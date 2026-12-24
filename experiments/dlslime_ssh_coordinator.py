"""Loopback-only DLRouter lab driver for the exact DLSlime sidecar protocol.

Operator-provided config binds fixed SSH targets and private scratch/stage
directories. SSH transfers control JSON, never KV bytes. The independently
installed sidecar is checked against the operator-pinned upstream file SHA.
Not intended as a production RPC transport.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shlex
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path, PurePosixPath
from time import monotonic, time_ns
from typing import Any

import uvicorn

from dlrouter.api.app import create_app
from dlrouter.backends.pd.selection import PDPair
from dlrouter.backends.vllm.backend import VLLMBackend
from dlrouter.backends.vllm.dlslime_stage import StageOffer, StageReceipt
from dlrouter.config import RouterConfig
from dlrouter.constants import BackendType, ServingStrategy


_CONTROL_FILES = (
    'qp.json',
    'peer.json',
    'ready.json',
    'go.json',
    'stale-arm.json',
    'permit-recv.json',
    'sink-arm.json',
    'receipt.json',
)
_SAFE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}')
_HEX = re.compile(r'[0-9a-f]{64}')
_ATTEMPT = re.compile(r'[0-9a-f]{32}')
_SIZES = (5_505_024, 7_340_032)
_READ = """import json, pathlib, sys, time
f = pathlib.Path(sys.argv[1])
end = time.monotonic() + 10
while True:
    try:
        with f.open('rb') as stream:
            data = stream.read(65537)
        if len(data) > 65536 or not isinstance(json.loads(data), dict):
            raise ValueError('invalid control message')
        sys.stdout.buffer.write(data)
        break
    except FileNotFoundError:
        if time.monotonic() >= end:
            raise
        time.sleep(.025)
"""
_WRITE = """import pathlib, sys
f = pathlib.Path(sys.argv[1])
t = f.with_suffix('.router-tmp')
with t.open('x') as out:
    out.write(sys.argv[2])
t.replace(f)
"""
_CHECK = """import hashlib, pathlib, sys
path, expected = pathlib.Path(sys.argv[1]), sys.argv[2]
if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
    raise SystemExit('sidecar digest mismatch')
"""


def _identity(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class Peer:
    url: str
    alias: str
    nic: str
    python: str
    sidecar: str
    sidecar_sha256: str
    work_root: str
    stage: str
    socket: str | None = None
    sdk_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _SAFE.fullmatch(self.alias) or not _SAFE.fullmatch(self.nic):
            raise ValueError('invalid configured SSH alias or NIC')
        if not _HEX.fullmatch(self.sidecar_sha256):
            raise ValueError('invalid pinned sidecar SHA')
        for value in (self.python, self.sidecar, self.work_root, self.stage):
            path = PurePosixPath(value)
            if not path.is_absolute() or len(path.parts) < 3 or '..' in path.parts:
                raise ValueError('configured paths must be explicit private absolute paths')
        if any(not re.fullmatch(r'[A-Z_][A-Z0-9_]*', key) for key in self.sdk_env):
            raise ValueError('invalid process environment key')

    async def spawn(self, *command: str, quiet: bool = False) -> asyncio.subprocess.Process:
        ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=5']
        if self.socket:
            ssh.extend(('-S', self.socket))
        return await asyncio.create_subprocess_exec(
            *ssh,
            '--',
            self.alias,
            shlex.join(command),
            stdout=asyncio.subprocess.DEVNULL if quiet else asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            stdin=asyncio.subprocess.DEVNULL,
        )

    async def run(self, *command: str) -> str:
        proc = await self.spawn(*command)
        try:
            result, _ = await asyncio.wait_for(proc.communicate(), timeout=12)
        except BaseException:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()
            raise
        if proc.returncode != 0:
            raise RuntimeError('lab sidecar control operation failed')
        return result.decode()

    async def read(self, directory: str, name: str) -> dict[str, Any]:
        return json.loads(await self.run('python3', '-c', _READ, f'{directory}/{name}'))

    async def write(self, directory: str, name: str, value: dict[str, Any]) -> None:
        await self.run('python3', '-c', _WRITE, f'{directory}/{name}', json.dumps(value, separators=(',', ':')))

    async def verify_artifact(self) -> None:
        await self.run('python3', '-c', _CHECK, self.sidecar, self.sidecar_sha256)

    async def prepare(self, attempt: str) -> str:
        template = f'{self.work_root.rstrip("/")}/dlrouter-stage.{attempt}.XXXXXXXX'
        directory = (await self.run('mktemp', '-d', '--', template)).strip()
        if not re.fullmatch(re.escape(template[:-8]) + r'[A-Za-z0-9]{8}', directory):
            raise RuntimeError('invalid private scratch directory')
        return directory

    async def launch(self, role: str, directory: str) -> asyncio.subprocess.Process:
        return await self.spawn(
            'timeout',
            '--kill-after=2',
            '25',
            'env',
            '-u',
            'PYTHONOPTIMIZE',
            *(f'{k}={v}' for k, v in self.sdk_env.items()),
            self.python,
            '-u',
            self.sidecar,
            role,
            self.nic,
            directory,
            self.stage,
            quiet=True,
        )

    async def cleanup(self, directory: str | None, attempt: str) -> None:
        if directory:
            # Fixed known files only; never recursively remove an operator-supplied directory.
            names = list(_CONTROL_FILES)
            names += [name + '.tmp' for name in _CONTROL_FILES]
            names += [str(PurePosixPath(name).with_suffix('.router-tmp')) for name in _CONTROL_FILES]
            await self.run('rm', '-f', '--', *(f'{directory}/{name}' for name in names))
            await self.run('rmdir', '--', directory)
        await self.run(
            'rm',
            '-f',
            '--',
            *(f'{self.stage}/{attempt}{suffix}' for suffix in ('.kv', '.kv.tmp', '.json', '.json.tmp')),
        )


@dataclass
class _StageRun:
    directories: list[str | None] = field(default_factory=lambda: [None, None])
    processes: list[asyncio.subprocess.Process] = field(default_factory=list)
    latest_start: float = 0.0
    cleanup: asyncio.Task[None] | None = None


class SSHLabCoordinator:
    """Serial adapter for the independently exercised one-shot sidecars."""

    def __init__(self, source: Peer, sink: Peer) -> None:
        self.peers = (source, sink)
        self.pair = PDPair(source.url, sink.url)
        self._runs: dict[str, _StageRun] = {}
        self._cleanups: set[asyncio.Task[None]] = set()

    async def stage(self, pair: PDPair, offer: StageOffer) -> tuple[StageReceipt, StageReceipt]:
        if (
            pair != self.pair
            or not _ATTEMPT.fullmatch(offer.attempt)
            or offer.nbytes not in _SIZES
            or offer.expires_ns <= time_ns()
            or self._runs
        ):
            raise ValueError('staging request does not match the idle verified lab pair')
        run = _StageRun()
        self._runs[offer.attempt] = run

        # No sidecar can start until both independently pinned artifacts
        # and both attempt-scoped directories are confirmed.
        await self._both(*(peer.verify_artifact() for peer in self.peers))

        async def prepare(index: int, peer: Peer) -> None:
            run.directories[index] = await peer.prepare(offer.attempt)

        await self._both(*(prepare(i, peer) for i, peer in enumerate(self.peers)))

        async def launch(peer: Peer, role: str, directory: str | None) -> None:
            if directory is None:
                raise RuntimeError('missing sidecar work directory')
            run.latest_start = monotonic()
            run.processes.append(await peer.launch(role, directory))

        await self._both(
            *(
                launch(peer, role, directory)
                for peer, role, directory in zip(self.peers, ('source', 'sink'), run.directories)
            )
        )
        source, sink = self.peers
        source_dir, sink_dir = run.directories
        if source_dir is None or sink_dir is None:
            raise RuntimeError('sidecar scratch paths are unavailable')

        source_desc, sink_desc = await asyncio.gather(
            source.read(source_dir, 'qp.json'), sink.read(sink_dir, 'qp.json')
        )
        pair_hash = _identity({'source': source_desc, 'sink': sink_desc})
        await asyncio.gather(
            source.write(source_dir, 'peer.json', sink_desc), sink.write(sink_dir, 'peer.json', source_desc)
        )
        ready = await asyncio.gather(source.read(source_dir, 'ready.json'), sink.read(sink_dir, 'ready.json'))
        if ready != [{'role': 'source', 'pair': pair_hash}, {'role': 'sink', 'pair': pair_hash}]:
            raise RuntimeError('both peers must report the current connection pair')
        bound = {
            'attempt': offer.attempt,
            'pair': pair_hash,
            'payload_sha256': offer.payload_sha256,
            'nbytes': offer.nbytes,
        }
        await asyncio.gather(
            source.write(source_dir, 'go.json', bound),
            sink.write(sink_dir, 'go.json', bound),
            source.write(
                source_dir,
                'stale-arm.json',
                {
                    **bound,
                    'pair': '0' * 64 if pair_hash != '0' * 64 else '1' * 64,
                },
            ),
        )
        await sink.write(sink_dir, 'permit-recv.json', bound)
        arm = await sink.read(sink_dir, 'sink-arm.json')
        if arm != bound:
            raise RuntimeError('receive arm is not bound to this attempt')
        await source.write(source_dir, 'sink-arm.json', arm)
        received = await asyncio.gather(source.read(source_dir, 'receipt.json'), sink.read(sink_dir, 'receipt.json'))
        for receipt, role in zip(received, ('source', 'sink')):
            elapsed = receipt.get('await_completion_ns')
            if (
                type(elapsed) is not int
                or elapsed < 0
                or receipt != {'role': role, **bound, 'await_completion_ns': elapsed}
            ):
                raise RuntimeError('authorized sidecar receipt does not match')
        exits = await asyncio.gather(*(process.wait() for process in run.processes))
        if exits != [0, 0] or offer.expires_ns <= time_ns():
            raise RuntimeError('both current sidecars must complete before lease expiry')
        return (
            StageReceipt(source.url, pair_hash, offer.attempt, offer.payload_sha256, offer.nbytes),
            StageReceipt(sink.url, pair_hash, offer.attempt, offer.payload_sha256, offer.nbytes),
        )

    @staticmethod
    async def _both(*operations) -> None:
        # Each control operation is bounded. Shield ownership-changing calls
        # long enough to capture directories/processes even after cancellation.
        setup = asyncio.gather(*operations, return_exceptions=True)
        try:
            results = await asyncio.shield(setup)
        except asyncio.CancelledError:
            await asyncio.shield(setup)
            raise
        if any(isinstance(result, BaseException) for result in results):
            raise RuntimeError('lab sidecar preparation failed')

    async def finish(self, pair: PDPair, attempt: str) -> None:
        if pair != self.pair or not _ATTEMPT.fullmatch(attempt):
            raise ValueError('invalid cleanup scope')
        run = self._runs.get(attempt)
        if run is None:
            # The prefill plugin may stage an export before a coordinator
            # session is started, including when its response fails validation.
            await self.peers[0].cleanup(None, attempt)
            return
        if run.cleanup is None:
            run.cleanup = asyncio.create_task(self._cleanup(attempt, run))
            self._cleanups.add(run.cleanup)
            run.cleanup.add_done_callback(self._cleanups.discard)
        await asyncio.shield(run.cleanup)

    async def _cleanup(self, attempt: str, run: _StageRun) -> None:
        try:
            # Never remove a buffer while the bounded remote sidecar owns it.
            statuses = await asyncio.gather(*(process.wait() for process in run.processes))
            if run.latest_start and statuses != [0, 0]:
                # An interrupted SSH connection may have returned before the
                # remote timeout ended. Give its bounded process time to exit.
                await asyncio.sleep(max(0.0, run.latest_start + 30 - monotonic()))
            await asyncio.gather(
                *(peer.cleanup(directory, attempt) for peer, directory in zip(self.peers, run.directories))
            )
        finally:
            self._runs.pop(attempt, None)

    async def close(self) -> None:
        if self._cleanups:
            await asyncio.wait(tuple(self._cleanups), timeout=30)


async def _serve(config: dict[str, Any], port: int) -> None:
    source, sink = Peer(**config['source']), Peer(**config['sink'])
    coordinator = SSHLabCoordinator(source, sink)
    kwargs = {'prefill_urls': source.url, 'decode_urls': sink.url, 'models': config['model']}
    backend = VLLMBackend(
        VLLMBackend.parse_config(**kwargs), stage_coordinator=coordinator, stage_tenant=config['tenant']
    )
    key = os.environ.get('DLROUTER_LAB_API_KEY')
    if not key:
        raise ValueError('set the private loopback DLROUTER_LAB_API_KEY')
    app = create_app(
        RouterConfig(
            backend_type=BackendType.VLLM,
            serving_strategy=ServingStrategy.DISTSERVE,
            backend_config=kwargs,
            api_keys=[key],
            cache_status=False,
        ),
        backend_override=backend,
    )
    try:
        await uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port, access_log=False)).serve()
    finally:
        await coordinator.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--port', type=int, default=8090)
    args = parser.parse_args()
    asyncio.run(_serve(json.loads(args.config.read_text()), args.port))


if __name__ == '__main__':
    main()
