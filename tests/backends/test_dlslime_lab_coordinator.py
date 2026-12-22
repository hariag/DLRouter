from __future__ import annotations

import asyncio
from time import time_ns
from unittest.mock import AsyncMock

import pytest

from dlrouter.backends.pd.selection import PDPair
from dlrouter.backends.vllm.dlslime_stage import StageOffer
from experiments.dlslime_ssh_coordinator import SSHLabCoordinator, _identity


class FakePeer:
    def __init__(self, role, wire):
        self.role = role
        self.url = 'http://127.0.0.1:' + ('8200' if role == 'source' else '8201')
        self.wire = wire
        self.own_desc = {'role': role, 'fixed-qpn': 5 if role == 'source' else 7}
        self.cleanup = AsyncMock()
        self.verify_artifact = AsyncMock()
        self.launch_count = 0

    async def prepare(self, attempt):
        return f'/tmp/mock/{self.role}/{attempt}'

    async def launch(self, role, _directory):
        assert role == self.role
        self.launch_count += 1
        return FakeProcess()

    async def read(self, _, name):
        if name == 'qp.json':
            return self.own_desc
        if name == 'ready.json':
            assert 'peer.json' in self.wire[self.role]
            return {'role': self.role, 'pair': self.wire['pair']}
        bound = self.wire[self.role]['go.json']
        if name == 'sink-arm.json':
            assert self.role == 'sink'
            assert self.wire['sink']['permit-recv.json'] == bound
            assert 'sink-arm.json' not in self.wire['source']
            return {**bound, **self.wire.get('arm_overrides', {})}
        if name == 'receipt.json':
            assert self.wire['source']['sink-arm.json'] == bound
            return {'role': self.role, **bound, 'await_completion_ns': 0}
        raise AssertionError(f'unexpected control read: {name}')

    async def write(self, _, name, value):
        self.wire[self.role][name] = value


class FakeProcess:
    async def wait(self):
        await asyncio.sleep(0)
        return 0


def _setup():
    wire = {'source': {}, 'sink': {}}
    p, d = FakePeer('source', wire), FakePeer('sink', wire)
    wire['pair'] = _identity({'source': p.own_desc, 'sink': d.own_desc})
    offer = StageOffer(
        version=1,
        tenant='local-lab',
        generation='test',
        attempt='a' * 32,
        prompt_fingerprint='b' * 64,
        layout_fingerprint='c' * 64,
        tokens=48,
        nbytes=5_505_024,
        payload_sha256='d' * 64,
        expires_ns=time_ns() + 20_000_000_000,
    )
    return SSHLabCoordinator(p, d), offer, wire


@pytest.mark.asyncio
async def test_lab_coordinator_binds_both_reports_and_cleans_after_exit():
    coordinator, offer, wire = _setup()
    source, sink = await coordinator.stage(coordinator.pair, offer)
    assert source.pair_sha256 == sink.pair_sha256 == wire['pair']
    assert source.attempt == sink.attempt == offer.attempt
    assert wire['source']['stale-arm.json']['pair'] != wire['pair']
    assert source.endpoint == coordinator.pair.prefill_url
    assert sink.endpoint == coordinator.pair.decode_url
    await coordinator.finish(coordinator.pair, offer.attempt)
    for peer in coordinator.peers:
        peer.cleanup.assert_awaited_once()
    assert coordinator._runs == {}


@pytest.mark.asyncio
async def test_lab_coordinator_refuses_old_arm_and_unconfigured_pair():
    coordinator, offer, wire = _setup()
    with pytest.raises(ValueError, match='verified lab pair'):
        await coordinator.stage(PDPair('http://bad.invalid', coordinator.pair.decode_url), offer)
    wire['arm_overrides'] = {'pair': 'f' * 64}
    with pytest.raises(RuntimeError, match='receive arm'):
        await coordinator.stage(coordinator.pair, offer)
    assert 'sink-arm.json' not in wire['source']
    await coordinator.finish(coordinator.pair, offer.attempt)


@pytest.mark.asyncio
async def test_bad_artifact_on_one_side_launches_neither_side_and_cleans_the_attempt():
    coordinator, offer, _ = _setup()
    source, sink = coordinator.peers
    sink.verify_artifact.side_effect = ValueError('invalid digest')
    with pytest.raises(RuntimeError, match='preparation'):
        await coordinator.stage(coordinator.pair, offer)
    assert source.launch_count == 0
    assert sink.launch_count == 0
    await coordinator.finish(coordinator.pair, offer.attempt)
    source.cleanup.assert_awaited_once_with(None, offer.attempt)
    sink.cleanup.assert_awaited_once_with(None, offer.attempt)
    assert coordinator._runs == {}
