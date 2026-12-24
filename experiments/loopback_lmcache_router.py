"""Private 227 experiment using official DLRouter routing and existing Workers."""

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import aiohttp
from fastapi import HTTPException
import uvicorn

from dlrouter.api.app import create_app
from dlrouter.backends.vllm.backend import VLLMBackend
from dlrouter.config import RouterConfig
from dlrouter.constants import BackendType, ServingStrategy
from dlrouter.routing.prefill_owner import CacheRequest, Owner, Reservation, RetrieveReceipt
from dot_retrieve_receipt import Claim, aggregate
from experiments.lease_probe_provider import CompletedPrefill, complete


MODEL = 'dot-combined'
URLS = ('http://127.0.0.1:16756', 'http://127.0.0.1:16766')
DECODE = 'http://127.0.0.1:16758'
GATE = Path('/out/gate')
RECEIPTS = Path('/out/receipts')
PLAN = Path('/out/fixtures.json')
LAB_PORT = 16760


def epoch(index):
    return (GATE / f'owner.{index}.epoch').read_text().strip()


def put(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(value)
    tmp.replace(path)


async def until(callback, done_task=None, seconds=14):
    async def poll():
        while True:
            value = callback()
            if value is not None:
                return value
            if done_task is not None and done_task.done():
                done_task.result()
                raise ValueError('Prefill returned before its expected native barrier')
            await asyncio.sleep(0.035)

    return await asyncio.wait_for(poll(), seconds)


def maybe_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


async def completion(session, url, tokens, n, kv=None):
    body = dict(model=MODEL, prompt=list(tokens), temperature=0, max_tokens=n, return_token_ids=True)
    if kv is not None:
        body['kv_transfer_params'] = kv
    async with session.post(url + '/v1/completions', json=body, allow_redirects=False) as r:
        if r.status != 200:
            raise ValueError(f'loopback Worker returned HTTP {r.status}')
        return await r.json()


class LabWorkers:
    def __init__(self, session, tag, bad_receipt):
        self.session = session
        self.tag = tag
        self.bad_receipt = bad_receipt

    @asynccontextmanager
    async def begin(self, owner, request):
        slot = int(owner.worker)
        prefix = GATE / f'{self.tag}.{slot}'
        kv = dict(do_remote_decode=True, do_remote_prefill=False, dot_lease_tag=self.tag)
        task = asyncio.create_task(completion(self.session, URLS[slot], request.token_ids, 1, kv))
        pin = None
        resumed = False
        try:
            pin = await until(lambda: maybe_json(prefix.with_suffix(f'.{slot}.pinned')), task)
            native = pin['internal_request_id']
            if pin['epoch'] != owner.epoch or pin['tag'] != self.tag or pin['event'] != 'pinned':
                raise ValueError('stale or wrong probe reply')
            r = Reservation(1, owner, request, native, uuid4().hex, pin['tokens'])

            async def resume():
                nonlocal resumed
                if epoch(slot) != owner.epoch:
                    raise ValueError('owner changed before native admission')
                claim = Claim(
                    owner.worker, owner.epoch, request.attempt, r.native_id, r.reservation_id, r.pinned_tokens, 1
                )
                path = RECEIPTS / f'{self.tag}.{slot}.claim.json'
                put(path, json.dumps(vars(claim)))
                put(GATE / f'{self.tag}.{slot}.admit', owner.epoch)
                resumed = True
                result = await task
                admitted = await until(lambda: maybe_json(GATE / f'{self.tag}.{slot}.guarded_admitted'))
                if admitted['internal_request_id'] != native or admitted['tokens'] != r.pinned_tokens:
                    raise ValueError('native admission differs from pin')
                record = await until(lambda: aggregate(RECEIPTS, claim))
                if epoch(slot) != owner.epoch:
                    raise ValueError('owner changed after native retrieval')
                actual = RetrieveReceipt(
                    record['version'],
                    owner,
                    record['attempt'],
                    record['native_id'],
                    record['reservation_id'],
                    record['retrieved_tokens'],
                )
                if self.bad_receipt:
                    actual = replace(actual, native_id='test-mismatched-receipt')
                print(
                    f'RETRIEVED {self.tag} P={slot} native={native} '
                    f'tokens={record["retrieved_tokens"]} fault={self.bad_receipt}',
                    flush=True,
                )
                return CompletedPrefill(result['kv_transfer_params'], actual)

            yield SimpleNamespace(reservation=r, resume=resume)
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            if not resumed and pin is not None:
                aborted = await until(lambda: maybe_json(GATE / f'{self.tag}.{slot}.cancelled'))
                if aborted['internal_request_id'] != pin['internal_request_id']:
                    raise ValueError('cancellation of held Prefill was not confirmed')
                if pin['tokens']:
                    released = await until(lambda: maybe_json(GATE / f'{self.tag}.{slot}.released'))
                    if released['internal_request_id'] != pin['internal_request_id']:
                        raise ValueError('candidate cache lock was not released')
                print(f'ABORTED {self.tag} P={slot} tokens={pin["tokens"]}', flush=True)

    async def decode(self, request, stage):
        print(f'DECODE {self.tag} parent={stage.receipt.native_id}', flush=True)
        return await completion(self.session, DECODE, request.token_ids, 8, stage.transfer)


class LabBackend(VLLMBackend):
    async def handle_pd_request(self, request_data, model_name, endpoint, stream, context):
        tokens = tuple(request_data['prompt'])
        fixtures = json.loads(PLAN.read_text())
        matched = [item for item in fixtures if tuple(item['tokens']) == tokens]
        if stream or endpoint != '/v1/completions' or not matched or model_name != MODEL:
            raise HTTPException(400, 'only enrolled offline fixture completions are accepted')
        fixture = matched[0]
        request = CacheRequest(
            'private-lab',
            MODEL,
            'qwen3-fp16-block16-single-group',
            uuid4().hex,
            tokens,
            tuple(Owner(str(i), epoch(i)) for i in (0, 1)),
        )
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=45)) as session:
            workers = LabWorkers(session, fixture['tag'], fixture.get('bad_receipt', False))

            async def fallback():
                print(f'COLD_FALLBACK {fixture["tag"]}', flush=True)
                return await completion(session, DECODE, tokens, 8)

            try:
                return await complete(workers, request, fallback, 24)
            except (ValueError, TimeoutError, aiohttp.ClientError) as exc:
                print(f'GUARDED_FAILURE {fixture["tag"]} {type(exc).__name__} {exc}', flush=True)
                raise HTTPException(502, 'guarded Prefill could not be verified') from None


def main():
    conf = dict(prefill_urls=','.join(URLS), decode_urls=DECODE, models=MODEL)
    backend = LabBackend(pd_config=VLLMBackend.parse_config(**conf))
    app = create_app(
        RouterConfig(
            backend_type=BackendType.VLLM,
            serving_strategy=ServingStrategy.DISTSERVE,
            cache_status=False,
            backend_config=conf,
        ),
        backend_override=backend,
    )
    uvicorn.run(app, host='127.0.0.1', port=LAB_PORT)


if __name__ == '__main__':
    main()
