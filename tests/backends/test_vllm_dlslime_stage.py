import asyncio
import json
from dataclasses import replace
from hashlib import sha256
from time import time_ns
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web

from dlrouter.backends.base import PDRequestContext
from dlrouter.backends.vllm.backend import VLLMBackend
from dlrouter.backends.vllm.dlslime_stage import DLSlimeStageExecutor, StageOffer, StageReceipt
from dlrouter.backends.vllm.kv_transfer import VLLMKVTransferAdapter
from dlrouter.constants import EngineRole
from dlrouter.models.protocol import CompletionRequest


SOURCE = 'http://127.0.0.1:8200'
SINK = 'http://127.0.0.1:8201'
REQUEST = {'model': 'm', 'prompt': list(range(49)), 'max_tokens': 2}
DIGEST = 'b' * 64


def _offer(attempt, **changes):
    prefix = json.dumps(REQUEST['prompt'][:48], separators=(',', ':')).encode()
    return {
        'version': 1,
        'tenant': 'local-lab',
        'generation': 'g1',
        'attempt': attempt,
        'prompt_fingerprint': sha256(prefix).hexdigest(),
        'layout_fingerprint': 'a' * 64,
        'tokens': 48,
        'nbytes': 5_505_024,
        'payload_sha256': DIGEST,
        'expires_ns': time_ns() + 20_000_000_000,
        **changes,
    }


def _context(source=SOURCE, sink=SINK):
    manager = Mock()
    manager.get_node_url.side_effect = lambda _, role, request_key: source if role == EngineRole.PREFILL else sink
    manager.pre_call.return_value = 1.0
    return PDRequestContext(node_manager=manager, request_key='must not treat this as measured residency')


def _receipts(pair, offer):
    return tuple(
        StageReceipt(url, 'd' * 64, offer.attempt, offer.payload_sha256, offer.nbytes)
        for url in (pair.prefill_url, pair.decode_url)
    )


def _setup(prefill=None, stage=None):
    sequence = []

    async def forward(url, payload, attempt):
        sequence.append(('prefill' if url == SOURCE else 'decode', payload))
        if url == SOURCE:
            return prefill(attempt) if prefill else {'kv_transfer_params': {'dlslime_stage_offer': _offer(attempt)}}
        return {'choices': [{'text': 'ok'}], 'kv_transfer_params': {'internal': True}}

    async def perform_stage(pair, offer):
        sequence.append(('stage', offer))
        return await stage(pair, offer) if stage else _receipts(pair, offer)

    transport = Mock(forward_staged_request=AsyncMock(side_effect=forward))
    coordinator = Mock(stage=AsyncMock(side_effect=perform_stage), finish=AsyncMock())
    executor = DLSlimeStageExecutor(
        transport,
        coordinator,
        tenant='local-lab',
        prefill_urls=frozenset({SOURCE}),
        decode_urls=frozenset({SINK}),
        stage_timeout=0.05,
    )
    return executor, coordinator, sequence


@pytest.mark.asyncio
async def test_staged_vllm_uses_committed_offer_and_receipts():
    executor, coordinator, sequence = _setup()
    context = _context()
    response = await executor.execute(REQUEST, '/v1/completions', False, context)
    assert response.status_code == 200
    assert json.loads(response.body) == {'choices': [{'text': 'ok'}]}
    assert [step for step, _ in sequence] == ['prefill', 'stage', 'decode']
    prefill, offer, decode = [payload for _, payload in sequence]
    assert prefill['max_tokens'] == 1
    assert prefill['kv_transfer_params'] == {'do_remote_decode': True, 'dlslime_attempt': offer.attempt}
    assert isinstance(offer, StageOffer)
    assert decode['max_tokens'] == 2
    assert decode['prompt'] == REQUEST['prompt']
    assert decode['kv_transfer_params'] == {
        'do_remote_prefill': True,
        'dlslime_attempt': offer.attempt,
        'dlslime_stage_offer': offer.model_dump(),
    }
    assert 'kv_transfer_params' not in REQUEST
    coordinator.finish.assert_awaited_once()
    assert context.node_manager.pre_call.call_count == context.node_manager.post_call.call_count == 2
    assert all(call.kwargs['request_key'] is None for call in context.node_manager.get_node_url.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'changes',
    [
        None,
        {'tenant': 'other'},
        {'attempt': 'b' * 32},
        {'prompt_fingerprint': '0' * 64},
        {'expires_ns': 1},
        {'expires_ns': 10**24},
        {'tokens': 49},
        {'nbytes': 129 << 20},
    ],
)
async def test_missing_or_mismatched_offer_does_not_fall_back(changes):
    def prefill(attempt):
        if changes is None:
            return {'choices': []}
        return {'kv_transfer_params': {'dlslime_stage_offer': _offer(attempt, **changes)}}

    executor, coordinator, sequence = _setup(prefill=prefill)
    assert (await executor.execute(REQUEST, '/v1/completions', False, _context())).status_code == 502
    assert [step for step, _ in sequence] == ['prefill']
    coordinator.stage.assert_not_awaited()
    coordinator.finish.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'changes',
    [
        {'endpoint': SOURCE},
        {'pair_sha256': 'b' * 64},
        {'attempt': 'a' * 32},
        {'nbytes': 15},
        {'payload_sha256': 'f' * 64},
    ],
)
async def test_mismatched_receipts_never_reach_decode(changes):
    async def stage(pair, offer):
        source, sink = _receipts(pair, offer)
        return source, replace(sink, **changes)

    executor, coordinator, sequence = _setup(stage=stage)
    assert (await executor.execute(REQUEST, '/v1/completions', False, _context())).status_code == 502
    assert [step for step, _ in sequence] == ['prefill', 'stage']
    coordinator.finish.assert_awaited_once()


@pytest.mark.asyncio
async def test_timeout_and_cancellation_do_not_reach_decode():
    ready = asyncio.Event()

    async def stage(_pair, _offer):
        ready.set()
        await asyncio.Event().wait()

    executor, coordinator, sequence = _setup(stage=stage)
    assert (await executor.execute(REQUEST, '/v1/completions', False, _context())).status_code == 504
    coordinator.finish.assert_awaited_once()
    ready.clear()
    sequence.clear()
    task = asyncio.create_task(executor.execute(REQUEST, '/v1/completions', False, _context()))
    await ready.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [step for step, _ in sequence] == ['prefill', 'stage']
    assert coordinator.finish.await_count == 2


@pytest.mark.asyncio
async def test_rejects_unsupported_request_and_unknown_pair_before_forwarding():
    executor, coordinator, sequence = _setup()
    for request in (
        {**REQUEST, 'kv_transfer_params': {}},
        {**REQUEST, 'prompt': [[1]]},
        {**REQUEST, 'n': 2},
        {**REQUEST, 'session_id': 2},
    ):
        assert (await executor.execute(request, '/v1/completions', False, _context())).status_code == 400
    assert (await executor.execute(REQUEST, '/v1/chat/completions', False, _context())).status_code == 400
    assert (await executor.execute(REQUEST, '/v1/completions', True, _context())).status_code == 400
    context = _context(sink='http://other.invalid:80')
    assert (await executor.execute(REQUEST, '/v1/completions', False, context)).status_code == 503
    assert not sequence
    coordinator.finish.assert_not_awaited()


def test_existing_backend_default_unchanged():
    assert isinstance(VLLMBackend()._get_pd_executor().adapter, VLLMKVTransferAdapter)
    with pytest.raises(ValueError, match='static P/D URLs'):
        VLLMBackend(stage_coordinator=Mock(), stage_tenant='local-lab')
    with pytest.raises(ValueError, match='trusted coordinator'):
        VLLMBackend(stage_tenant='local-lab')


@pytest.mark.asyncio
@pytest.mark.parametrize('redirect', [False, True])
async def test_actual_loopback_workers_use_http_status_and_do_not_follow_redirects(redirect):
    events = []

    async def prefill(request):
        payload = await request.json()
        events.append('P')
        assert request.headers['X-Request-Id'] == payload['kv_transfer_params']['dlslime_attempt']
        return web.json_response(
            {'kv_transfer_params': {'dlslime_stage_offer': _offer(request.headers['X-Request-Id'])}}
        )

    async def decode(request):
        data = await request.json()
        events.append('D')
        assert data['kv_transfer_params']['dlslime_stage_offer']['payload_sha256'] == DIGEST
        if 'session_id' in data and not isinstance(data['session_id'], str):
            raise web.HTTPBadRequest(reason='Input should be a valid string: body.session_id')
        assert data['max_tokens'] == 2
        assert data['temperature'] == 0.25
        if redirect:
            raise web.HTTPTemporaryRedirect(location='/unexpected')
        return web.json_response({'choices': [{'text': 'ok'}]})

    runners = []
    urls = []
    for handler in (prefill, decode):
        app = web.Application()
        app.router.add_post('/v1/completions', handler)
        runner = web.AppRunner(app)
        runners.append(runner)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        urls.append(f'http://127.0.0.1:{runner.addresses[0][1]}')

    async def stage(pair, offer):
        events.append('stage')
        return _receipts(pair, offer)

    backend = VLLMBackend(
        pd_config=VLLMBackend.parse_config(prefill_urls=urls[0], decode_urls=urls[1]),
        stage_coordinator=Mock(stage=AsyncMock(side_effect=stage), finish=AsyncMock()),
        stage_tenant='local-lab',
    )
    try:
        # Serializing the actual OpenAI route model adds the default sentinel.
        payload = CompletionRequest(**REQUEST, temperature=0.25).model_dump(exclude_none=True)
        assert payload['session_id'] == -1
        result = await backend.handle_pd_request(payload, 'm', '/v1/completions', False, _context(*urls))
        assert result.status_code == (502 if redirect else 200)
        if not redirect:
            assert json.loads(result.body) == {'choices': [{'text': 'ok'}]}
        assert events == ['P', 'stage', 'D']
    finally:
        await backend.close()
        for runner in runners:
            await runner.cleanup()
