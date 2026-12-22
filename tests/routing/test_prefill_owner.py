"""App-level contract fixture; only the separate lab exercised actual LMCache."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from dlrouter.routing.prefill_owner import (
    CacheProviderUnavailableError,
    CacheRequest,
    Owner,
    Reservation,
    RetrieveReceipt,
    confirmed_tokens,
    reserve,
)


OWNER = Owner('prefill-b', 'ready-generation')
OTHER = Owner('prefill-a', 'other-generation')
REQ = CacheRequest('deployment-scope', 'Qwen3-0.6B', 'layout', 'trusted-attempt', tuple(range(730)), (OTHER, OWNER))
PIN = Reservation(1, OWNER, REQ, 'worker-native-prefill', 'reservation', 512)
RECEIPT = RetrieveReceipt(1, OWNER, REQ.attempt, PIN.native_id, PIN.reservation_id, 512)


def app_fixture(pin=PIN, receipt=RECEIPT, *, mode='ok'):
    trace = []

    class Provider:
        @asynccontextmanager
        async def pin(self, request):
            assert request == REQ
            trace.append('pin')
            try:
                if mode == 'delay':
                    await asyncio.sleep(10)
                if mode == 'unavailable':
                    raise CacheProviderUnavailableError
                yield pin
            finally:
                trace.append('release')

    app = FastAPI()

    @app.post('/v1/completions')
    async def call():
        async with reserve(None if mode == 'off' else Provider(), REQ, 0.05) as pinned:
            if pinned is None:
                trace.append('original')
                return {'worker': OTHER.worker, 'cached_tokens': 0}
            trace.append('guarded-prefill')
            try:
                cached = confirmed_tokens(pinned, receipt)
            except ValueError as exc:
                raise HTTPException(502, 'guarded worker did not confirm retrieve') from exc
            trace.append('decode')
            return {'worker': pinned.owner.worker, 'cached_tokens': cached}

    return TestClient(app), trace


def test_same_native_retrieve_opens_decode_and_ignores_client_claims():
    client, trace = app_fixture()
    response = client.post('/v1/completions', json={'owner': 'untrusted', 'tokens': 730})
    assert response.json() == {'worker': OWNER.worker, 'cached_tokens': 512}
    assert trace == ['pin', 'guarded-prefill', 'decode', 'release']


@pytest.mark.parametrize(
    ('pin', 'mode'),
    [
        (None, 'ok'),
        (replace(PIN, owner=Owner(OWNER.worker, 'restarted')), 'ok'),
        (replace(PIN, request=replace(REQ, scope='other-scope')), 'ok'),
        (replace(PIN, request=replace(REQ, token_ids=(42,))), 'ok'),
        (replace(PIN, version=2), 'ok'),
        (PIN, 'unavailable'),
        (PIN, 'delay'),
        (PIN, 'off'),
    ],
)
def test_admission_miss_or_unavailable_uses_original_route(pin, mode):
    client, trace = app_fixture(pin=pin, mode=mode)
    assert client.post('/v1/completions').json() == {'worker': OTHER.worker, 'cached_tokens': 0}
    assert trace == (['original'] if mode == 'off' else ['pin', 'release', 'original'])


@pytest.mark.parametrize(
    'receipt',
    [
        replace(RECEIPT, native_id='another-prefill-request'),
        replace(RECEIPT, owner=Owner(OWNER.worker, 'restarted')),
        replace(RECEIPT, reservation_id='prior-reservation'),
        replace(RECEIPT, attempt='prior-attempt'),
        replace(RECEIPT, retrieved_tokens=0),
        replace(RECEIPT, retrieved_tokens=513),
    ],
)
def test_guarded_mismatch_stops_decode_without_unguarded_replay(receipt):
    client, trace = app_fixture(receipt=receipt)
    assert client.post('/v1/completions').status_code == 502
    assert trace == ['pin', 'guarded-prefill', 'release']
