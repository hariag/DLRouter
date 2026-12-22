from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from dlrouter.routing.prefill_owner import Reservation, RetrieveReceipt
from experiments.lease_probe_provider import CompletedPrefill, complete
from tests.routing.test_prefill_owner import OTHER, OWNER, REQ


class Held:
    def __init__(self, owner, request, token_count, trace, bad):
        self.reservation = Reservation(
            1, owner, request, 'native-' + owner.worker, 'lease-' + owner.worker, token_count
        )
        self.trace = trace
        self.bad = bad

    async def resume(self):
        r = self.reservation
        self.trace.append(('resume', r.native_id))
        receipt = RetrieveReceipt(1, r.owner, r.request.attempt, r.native_id, r.reservation_id, r.pinned_tokens)
        if self.bad:
            receipt = replace(receipt, native_id='unrelated-native-request')
        return CompletedPrefill({'remote_request_id': r.native_id}, receipt)


class Driver:
    def __init__(self, counts, trace, bad=False):
        self.counts = counts
        self.trace = trace
        self.bad = bad

    @asynccontextmanager
    async def begin(self, owner, request):
        held = Held(owner, request, self.counts[owner], self.trace, self.bad)
        self.trace.append(('begin', held.reservation.native_id))
        try:
            yield held
        finally:
            self.trace.append(('release', held.reservation.native_id))

    async def decode(self, request, stage):
        native_id = stage.transfer['remote_request_id']
        assert native_id == stage.receipt.native_id
        assert request is REQ
        self.trace.append(('decode', native_id))
        return {'retrieved': stage.receipt.retrieved_tokens}

    async def fallback(self):
        self.trace.append(('fallback', None))
        return {}


@pytest.mark.asyncio
@pytest.mark.parametrize(('first', 'second', 'chosen'), [(512, 0, OTHER), (0, 512, OWNER), (512, 512, OTHER)])
async def test_two_actual_inflight_handles_choose_then_resume_same_handle(first, second, chosen):
    trace = []
    driver = Driver({OTHER: first, OWNER: second}, trace)
    assert await complete(driver, REQ, driver.fallback, 1) == {'retrieved': 512}
    native = 'native-' + chosen.worker
    other = 'native-' + (OTHER.worker if chosen == OWNER else OWNER.worker)
    events = [
        ('begin', 'native-' + OTHER.worker),
        ('begin', 'native-' + OWNER.worker),
        ('release', other),
    ]
    if first == 0:
        events[1], events[2] = events[2], events[1]
    assert trace == [
        *events,
        ('resume', native),
        ('decode', native),
        ('release', native),
    ]


@pytest.mark.asyncio
async def test_no_hit_falls_back_and_releases_every_handle():
    trace = []
    driver = Driver({OTHER: 0, OWNER: 0}, trace)
    assert await complete(driver, REQ, driver.fallback, 1) == {}
    assert trace[-1] == ('fallback', None)
    assert [action for action, _ in trace].count('release') == 2
    assert not {'decode', 'resume'} & {action for action, _ in trace}


@pytest.mark.asyncio
async def test_foreign_native_receipt_does_not_open_decode_or_fallback():
    trace = []
    driver = Driver({OTHER: 0, OWNER: 512}, trace, bad=True)
    with pytest.raises(ValueError, match='unconfirmed cache retrieve'):
        await complete(driver, REQ, driver.fallback, 1)
    assert [action for action, _ in trace].count('release') == 2
    assert not {'decode', 'fallback'} & {action for action, _ in trace}
