"""Single-request lab glue. No stock worker implementation or public controls here."""

from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from dlrouter.routing.prefill_owner import (
    CacheProviderUnavailableError,
    Reservation,
    confirmed_tokens,
    reserve,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from contextlib import AbstractAsyncContextManager

    from dlrouter.routing.prefill_owner import CacheRequest, Owner, RetrieveReceipt


@dataclass(frozen=True)
class CompletedPrefill:
    # Keep engine transfer metadata private to the decoder transport adapter.
    transfer: dict
    receipt: RetrieveReceipt


class HeldPrefill(Protocol):
    reservation: Reservation

    async def resume(self) -> CompletedPrefill:
        """Continue the already held native Prefill, never send a new HTTP request."""


class LabWorkers(Protocol):
    def begin(
        self,
        owner: Owner,
        request: CacheRequest,
    ) -> AbstractAsyncContextManager[HeldPrefill | None]:
        """Open a fixed private worker endpoint; release/wait for abort on exit."""

    async def decode(self, request: CacheRequest, stage: CompletedPrefill) -> dict:
        """Use the existing authenticated, validated P/D transport."""


class LeaseProbeProvider:
    """Bound to a single router request; never share between concurrent requests."""

    def __init__(self, workers: LabWorkers) -> None:
        self.workers = workers
        self._handle: HeldPrefill | None = None
        self._used = False
        self._resumed = False

    @asynccontextmanager
    async def pin(self, request: CacheRequest):
        if self._used:
            raise RuntimeError('cache provider is single-use')
        self._used = True
        async with AsyncExitStack() as all_open:
            choices: list[tuple[HeldPrefill, AsyncExitStack]] = []
            for owner in request.eligible:
                entry = await all_open.enter_async_context(AsyncExitStack())
                try:
                    held = await entry.enter_async_context(self.workers.begin(owner, request))
                except CacheProviderUnavailableError:
                    held = None
                if held is None:
                    continue
                pin = held.reservation
                if (
                    type(pin.version) is int
                    and pin.version == request.version
                    and pin.owner == owner
                    and pin.request == request
                    and type(pin.pinned_tokens) is int
                    and 0 < pin.pinned_tokens <= len(request.token_ids)
                    and pin.native_id
                    and pin.reservation_id
                ):
                    choices.append((held, entry))
                else:
                    await entry.aclose()
            if not choices:
                yield None
                return
            # Keep baseline candidate order on a tie.
            winner, _ = max(choices, key=lambda choice: choice[0].reservation.pinned_tokens)
            for held, entry in choices:
                if held is not winner:
                    await entry.aclose()
            self._handle = winner
            try:
                yield winner.reservation
            finally:
                self._handle = None

    async def resume(self, pin: Reservation) -> CompletedPrefill:
        if self._resumed or self._handle is None or self._handle.reservation is not pin:
            raise ValueError('reservation is not the current live Prefill')
        self._resumed = True
        stage = await self._handle.resume()
        confirmed_tokens(pin, stage.receipt)
        if stage.transfer.get('remote_request_id') != pin.native_id:
            raise ValueError('transfer request does not match the reservation')
        return stage


async def complete(
    workers: LabWorkers,
    request: CacheRequest,
    fallback: Callable[[], Awaitable[dict]],
    timeout: float,
) -> dict:
    """Assembly point for a private product-router experiment.

    Fallback is only legal before resume. The driver must enforce its bounded
    engine/transport deadlines and treat failed cleanup as an error.
    """
    provider = LeaseProbeProvider(workers)
    async with reserve(provider, request, timeout) as pin:
        if pin is None:
            return await fallback()
        stage = await provider.resume(pin)
        return await workers.decode(request, stage)
