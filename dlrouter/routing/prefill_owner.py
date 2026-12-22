"""Opt-in request-scoped cache owner interface, not a stock LMCache client."""

from __future__ import annotations

import asyncio
import math
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@dataclass(frozen=True)
class Owner:
    worker: str
    epoch: str


@dataclass(frozen=True)
class CacheRequest:
    """All values are assembled by trusted application code, not HTTP input."""

    version: ClassVar[int] = 1
    scope: str
    model: str
    layout: str
    attempt: str
    token_ids: tuple[int, ...]
    eligible: tuple[Owner, ...]


@dataclass(frozen=True)
class Reservation:
    version: int
    owner: Owner
    request: CacheRequest
    native_id: str
    reservation_id: str
    pinned_tokens: int


@dataclass(frozen=True)
class RetrieveReceipt:
    version: int
    owner: Owner
    attempt: str
    native_id: str
    reservation_id: str
    retrieved_tokens: int


class CacheProviderUnavailableError(Exception):
    """Expected owner unavailability before guarded dispatch."""


class PrefillCacheProvider(Protocol):
    def pin(self, request: CacheRequest) -> AbstractAsyncContextManager[Reservation | None]:
        """Return an owner reservation or None; release unclaimed reads on exit.

        Cancellation during enter must also release partial reservations. The provider
        is trusted application code and owns bounded, idempotent native cleanup.
        """


def _valid_request(request: CacheRequest) -> bool:
    return (
        all(type(v) is str and v for v in (request.scope, request.model, request.layout, request.attempt))
        and bool(request.token_ids)
        and all(type(v) is int and v >= 0 for v in request.token_ids)
        and bool(request.eligible)
        and len({o.worker for o in request.eligible}) == len(request.eligible)
        and all(type(o.worker) is str and o.worker and type(o.epoch) is str and o.epoch for o in request.eligible)
    )


def _valid_pin(request: CacheRequest, pin: Reservation | None) -> bool:
    return (
        isinstance(pin, Reservation)
        and type(pin.version) is int
        and pin.version == request.version
        and pin.request == request
        and pin.owner in request.eligible
        and type(pin.native_id) is str
        and bool(pin.native_id)
        and type(pin.reservation_id) is str
        and bool(pin.reservation_id)
        and type(pin.pinned_tokens) is int
        and 0 < pin.pinned_tokens <= len(request.token_ids)
    )


@asynccontextmanager
async def reserve(
    provider: PrefillCacheProvider | None,
    request: CacheRequest,
    timeout: float,
) -> AsyncIterator[Reservation | None]:
    """Yield an authorized pin or None (use the original strategy before dispatch).

    The caller must not retry as an unguarded request after guarded dispatch.
    """
    if provider is None or not _valid_request(request):
        yield None
        return
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('invalid cache admission timeout')
    async with AsyncExitStack() as stack:
        try:
            pin = await asyncio.wait_for(stack.enter_async_context(provider.pin(request)), timeout)
        except (asyncio.TimeoutError, CacheProviderUnavailableError):
            pin = None
        if not _valid_pin(request, pin):
            await stack.aclose()
            pin = None
        yield pin


def confirmed_tokens(pin: Reservation, receipt: RetrieveReceipt) -> int:
    """Count only the owner's actual retrieve for the admitted native request.

    An exception means the guarded request cannot be opened to Decode. The caller
    must pass a receipt from trusted worker code, never from the client response.
    """
    if (
        not _valid_pin(pin.request, pin)
        or not isinstance(receipt, RetrieveReceipt)
        or type(receipt.version) is not int
        or receipt.version != pin.version
        or receipt.owner != pin.owner
        or receipt.attempt != pin.request.attempt
        or receipt.native_id != pin.native_id
        or receipt.reservation_id != pin.reservation_id
        or type(receipt.retrieved_tokens) is not int
        or not 0 < receipt.retrieved_tokens <= pin.pinned_tokens
    ):
        raise ValueError('unconfirmed cache retrieve for guarded request')
    return receipt.retrieved_tokens
