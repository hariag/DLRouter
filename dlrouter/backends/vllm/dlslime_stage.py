"""Opt-in vLLM PD adapter for a trusted DLSlime staging coordinator."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import dataclass
from hashlib import sha256
from time import time_ns
from typing import TYPE_CHECKING, Any, Protocol

from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dlrouter.backends.pd.selection import PDPairSelector, no_pd_pair_response
from dlrouter.core.node_lifecycle import post_call, pre_call
from dlrouter.logger import get_logger


if TYPE_CHECKING:
    from dlrouter.backends.base import PDRequestContext
    from dlrouter.backends.pd.selection import PDPair

logger = get_logger('dlrouter.backends.vllm.dlslime_stage')
_DIGEST = re.compile(r'[0-9a-f]{64}')
_MAX_KV_BYTES = 128 * (1 << 20)
_MAX_OFFER_AGE_NS = 30_000_000_000


class StageOffer(BaseModel):
    """Manifest returned by the vLLM prefill plugin; holds no KV bytes."""

    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)

    version: int = Field(ge=1, le=1)
    attempt: str = Field(pattern=r'^[0-9a-f]{32}$')
    tenant: str = Field(pattern=r'^[A-Za-z0-9_.:/+-]{1,128}$')
    generation: str = Field(pattern=r'^[A-Za-z0-9_.:/+-]{1,128}$')
    prompt_fingerprint: str = Field(pattern=r'^[0-9a-f]{64}$')
    layout_fingerprint: str = Field(pattern=r'^[0-9a-f]{64}$')
    tokens: int = Field(gt=0)
    nbytes: int = Field(gt=0, le=_MAX_KV_BYTES)
    payload_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    expires_ns: int = Field(gt=0)


@dataclass(frozen=True)
class StageReceipt:
    """A current-attempt result from one authenticated sidecar."""

    endpoint: str
    pair_sha256: str
    attempt: str
    payload_sha256: str
    nbytes: int


class StageCoordinator(Protocol):
    """Trusted deployment-owned control plane, not a client-supplied address.

    Stage must check source lease expiry, both peers' readiness for this attempt,
    native transfer completion, destination SHA-256 and visibility of the staged
    bytes to the selected decoder. Finish is idempotent, including for a failed
    prefill, and never frees buffers still owned by an active transfer.
    """

    async def stage(self, pair: PDPair, offer: StageOffer) -> tuple[StageReceipt, StageReceipt]: ...

    async def finish(self, pair: PDPair, attempt: str) -> None: ...


class StageTransport(Protocol):
    async def forward_staged_request(
        self, node_url: str, request_data: dict[str, Any], request_id: str
    ) -> dict[str, Any]: ...


def _matches_receipts(pair: PDPair, offer: StageOffer, source: StageReceipt, sink: StageReceipt) -> bool:
    return (
        (source.endpoint, sink.endpoint) == (pair.prefill_url, pair.decode_url)
        and _DIGEST.fullmatch(source.pair_sha256) is not None
        and source.pair_sha256 == sink.pair_sha256
        and all(
            (receipt.attempt, receipt.payload_sha256, receipt.nbytes)
            == (offer.attempt, offer.payload_sha256, offer.nbytes)
            for receipt in (source, sink)
        )
    )


class DLSlimeStageExecutor:
    """Run P → confirmed stage → D; never fall back to ordinary decode."""

    def __init__(
        self,
        transport: StageTransport,
        coordinator: StageCoordinator,
        *,
        tenant: str,
        prefill_urls: frozenset[str],
        decode_urls: frozenset[str],
        stage_timeout: float = 15.0,
        finish_timeout: float = 2.0,
    ) -> None:
        if not tenant or not 0 < stage_timeout <= 120 or not 0 < finish_timeout <= 10:
            raise ValueError('invalid staged executor configuration')
        self.transport = transport
        self.coordinator = coordinator
        self.tenant = tenant
        self.prefill_urls = prefill_urls
        self.decode_urls = decode_urls
        self.stage_timeout = stage_timeout
        self.finish_timeout = finish_timeout
        self.pair_selector = PDPairSelector()

    async def execute(
        self,
        request_data: dict[str, Any],
        endpoint: str,
        stream: bool,
        context: PDRequestContext,
    ) -> JSONResponse:
        prompt = request_data.get('prompt')
        if (
            endpoint != '/v1/completions'
            or stream
            or request_data.get('stream')
            or request_data.get('n', 1) != 1
            or request_data.get('echo')
            or request_data.get('suffix') is not None
            or request_data.get('session_id', -1) != -1
            or request_data.get('session_params') is not None
            or 'kv_transfer_params' in request_data
            or not isinstance(prompt, list)
            or not prompt
            or any(type(token) is not int or token < 0 for token in prompt)
        ):
            return JSONResponse({'error': 'Staged PD requires one nonstreaming token-ID completion'}, status_code=400)

        # A guessed prompt-affinity entry is not a KV/LMCache residency observation.
        pair = self.pair_selector.select_pair(
            node_manager=context.node_manager, model_name=request_data.get('model', ''), request_key=None
        )
        if pair is None or pair.prefill_url not in self.prefill_urls or pair.decode_url not in self.decode_urls:
            return no_pd_pair_response()
        attempt = uuid.uuid4().hex
        try:
            return await self._execute_pair(context, pair, request_data, attempt)
        except asyncio.TimeoutError:
            return JSONResponse({'error': 'Staged PD timed out'}, status_code=504)
        except Exception as exc:
            # Worker responses and manifests can contain private deployment details.
            logger.warning('Staged PD failed (%s)', type(exc).__name__)
            return JSONResponse({'error': 'Staged PD failed'}, status_code=502)
        finally:
            try:
                await asyncio.wait_for(self.coordinator.finish(pair, attempt), timeout=self.finish_timeout)
            except Exception as exc:
                logger.warning('Staged PD cleanup failed (%s); coordinator lease must expire', type(exc).__name__)

    async def _execute_pair(
        self, context: PDRequestContext, pair: PDPair, request: dict[str, Any], attempt: str
    ) -> JSONResponse:
        prefill = {
            'model': request['model'],
            'prompt': request['prompt'],
            'stream': False,
            'max_tokens': 1,
            'kv_transfer_params': {'do_remote_decode': True, 'dlslime_attempt': attempt},
        }
        response = await self._forward(context, pair.prefill_url, prefill, attempt)
        transfer = response.get('kv_transfer_params')
        manifest = transfer.get('dlslime_stage_offer') if isinstance(transfer, dict) else None
        try:
            offer = StageOffer.model_validate(manifest)
        except ValidationError:
            raise ValueError('invalid prefill offer') from None
        prefix = request['prompt'][: offer.tokens]
        prompt_sha256 = sha256(json.dumps(prefix, separators=(',', ':')).encode()).hexdigest()
        now = time_ns()
        if (
            offer.attempt != attempt
            or offer.tenant != self.tenant
            or offer.tokens >= len(request['prompt'])
            or offer.prompt_fingerprint != prompt_sha256
            or not now < offer.expires_ns <= now + _MAX_OFFER_AGE_NS
        ):
            raise ValueError('prefill offer does not match request')

        receipts = await asyncio.wait_for(self.coordinator.stage(pair, offer), timeout=self.stage_timeout)
        if time_ns() >= offer.expires_ns or not _matches_receipts(pair, offer, *receipts):
            raise ValueError('staging receipts do not match')
        decode = {
            **request,
            'kv_transfer_params': {
                'do_remote_prefill': True,
                'dlslime_attempt': attempt,
                'dlslime_stage_offer': offer.model_dump(),
            },
        }
        # DLRouter's OpenAI-compatible request model supplies the LMDeploy
        # no-session sentinel (-1); vLLM 0.33 accepts only string session IDs.
        # Non-default sessions were rejected before prefill.
        decode.pop('session_id', None)
        result = await self._forward(context, pair.decode_url, decode, attempt)
        if 'error' in result or not isinstance(result.get('choices'), list) or not result['choices']:
            raise ValueError('invalid decode completion')
        return JSONResponse({key: value for key, value in result.items() if key != 'kv_transfer_params'})

    async def _forward(
        self, context: PDRequestContext, node_url: str, payload: dict[str, Any], attempt: str
    ) -> dict[str, Any]:
        started = pre_call(context.node_manager, node_url)
        try:
            return await self.transport.forward_staged_request(node_url, payload, attempt)
        finally:
            post_call(context.node_manager, node_url, started)
