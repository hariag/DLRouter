# Experimental staged DLSlime transport for vLLM PD

This adapter is opt-in through `VLLMBackend(..., stage_coordinator=..., stage_tenant=...)`
for an embedding deployment that owns its coordinator. The default backend
factory, the standard two-stage KV path and all CLI options are unchanged.
The server does not include a coordinator transport or start the lab sidecars.
Do not enable this until an authenticated, isolated deployment provides them.

The request contract matches the tested vLLM 0.33 TP1 host-staged prototype at
[GPUStack 3c46494](https://github.com/hariag/gpustack/tree/3c46494ff73efbad0e714073958d574f21ed0bc0/experiments/deeplink/vllm033_dlslime_roce).
Use static disjoint internal HTTP P and D worker origins, one fixed deployment
tenant, no automatic endpoint redirection, and restrict each worker endpoint
to trusted routing peers. Client routing hints do not authorize staging. Do not
expose the worker APIs or control plane to unauthenticated networks.

1. Accept only a single nonstreaming `/v1/completions` with one list of token
   IDs. The router generates an attempt and sends a one-token Prefill request.
2. Validate the Prefill offer shape, selected attempt and tenant, prompt-prefix
   digest, bounded size (128 MiB), and bounded Unix-nanosecond validity. The lab
   v1 protocol requires synchronized hosts. The deployment coordinator must
   also check lease freshness, layout compatibility and the engine generation.
3. The trusted coordinator binds the selected P/D identities to the current
   pair, waits for current-attempt receiver readiness and native completion at
   both ends, then makes the verified bytes visible to that Decoder. It adapts
   the lab's source/sink receipt dictionaries into directional `StageReceipt`
   values. Endpoint identity should come from authenticated peer context, not
   from a URL supplied by an unauthenticated request or the receipt body.
4. Submit the original completion plus the exact committed offer to Decoder
   only when both receipts match. Missing offers, mismatches, failure and
   timeout never fall back to standalone Decode. Always call the coordinator's
   bounded idempotent cleanup; the deployment must own cleanup after process
   loss and not free a buffer before its in-flight operation is done.

This is an adapter and contract, not production GPUStack deployment, direct
GPU-to-GPU transfer, or a full official DLInfer/DLEngine path. Tests use
coordinator stand-ins and actual loopback HTTP workers; no GPU claims are made.

## Next step: measured cache locality (not implemented)

The upstream `PrefixCacheStrategy` uses a whitespace-normalized character trie
and records a selected node before computation. That is prompt affinity, not
proof of a resident KV block or an LMCache hit. This experimental executor
passes no request prefix to that heuristic.

An optional measured strategy should filter to healthy, eligible Prefill
workers, then obtain an authoritative, short-lived cache read/claim from the
actual cache owner. Scope it to tenant, model/layout, worker generation, exact
token prefix and the native request ID the Worker will use. Bind a positive
result to the same request; a stale, unavailable, partial or unclaimed report
ranks as unknown, not a hit. Keep original routing for deployments without
the measured capability. Record successful retrieval/token counts from the
actual worker separately from routing hints, and measure Decode external-KV and
local compute separately. Verify on two Prefill workers with known unequal
cache contents, positive and no-hit controls, delayed/expired observations, a
worker restart, and unchanged token IDs/output.
