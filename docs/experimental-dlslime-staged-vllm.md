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
the measured capability. The separate
[LMCache owner-restart experiment](https://github.com/hariag/gpustack/tree/0c38b0f8df1a60d77ba1dee655c12a61048b7881/hack/deeplink/lmcache-owner-epoch)
shows how to validate an unchanged owner's real 512-token CPU retrieval versus
a changed owner's rejection at retrieve for the same native request ID.
That is NIXL/UCX, not evidence that this DLSlime transport has acquired an
LMCache lease. A publisher's KV events can prioritize which owner to ask;
only an owner-confirmed reservation and observed successful retrieval justify
reporting cache reuse. Do not pass an asserted claim from a client into the
engine: an authenticated control plane must bind it to the actual admitted
request and confirm it again at retrieve. Record successful retrieval/token counts from the
actual worker separately from routing hints, and measure Decode external-KV and
local compute separately. Verify on two Prefill workers with known unequal
cache contents, positive and no-hit controls, delayed/expired observations, a
worker restart, and unchanged token IDs/output.

## Optional single-request SSH lab driver

From this source checkout, run
`python experiments/dlslime_ssh_coordinator.py --config /path/to/local-only.json --port 8090`.
Supply `DLROUTER_LAB_API_KEY` through the local process environment, and send the
matching Bearer token to the loopback-only DLRouter API. It is separate from
the optional upstream `OPENAI_API_KEY`. Do not commit the operator config.

The JSON contains `model`, `tenant`, and `source` / `sink` objects. Each peer
object requires `url` (its existing loopback-forwarded worker origin), `alias`
(an operator-established strict host-key SSH target), `nic`, `python`
(ABI-compatible interpreter), `sidecar` and `sidecar_sha256` (exact already
installed `model_transfer_bound.py` from the experiment), and private,
existing `work_root` and `stage` directories. Optional `socket` is an already
authenticated local SSH multiplex socket; optional `sdk_env` supplies required
vendor SDK environment names/values. Keep both worker ports private and scope
the role/stage directories to that experiment.

This driver orchestrates the tested sidecar's two specific payload sizes,
5,505,024 and 7,340,032 bytes. It never reads/transports the KV contents over SSH.
It exchanges current-peer descriptors, matches both readiness reports, permits
the sink's receive, relays its exact current arm to the source, validates both
native completion receipts and exit codes, then lets the adapter issue Decode.
It serves a single active transfer per deployment pair and uses bounded local
waits and a bounded remote sidecar process. There is no production coordinator
service, no LMCache claim, and no GPU availability implied by starting the router.

### Recorded hardware verification

With the staged vLLM 0.33 Qwen3-0.6B lab on 6KD (Prefill) and BW150 (Decode),
a request to the actual DLRouter HTTP endpoint returned 200 in 3.379 s.
The two authenticated sidecar receipts matched the current attempt, pair and
payload SHA; Decode accounted for 48 external KV prompt tokens, one locally
computed token and zero local hits, and generated the same output as standalone
BW150. The path used host-staged DLSlime RoCE, not GPU-direct. The 3.379 s
measurement is a single request, not a throughput or latency benchmark.

A deliberately nonmatching sink sidecar artifact digest returned 502 without
advancing the Decoder's external-token counter; standalone still returned 200.
The revised preflight verifies **both** artifacts and prepares both private
directories before either sidecar can launch. The exact rejected attempt left
no new KV or manifest, scratch directory contents, or sidecar QPs on either
host, and no cleanup timeout was observed.

Evidence log SHA-256 (logs retained in the isolated lab, not included here):
success `36529cc53d4dfc685b20a3f491cb2253d92ed28b256f28b8ddde93f8cd465145`;
bad-artifact control `44f763e454cb026422497d7921d752f4a9537ceb15f3b9fb70c33551e04593cf`.
These are not GPUStack product deployment or LMCache locality acceptance.
