# Historical Prefill token-source feedback (experimental)

This opt-in changes only similarly loaded Prefill peers using the existing
minimum-expected-latency strategy. The CLI, default NodeManager, Decode,
hybrid, prefix-affinity and all other strategy paths remain unchanged. There
is no request-level KV locality or LMCache availability support here.

## Trusted collector integration

The deploying application constructs an `ObservedPrefillFeedback` for one
dedicated, isolated deployment and hands it to the standard
`NodeManager(..., prefill_feedback=feedback)`. It declares no route or scraper,
does not consume request prompts, and does not choose scrape targets from users
or inventory. Leave it disabled for mixed or unverified traffic scopes.

1. Bind each healthy registered Prefill URL and model to its configured
   Prometheus job/instance, precise engine label and current confirmed worker
   process generation using `PrefillMetricBinding`. The deployment must label
   its trusted scrape target with `dlrouter_scope` and `dlrouter_epoch`; these
   are explicit external identity metadata, not fields emitted by vanilla
   vLLM or supplied by an inference client. Advance the epoch on replacement
   even when the URL and model name stay the same. Ordinary NodeManager
   removal drops the corresponding bindings and observations immediately.
2. The trusted collector calls the standard Prometheus instant query API with
   an **unaggregated range selector** for the exact bound engine, generation and
   deployment scope. Example query shape (placeholders are deployer-controlled):

   ```promql
   vllm:prompt_tokens_by_source_total{job="PREFILL_JOB",instance="PREFILL_TARGET",model_name="MODEL",engine="0",dlrouter_scope="DEPLOYMENT_SCOPE",dlrouter_epoch="WORKER_PROCESS_EPOCH"}[30s]
   ```

   Pass the decoded response to `feedback.observe(binding, response)`. Require
   exactly one aligned series for each of `local_compute`, `local_cache_hit`
   and `external_kv_transfer`. Raw source counters are cumulative;
   only deltas from a fresh, aligned window are ranked. Do not pass `rate`,
   an instant vector, labels changed by aggregation, query-range interpolations,
   lookup-hit candidates, or placement/directory gauge data. A reset, stale,
   incomplete, duplicate, or mismatched generation response is unmeasured and
   restores normal routing.
3. For a decision, require sufficient measured token volume, comparable time
   windows, equal unfinished depth, and similar actual latency and known
   relative worker throughput. Prefer the peer only when the observed reuse
   share meaningfully exceeds the original worker's. Engine history describes
   prior traffic, not the expected outcome of the next prompt. Missing data
   never sends a request to another model or a different role.

The vLLM [0.33.0 metrics logger](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/metrics/loggers.py)
increments these source counters from actual engine iteration statistics.
`external_kv_transfer` can represent connectors other than LMCache and is not a
claim of resident CPU KV. The [Prometheus HTTP API](https://prometheus.io/docs/prometheus/latest/querying/api/#range-vectors)
defines the matrix response shape used here. The regression fixtures follow
that public wire format; they are not a live 2P1D deployment or a performance
measurement.

## Separate request-level owner contract still needed

The [LMCache MP coordinator](https://docs.lmcache.ai/mp/coordinator.html) builds
its directory from store/access/delete reporting. The inventory and pin
APIs are useful control inputs, not proof that the chosen engine has admitted
the same request with a valid request-scoped warm prefix. Likewise, documented
[vLLM KV cache events](https://docs.vllm.ai/en/stable/api/vllm/distributed/kv_events/)
describe vLLM block lifecycle, not the lifetime of a separately managed CPU
LMCache owner. Use those signals only as suggestions for which owner to consult.
Discard a suggestion on worker epoch change, reporting gaps, resets or expiry.

The [existing real LMCache restart experiment](https://github.com/hariag/gpustack/tree/0c38b0f8df1a60d77ba1dee655c12a61048b7881/hack/deeplink/lmcache-owner-epoch)
already demonstrated 512 tokens actually recovered for the same native request
ID, and a replacement daemon rejecting an old request at retrieve. Its epoch
check is injected by the lab scheduler into request configs on LOOKUP/RETRIEVE;
untagged lab warmup remains allowed. That is not a public production Gateway
lease contract and used NIXL/UCX, not DLSlime.

A normal product adaptation should add a narrow authenticated owner readiness
contract, bound to the real native request ID mapped at worker admission,
tenant/model/layout, exact token-prefix identity, worker/owner epochs and
bounded expiry. Deployers can use inventory or publisher events to narrow the
candidate list but should not report a hit for an unclaimed or canceled
reservation. Confirm any claim again at real CPU retrieve; measure returned
tokens per request and release/purge on completion, cancellation or owner
restart. Keep ordinary healthy routing when evidence is unknown before
admission; never report a failed retrieve as successful cache reuse.
Validate two Prefill workers with deliberately unequal cache contents, the
same prompt/renderer and model, a cache-miss control, stale and restarted owner
controls, actual retrieved token counts and unchanged Decode output. No such
DLRouter 2P1D acceptance is claimed here.
