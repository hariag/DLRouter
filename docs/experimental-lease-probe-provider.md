# Isolated LeaseProbe provider assembly

This glue connects a fixed private worker driver to the v1 request owner
contract. It does not install that driver or register any public route.
It is not a stock vLLM/LMCache configuration. See
[the owner contract](experimental-prefill-cache-owner.md).

The driver opens one ordinary, dormant Prefill per eligible worker. Each
handle is the *same* in-flight application request resumed after selection.
The provider holds the candidates, chooses the highest pinned-token count
(ties preserve existing candidate order), releases losers before resuming
the winner, and admits Decode only after the winner's exact native-ID
retrieve receipt. There is no fallback or replay once a winner resumes.

## Missing driver on the published 227 setup

The exact [GPUStack experiment](https://github.com/hariag/gpustack/tree/0c38b0f8df1a60d77ba1dee655c12a61048b7881/hack/deeplink/lmcache-owner-epoch)
only recognizes fixed test tags, with a local admission file and logs.
Its `pinned` and `admitted` files report scheduler observations, not
completed retrieves. Its daemon patch fences an old epoch but does not
emit a structured request-scoped success receipt. The existing runner's
serialized log cross-check is useful experimental evidence, not this
driver's per-request completion interface. Do not run it unchanged as an
integrated router trial.

Smallest implementable driver and worker extension:

1. In the one-container test only, create a fresh exclusive lab directory
   before startup. Register a server-issued attempt per owner alongside
   owner/epoch, exact fixture token IDs, deployment/model/layout and expiry.
   Adapt the fixture's native scheduler lookup hold to resolve an attempt
   against those records. The route only calls fixed loopback Workers.
   Do not expose lab files, public query knobs, or public components.
2. Map each held response and pinned file to exactly one native ID.
   Use the *same* HTTP request handle through claim, Prefill completion and
   release; compare exact identity and current owner generation.
   Failed, canceled, abandoned and unenrolled candidates must release their
   lookup locks. A driver must not return a normal fallback until abort
   finishes for every held candidate.
3. Extend the private LMCache/vLLM experimental connector to track submitted
   RETRIEVE ranges per native request and to observe successful completion at
   the actual worker completion boundary. Relevant LMCache 0.5.8 hooks are
   `LMCacheMPConnector._process_retrieve_requests`,
   `worker_adapter.batched_submit_retrieve_requests` and the worker
   completion/failure aggregation exposed by `get_transfer_results`
   and `get_finished`; inspect per-transfer status rather than emitting a
   receipt merely because the request is in finished_recving
   (failures are also reported as finished). Emit the exact positive
   token count and native ID only after all required shards completed
   successfully, bound to owner/epoch/attempt/reservation. Make it private
   and atomic with respect to the request, not synthesized from a regex
   over aggregate logs.
4. Have the driver use the existing Prefill transfer response. In the
   published NIXL fixture check that remote_request_id equals the same
   admitted native ID. Only then submit the existing Decode and independently
   verify external KV token/byte deltas and token output against a control.
   Those metrics are downstream consumption, not the Prefill receipt.

No existing published worker exposes step 3. The tests use stub driver
handles to establish selection, same-handle resumption, release and
fail-before-Decode; they do not claim a GPU run or DLSlime/RDMA evidence.
