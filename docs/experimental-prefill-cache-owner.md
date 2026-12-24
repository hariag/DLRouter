# Request-scoped Prefill cache owner contract (v1)

This branch adds an optional application extension contract. It does not
configure a provider, create worker endpoints, alter DLRouter's routing
defaults, or change a published OpenAI API. The separate historical metric
feedback experiment estimates past performance; it is not a provider here.

## What stock components actually provide

- LMCache 0.5.8's public Coordinator catalogs placement and incarnation
  observations, not a lease on current L1 data bound to an about-to-run
  vLLM request. Restart, eviction and event gaps are material.
- vLLM 0.33's OpenAI request correlation header is not the complete
  scheduler-native PREFILL ID. Standard aggregate cached-token/Prometheus
  output cannot assert LMCache owner generation or reservation adoption.
- The experiment pinned at
  [GPUStack 0c38b0f8](https://github.com/hariag/gpustack/tree/0c38b0f8df1a60d77ba1dee655c12a61048b7881/hack/deeplink/lmcache-owner-epoch)
  injected epoch at the scheduler with a lab connector, not via stock HTTP.
  Its stable peer actually read 512 CPU-cached tokens and passed KV to Decode;
  after owner restart, RETRIEVE for the old native request was rejected before
  data access. It does not supply a production callable provider.
- Neither stock endpoint nor that test-only connector is represented here as
  a production implementation. No router request is dispatched to the lab
  probe by this change.

## Adapter sequence and prerequisites

1. Resolve scope, model/layout and eligible workers (including owner process
   epochs) using existing authenticated deployment state. Canonicalize exact
   engine token IDs. Begin with single nonstream text completions, no batched
   prompts, and an isolated scope. Generate a server-owned attempt ID.
2. Use `reserve` to call the injected trusted extension. The worker must use
   ordinary admission to create a dormant request, observe its exact
   scheduler-native ID and use it for the native cache lookup. It must not
   dispatch compute before a successful claim. The owner must bind the
   reservation to that ID, scope/model/layout, immutable token IDs and current
   process epoch without an unguarded second lookup; the candidate owner and
   request cannot be switched by client headers or body fields.
3. The provider must use release on rejected reservations, cancellation, or
   timeout, including partially entered acquisitions. Use an owner-side
   monotonic lease expiry and single-claim transition; never assume the router
   timeout is itself an owner lifetime deadline. Production worker must
   implement idempotent bounded abort/release and reap across process loss.
   Prefill scheduling starts only after the owner confirms the live claim.
4. A successful guarded dispatch must obtain an authenticated *actual
   retrieve* receipt from the admitted native request. Verify ownership,
   epoch, attempt, native ID, reservation ID and actual token count via
   `confirmed_tokens` before opening the existing P/D handoff. Different
   downstream Decode IDs are fine. Positive receipt does not bypass the
   independent P/D transport checks (both DLSlime receipts when using staged
   DeepLink transport).
5. On unknown or zero hit before dispatch, use the unmodified route and do
   not report a hit. After guarded dispatch, a mismatch/expiry or no actual
   retrieve fails that attempt, without Decode or a hidden unguarded retry.
   A later permitted retry is a fresh request with a new attempt/admission.
   Scope and generation are attested inside the trusted envelope; comparison
   is not authentication. The connector/owner must enforce exact
   authorization and token validation, not an operator-provided static map.

The missing component is a trusted engine-side dormant-request/adoption hook
and matching owner-side atomic reservation/epoch checks. Any needed vLLM or
LMCache patch must start from the actual official component fork and preserve
stock behavior outside the explicitly operated profile. Do not add a public
pin endpoint or authorize private control by OpenAI API parameters alone.
Production concurrency validation must include expired acquisitions, identity
rotation and owner restart during claim/retrieve plus cancellation cleanup.

## Verification scope

Ordinary FastAPI HTTP fixture uses the contract with a controlled provider
fixture, tests original routing on missing/invalid/unavailable feedback, and
fails before Decode on mismatched receipts. The 512/730 values mirror the
separate recorded experiment; fixture IDs and actual receipt transport are
not its hardware trace. No integrated 2P1D or GPUStack deployment is
claimed.
