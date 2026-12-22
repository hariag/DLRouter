# Offline 2P1D LMCache / DLRouter experiment

This is not the normal backend or a deployment recipe. The experiment
starts the official DLRouter application, publicly shaped `/v1/completions`
route, and a fixed loopback test backend injected via `create_app` only by
the experiment. It accepts only enrolled synthetic token-ID prompts. No
CLI or normal router defaults change. Nothing needs a publicly reachable
worker or network interface.

## Reproduction

Supply the exact [experimental Worker receipt tree](https://github.com/hariag/gpustack/tree/f1043205993c7c8d22faf3eeae67c151c10da26e/hack/deeplink/lmcache-owner-epoch),
a matching extracted LMCache 0.5.8 wheel with its published
`daemon-epoch.patch` applied to a copy, a real local Qwen3-0.6B directory,
local DLRouter dependencies, and a preinstalled compatible vLLM 0.33 image.
The earlier test used image sha256:26a0b9eeec3868f7084e94a4075483340046a311f246868405bbe4882876bdff.
Reserve three idle GPUs exclusively before running. The script does not
manage the ordinary Worker, Docker config, package installs or images.

    bash experiments/reproduce_loopback_lmcache_router.sh \
      /path/to/experimental-worker-source /path/to/patched-offline-wheel \
      /path/to/Qwen3-0.6B /path/to/router-extras sha256:<local-image> 0,1,2

`--network none` provides only a container-local loopback interface. Local
workers and daemon share an exclusive mode-0700 experiment directory.
Two Prefill start with distinct warmed prefixes, not a precomputed routing
table. Each request performs its own actual native lookup and candidate
choice. Loser cancellation must be confirmed and, if pinned, the native
lock released before the winning request resumes. The existing HTTP
request stays open, not reissued. The winning Prefill must report the same
scheduler-native ID for the exact initial admission, genuine GPU completion
receipt, and NIXL transfer. D consumes external KV using NIXL/UCX with CPU
buffers and standalone output tokens remain the reference.

The cold branch is an intentional isolated standalone control, not a
statement about GPUStack's ordinary vLLM/P/D fallback. The negative test
modifies the driver's *validated-receipt input* after obtaining an actual
receipt, to show DLRouter rejects it before Decode; it is not a statement
about protection from malicious host or worker compromise.

The tested experimental Worker has TP=PP=1 (one rank per Prefill). The
separate plugin tests complete multi-rank aggregation using future fixtures;
this is not a real multi-rank benchmark. This is local NVIDIA A10 with
NIXL/UCX host staging, not DLSlime/RDMA, GPU-direct, a heterogeneous
experiment, DLInfer, or a GPUStack native deployment.

## Observed acceptance: three local NVIDIA A10 GPUs

Qwen3-0.6B FP16, vLLM 0.33.0 and LMCache 0.5.8. On the first run, a
real 512-token device receipt on P0 was followed by HTTP 500 internally:
ordinary second allocation (zero new external tokens) was incorrectly
treated as a new guarded admission. The pinned Worker patch now preserves
the immutable first guarded allocation and permits later normal scheduling.
The next, fresh-container run passed:

| Fixture | Route / result | Actual CPU LMCache read | Decode |
|---|---|---:|---|
| Cold | Both Prefill miss and are aborted; HTTP 200 output matches independent baseline | 0 | No external increase |
| Warm A | P0 wins, P1 is aborted; HTTP 200 exact output equality | 512 tokens | +730 external tokens, +84,410,368 bytes, 0 failed transfers |
| Warm B | P1 wins, P0 is aborted; HTTP 200 exact output equality | 512 tokens | +730 external tokens, +84,410,368 bytes, 0 failed transfers |
| Bad receipt | Mismatched native ID introduced at verification; Router HTTP 502 | 512 tokens before injected mismatch | No Decode dispatch or external increase; standalone Decode still matches |

Native IDs: warm A `cmpl-9c2b8ce2e96e8cae-0-ab8346df`, warm B
`cmpl-aa075ca4f63db317-0-9cf0d98e`, and negative
`cmpl-b826aa6d5a468cfd-0-8b07d132`. Pin, immutable admission, device
completion and NIXL parent IDs agree for both positive cases.

- Full run/recovery SHA-256:
  `d161e2a6bd63c1153aaef8744c3bbda2b376f709cdce89b78e6d49b27886fe3d`
- Router trace SHA-256:
  `b2905952a01081ab4ff556ac0db693de737312b8f4fb9b9f351d6bfc13a2c43b`

The isolated container no longer existed after the run. The idle
experiment Worker stopped for GPU exclusivity returned with its same
container ID, and both its and the original Server's health returned
HTTP 200; no original Server/database restart. No GPU compute process
remained, and all eight cards returned to 4 MiB and 0% utilization.
Only private evidence files were retained.
