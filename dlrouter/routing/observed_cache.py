"""Opt-in, historical Prefill feedback from vLLM's real token sources.

No request hashes, cache inventory, or claims are accepted. The deployment's
trusted metrics collector calls this module out of band.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite
from threading import RLock
from time import monotonic, time
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable

    from dlrouter.models.node import NodeStatus


SOURCE_METRIC = 'vllm:prompt_tokens_by_source_total'
_SOURCES = ('local_compute', 'local_cache_hit', 'external_kv_transfer')


@dataclass(frozen=True)
class PrefillMetricBinding:
    """One engine and process identity in a dedicated metrics scope."""

    node_url: str
    model_name: str
    job: str
    instance: str
    engine: str
    epoch: str

    def __post_init__(self) -> None:
        for field in (self.node_url, self.model_name, self.job, self.instance, self.engine, self.epoch):
            if not isinstance(field, str) or not field or len(field) > 512:
                raise ValueError('invalid Prefill metrics identity')


@dataclass(frozen=True)
class ObservedPromptTokens:
    local_compute: int
    local_cache_hit: int
    external_kv_transfer: int
    duration_seconds: float
    sampled_at: float

    @property
    def total(self) -> int:
        return self.local_compute + self.local_cache_hit + self.external_kv_transfer

    @property
    def reuse(self) -> float:
        return (self.local_cache_hit + self.external_kv_transfer) / self.total


def _point(value: Any) -> tuple[float, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or type(value[0]) not in (int, float)
        or not isinstance(value[1], str)
        or not 0 < len(value[1]) <= 40
    ):
        raise ValueError('invalid measured sample')
    sampled_at = float(value[0])
    try:
        tokens = Decimal(value[1])
    except InvalidOperation:
        raise ValueError('invalid measured counter') from None
    if not isfinite(sampled_at) or not tokens.is_finite() or not 0 <= tokens < 2**53:
        raise ValueError('invalid measured sample bounds')
    if tokens != tokens.to_integral_value():
        raise ValueError('prompt tokens must be integral')
    return sampled_at, int(tokens)


def _parse_matrix(
    payload: Any, binding: PrefillMetricBinding, scope: str, *, now: float, window: float, freshness: float
) -> ObservedPromptTokens | None:
    """Read an unaggregated Prometheus range selector via /api/v1/query."""
    if not isinstance(payload, dict) or payload.get('status') != 'success' or payload.get('warnings'):
        return None
    data = payload.get('data')
    if not isinstance(data, dict) or data.get('resultType') != 'matrix':
        return None
    result = data.get('result')
    if not isinstance(result, list) or len(result) != 3:
        return None
    identity = {
        '__name__': SOURCE_METRIC,
        'job': binding.job,
        'instance': binding.instance,
        'model_name': binding.model_name,
        'engine': binding.engine,
        'dlrouter_scope': scope,
        'dlrouter_epoch': binding.epoch,
    }
    samples: dict[str, list[tuple[float, int]]] = {}
    for series in result:
        if not isinstance(series, dict) or not isinstance(labels := series.get('metric'), dict):
            return None
        if any(labels.get(key) != expected for key, expected in identity.items()):
            return None
        source = labels.get('source')
        values = series.get('values')
        if source not in _SOURCES or source in samples or not isinstance(values, list) or not 2 <= len(values) <= 256:
            return None
        try:
            points = [_point(value) for value in values]
        except (ValueError, OverflowError):
            return None
        if any(t0 >= t1 or n0 > n1 for (t0, n0), (t1, n1) in zip(points, points[1:])):
            # Do not bridge a restart, partial scrape, or source counter reset.
            return None
        samples[source] = points

    timestamps = [point[0] for point in samples[_SOURCES[0]]]
    if any([point[0] for point in points] != timestamps for points in samples.values()):
        return None
    age = now - timestamps[-1]
    duration = timestamps[-1] - timestamps[0]
    if not 0 <= age < freshness or not 0 < duration <= window:
        return None
    return ObservedPromptTokens(
        *(samples[source][-1][1] - samples[source][0][1] for source in _SOURCES),
        duration,
        timestamps[-1],
    )


class ObservedPrefillFeedback:
    """Conservative tie-breaker; never models per-request cache residency.

    Enable only for a dedicated scope, with bindings from authenticated worker
    lifecycle state. A verified new process must get a new epoch metric label.
    """

    def __init__(
        self,
        scope: str,
        *,
        min_tokens: int = 1024,
        min_observation_seconds: float = 5,
        window_seconds: float = 60,
        freshness_seconds: float = 15,
        min_reuse_gain: float = 0.10,
        max_latency_ratio: float = 1.05,
        wall_clock: Callable[[], float] = time,
        steady_clock: Callable[[], float] = monotonic,
    ) -> None:
        if (
            not scope
            or min_tokens < 1
            or not 0 < min_observation_seconds <= window_seconds < float('inf')
            or not 0 < freshness_seconds <= window_seconds
            or not 0 < min_reuse_gain <= 1
            or not 1 <= max_latency_ratio < float('inf')
        ):
            raise ValueError('invalid Prefill cache feedback configuration')
        self.scope = scope
        self.min_tokens = min_tokens
        self.min_observation_seconds = min_observation_seconds
        self.window = window_seconds
        self.freshness = freshness_seconds
        self.min_reuse_gain = min_reuse_gain
        self.max_latency_ratio = max_latency_ratio
        self._wall = wall_clock
        self._steady = steady_clock
        self._lock = RLock()
        self._bindings: dict[tuple[str, str], PrefillMetricBinding] = {}
        self._observations: dict[tuple[str, str], tuple[ObservedPromptTokens, float]] = {}

    def bind(self, binding: PrefillMetricBinding) -> None:
        """Assign a deployment-confirmed, current worker generation."""
        key = (binding.node_url, binding.model_name)
        with self._lock:
            if self._bindings.get(key) != binding:
                self._bindings[key] = binding
                self._observations.pop(key, None)

    def unbind_node(self, node_url: str) -> None:
        """Invalidate all models when ordinary health/discovery removes a node."""
        with self._lock:
            for key in [key for key in self._bindings if key[0] == node_url]:
                self._bindings.pop(key)
                self._observations.pop(key, None)

    def observe(self, binding: PrefillMetricBinding, payload: Any) -> bool:
        """Ingest the configured scrape data, not arbitrary request metadata."""
        now = self._wall()
        observation = _parse_matrix(payload, binding, self.scope, now=now, window=self.window, freshness=self.freshness)
        key = (binding.node_url, binding.model_name)
        with self._lock:
            if self._bindings.get(key) != binding:
                return False
            if (
                observation is None
                or observation.total < self.min_tokens
                or observation.duration_seconds < self.min_observation_seconds
            ):
                self._observations.pop(key, None)
                return False
            previous = self._observations.get(key)
            if previous and observation.sampled_at <= previous[0].sampled_at:
                # An old fetch cannot extend the life of the last measured data.
                return False
            deadline = self._steady() + self.freshness - (now - observation.sampled_at)
            self._observations[key] = (observation, deadline)
            return True

    def read(self, node_url: str, model_name: str) -> ObservedPromptTokens | None:
        """Return fresh measured deltas for a currently bound worker."""
        key = (node_url, model_name)
        with self._lock:
            result = self._observations.get(key)
            if result and self._steady() < result[1]:
                return result[0]
            self._observations.pop(key, None)
            return None

    @staticmethod
    def _latency(status: NodeStatus) -> float | None:
        latencies = tuple(status.latency)
        mean = sum(latencies) / len(latencies) if latencies else 0
        return mean if isfinite(mean) and mean > 0 else None

    def _speed_comparable(self, baseline: NodeStatus, candidate: NodeStatus) -> bool:
        a, b = baseline.speed, candidate.speed
        if a is None or b is None:
            return a is None and b is None
        return isfinite(a) and isfinite(b) and a > 0 and b > 0 and a / b <= self.max_latency_ratio

    def adjust(self, baseline: str | None, model_name: str, candidates: dict[str, NodeStatus]) -> str | None:
        """Keep the normal choice unless a similarly loaded peer has stronger recent reuse."""
        if baseline is None or baseline not in candidates:
            return baseline
        baseline_status = candidates[baseline]
        baseline_latency = self._latency(baseline_status)
        baseline_observation = self.read(baseline, model_name)
        if baseline_latency is None or baseline_observation is None:
            return baseline
        best_url, best_reuse = baseline, baseline_observation.reuse
        for url, status in candidates.items():
            if url == baseline or model_name not in status.models or status.unfinished != baseline_status.unfinished:
                continue
            if not self._speed_comparable(baseline_status, status):
                continue
            latency = self._latency(status)
            if latency is None or latency > baseline_latency * self.max_latency_ratio:
                continue
            observation = self.read(url, model_name)
            if observation is None:
                continue
            overlap = min(observation.sampled_at, baseline_observation.sampled_at) - max(
                observation.sampled_at - observation.duration_seconds,
                baseline_observation.sampled_at - baseline_observation.duration_seconds,
            )
            if overlap < 0.8 * max(observation.duration_seconds, baseline_observation.duration_seconds):
                continue
            reuse = observation.reuse
            if reuse - baseline_observation.reuse >= self.min_reuse_gain and reuse > best_reuse:
                best_url, best_reuse = url, reuse
        return best_url
