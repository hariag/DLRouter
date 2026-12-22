from dataclasses import replace
from unittest.mock import Mock

import pytest

from dlrouter.constants import EngineRole, RoutingStrategy, ServingStrategy
from dlrouter.core.node_manager import NodeManager
from dlrouter.models.node import NodeStatus
from dlrouter.routing.observed_cache import (
    SOURCE_METRIC,
    ObservedPrefillFeedback,
    PrefillMetricBinding,
)


A = 'http://worker-a.invalid:8000'
B = 'http://worker-b.invalid:8000'
MODEL = 'Qwen3-0.6B'
SCOPE = 'dedicated-test'
FIRST = PrefillMetricBinding(A, MODEL, 'vllm', 'prefill-a', '0', 'process-a1')
SECOND = PrefillMetricBinding(B, MODEL, 'vllm', 'prefill-b', '0', 'process-b1')


def _prometheus(binding, deltas, *, timestamps=(100.0, 110.0)):
    rows = []
    # Keep nonzero totals to catch code that mistakes historical totals for deltas.
    for source, start, delta in zip(
        ('local_compute', 'local_cache_hit', 'external_kv_transfer'), (8000, 12000, 27000), deltas
    ):
        rows.append(
            {
                'metric': {
                    '__name__': SOURCE_METRIC,
                    'model_name': binding.model_name,
                    'engine': binding.engine,
                    'source': source,
                    'job': binding.job,
                    'instance': binding.instance,
                    'dlrouter_epoch': binding.epoch,
                    'dlrouter_scope': SCOPE,
                },
                'values': [[timestamps[0], str(start)], [timestamps[1], str(start + delta)]],
            }
        )
    return {'status': 'success', 'data': {'resultType': 'matrix', 'result': rows}}


def _setup():
    clock = {'wall': 111, 'steady': 9}
    feedback = ObservedPrefillFeedback(
        SCOPE, min_tokens=512, wall_clock=lambda: clock['wall'], steady_clock=lambda: clock['steady']
    )
    feedback.bind(FIRST)
    feedback.bind(SECOND)
    manager = NodeManager(
        Mock(), serving_strategy=ServingStrategy.DISTSERVE, cache_status=False, prefill_feedback=feedback
    )
    manager.nodes = {
        A: NodeStatus(role=EngineRole.PREFILL, models=[MODEL], latency=[1.0], unfinished=1, speed=1.03),
        B: NodeStatus(role=EngineRole.PREFILL, models=[MODEL], latency=[1.03], unfinished=1, speed=1.0),
    }
    return feedback, manager, clock


def _seed(feedback):
    assert feedback.observe(FIRST, _prometheus(FIRST, (1024, 0, 0)))
    assert feedback.observe(SECOND, _prometheus(SECOND, (512, 0, 512)))


def test_default_selection_unchanged_and_prefill_opt_in_uses_actual_source_deltas():
    feedback, manager, _ = _setup()
    assert manager.get_node_url(MODEL, EngineRole.PREFILL) == A
    _seed(feedback)
    observed = feedback.read(B, MODEL)
    assert observed.external_kv_transfer == 512
    assert observed.local_cache_hit == 0
    assert observed.total == 1024
    assert manager.get_node_url(MODEL, EngineRole.PREFILL) == B
    default = NodeManager(Mock(), cache_status=False)
    default.nodes = manager.nodes
    assert default.get_node_url(MODEL, EngineRole.PREFILL) == A


@pytest.mark.parametrize(
    'test_case', ['busy', 'slow', 'low-speed', 'unknown-speed', 'different-model', 'decode', 'affinity', 'nonoverlap']
)
def test_does_not_change_uncomparable_or_other_strategies(test_case):
    feedback, manager, clock = _setup()
    _seed(feedback)
    if test_case == 'busy':
        manager.nodes[B].unfinished = 2
    elif test_case == 'slow':
        manager.nodes[B].latency.append(2.0)
    elif test_case == 'low-speed':
        manager.nodes[B].speed = 0.5
    elif test_case == 'unknown-speed':
        manager.nodes[B].speed = None
        # The upstream strategy imputes the peer speed; its resulting tie may pick either.
        assert feedback.adjust(A, MODEL, manager.nodes) == A
        assert feedback.adjust(B, MODEL, manager.nodes) == B
        return
    elif test_case == 'different-model':
        manager.nodes[B].models = ['different']
    elif test_case == 'decode':
        manager.nodes[A].role = manager.nodes[B].role = EngineRole.DECODE
        assert manager.get_node_url(MODEL, EngineRole.DECODE) == A
        return
    elif test_case == 'affinity':
        manager.routing_strategy = RoutingStrategy.PREFIX_CACHE
    else:
        clock['wall'] = 119
        assert feedback.observe(SECOND, _prometheus(SECOND, (512, 0, 512), timestamps=(108, 118)))
    assert manager.get_node_url(MODEL, EngineRole.PREFILL) == A


@pytest.mark.parametrize(
    'fault',
    [
        'wrong_placement_metric',
        'missing_source',
        'duplicate_source',
        'wrong_engine',
        'wrong_model',
        'wrong_target',
        'wrong_scope',
        'old_generation_label',
        'stale_samples',
        'future_samples',
        'reset',
        'short_window',
        'too_few',
        'mismatched_times',
        'fractional_value',
        'nan',
        'warnings',
    ],
)
def test_missing_stale_or_ambiguous_observations_restore_normal_routing(fault):
    feedback, manager, _ = _setup()
    _seed(feedback)
    payload = _prometheus(SECOND, (512, 512, 512))
    rows = payload['data']['result']
    if fault == 'wrong_placement_metric':
        rows[0]['metric']['__name__'] = 'lmcache_coordinator_key_directory_placement_bytes'
    elif fault == 'missing_source':
        rows.pop()
    elif fault == 'duplicate_source':
        rows[1]['metric']['source'] = rows[0]['metric']['source']
    elif fault == 'wrong_engine':
        rows[0]['metric']['engine'] = '1'
    elif fault == 'wrong_model':
        rows[0]['metric']['model_name'] = 'another-model'
    elif fault == 'wrong_target':
        rows[0]['metric']['instance'] = 'other-target'
    elif fault == 'wrong_scope':
        rows[0]['metric']['dlrouter_scope'] = 'shared'
    elif fault == 'old_generation_label':
        rows[0]['metric']['dlrouter_epoch'] = 'old'
    elif fault == 'stale_samples':
        payload = _prometheus(SECOND, (512, 512, 512), timestamps=(80, 90))
    elif fault == 'future_samples':
        payload = _prometheus(SECOND, (512, 512, 512), timestamps=(105, 115))
    elif fault == 'reset':
        rows[0]['values'][1][1] = '12'
    elif fault == 'short_window':
        payload = _prometheus(SECOND, (512, 512, 512), timestamps=(109, 110))
    elif fault == 'too_few':
        payload = _prometheus(SECOND, (1, 1, 0))
    elif fault == 'mismatched_times':
        rows[0]['values'][0][0] = 99.0
    elif fault == 'fractional_value':
        rows[0]['values'][1][1] = '8512.25'
    elif fault == 'nan':
        rows[0]['values'][1][1] = 'NaN'
    else:
        payload['warnings'] = ['partial response']
    assert not feedback.observe(SECOND, payload)
    assert feedback.read(B, MODEL) is None
    assert manager.get_node_url(MODEL, EngineRole.PREFILL) == A


def test_removal_epoch_rollover_and_replayed_samples_do_not_reuse_old_rankings():
    feedback, manager, clock = _setup()
    _seed(feedback)
    clock['steady'] = 22
    assert not feedback.observe(SECOND, _prometheus(SECOND, (512, 0, 512)))
    clock['steady'] = 23
    assert manager.get_node_url(MODEL, EngineRole.PREFILL) == A
    # The deployment observed process replacement before a new observation arrives.
    newer = replace(SECOND, epoch='process-b2')
    feedback.bind(newer)
    assert not feedback.observe(SECOND, _prometheus(SECOND, (512, 0, 512)))
    assert feedback.observe(newer, _prometheus(newer, (512, 0, 512)))
    assert feedback.read(B, MODEL).external_kv_transfer == 512
    manager.remove(B)
    assert feedback.read(B, MODEL) is None
    assert not feedback.observe(newer, _prometheus(newer, (512, 0, 512)))
