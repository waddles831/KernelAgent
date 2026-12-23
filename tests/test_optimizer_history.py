"""Manager rounds must consume feedback without recounting inherited evidence."""
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kernel_memory.collector import attempt_records_from_optimization_evidence
from tests.memory_helpers import compat, task_features
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationOrchestrator


def test_empty_replies_change_next_round_prompt_and_export_only_new_attempt(tmp_path):
    problem = tmp_path / 'problem.py'
    problem.write_text('reference problem')
    history = []
    prompts = []
    for round_num in range(1, 4):
        directory = tmp_path / str(round_num)
        directory.mkdir()
        prompt_manager = Mock()
        prompt_manager.render_kernel_optimization_prompt.side_effect = lambda **kw: '\n'.join(
            a.format_for_prompt() for a in kw['recent_attempts'] or [])
        worker = OptimizationOrchestrator(
            profiler=Mock(), benchmarker=Mock(), bottleneck_analyzer=Mock(),
            verification_worker=Mock(), prompt_manager=prompt_manager, provider=Mock(),
            model='test', high_reasoning_effort=False, kernel_file=directory / 'kernel.py',
            gpu_specs={}, pytorch_baseline_time=20., artifact_dir=directory,
            output_dir=directory, logger=logging.getLogger('history-test'),
            roofline_analyzer=Mock(), prior_history=history,
            prior_reflexions=[{'round_num': 99, 'lessons': ['inherited lesson']}],
            collect_full_trajectory=True,
        )
        worker._benchmark_baseline = Mock(return_value=(10., {'time_ms': 10.}, 20., 0.))
        primary = SimpleNamespace(category='compute', summary='compute bound', reasoning='test',
                                  root_causes=[{'cause': 'test'}], recommended_fixes=[{'fix': 'test'}])
        worker._profile_and_analyze = Mock(return_value=([primary], None, None))
        worker._generate_optimized_kernel = Mock(return_value=None)
        success, kernel, metrics = worker.optimize_kernel('initial', problem, [], known_kernel_time=10., max_opt_rounds=1)
        assert not success  # Manager retains the separately verified incumbent.
        assert kernel == 'initial'
        assert len(metrics['attempts']) == 1
        assert metrics['reflexions'] == []
        assert 'last_reflexion' not in metrics
        attempt = metrics['last_attempt']
        assert attempt['failure_stage'] == 'generation'
        assert attempt['parent_source'] == 'initial'  # Also retained without a memory bridge.
        assert not attempt['passed_verification']
        assert attempt['time_after_ms'] == 0
        assert 'no complete code' in attempt['error_message']
        prompts.append(worker._generate_optimized_kernel.call_args.args[0])
        worker._generate_optimized_kernel.assert_called_once()
        worker.verification_worker.assert_not_called()
        assert len(worker.attempt_history) == round_num
        history.append(attempt)
    assert len(set(prompts)) == 3
    assert 'FAILED GENERATION' in prompts[1]
    assert 'no complete code' in prompts[2]


@pytest.mark.parametrize('before,after,available', [
    (10., 5., True), (float('inf'), 5., False),
    (10., float('inf'), False), (float('nan'), 5., False),
    (10., float('nan'), False), (10., 0., False),
])
def test_collector_uses_manager_coordinates_and_finite_measurements(before, after, available):
    records = attempt_records_from_optimization_evidence([{
        'round_num': 3, 'worker_id': 2, 'parent_id': 'initial', 'success': True,
        'attempts': [{'round_num': 1, 'worker_id': 0, 'passed_verification': True,
                      'time_before_ms': before, 'time_after_ms': after}],
    }], run_id='test', task_id=1, task_name='task', task_features=task_features(),
        compatibility=compat(), memory_version='v1')
    record, = records
    assert record['round_num'] == 3
    assert record['worker_id'] == 2
    assert record['provenance']['worker_local_round_num'] == 1
    assert record['measurement']['available'] is available
    assert record['measurement']['local_speedup'] == (2. if available else None)
