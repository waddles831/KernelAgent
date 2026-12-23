import json
from dataclasses import asdict

import pytest

from kernelbench_runner.adapter import wrap_kernel_as_modelnew
from kernelbench_runner.generation_control import sha
from kernelbench_runner.runner import _result_status, optimization_stage_status
from kernelbench_runner.task_outcome_audit import audit, audit_inventory
from tests.test_timed_generation import complete_payload
from tests.test_timed_generation_audit import fixture


def task(tmp_path, *, outcome='passed'):
    generation, config, problem, _ = fixture(tmp_path, source=False, malformed=outcome == 'generation_failed')
    state = json.loads((generation / 'result.json').read_text())
    selected = state['slots'][state['selected_index']]['final_source'] if state['success'] else None
    agent = dict(success=state['success'], route='kernelagent_timed_all', infrastructure_error=False,
                 kernel_code=selected)
    agent_path = tmp_path / 'kernelagent_result.json';agent_path.write_text(json.dumps(agent))
    evaluation = None
    artifacts = {'kernelagent_result': str(agent_path)}
    if selected:
        kernel = tmp_path / 'kernel_function.py';kernel.write_text(selected)
        model = tmp_path / 'ModelNew.py'
        model.write_text(wrap_kernel_as_modelnew(problem.read_text(), selected, invocation_protocol=config.invocation_protocol))
        evaluation = complete_payload(config, problem, model)
        if outcome == 'incorrect':
            evaluation['correct'] = False
            evaluation['metadata']['correctness_trials']['results'][0]['passed'] = False
            evaluation['metadata']['semantic_validation']['all_passed'] = False
            evaluation.update(baseline_latency_ms=None, candidate_latency_ms=None, speedup=None)
        evaluation_path = tmp_path / 'evaluation.json';evaluation_path.write_text(json.dumps(evaluation))
        artifacts.update(kernel_function=str(kernel), modelnew=str(model), kernelagent_benchmark_result=str(evaluation_path))
    result = dict(task_id=2, agent_success=state['success'], artifacts=artifacts,
        metadata={'kernelagent': agent, 'benchmark': evaluation or {}, 'optimization': {},
                  'optimization_stage': optimization_stage_status(False, state['success'], {})},
        evaluation_status=_result_status(state['success'], evaluation, False, False, None))
    for source, target in (('compiled', 'compile_success'), ('runtime_success', 'runtime_success'), ('correct', 'correct')):
        result[target] = evaluation.get(source) if evaluation else None
    for key in ('baseline_latency_ms', 'candidate_latency_ms', 'speedup'):
        result[key] = evaluation.get(key) if evaluation else None
    path = tmp_path / 'task_result.json';path.write_text(json.dumps(result))
    return config, problem, generation, path, result


@pytest.mark.parametrize('outcome,expected', [('passed', 'passed'), ('generation_failed', 'target_generation_failed'),
                                           ('incorrect', 'target_incorrect')])
def test_real_generation_artifact_audit_joins_task_and_preserves_negatives(tmp_path, outcome, expected):
    config, problem, generation, _, _ = task(tmp_path, outcome=outcome)
    report = audit(tmp_path, config, 2, problem, sha(problem), run_root=tmp_path, generation_dir=generation)
    assert report['complete'] and report['validated'] and report['outcome'] == expected


@pytest.mark.parametrize('damage', ['task', 'problem', 'agent', 'kernel', 'adapter', 'summary',
                                   'infrastructure', 'incomplete', 'unresolved', 'negative_seed', 'negative_contract'])
def test_false_success_partial_or_unknown_failure_cannot_complete_coverage(tmp_path, damage):
    config, problem, generation, path, result = task(tmp_path, outcome='incorrect' if damage.startswith('negative') else 'passed')
    problem_sha = sha(problem)
    if damage == 'task':result['task_id'] = 1
    elif damage == 'problem':problem.write_text('changed dataset')
    elif damage == 'agent':result['metadata']['kernelagent']['success'] = False
    elif damage == 'kernel':(tmp_path / 'kernel_function.py').write_text('changed')
    elif damage == 'adapter':(tmp_path / 'ModelNew.py').write_text('changed')
    elif damage == 'summary':result['speedup'] = 100
    else:
        evaluation = json.loads((tmp_path / 'evaluation.json').read_text())
        if damage == 'infrastructure':evaluation['error'] = 'CUDA initialization failed'
        elif damage == 'incomplete':evaluation['evaluation_complete'] = False
        elif damage == 'unresolved':evaluation.update(correct=False, fatal_error='unknown setup failure');evaluation['metadata']['correctness_trials'] = {}
        elif damage == 'negative_seed':evaluation['metadata']['correctness_trials']['results'][0]['seed'] += 1
        elif damage == 'negative_contract':evaluation['metadata']['correctness_trials']['results'][0]['contract'] = 'wrong'
        result['metadata']['benchmark'] = evaluation
        (tmp_path / 'evaluation.json').write_text(json.dumps(evaluation))
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        audit(tmp_path, config, 2, problem, problem_sha, run_root=tmp_path, generation_dir=generation)


@pytest.mark.parametrize('damage', ['none', 'omitted', 'duplicate', 'changed_row', 'extra_file', 'manifest'])
def test_frozen_inventory_requires_all_outcomes_and_exact_aggregate(tmp_path, damage):
    config, problem, generation, _, result = task(tmp_path, outcome='generation_failed')
    config.task_ids = [2]
    inputs = json.loads((generation / 'inputs.json').read_text())
    inputs['config'] = asdict(config);(generation / 'inputs.json').write_text(json.dumps(inputs))
    manifest = dict(protocol='arm-task-inventory-v1', config=asdict(config), run_root=str(tmp_path),
        tasks=[dict(task_id=2, problem=str(problem), problem_sha256=sha(problem),
                    task_dir=str(tmp_path), generation_dir=str(generation))])
    spec = tmp_path / 'inventory.json';spec.write_text(json.dumps(manifest));spec_sha = sha(spec)
    rows = [result]
    if damage == 'omitted':rows = []
    elif damage == 'duplicate':rows.append(result)
    elif damage == 'changed_row':rows[0] = dict(result, error='changed aggregate')
    elif damage == 'extra_file':
        extra = tmp_path / 'extra';extra.mkdir();(extra / 'task_result.json').write_text('{}')
    elif damage == 'manifest':spec.write_text('{}')
    (tmp_path / 'task_results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    if damage == 'none':
        report = audit_inventory(spec, spec_sha, config)
        assert report['validated'] and report['tasks'][0]['outcome'] == 'target_generation_failed'
    else:
        with pytest.raises(ValueError):audit_inventory(spec, spec_sha, config)
