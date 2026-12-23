"""Read-only task completion audit retaining legitimate negative outcomes."""
import json
import math
from dataclasses import asdict
from pathlib import Path

from .adapter import wrap_kernel_as_modelnew
from .completion import completed_evaluation
from .generation_control import sha
from .runner import _result_status, optimization_stage_status
from .timed_generation import INFRA_MARKERS
from .worker_inventory_audit import audit as audit_workers
from scripts.audit_timed_generation import audit as audit_generation


def audit(task_dir, config, task_id, problem, expected_problem_sha256, *, run_root,
          generation_dir=None, store=None, source_bridge=None):
    root, directory, problem = Path(run_root).resolve(), Path(task_dir).resolve(), Path(problem).resolve()
    bindings, generation, workers = {}, None, None
    def read(path):
        path = Path(path).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Task evidence outside declared private arm')
        bindings[str(path)] = sha(path)
        return json.loads(path.read_text())
    def artifact(result, key):
        value = result['artifacts'][key]
        if not value:
            raise ValueError('Missing task artifact: ' + key)
        return Path(value).resolve()
    config.validate()
    if sha(problem) != expected_problem_sha256:
        raise ValueError('Task dataset differs from frozen problem')
    result = read(directory / 'task_result.json')
    if result['task_id'] != task_id or type(result['agent_success']) is not bool:
        raise ValueError('Task identity/agent completion mismatch')
    agent = read(artifact(result, 'kernelagent_result'))
    if result['metadata']['kernelagent'] != agent:
        raise ValueError('Task agent summary differs from raw completion')
    gen_dir = Path(generation_dir or directory / 'timed_generation').resolve()
    if not gen_dir.is_relative_to(directory):
        raise ValueError('Generation evidence outside expected task directory')
    generation = audit_generation(gen_dir, config, problem, store=store)
    if not generation['passed'] or not generation['complete']:
        raise ValueError('Generation batch is incomplete or failed artifact audit')
    bindings.update(generation['bindings'])
    state = read(gen_dir / 'result.json')
    if read(gen_dir / 'inputs.json')['task_id'] != task_id:
        raise ValueError('Generation target task mismatch')
    if (result['agent_success'] != state['success'] or agent['success'] != state['success']
            or agent.get('infrastructure_error') or agent.get('route') != 'kernelagent_timed_all'):
        raise ValueError('Generation/task outcome disagreement or infrastructure hold')
    optimization = result['metadata']['optimization']
    if state['success']:
        selected = state['slots'][state['selected_index']]['final_source']
        if agent['kernel_code'] != selected:
            raise ValueError('Agent returned source differs from selected generation candidate')
        kernel = artifact(result, 'kernel_function')
        modelnew = artifact(result, 'modelnew')
        for path in (kernel, modelnew):
            if not path.is_relative_to(directory):
                raise ValueError('Final candidate outside expected task directory')
            bindings[str(path)] = sha(path)
        if config.optimize:
            raw_optimization = read(artifact(result, 'optimization_result'))
            if raw_optimization != optimization or not optimization.get('optimization_stage_completed'):
                raise ValueError('Optimization incomplete; no fallback acceptance')
            if kernel.read_text() != optimization['kernel_code']:
                raise ValueError('Final kernel differs from optimizer return')
            log_dir = artifact(result, 'optimization_log').parent
            if not log_dir.is_relative_to(root):
                raise ValueError('Optimizer logs outside private arm')
            workers = audit_workers(log_dir, config, task_id, problem, optimization, source_bridge=source_bridge)
            bindings.update(workers['bindings'])
        elif optimization or kernel.read_text() != selected:
            raise ValueError('O-minus final source changed or received optimization')
        if modelnew.read_text() != wrap_kernel_as_modelnew(problem.read_text(), kernel.read_text(),
                                                         invocation_protocol=config.invocation_protocol):
            raise ValueError('Final ModelNew adapter differs from actual kernel')
        evaluation = read(artifact(result, 'kernelagent_benchmark_result'))
        if result['metadata']['benchmark'] != evaluation or evaluation.get('evaluation_complete') is not True:
            raise ValueError('Final evaluation incomplete or differs from task summary')
        meta = evaluation['metadata']
        if (meta['problem_sha256'] != sha(problem) or meta['candidate_sha256'] != sha(modelnew)
                or meta['evaluation_protocol'] != config.evaluation_protocol
                or meta['invocation_protocol'] != config.invocation_protocol):
            raise ValueError('Final evaluation source/contract mismatch')
        trials = meta.get('correctness_trials', {}).get('results', [])
        errors = str(evaluation.get('error', '')) + str(evaluation.get('fatal_error', '')) + str([t.get('error') for t in trials])
        if any(marker in errors.lower() for marker in INFRA_MARKERS):
            raise ValueError('Infrastructure outcome cannot complete task coverage')
        complete = completed_evaluation(evaluation, config, problem, modelnew)
        if complete:
            outcome = 'passed'
        else:
            # Only independently recorded failed correctness trials establish a
            # target negative here. Unknown setup/compile/timing failures stay
            # unaccepted with their raw evidence; no favorable replacement.
            if (evaluation.get('correct') is not False or not trials
                    or len(trials) != config.num_correct_trials
                    or not any(t.get('passed') is False for t in trials)):
                raise ValueError('Unresolved final failure requires independent target/infrastructure attribution')
            if [t.get('seed') for t in trials] != [config.random_seed + 17171*(i+1) for i in range(len(trials))]:
                raise ValueError('Negative correctness trial seed mismatch')
            from .semantic_v3 import IMPLEMENTATION_SHA256
            if (config.evaluation_protocol != 'semantic-v3'
                    or any(t.get('contract') != 'semantic-v3' or t.get('implementation_sha256') != IMPLEMENTATION_SHA256
                           or type(t.get('passed')) is not bool for t in trials)
                    or meta['semantic_validation']['all_passed'] is not False
                    or meta['semantic_validation'].get('contract') != 'semantic-v3'
                    or meta['semantic_validation']['cases'] != [t.get('case') for t in trials]
                    or any(meta['precision_policy'].get(k) is not False for k in ('cudnn_allow_tf32', 'matmul_allow_tf32'))
                    or not 0 <= float(evaluation['elapsed_time_s']) <= config.evaluation_timeout_s):
                raise ValueError('Negative correctness contract/precision/completion mismatch')
            outcome = 'target_incorrect'
        for source, target in (('compiled', 'compile_success'), ('runtime_success', 'runtime_success'), ('correct', 'correct')):
            if result[target] is not evaluation.get(source):
                raise ValueError('Task correctness flags disagree with raw evaluation')
        for key in ('baseline_latency_ms', 'candidate_latency_ms', 'speedup'):
            value = evaluation.get(key)
            expected = value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None
            if result.get(key) != expected:
                raise ValueError('Task latency/speedup differs from raw evaluation')
    else:
        evaluation = None
        if optimization or result['metadata']['benchmark']:
            raise ValueError('Generation-unavailable task received downstream outcome')
        if any(result['artifacts'].get(k) for k in ('kernel_function', 'modelnew')):
            raise ValueError('Generation-negative task contains a stale final candidate')
        if any(result.get(k) is not None for k in ('correct', 'runtime_success', 'compile_success',
                                                  'baseline_latency_ms', 'candidate_latency_ms', 'speedup')):
            raise ValueError('Generation-negative task contains fabricated evaluation')
        outcome = 'target_generation_failed'
    if result['evaluation_status'] != _result_status(state['success'], evaluation, False, False, None):
        raise ValueError('Task status differs from actual stage outcomes')
    expected_stage = optimization_stage_status(config.optimize, state['success'], optimization)
    if result['metadata']['optimization_stage'] != expected_stage:
        raise ValueError('Optimization-stage summary mismatch')
    return {'protocol': 'task-outcome-artifact-audit-v1', 'validated': True, 'complete': True,
            'task_id': task_id, 'outcome': outcome, 'generation': generation, 'workers': workers,
            'bindings': bindings, 'scope': 'Artifact completion including proven target negatives; no efficacy claim.'}


def audit_inventory(spec_path, expected_sha256, config, *, store=None, source_bridges=None):
    spec_path = Path(spec_path).resolve()
    if sha(spec_path) != expected_sha256:
        raise ValueError('Frozen task inventory changed')
    spec = json.loads(spec_path.read_text())
    root = Path(spec['run_root']).resolve()
    tasks = spec['tasks']
    ids = [row['task_id'] for row in tasks]
    if (spec['protocol'] != 'arm-task-inventory-v1' or spec['config'] != asdict(config)
            or not config.task_ids or ids != config.task_ids or len(set(ids)) != len(ids)):
        raise ValueError('Frozen task order/coverage/config mismatch')
    aggregate = root / 'task_results.jsonl'
    results = [json.loads(line) for line in aggregate.read_text().splitlines()]
    if [row['task_id'] for row in results] != ids:
        raise ValueError('Aggregate omitted/reordered/duplicated task outcomes')
    expected = {Path(row['task_dir']).resolve() / 'task_result.json' for row in tasks}
    if expected != {p.resolve() for p in root.rglob('task_result.json')}:
        raise ValueError('Extra/missing task result artifacts')
    reports, bindings = [], {str(spec_path): expected_sha256, str(aggregate): sha(aggregate)}
    for row, result in zip(tasks, results):
        path = Path(row['task_dir']) / 'task_result.json'
        if json.loads(path.read_text()) != result:
            raise ValueError('Aggregate differs from per-task raw outcome')
        report = audit(row['task_dir'], config, row['task_id'], row['problem'], row['problem_sha256'],
            run_root=root, generation_dir=row.get('generation_dir'), store=store,
            source_bridge=(source_bridges or {}).get(row['task_id']))
        reports.append(report);bindings.update(report['bindings'])
    return {'protocol': 'arm-task-inventory-audit-v1', 'validated': True, 'complete': True,
            'task_ids': ids, 'tasks': reports, 'bindings': bindings,
            'scope': 'Frozen task/outcome coverage; budget/HTTP/prereg release gates remain separate.'}
