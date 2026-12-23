"""Bind manager dispatch, worker return and paired-request inventories."""
import json
from pathlib import Path

from .generation_control import sha
from .optimization_pairing import payload, schedule
from .optimization_pair_audit import audit as audit_worker
from .timed_generation import digest


def audit(log_dir, config, task_id, problem, optimization_metadata, *, source_bridge=None):
    config.validate()
    log_dir, problem = Path(log_dir).resolve(), Path(problem).resolve()
    if not config.optimize or not optimization_metadata.get('optimization_stage_completed'):
        raise ValueError('Worker inventory requires a completed O+ stage')
    workers_max = (1 if config.optimization_strategy == 'greedy' else
                   config.optimization_top_kernels * config.optimization_bottlenecks)
    rounds = optimization_metadata['round_outcomes']
    if (not rounds or len(rounds) > config.optimization_rounds
            or [row['round'] for row in rounds] != list(range(1, len(rounds) + 1))):
        raise ValueError('Worker round inventory differs from declared schedule')
    expected_dispatches, expected_results, expected_states = set(), set(), set()
    reports, bindings = [], {}
    def read(path):
        bindings[str(path)] = sha(path)
        return json.loads(path.read_text())
    for row in rounds:
        count = row['workers_returned']
        if type(count) is not int or not 1 <= count <= workers_max:
            raise ValueError('Worker count exceeds configured opportunities')
        successes = 0
        for index in range(count):
            work = log_dir / 'workers' / f'w{index}' / f"r{row['round']}"
            dispatch_path = work / 'scheduled_input.json'
            result_path = log_dir / f"bounded_worker_results_round_{row['round']:03d}_worker_{index:03d}.json"
            state_path = work / 'paired_requests/schedule.json'
            expected_dispatches.add(dispatch_path);expected_results.add(result_path);expected_states.add(state_path)
            dispatch, batch = read(dispatch_path), read(result_path)
            position = schedule({'pairing_config': payload(config, task_id)}, row['round'], index)['pairing_config']
            if (dispatch['protocol'] != 'paired-worker-dispatch-v1' or dispatch['position'] != position
                    or dispatch['worker_id'] != index or dispatch['global_round'] != row['round']
                    or dispatch['gpu_id'] != config.gpu_id or dispatch['model'] != config.model
                    or dispatch['problem_path'] != str(problem) or dispatch['problem_sha256'] != sha(problem)
                    or digest(dispatch['parent_source']) != dispatch['parent_sha256']):
                raise ValueError('Actual dispatch differs from configured task/worker/source')
            if (len(batch) != 1 or batch[0].get('worker_id') != index or batch[0].get('traceback')
                    or batch[0].get('infrastructure_error') or batch[0]['parent_id'] != dispatch['parent_id']):
                raise ValueError('Missing/crashed/mismatched worker return')
            result = batch[0]
            if type(result['success']) is not bool or not isinstance(result['kernel_code'], str):
                raise ValueError('Unresolved worker outcome')
            state = read(state_path)
            if state['target_success'] != result['success']:
                raise ValueError('Worker return disagrees with worker completion')
            if not state['requests']:
                from .optimization_pairing import VERSION, CAPS
                from .source_worker_audit import audit as audit_source
                from .project_test import build_kernelagent_test_source
                if (source_bridge is None or config.memory_source_candidate_protocol != 'source-slot-v1'
                        or source_bridge.task_id != task_id
                        or source_bridge.config.namespace_id != config.memory_namespace_id
                        or not config.memory_dir
                        or Path(source_bridge.store.directory).resolve() != Path(config.memory_dir).resolve()
                        or state['position'] != position or state['protocol'] != VERSION
                        or state['caps'] != CAPS or state['local_round'] != 1):
                    raise ValueError('Zero-call worker requires explicit configured owned-source context')
                target_test = build_kernelagent_test_source(problem.read_text(), seed=config.random_seed,
                    evaluation_protocol=config.evaluation_protocol, invocation_protocol=config.invocation_protocol,
                    num_correct_trials=config.num_correct_trials)
                report = audit_source(work, bridge=source_bridge, problem=problem,
                    parent_source=dispatch['parent_source'], incumbent_time_ms=dispatch['incumbent_time_ms'],
                    returned_source=result['kernel_code'], test_code=[target_test])
            else:
                report = audit_worker(work / 'paired_requests', expected_position=position,
                    parent_source=dispatch['parent_source'], returned_source=result['kernel_code'],
                    cache_events=dispatch['cache_events'], transport_events=dispatch['transport_events'])
            bindings.update(report.get('bindings', {}))
            reports.append(report);successes += result['success']
            for name in ('cache_events', 'transport_events'):
                if not dispatch.get(name):
                    continue
                log = Path(dispatch[name])
                if log.exists():
                    bindings[str(log.resolve())] = sha(log)
            for path in (work / 'paired_requests').rglob('request_*.json'):
                bindings[str(path)] = sha(path)
                origin = Path(json.loads(path.read_text())['request']['paired_origin'])
                bindings[str(origin)] = sha(origin)
        if row['workers_succeeded'] != successes:
            raise ValueError('Manager worker-success total mismatch')
    if (set(log_dir.rglob('scheduled_input.json')) != expected_dispatches
            or set(log_dir.glob('bounded_worker_results_round_*.json')) != expected_results
            or set(log_dir.rglob('paired_requests/schedule.json')) != expected_states):
        raise ValueError('Extra or missing worker dispatch/result/request schedule')
    return {'protocol': 'paired-worker-inventory-audit-v1', 'validated': True,
            'task_id': task_id, 'workers': len(reports), 'rounds': len(rounds),
            'new_local_http_requests': sum(r['new_local_http_requests'] for r in reports),
            'paired_replays': sum(r['paired_replays'] for r in reports), 'bindings': bindings,
            'source_slots': sum(r['protocol'] == 'owned-source-worker-audit-v1' for r in reports),
            'scope': 'Manager/worker/request consistency, not GPU correctness or search-policy efficacy.'}
