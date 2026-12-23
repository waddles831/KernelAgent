"""Prospective conservative ceilings for the existing serialized direct policy.

This computes reservations, not observed cost, matched-cost efficacy or release
authorization. Existing config launch guards remain authoritative.
"""
from .optimization_pairing import CAPS
from .generation_control import OPTIMIZATION_VERSION
from utils.timeout_contract import effective

VERSION = 'serialized-policy-ceilings-v1'


def derive(config, task_ids, *, max_model_input_bytes):
    config.validate()
    tasks = list(task_ids)
    if (not tasks or len(set(tasks)) != len(tasks)
            or any(type(t) is not int or not 1 <= t <= 100 for t in tasks)
            or type(max_model_input_bytes) is not int or max_model_input_bytes <= 0):
        raise ValueError('Explicit unique tasks and positive model input ceiling required')
    if (config.generation_selection_protocol != 'timed-all-v1'
            or config.llm_retry_policy != 'single-attempt-v1' or config.llm_policy != 'phase-v2'
            or config.timeout_protocol != 'explicit-v1'):
        raise ValueError('Budget derivation requires timed-all/single-attempt/phase-v2/explicit-v1')
    if config.starting_kernel_root or config.resume_prefix_dir:
        raise ValueError('Fresh direct policy cannot import a prefix/starting kernel')
    if config.task_ids is None or tasks != config.task_ids:
        raise ValueError('Budget task order differs from configured task sequence')
    if config.optimize and config.optimization_strategy not in ('greedy', 'beam_search'):
        raise ValueError('Unsupported worker scheduling policy')
    n, c, s = len(tasks), config.candidate_count, config.search_budget
    w = (1 if config.optimization_strategy == 'greedy' else
         config.optimization_top_kernels * config.optimization_bottlenecks) if config.optimize else 0
    r = config.optimization_rounds if config.optimize else 0
    workers = w * r
    semantic = int(config.memory_mode == 'continual' and config.memory_semantic_selection_protocol != 'off')
    distill = int(config.memory_mode in ('collect', 'continual') and config.memory_distillation_protocol != 'off')
    main_calls = c * s + workers * sum(CAPS.values())
    helper_calls = semantic * (1 + workers) + distill
    timeouts = effective(config)
    model_wall = max(timeouts['llm_per_attempt_s'].values()) + 30
    walls = {'model': model_wall, 'optimization_verification': config.agent_test_timeout_s + 30,
             'optimization_benchmark': timeouts['optimization_benchmark_s'] + 30,
             'optimization_profile': timeouts['optimization_profile_s'] + 30,
             'optimization_reference': timeouts['optimization_benchmark_s'] + 30,
             'candidate_measurement': config.evaluation_timeout_s + 70,
             'final_evaluation': config.evaluation_timeout_s + 70,
             'cpu_probe': 90, 'environment_probe': 100, 'initial_admission': 40}
    per_task = {'model': main_calls + helper_calls,
                'optimization_verification': c * s + (1 + 4 * workers if config.optimize else 0),
                'candidate_measurement': c, 'final_evaluation': 1,
                'cpu_probe': 1, 'environment_probe': 1}
    if config.optimize:
        # Per worker: <=4 profile call sites, <=2 normal benchmark paths;
        # reserve4 benchmarks including source/initialization alternatives.
        # Each distinct scheduled parent can add one manager-owned profile.
        per_task.update(optimization_profile=5 * workers,
                        optimization_benchmark=1 + 4 * workers, optimization_reference=2)
    actions = {kind: {'cap': cap * n, 'wall_s': walls[kind], 'gpu': kind not in ('model', 'cpu_probe')}
               for kind, cap in per_task.items()}
    actions['initial_admission'] = {'cap': 1, 'wall_s': 40, 'gpu': True}
    worker_wall = (sum(CAPS.values()) * model_wall + 4 * walls['optimization_verification']
                   + 4 * walls['optimization_profile'] + 4 * walls['optimization_benchmark']
                   + semantic * model_wall + 30)
    generation_wall = ((c * s + semantic) * model_wall + c * s * walls['optimization_verification']
                       + c * walls['candidate_measurement'] + 30)
    optimization_wall = (workers * worker_wall + workers * walls['optimization_profile']
                         + walls['optimization_verification'] + walls['optimization_benchmark']
                         + 2 * walls['optimization_reference'] + 30) if config.optimize else 0
    issues = []
    for label, declared, required in (
        ('generation', config.generation_timeout_s, generation_wall),
        ('optimization', config.optimization_timeout_s, optimization_wall),
        ('worker', timeouts['optimization_worker_s'], worker_wall if config.optimize else 0)):
        if declared < required:
            issues.append(f'{label} timeout {declared}s < full remaining reservation {required}s')
    action_wall = sum(a['cap'] * a['wall_s'] for a in actions.values())
    overhead = 120 + n * (60 + 30 * workers)
    return {'protocol': VERSION, 'task_ids': tasks, 'workers_per_round': w, 'workers_per_task_max': workers,
            'model_breakdown_per_task': {'main': main_calls, 'paid_helpers': helper_calls},
            'actions': actions, 'action_wall_reservation_s': action_wall,
            'startup_and_policy_overhead_s': overhead, 'batch_wall_s': action_wall + overhead,
            'max_model_input_bytes': max_model_input_bytes,
            'logical_token_reservation': actions['model']['cap'] * (max_model_input_bytes + 65536 + 256),
            'required_stage_wall_s': {'generation': generation_wall, 'optimization': optimization_wall,
                                      'worker': worker_wall if config.optimize else 0},
            'deadline_issues': issues, 'launch_ready': False,
            'scope': 'Conservative direct-policy ceilings; no observed cost/efficacy/release claim.'}


def validate_policy(config, task_ids, policy, *, max_model_input_bytes):
    ceiling = derive(config, task_ids, max_model_input_bytes=max_model_input_bytes)
    if ceiling['deadline_issues']:
        raise ValueError('; '.join(ceiling['deadline_issues']))
    if (policy['protocol'] != OPTIMIZATION_VERSION or policy['cooldown_s'] != 5 or policy['max_memory_mib'] != 512
            or policy['actions'] != ceiling['actions'] or policy['gpu_id'] != config.gpu_id
            or policy['random_seed'] != config.random_seed
            or policy['batch_timeout_s'] < ceiling['batch_wall_s']
            or policy['max_model_input_bytes'] != max_model_input_bytes
            or policy['observed_token_cap'] != ceiling['logical_token_reservation']):
        raise ValueError('Prospective policy differs from derived complete reservations')
    return ceiling
