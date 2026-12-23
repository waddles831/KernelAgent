"""Prepare an independent online factorial study; never launch or approve."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from kernelbench_runner.config import RunnerConfig

ARMS = {
    'cases_rule': ('normal', False, 'off'),
    'facts_rule': ('normal', True, 'off'),
    'cases_semantic': ('normal', False, 'semantic-applicability-v2'),
    'facts_semantic': ('normal', True, 'semantic-applicability-v2'),
    'random_history': ('random', True, 'off'),
    'disabled': ('disabled', False, 'off'),
}
EXPOSED_V5 = [1, 6, 12, 14, 17, 33, 34, 47, 50, 54, 57, 62, 65, 66, 74, 84]


def prepare(batch, template, *, semantic_protocol='semantic-applicability-v2'):
    batch = Path(batch).resolve()
    if batch.exists():
        raise FileExistsError(batch)
    base = json.loads(Path(template).read_text())
    targets = sorted(random.Random(20261102).sample(
        [task for task in range(2, 101) if task not in EXPOSED_V5], 3))
    runs = []
    for stage, seeds, tasks, names in [
        ('development', [11042, 12042, 13042], [1, 14, 17, 50, 57, 65], list(ARMS)),
        ('holdout', [21042, 22042, 23042], sorted(set([1, 17, 50] + targets)),
         ['facts_semantic', 'random_history', 'disabled'])]:
        for repeat, seed in enumerate(seeds, 1):
            # Deterministic rotation avoids a single treatment always running first.
            shift = 2 * (repeat - 1) if stage == 'development' else repeat - 1
            order = names[shift:] + names[:shift]
            for position, arm in enumerate(order):
                policy, delivery, selection = ARMS[arm]
                if selection != 'off':selection = semantic_protocol
                name = f'{stage}_r{repeat:02d}_{arm}'
                config = dict(base)
                config.update(experiment_name=name, output_root=str(batch / 'experiments'),
                    task_ids=tasks, task_range=None, random_seed=seed, gpu_id=repeat - 1,
                    memory_mode='continual', memory_protocol='quality-v5',
                    memory_dir=str(batch / 'experiments' / name / 'memory'), memory_namespace_id=None,
                    memory_snapshot_dir=None, memory_snapshot_label=None, resume_prefix_dir=None,
                    starting_kernel_root=None, response_cache_dir=str(batch / 'response_cache' / name),
                    memory_distillation_protocol='mechanism-facts-v1',
                    memory_hypothesis_delivery=delivery, memory_semantic_selection_protocol=selection,
                    memory_retrieval_policy=policy, memory_retrieval_seed=seed,
                    memory_prompt_budget_chars=16000, memory_max_items=3,
                    optimize=True, optimization_rounds=3, evaluation_protocol='semantic-v3',
                    invocation_protocol='explicit-state-v1', llm_policy='phase-v2')
                RunnerConfig(**config).validate()
                runs.append((name, stage, repeat, seed, arm, position, config))
    batch.mkdir(parents=True)
    (batch / 'configs').mkdir()
    entries = []
    for name, stage, repeat, seed, arm, position, config in runs:
        path = batch / 'configs' / (name + '.json')
        path.write_text(json.dumps(config, indent=2) + '\n')
        entries.append(dict(name=name, stage=stage, repeat=repeat, seed=seed, arm=arm,
                            position=position, gpu_id=repeat - 1, config=str(path),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    plan = {'version': 'memory-facts-factorial-v2' if semantic_protocol=='semantic-applicability-v3' else 'memory-facts-factorial-v1', 'runs': entries,
            'development_tasks': [1, 14, 17, 50, 57, 65],
            'development_primary': [14, 57, 65], 'source_accumulation_tasks': [1, 17, 50],
            'holdout_primary': targets, 'holdout_selection_seed': 20261102,
            'holdout_excluded_tasks': EXPOSED_V5,
            'task_executions_planned': sum(len(row[-1]['task_ids']) for row in runs),
            'development_executions': 108, 'holdout_executions': 54,
            'arms': {name: dict(retrieval_policy=p, hypothesis_delivery=h,
                               semantic_selection_protocol=semantic_protocol if s!='off' else 'off') for name, (p, h, s) in ARMS.items()},
            'distillation_computation': 'All arms construct own fact hypotheses after tasks. Only the delivery flag permits reading them into selection/execution context. This balances consolidation-call budgets, not realized tokens.',
            'semantic_compute_caveat': 'Semantic selection includes extra bounded model inference and broader candidate generation. It is a policy-component effect, not a compute-matched information-only ranking effect. Costs reported separately.',
            'history_scope': 'Independent empty memory/cache per arm/repeat/stage; only own earlier tasks. No shared bank, pinned code, prewarming or history exchange.',
            'primary_contrasts': ['facts_semantic/cases_semantic', 'facts_rule/cases_rule',
                                  'facts_semantic/facts_rule', 'cases_semantic/cases_rule',
                                  'facts_semantic/disabled', 'facts_semantic/random_history'],
            'holdout_contrasts': ['facts_semantic/disabled', 'facts_semantic/random_history'],
            'analysis': {'paired_speed_ratio': 'control latency / treatment latency, joint-valid planned primary task pairs per repeat; retain all planned failures and report denominators',
                         'summaries': 'per-repeat geometric mean, median, >2% improve/regress counts, correctness/success coverage; no favorable pooling or task-bootstrap as LLM repetition',
                         'all_task_secondary': 'include accumulation tasks with explicit primary/secondary separation',
                         'mechanism': 'retrieval rejection, source and hypothesis exposure, adoption, actual diffs, failed/regressed attempts, incumbent retention and position/family strata',
                         'cost': 'all generation/optimization/consolidation/selection observed usage, cache replay and missing terminal-event gaps; auxiliary tasks included'},
            'holdout_caveat': 'Held out from current v5 task-specific tuning only. Historical old full runs exposed every L1 task; never claim globally unseen.',
            'stopping_rule': 'Retain ordinary failures and invalid replies; no performance resampling. Stop confirmed infrastructure/protocol failures for inspection; only reviewed same-lineage prefix recovery.',
            'gates': ['source/config/prompt/control preflight', 'actual development content/results review before holdout'],
            'launch_allowed': False, 'full_run_allowed': False}
    (batch / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.batch, args.template)
    print(json.dumps({'runs': len(plan['runs']), 'executions': plan['task_executions_planned'],
                      'holdout_primary': plan['holdout_primary'], 'launch_allowed': False}))


if __name__ == '__main__':
    main()
