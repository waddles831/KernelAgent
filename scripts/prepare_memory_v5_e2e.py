"""Prepare prospective independent O+ studies; never launch or approve."""
import argparse
import hashlib
import json
from pathlib import Path
from kernelbench_runner.config import RunnerConfig


def prepare(batch, template):
    batch = batch.resolve()
    if batch.exists():
        raise FileExistsError(batch)
    base = json.loads(template.read_text())
    runs = []
    for stage, seeds, targets in [
        ('e2e_development', [3042, 4042, 5042], [14, 54, 57, 62, 65, 74]),
        ('e2e_transfer', [6042, 7042, 8042], [6, 12, 34, 47, 66, 84])]:
        for repeat, seed in enumerate(seeds, 1):
            for policy in ['normal', 'disabled', 'random']:
                name = f'{stage}_r{repeat:02d}_{policy}'
                cfg = dict(base)
                cfg.update(experiment_name=name, random_seed=seed, gpu_id=repeat - 1,
                    task_ids=sorted(set([1, 17, 33, 50] + targets)), task_range=None,
                    output_root=str(batch / 'experiments'),
                    memory_dir=str(batch / 'experiments' / name / 'memory'),
                    memory_namespace_id=None, memory_mode='continual', memory_snapshot_dir=None,
                    memory_snapshot_label=None, memory_protocol='quality-v5',
                    memory_retrieval_policy=policy, memory_retrieval_seed=seed,
                    memory_prompt_budget_chars=6000,
                    response_cache_dir=str(batch / 'response_cache' / name),
                    resume_prefix_dir=None, starting_kernel_root=None,
                    optimize=True, optimization_rounds=3,
                    evaluation_protocol='semantic-v3', invocation_protocol='explicit-state-v1',
                    llm_policy='phase-v2')
                # Validate all configs before writing anything.
                RunnerConfig(**cfg).validate()
                runs.append((name, stage, repeat, seed, policy, cfg))
    batch.mkdir(parents=True)
    (batch / 'configs').mkdir()
    entries = []
    variable = {'experiment_name', 'output_root', 'memory_dir', 'response_cache_dir', 'memory_retrieval_policy'}
    for stage in ['e2e_development', 'e2e_transfer']:
        for repeat in [1, 2, 3]:
            group = [r[-1] for r in runs if r[1] == stage and r[2] == repeat]
            normalized = [{k: v for k, v in c.items() if k not in variable} for c in group]
            assert normalized[0] == normalized[1] == normalized[2]
    for name, stage, repeat, seed, policy, cfg in runs:
        cp = batch / 'configs' / (name + '.json')
        cp.write_text(json.dumps(cfg, indent=2) + '\n')
        entries.append(dict(name=name, stage=stage, repeat=repeat, seed=seed,
                            policy=policy, config=str(cp), sha256=hashlib.sha256(cp.read_bytes()).hexdigest()))
    plan = dict(version='memory-v5-e2e-o-plus-v1', memory_scope='per_run_empty',
                full_run_allowed=False, launch_allowed=False, runs=entries,
                development_tasks=[14, 54, 57, 62, 65, 74],
                transfer_tasks=[6, 12, 34, 47, 66, 84], warmup_tasks=[1, 17, 33, 50],
                task_executions_planned=180, auxiliary_task_executions=72,
                imported_memory_allowed=False, starting_kernel_allowed=False,
                evaluator='semantic-v3', optimization_rounds=3,
                transfer_caveat='Previously exposed O-minus transfer tasks; not globally unseen or untouched after current diagnostics.',
                stopping_rule='No performance resampling; retain failures. Confirmed infrastructure recovery only, own valid prefix and original cache.',
                requires=['actual_prompt_memory_and_fairness_preflight', 'dedicated_locked_controller', 'development_review_before_transfer'])
    (batch / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    return plan


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--template', type=Path, required=True)
    a = p.parse_args()
    plan = prepare(a.batch, a.template)
    print(json.dumps({'configs': len(plan['runs']), 'launch_allowed': False}))


if __name__ == '__main__':
    main()
