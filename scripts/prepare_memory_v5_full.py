"""Prepare fresh full100 factorial configs; never launch or import a prior run."""
import argparse
import hashlib
import json
from pathlib import Path

from kernelbench_runner.config import RunnerConfig
from utils.protocol_contract import effective
from triton_kernel_agent.opt_worker_component.orchestrator.source_feedback import PROTOCOL as FEEDBACK_PROTOCOL

ROOT = Path(__file__).resolve().parents[1]
ARMS = [(False, True, 0), (False, False, 0), (True, False, 1), (True, True, 1)]


def prepare(batch, template):
    batch = Path(batch).resolve()
    template = Path(template).resolve()
    base = json.loads(template.read_text())
    batch.mkdir(parents=True, exist_ok=False)
    (batch / 'configs').mkdir()
    runs = []
    for optimize, memory, gpu in ARMS:
        name = f"full_o_{'plus' if optimize else 'minus'}_m_{'plus' if memory else 'minus'}"
        config = dict(base, experiment_name=name, task_ids=list(range(1, 101)),
            task_range=None, random_seed=41042, memory_retrieval_seed=41042,
            gpu_id=gpu, optimize=optimize, output_root=str(batch / 'experiments'),
            memory_mode='continual' if memory else 'off',
            memory_dir=str(batch / 'experiments' / name / 'memory') if memory else None,
            memory_distillation_protocol='mechanism-facts-v1' if memory else 'off',
            memory_semantic_selection_protocol='semantic-applicability-v3' if memory else 'off',
            memory_hypothesis_delivery=True, memory_retrieval_policy='normal',
            response_cache_dir=str(batch / 'response_cache' / name),
            campaign_stop_file=str(batch / 'stop_after_task.json'),
            resume_prefix_dir=None, starting_kernel_root=None,
            memory_snapshot_dir=None, memory_snapshot_label=None, memory_namespace_id=None)
        if (config['evaluation_protocol'] != 'semantic-v3' or
                config['memory_protocol'] != 'quality-v5' or
                config['invocation_protocol'] != 'explicit-state-v1' or
                config['llm_policy'] != 'phase-v2' or
                config['optimization_rounds'] != 3 or config['candidate_count'] != 4 or
                config['search_budget'] != 5 or not config['fair_comparison']):
            raise ValueError('Template does not match the qualified common protocol')
        path = batch / 'configs' / f'{name}.json'
        path.write_text(json.dumps(config, indent=2) + '\n')
        cfg = RunnerConfig.from_json(path)
        cfg.validate()
        runs.append(dict(name=name, config=str(path), gpu_id=gpu, optimize=optimize,
            memory=memory, position=sum(r['gpu_id'] == gpu for r in runs),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), protocols=effective(cfg)))
    plan = dict(version='memory-v5-full-source-feedback-v1', runs=runs,
        tasks=list(range(1, 101)), seed=41042, planned_outcomes=400,
        full_run_allowed=False, old_results_reused=False, imported_memory=False,
        benefit_proven=False, template_sha256=hashlib.sha256(template.read_bytes()).hexdigest(),
        source_feedback=FEEDBACK_PROTOCOL,
        schedule='GPU0: O−M+ then O−M−; GPU1: O+M− then O+M+. Each memory pair shares hardware.',
        cost_estimate_tokens=[60000000, 100000000],
        cost_estimate_scope='Rough observed small-study extrapolation, not billed price or a hard bound. Full memory histories differ.',
        required_observed_token_stop=120000000,
        launch_requirement='Actual source/config/problem freeze, review, and task-boundary cost stop must be implemented and checked before launch.')
    (batch / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    return plan


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--template', type=Path, required=True)
    args = p.parse_args()
    plan = prepare(args.batch, args.template)
    print(json.dumps({'batch': str(args.batch), 'prepared_arms': len(plan['runs']), 'launched': False}))
