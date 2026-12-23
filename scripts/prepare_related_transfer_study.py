"""Prepare two-family independent online validation; no launches or memory import."""
import argparse
import hashlib
import json
from pathlib import Path
from kernelbench_runner.config import RunnerConfig
from utils.protocol_contract import effective

TASKS = [1,16,54,59]
SEEDS = [91042,92042,93042]
ARMS = ['normal','random_history','disabled']


def prepare(batch, template):
    batch=Path(batch).resolve();base=json.loads(Path(template).read_text())
    batch.mkdir(parents=True,exist_ok=False);(batch/'configs').mkdir();runs=[]
    for repeat,seed in enumerate(SEEDS,1):
        order=ARMS[repeat-1:]+ARMS[:repeat-1]
        for position,arm in enumerate(order):
            name=f'related_r{repeat:02d}_{arm}';memory=arm!='disabled'
            c=dict(base,experiment_name=name,task_ids=TASKS,task_range=None,
                random_seed=seed,memory_retrieval_seed=seed,gpu_id=repeat-1,
                output_root=str(batch/'experiments'),response_cache_dir=str(batch/'response_cache'/name),
                memory_mode='continual' if memory else 'off',
                memory_dir=str(batch/'experiments'/name/'memory') if memory else None,
                memory_retrieval_policy='random' if arm=='random_history' else 'normal',
                memory_distillation_protocol='mechanism-facts-v1' if memory else 'off',
                memory_semantic_selection_protocol='semantic-applicability-v3' if arm=='normal' else 'off',
                memory_hypothesis_delivery=True,memory_namespace_id=None,memory_snapshot_dir=None,
                memory_snapshot_label=None,resume_prefix_dir=None,starting_kernel_root=None,
                campaign_stop_file=str(batch/'stop_after_task.json'),optimize=True)
            c['transport_error_hold_file']=str(batch/'transport_hold.json')
            path=batch/'configs'/f'{name}.json';path.write_text(json.dumps(c,indent=2)+'\n')
            cfg=RunnerConfig.from_json(path);cfg.validate()
            if (not cfg.fair_comparison or cfg.evaluation_protocol!='semantic-v3' or
                cfg.invocation_protocol!='explicit-state-v1' or cfg.memory_protocol!='quality-v5' or
                cfg.llm_policy!='phase-v2' or cfg.optimization_rounds!=3 or cfg.candidate_count!=4 or cfg.search_budget!=5):
                raise ValueError('Unqualified common budget/protocol')
            runs.append(dict(name=name,arm=arm,repeat=repeat,stage='holdout',position=position,
                gpu_id=repeat-1,config=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),protocols=effective(cfg)))
    plan={'version':'related-transfer-loop-structure-v1','runs':runs,'tasks':TASKS,
        'holdout_primary':[16,59],'holdout_contrasts':['normal/disabled','normal/random_history'],
        'source_target_chains':[[1,16],[54,59]],'seeds':SEEDS,'planned_outcomes':36,
        'observed_token_stop':10000000,'estimated_tokens':[7000000,10000000],
        'transport_error_policy':'first-server-error-hold-v1',
        'estimated_cost_scope':'Extrapolated observed usage, not billing; in-flight tasks can overshoot observed boundary stop.',
        'full_run_allowed':False,'launch_allowed':False,'old_outcomes_reused':False,'imported_memory':False,
        'release_gate':{'all_planned_primary_valid':True,'all_protocol_audits_pass':True,
            'per_repeat_primary_geomean_min_vs_each_control':1.02,
            'each_family_median_min_vs_each_control':1.02,
            'normal_success_not_below_controls':True,
            'each_family_related_exposure_min_repeats':2,'actual_mechanism_review_required':True,
            'automatic_full_release':False},
        'scope':'Two prospectively fixed task-family transfers, independent empty own trajectories. Historically all L1 tasks exposed; not globally unseen or population proof.',
        'next':'Freeze sources/configs/problems, audit exact prompts/budget/transport policy and implement study driver. No model calls authorized automatically by this preparer.'}
    (batch/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');return plan


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--template',type=Path,required=True);a=p.parse_args()
    plan=prepare(a.batch,a.template);print(json.dumps({'prepared_runs':len(plan['runs']),'outcomes':36,'launched':False}))
