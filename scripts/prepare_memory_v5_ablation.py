"""Preregister independent, equal-budget retrieval ablations. No launch/review bypass."""
import argparse
import json
from pathlib import Path
from kernelbench_runner.config import RunnerConfig

DEV=[14,54,57,62,65,74]
TRANSFER=[6,12,34,47,66,84]
SEEDS=[42,1042,2042]
SOURCES=[1,17,33,50]
FIXED=[1,17,33,50,57,65]
POLICIES=['normal','disabled','random']


def prepare(batch,template,evaluation_protocol=None):
    template=json.loads(Path(template).read_text())
    if evaluation_protocol is None:
        evaluation_protocol=template.get('evaluation_protocol','semantic-v2')
        if evaluation_protocol=='legacy':evaluation_protocol='semantic-v2'
    if evaluation_protocol not in ('semantic-v2','semantic-v3'):raise ValueError('Unknown ablation evaluator')
    batch.mkdir(parents=True,exist_ok=False)
    runs=[]
    for repeat,seed in enumerate(SEEDS,1):
        for stage,ids in [('generation',sorted(set(SOURCES+DEV))),('fixed_optimization',FIXED),('transfer',sorted(set(SOURCES+TRANSFER)))]:
            for policy in POLICIES:
                name=f'{stage}_r{repeat:02d}_{policy}';cfg=dict(template)
                cfg.update(experiment_name=name,task_ids=ids,random_seed=seed,gpu_id=repeat-1,memory_protocol='quality-v5',
                    memory_retrieval_policy=policy,memory_retrieval_seed=seed,memory_prompt_budget_chars=6000,
                    output_root=str(batch/'experiments'),memory_dir=str(batch/'experiments'/name/'memory'),
                    memory_mode='continual',memory_snapshot_dir=None,memory_namespace_id=None,
                    response_cache_dir=str(batch/'response_cache'/name),resume_prefix_dir=None,starting_kernel_root=None,
                    optimize=stage=='fixed_optimization',optimization_rounds=3,
                    generation_timeout_s=5400,optimization_timeout_s=7200,agent_test_timeout_s=900,evaluation_timeout_s=1200,
                    llm_policy='phase-v2',invocation_protocol='explicit-state-v1',evaluation_protocol=evaluation_protocol)
                path=batch/'configs'/f'{name}.json';path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(cfg,indent=2)+'\n');RunnerConfig.from_json(path).validate()
                runs.append({'name':name,'stage':stage,'repeat':repeat,'seed':seed,'policy':policy,'config':str(path),
                    'requires':['owned_empty_memory_preflight'],
                    'launch_allowed':False,'note':'fixed_optimization requires a separately audited pinned-kernel manifest before launch' if stage=='fixed_optimization' else ''})
    protocol={'version':'memory-v5-online-isolated-v1','memory_scope':'per_run_empty','evaluation_protocol':evaluation_protocol,'runs':runs,'development_tasks':DEV,'transfer_tasks':TRANSFER,
        'transfer_caveat':'These L1 tasks have historical v4 results; held out from v5 tuning, not globally unseen benchmarks.',
        'source_tasks':SOURCES,'seeds':SEEDS,'candidate_count':template['candidate_count'],'search_budget':template['search_budget'],
        'no_old_memory_seeding':True,'all_response_cache_namespaces_independent':True,
        'target_memory_frozen':False,'shared_source_bank_import_allowed':False,'primary_comparison':'Online end-to-end generation normal vs disabled vs random; independent fresh runs and endogenous private histories',
        'warmup_tasks':SOURCES,'fixed_tasks':FIXED,'source_tasks_are_new_within_each_run':True,
        'fixed_candidate_scope':'Optimization mechanism only, not replacement for end-to-end generation evidence',
        'review_gates':['owned_memory_and_protocol_preflight','generation_content_and_adoption_review','development_ablation_review_before_transfer'],
        'stopping_rule':'No performance-based resampling; ordinary failures retained; only confirmed infrastructure recovery with original response cache and evidence',
        'full_run_allowed':False}
    (batch/'plan.json').write_text(json.dumps(protocol,indent=2)+'\n');return protocol


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--template',type=Path,required=True);p.add_argument('--evaluation-protocol',choices=['semantic-v2','semantic-v3']);a=p.parse_args();r=prepare(a.batch,a.template,a.evaluation_protocol);print(json.dumps({'configs':len(r['runs']),'evaluation_protocol':r['evaluation_protocol'],'full_run_allowed':False}))


if __name__=='__main__':main()
