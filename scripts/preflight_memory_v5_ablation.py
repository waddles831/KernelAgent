"""Read-only historical state replay and strict prospective config fairness audit."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from kernel_memory.integration import MemoryBridge
from kernelbench_runner.config import RunnerConfig
from scripts.run_memory_v5_ablation import bank_digest
from triton_kernel_agent.prompt_manager import PromptManager
from utils.timeout_contract import effective


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    imported=read(root/'runs/memory_v5_sources_semantic_v3_qualified_views/source_import.json')
    jobs=read(root/'runs/memory_v5_sources_semantic_v3_qualification/manifest.json')['jobs']
    parents={(o['repeat'],o['record_id']):j for j in jobs for o in j['origins'] if o['role']=='parent'}
    pm=PromptManager();queries=[];issues=[]
    for b in imported['banks']:
        bank=Path(b['bank']);before=bank_digest(bank)
        records=[json.loads(l) for l in (bank/'attempts.jsonl').read_text().splitlines()]
        for r in records:
            if r.get('phase')!='optimization':continue
            j=parents[b['repeat'],r['record_id']];source=Path(j['raw']).read_text()
            assert sha(j['raw'])==j['raw_sha256']==r['before_state']['source_sha256']
            for policy in ['normal','disabled','random']:
                for control in ['actual','missing_profile','matched_positive']:
                    state=r['before_state'] if control!='missing_profile' else None
                    target_id=101 if control=='matched_positive' else r['task_id']
                    bridge=MemoryBridge({'mode':'frozen','protocol':'quality-v5','snapshot_dir':str(bank),
                        'store_dir':str(a.output/'unused'),'phase':'optimization','task_id':target_id,
                        'run_id':'offline_state_replay','task_features':copy.deepcopy(r['task_features']),
                        'compatibility':r['compatibility'],'retrieval_policy':policy,'retrieval_seed':42,
                        'max_items':3,'prompt_budget_chars':6000},allow_historical_read=True)
                    text=bridge.build_context(bottleneck_category=(state or {}).get('primary','unknown'),performance_state=state,candidate_source=source,round_num=r['round_num'])
                    q=bridge.retrieval_records[-1]
                    if len(text)>6000:issues.append('prompt_budget')
                    if policy=='disabled' or (policy=='normal' and state is None):
                        if text or q['retrieved']:issues.append('disabled_or_missing_profile_leak')
                    for item in q['retrieved']:
                        if item['experience']['task_id']>=target_id:issues.append('same_or_future_task')
                        if policy=='normal' and not item.get('state_match'):issues.append('missing_state_match')
                        if policy=='normal' and not item['applicability']['eligible']:issues.append('inapplicable_normal')
                    name=f"r{b['repeat']}_{r['record_id']}_{policy}_{control}"
                    prompt=pm.render_kernel_optimization_prompt(problem_description=Path(j['problem']).read_text(),
                        kernel_code=source,gpu_specs={},roofline={},category=(state or {}).get('primary','unknown'),
                        summary='Offline replay of recorded parent state',reasoning='Exact source and recorded state; no new GPU measurement',
                        root_cause={},recommended_fix={},current_best_ms=1.0,experience_context=text or None)
                    (a.output/(name+'.txt')).write_text(prompt)
                    (a.output/(name+'.json')).write_text(json.dumps(q,indent=2))
                    queries.append({'name':name,'policy':policy,'control':control,'items':len(q['retrieved']),
                        'parent_sha256':j['raw_sha256'],'state_id':(state or {}).get('state_id'),'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()})
        assert bank_digest(bank)==before==b['bank_digest']
    if not any(q['items'] for q in queries if q['policy']=='normal' and q['control']=='matched_positive'):issues.append('no_positive_state_control')
    plan=read(a.batch/'plan.json');configs=[]
    variable={'experiment_name','output_root','memory_dir','response_cache_dir','memory_retrieval_policy'}
    for stage in ['generation','fixed_optimization','transfer']:
        for repeat in [1,2,3]:
            entries=[r for r in plan['runs'] if r['stage']==stage and r['repeat']==repeat]
            normalized=[]
            for e in entries:
                cfg=RunnerConfig.from_json(Path(e['config']));cfg.validate();raw=read(e['config'])
                assert raw['task_ids']==sorted(set(raw['task_ids']))
                assert raw['resume_prefix_dir'] is None and raw['memory_snapshot_dir'] is None and raw['memory_namespace_id'] is None
                assert raw['memory_mode']=='continual' and raw['starting_kernel_root'] is None
                assert raw['candidate_count']==4 and raw['search_budget']==5 and raw['optimization_rounds']==3
                assert raw['evaluation_protocol']=='semantic-v3' and not cfg.correctness_allow_tf32
                normalized.append({k:v for k,v in raw.items() if k not in variable})
                configs.append({'path':e['config'],'sha256':sha(e['config']),'effective_timeouts':effective(cfg)})
            assert len(entries)==3 and normalized[0]==normalized[1]==normalized[2]
    assert len(configs)==27 and not plan['full_run_allowed']
    for field in ['memory_dir','response_cache_dir']:
        assert len({read(c['path'])[field] for c in configs})==27
    report={'passed':not issues,'issues':issues,'queries':queries,'configs':configs,
        'scope':'Offline recorded parent-state replay only; archived banks unchanged and never imported into runtime. Config audit covers all 27 fresh private online runs.'}
    (a.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':report['passed'],'state_queries':len(queries),'nonempty_queries':sum(q['items']>0 for q in queries),'configs':len(configs)}))


if __name__=='__main__':main()
