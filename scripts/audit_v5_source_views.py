"""Audit frozen v3 views and actual rendered retrieval opportunities before targets."""
import argparse
import hashlib
import json
from pathlib import Path
from scripts.supervise_semantic_validation import read,rows,write,utc
from scripts.run_memory_v5_ablation import bank_digest
from scripts.prepare_memory_v5_ablation import DEV,TRANSFER
from scripts.audit_memory_quality_run import semantic_evidence_issues
from kernel_memory.features import extract_task_features
from kernel_memory.quality import enrich_features
from kernel_memory.runtime import probe
from kernel_memory.integration import MemoryBridge
from kernel_memory.experience_v5 import promotion

ROOT=Path(__file__).resolve().parents[1]

def audit(import_path,output):
    output.mkdir(parents=True,exist_ok=False);imported=read(import_path);issues=[];banks=[];queries=[]
    for b in imported['banks']:
        bank=Path(b['bank']);before=bank_digest(bank);assert before==b['bank_digest']
        tasks=rows(bank/'task_results.jsonl');attempts=rows(bank/'attempts.jsonl');summaries=rows(bank/'summaries.jsonl')
        issues+=semantic_evidence_issues({'evaluation_protocol':'semantic-v3','invocation_protocol':'explicit-state-v1'},tasks,attempts,summaries,[])
        experiences={a['experience']['experience_id']:a['experience'] for a in attempts if a.get('phase')=='optimization'}
        repeats=[]
        for entry in rows(bank/'experience_verifications.jsonl'):
            result=promotion(experiences[entry['experience_id']],entry['repeat_evidence'],entry['semantic_qualification'])
            repeats.append({'experience_id':entry['experience_id'],**result})
        for tid in DEV+TRANSFER:
            problem=next((ROOT.parent/'KernelBench/KernelBench/level1').glob(f'{tid}_*.py'))
            features=enrich_features(extract_task_features(problem),problem.read_text(),probe(problem),protocol='quality-v5')
            features.update(verification_contract='semantic-v3',invocation_protocol='explicit-state-v1')
            for policy in ['normal','disabled','random']:
                bridge=MemoryBridge({'protocol':'quality-v5','mode':'frozen','store_dir':str(output/'unused_writes'),'snapshot_dir':str(bank),'task_id':tid,'run_id':'offline_opportunity_audit','phase':'generation','task_features':dict(features),'compatibility':tasks[0]['compatibility'],'retrieval_policy':policy,'retrieval_seed':42+1000*(b['repeat']-1),'max_items':3,'prompt_budget_chars':6000,'include_failures':True},allow_historical_read=True)
                text=bridge.build_context(bottleneck_category='unknown',round_num=0)
                q=bridge.retrieval_records[-1];seen=set();negative=0
                if len(text)>6000:issues.append('budget_exceeded')
                if policy=='disabled' and (text or q['retrieved']):issues.append('disabled_not_empty')
                for item in q['retrieved']:
                    e=item['experience'];assert e['task_id']<tid
                    if item['verification_contract']!='semantic-v3':issues.append('mixed_verification_contract')
                    if policy=='normal' and not item['applicability']['eligible']:issues.append('normal_inapplicable')
                    if seen.intersection(item.get('evidence_ids',[])):issues.append('duplicate_underlying_evidence')
                    seen.update(item.get('evidence_ids',[]));negative+=e['role']=='counterexample'
                    if '[source_id='+item['source_id']+']' not in text:issues.append('not_rendered')
                    if e.get('reliable_gain_established') and e.get('repeat_validation',{}).get('reliable_gain_established') is not True:issues.append('unqualified_promotion')
                if negative>1:issues.append('negative_slots_exceeded')
                write(output/f'r{b["repeat"]:02d}_task{tid:03d}_{policy}.json',q)
                queries.append({'repeat':b['repeat'],'task':tid,'phase':'generation','policy':policy,'items':len(q['retrieved']),'source_tasks':[x['experience']['task_id'] for x in q['retrieved']],'prompt_chars':len(text),'prompt_sha256':hashlib.sha256(text.encode()).hexdigest(),'feature_ops':features['op_hints']})
        if bank_digest(bank)!=before:issues.append('source_bank_modified')
        banks.append({'repeat':b['repeat'],'digest':before,'tasks':len(tasks),'optimization_attempts':sum(a.get('phase')=='optimization' for a in attempts),'summaries':len(summaries),'repeat_validation':repeats})
    result={'passed':not issues,'issues':sorted(set(issues)),'utc':utc(),'banks':banks,'queries':queries,'scope':'Offline feature-only retrieval/prompt audit, not target generation, profile or performance evidence. Transfer outcomes not inspected.','full_run_allowed':False}
    write(output/'audit.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--import-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.import_manifest,a.output);print(json.dumps({'passed':r['passed'],'issues':r['issues']}))
