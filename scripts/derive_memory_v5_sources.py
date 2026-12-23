"""Build separate v3-qualified views; raw v2 traces and scores stay immutable."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from scripts.supervise_semantic_validation import rows,read,write,utc
from scripts.run_memory_v5_ablation import bank_digest
from kernel_memory.store import MemoryStore
from kernel_memory.quality import consolidate
from kernel_memory.experience_v5 import make_experience,conditions,promotion


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derive(qualification,output):
    manifest=read(qualification/'manifest.json');completed=read(qualification/'qualification_complete.json')
    assert completed['complete'] and completed['manifest_sha256']==sha(qualification/'manifest.json')
    original=Path(manifest['source_campaign']);review=read(original/'source_content_review_input.json')
    output.mkdir(parents=True,exist_ok=False);jobs={j['id']:j for j in manifest['jobs']};imported=[]
    def proof(key):
        path=qualification/'cases'/key/'qualification.json';value=read(path)
        assert value['resolved'] and value['implementation_sha256']==completed['implementation_sha256']
        assert value['source_sha256']==jobs[key]['raw_sha256']
        return value,{'artifact':str(path),'sha256':sha(path)}
    for bank in manifest['banks']:
        repeat=bank['repeat'];src=Path(bank['source_bank']);dst=output/f'r{repeat:02d}'
        assert bank_digest(src)==review['bank_digests'][str(repeat)],'Original bank changed'
        store=MemoryStore(dst);attempts=copy.deepcopy(rows(src/'attempts.jsonl'));tasks=copy.deepcopy(rows(src/'task_results.jsonl'));qualification_refs={};outcomes=[]
        for a in attempts:
            if a.get('phase')!='optimization':continue
            mapping=bank['attempt_jobs'][a['record_id']];parent,pp=proof(mapping['parent']);candidate,cp=proof(mapping['candidate'])
            qualification_refs[a['experience']['experience_id']]=[pp,cp]
            old=a.get('verification_contract');a['verification_contract']='semantic-v3';a['verification_passed']=candidate['all_passed'];a['verification_test_sha256']=candidate['test_sha256']
            a['task_features']['verification_contract']='semantic-v3'
            a['qualification_parent_passed']=parent['all_passed']
            a['provenance']['semantic_v3_qualification']={'parent':pp,'candidate':cp,'original_bank':str(src),'original_contract':old,'original_selection_contract':'semantic-v2','independent_new_source_generation':False}
            a['measurement']['origin_contract']='semantic-v2';a['measurement']['interpretation']='Historical factory timing, with separate new v3 source qualification; not a new v3 experiment score'
            if not parent['all_passed']:a['strategy_eligible']=False
            if not candidate['all_passed']:
                a['correctness_status']='internal_failed';a['failure_category']='correctness_failed';a['error_summary']='semantic-v3 qualification failed: '+str([t.get('error') for t in candidate['trials'] if not t.get('passed')])[:600]
                a['historical_measurement']=copy.deepcopy(a['measurement']);a['measurement']['available']=False
            parent_source=Path(jobs[mapping['parent']]['raw']).read_text();a['experience']=make_experience(a,parent_source)
            outcomes.append({'record_id':a['record_id'],'task_id':a['task_id'],'parent_passed':parent['all_passed'],'candidate_passed':candidate['all_passed']})
        for t in tasks:
            key=bank['task_jobs'][t['record_id']];value,reference=proof(key);old=t.get('verification_contract')
            t['verification_contract']='semantic-v3';t['verification_passed']=value['all_passed'];t['verification_test_sha256']=value['test_sha256'];t['task_features']['verification_contract']='semantic-v3'
            t.setdefault('provenance',{})['semantic_v3_qualification']={'candidate':reference,'original_bank':str(src),'original_contract':old,'original_selection_contract':'semantic-v2','independent_new_source_generation':False}
            t.setdefault('measurement',{'available':t.get('verification_passed',False),'method':t.get('measurement_basis'),'note':'Historical task timing, not a new semantic-v3 experiment score'})['origin_contract']='semantic-v2'
            if not value['all_passed']:
                t['correctness_status']='project_failed';t['historical_measurement']=copy.deepcopy(t['measurement']);t['measurement']['available']=False;t['error_summary']='semantic-v3 qualification rejected saved final candidate'
            t['experience']={'version':'quality-v5','task_id':t['task_id'],'role':'implementation_case' if value['all_passed'] else 'counterexample','conditions':conditions(t['task_features'],None,''),'transformation':{'kind':'verified_implementation','observed':'Saved implementation; historical generation/selection and timing use semantic-v2; separate semantic-v3 correctness qualification'},'verification_contract':'semantic-v3','verification_status':'unconfirmed_case','reliable_gain_established':False,'candidate_sha256':value['source_sha256'],'boundaries':{'observed_only':True,'do_not_generalize':True},'qualification':reference}
        store.append_attempts(attempts);store.append_task_results(tasks);consolidate(store)
        new_registry=[]
        by_exp={a['experience']['experience_id']:a['experience'] for a in attempts if a.get('phase')=='optimization'}
        for old in rows(src/'experience_verifications.jsonl'):
            eid=old['experience_id'];entry=copy.deepcopy(old);entry['semantic_qualification']=qualification_refs[eid];entry['audit']=promotion(by_exp[eid],entry['repeat_evidence'],entry['semantic_qualification']);entry['provenance']={'original_timing_contract':'semantic-v2','new_qualification_contract':'semantic-v3','original_bank':str(src)};new_registry.append(entry)
        (dst/'experience_verifications.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in new_registry))
        bank_report={'repeat':repeat,'bank':str(dst),'bank_digest':bank_digest(dst),'original_bank':str(src),'original_bank_digest':bank_digest(src),'qualification_manifest':str(qualification/'manifest.json'),'qualification_manifest_sha256':sha(qualification/'manifest.json'),'optimization_checks':outcomes,'task_count':len(tasks),'task_passed':sum(t['verification_passed'] for t in tasks),'raw_trace_contract':'semantic-v2','retrieval_verification_contract':'semantic-v3','timing_not_relabelled':True,'repeat_qualification':new_registry}
        write(dst/'qualified_view_provenance.json',bank_report);imported.append(bank_report)
    result={'utc':utc(),'banks':imported,'qualification':str(qualification/'qualification_complete.json'),'qualification_sha256':sha(qualification/'qualification_complete.json'),'raw_source_review_input_sha256':sha(original/'source_content_review_input.json'),'source_campaign':str(original),'scope':'Frozen derived views, not new source generation runs. No old scores/prompt/adoption traces edited.','full_run_allowed':False}
    write(output/'source_import.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--qualification',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();derive(a.qualification.resolve(),a.output.resolve())
