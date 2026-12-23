import copy,hashlib
import pytest
from scripts.audit_executable_source_slots import record_issues
CODE='def kernel_function(x): return x\n'
SHA=hashlib.sha256(CODE.encode()).hexdigest()


def evidence(outcome='accepted'):
    passed=outcome!='target_verification_failed';time=5 if outcome=='accepted' else 20 if outcome=='rejected_no_runtime_gain' else float('inf') if passed else 0
    e={'protocol':'source-slot-v1','model_generated':False,'memory_namespace_id':'own','source_task_id':1,'target_task_id':2,'source_record_id':'s1','source_sha256':SHA,'global_round':1,'worker_index':0,'outcome':outcome}
    raw={'candidate_source':CODE,'parent_source':'parent','source_execution':copy.deepcopy(e),'candidate_origin':'qualified_memory_source','verification_test_sha256':'test','time_before_ms':10,'time_after_ms':time,'passed_verification':passed,'is_improvement':outcome=='accepted','memory_decision':None,'failure_stage':'verification' if not passed else 'benchmark' if outcome=='target_timing_failed' else ''}
    record={'task_id':2,'memory_namespace_id':'own','source_execution':e,'candidate_origin':'qualified_memory_source','round_num':1,'worker_id':0,'candidate_sha256':SHA,'code_evidence':{'sha256':SHA},'memory_decision':None,'verification_contract':'semantic-v3','invocation_protocol':'explicit-state-v1','verification_test_sha256':'test','verification_passed':passed,'measurement':{'available':outcome in ('accepted','rejected_no_runtime_gain')}}
    source={'record_id':'s1','task_id':1,'memory_namespace_id':'own','verification_contract':'semantic-v3','verification_passed':True,'invocation_protocol':'explicit-state-v1','code_evidence':{'sha256':SHA}}
    return record,raw,CODE if outcome=='accepted' else 'parent',source


@pytest.mark.parametrize('outcome',['accepted','rejected_no_runtime_gain','target_verification_failed','target_timing_failed'])
def test_ordinary_source_outcomes_are_protocol_valid_not_model_reports(outcome):
    assert not record_issues(*evidence(outcome),'own',1,0)


@pytest.mark.parametrize('change',['foreign','future','late_round','wrong_worker','changed_code','false_model_report','wrong_return','bad_acceptance','raw_mismatch'])
def test_source_audit_rejects_scope_code_and_acceptance_corruption(change):
    r,a,returned,s=evidence()
    if change=='foreign':r['memory_namespace_id']='other'
    elif change=='future':s['task_id']=2
    elif change=='late_round':r['round_num']=2
    elif change=='wrong_worker':r['worker_id']=1
    elif change=='changed_code':a['candidate_source']='changed'
    elif change=='false_model_report':r['memory_decision']={'status':'reported'}
    elif change=='wrong_return':returned='wrong'
    elif change=='bad_acceptance':a['time_after_ms']=20
    elif change=='raw_mismatch':a['source_execution']={}
    assert record_issues(r,a,returned,s,'own',1,0)


def fixture_run(tmp_path):
    import json
    from kernel_memory.ownership import create_owner
    run=tmp_path/'arm';store=run/'memory';store.mkdir(parents=True);create_owner(store,'own','arm')
    r,a,returned,s=evidence();a.update(round_num=1,worker_id=0);s.update(task_features={'op_hints':['conv']},compatibility={'compatibility_key':'k'})
    source=run/'kernels/source.py';source.parent.mkdir();source.write_text(CODE);s['artifacts']={'kernel_function':str(source)}
    problem='class Model: pass\n';primary='primary target test\n';test_sha=hashlib.sha256(primary.encode()).hexdigest()
    r.update(provenance={'worker_local_round_num':1},phase='optimization',task_features={'source_sha256':hashlib.sha256(problem.encode()).hexdigest(),'op_hints':['conv']})
    r['verification_test_sha256']=a['verification_test_sha256']=test_sha
    target={'record_id':'t2','task_id':2,'memory_namespace_id':'own','task_features':r['task_features'],'compatibility':{'compatibility_key':'k'}}
    (store/'task_results.jsonl').write_text('\n'.join(json.dumps(x) for x in [s,target])+'\n')
    (store/'attempts.jsonl').write_text(json.dumps(r)+'\n')
    opt=run/'logs/002_target/optimization';workdir=opt/'workers/w0/r1';workdir.mkdir(parents=True)
    (workdir/'test_kernel.py').write_text(primary);(workdir/'problem.py').write_text(problem)
    (opt/'optimization_attempts.jsonl').write_text(json.dumps({'round_num':1,'worker_id':0,'kernel_code':returned,'attempts':[a]})+'\n')
    config={'output_root':str(tmp_path),'experiment_name':'arm','memory_dir':str(store),'memory_namespace_id':'own','memory_source_candidate_protocol':'source-slot-v1'}
    (run/'config.json').write_text(json.dumps(config));(run/'task_results.jsonl').write_text(json.dumps({'task_id':2,'metadata':{'optimization':{'total_rounds':3}}})+'\n')
    return config,run,workdir


def test_full_source_auditor_binds_raw_artifacts_and_expected_candidate(tmp_path):
    from scripts.audit_executable_source_slots import audit
    config,run,workdir=fixture_run(tmp_path);result=audit(config)
    assert result['passed'] and result['source_slots']==1 and result['expected_source_records']=={2:'s1'}
    artifacts=workdir/'artifacts';artifacts.mkdir();(artifacts/'round001_opt_prompt.txt').write_text('unexpected')
    assert 'model_proposal_artifact_in_source_slot' in audit(config)['issues']


def test_full_source_auditor_detects_missing_ingestion_instead_of_silent_skip(tmp_path):
    from scripts.audit_executable_source_slots import audit
    config,run,workdir=fixture_run(tmp_path);(run/'memory/attempts.jsonl').write_text('')
    issues=audit(config)['issues']
    assert 'source_execution_ingestion_count_mismatch' in issues
    assert 'expected_source_slot_not_executed' in issues
