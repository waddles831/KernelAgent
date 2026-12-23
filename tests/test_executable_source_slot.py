import copy,hashlib,logging
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from kernel_memory.executable_candidate import scheduled_worker_kwargs,choose_source
from kernel_memory.local_feedback import feedback_for
from kernel_memory.store import MemoryConfig
from kernelbench_runner.config import RunnerConfig
from utils.protocol_contract import prefix_identity
from tests.test_semantic_complete_sources import owned_store,SOURCE
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationOrchestrator


def test_scheduler_only_reserves_first_existing_worker_slot_and_no_mutation():
    kwargs={'memory_config':{'source_candidate_protocol':'source-slot-v1'}};old=copy.deepcopy(kwargs)
    for round in (1,2,3):
        for index in (0,1):
            actual=scheduled_worker_kwargs(kwargs,round,index)['memory_config']
            assert actual['source_candidate_slot_allowed']==(round==1 and index==0)
    assert kwargs==old
    disabled={'memory_config':None};assert scheduled_worker_kwargs(disabled,1,0) is disabled


def bridge(tmp_path):
    store,item,record,path=owned_store(tmp_path)
    record.update(invocation_protocol='explicit-state-v1',compatibility={'compatibility_key':'k'},task_features={'op_hints':['conv']})
    config=MemoryConfig(protocol='quality-v5',mode='continual',namespace_id='own',extra={
        'source_candidate_protocol':'source-slot-v1','source_candidate_slot_allowed':True,
        'source_candidate_global_round':1,'source_candidate_worker_index':0})
    b=SimpleNamespace(store=store,config=config,enabled=True,phase='optimization',task_id=2,
        task_features={'op_hints':['conv']},compatibility={'compatibility_key':'k'})
    return b,record


def test_own_earlier_source_selection_and_mismatch_do_not_read_foreign_code(tmp_path):
    b,r=bridge(tmp_path);candidate=choose_source(b)
    assert candidate['source']==SOURCE and candidate['execution']['source_task_id']==1
    assert not candidate['execution']['model_generated']
    for key,value in [('task_id',2),('memory_namespace_id','other'),('compatibility',{'compatibility_key':'other'}),('task_features',{'op_hints':['matmul']})]:
        original=r[key];r[key]=value;assert choose_source(b) is None;r[key]=original
    b.config.extra['source_candidate_slot_allowed']=False;assert choose_source(b) is None


def orchestrator(tmp_path,candidate,passed=True,latency=5.):
    o=OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    o.logger=logging.getLogger('source-slot');o.artifact_dir=tmp_path/'artifacts';o.artifact_dir.mkdir()
    o.output_dir=tmp_path/'output';o.output_dir.mkdir();o.attempt_history=deque();o.reflexions=[];o.collect_full_trajectory=True
    o.roofline_analyzer=SimpleNamespace(reset_history=Mock())
    o.memory_bridge=SimpleNamespace(config=SimpleNamespace(extra={'source_candidate_protocol':'source-slot-v1'}),
        executable_source_candidate=Mock(return_value=candidate),summary=Mock(return_value={}))
    o.profiler=SimpleNamespace(profile_kernel=Mock(return_value=None))
    o._benchmark_baseline=Mock(return_value=(10.,{'time_ms':10.},20.,0.))
    o.verification_worker=SimpleNamespace(verify_with_refinement=Mock(return_value=(passed,candidate['source'],'semantic failure' if not passed else '')))
    o.benchmarker=SimpleNamespace(benchmark_kernel=Mock(return_value={'time_ms':latency}))
    o._profile_and_analyze=Mock(side_effect=AssertionError('Source slot cannot call diagnosis/model'))
    o._generate_optimized_kernel=Mock(side_effect=AssertionError('Source slot cannot generate model code'))
    o._generate_reflexion=Mock(side_effect=AssertionError('Source slot cannot call reflection model'))
    return o


@pytest.mark.parametrize('passed,latency,expected,outcome',[
    (True,5.,SOURCE,'accepted'),(True,20.,'parent','rejected_no_runtime_gain'),
    (False,5.,'parent','target_verification_failed'),(True,float('nan'),'parent','target_timing_failed')])
def test_real_optimizer_loop_consumes_one_slot_no_retry_and_preserves_incumbent(tmp_path,monkeypatch,passed,latency,expected,outcome):
    monkeypatch.setenv('KERNELAGENT_EVALUATION_PROTOCOL','semantic-v3');monkeypatch.setenv('KERNELAGENT_INVOCATION_PROTOCOL','explicit-state-v1')
    b,r=bridge(tmp_path);candidate=choose_source(b);o=orchestrator(tmp_path,candidate,passed,latency)
    problem=tmp_path/'problem.py';problem.write_text('class Model: pass\n')
    test=['from kernelbench_runner.semantic_v3 import validate_case,cases_for\n# CALLING CONTRACT explicit-state-v1']
    success,source,metrics=o.optimize_kernel('parent',problem,test,known_kernel_time=10.,max_opt_rounds=1)
    assert source==expected and metrics['rounds']==1 and len(metrics['attempts'])==1
    a=metrics['attempts'][0];assert a['source_execution']['outcome']==outcome
    assert a['candidate_source']==SOURCE and a['memory_decision'] is None
    assert a['candidate_origin']=='qualified_memory_source'
    o.verification_worker.verify_with_refinement.assert_called_once()
    assert o.verification_worker.verify_with_refinement.call_args.kwargs['max_refine_attempts']==0
    assert o.benchmarker.benchmark_kernel.call_count==int(passed)
    o._profile_and_analyze.assert_not_called();o._generate_optimized_kernel.assert_not_called();o._generate_reflexion.assert_not_called()
    feedback=feedback_for([a],task_id=2,namespace_id='own')
    assert feedback['records'][0]['executed_source_ids']==['t1']
    assert 'delivered_source_ids' not in feedback['records'][0]
    assert success==passed


def test_candidate_protocol_changes_identity_and_rejects_invalid_mode():
    c=RunnerConfig(optimize=True,fair_comparison=True,response_cache_dir='/tmp/source-slot-test-cache',memory_mode='continual',memory_protocol='quality-v5',
        evaluation_protocol='semantic-v3',invocation_protocol='explicit-state-v1',llm_policy='phase-v2')
    original=prefix_identity(c);c.memory_source_candidate_protocol='source-slot-v1';c.validate()
    assert prefix_identity(c)!=original
    c.optimize=False
    with pytest.raises(ValueError,match='Source slot requires'):c.validate()


@pytest.mark.parametrize('latency,expected_parent',[(5.,SOURCE),(20.,'parent')])
def test_next_round_resumes_normal_path_with_measured_incumbent(tmp_path,monkeypatch,latency,expected_parent):
    monkeypatch.delenv('KERNELAGENT_EVALUATION_PROTOCOL',raising=False);monkeypatch.delenv('KERNELAGENT_INVOCATION_PROTOCOL',raising=False)
    b,r=bridge(tmp_path);o=orchestrator(tmp_path,choose_source(b),True,latency)
    o._profile_and_analyze=Mock(side_effect=RuntimeError('normal round reached'))
    problem=tmp_path/'problem.py';problem.write_text('class Model: pass')
    with pytest.raises(RuntimeError,match='normal round reached'):
        o.optimize_kernel('parent',problem,['test'],known_kernel_time=10.,max_opt_rounds=3)
    assert o.memory_bridge.executable_source_candidate.call_count==1
    assert len(o._invocation_attempts)==1
    assert o._profile_and_analyze.call_args.args[0]==expected_parent


def test_source_origin_survives_collector_and_quality_export(tmp_path,monkeypatch):
    from kernel_memory.collector import attempt_records_from_optimization_evidence
    from kernel_memory.quality import enrich_records
    monkeypatch.setenv('KERNELAGENT_EVALUATION_PROTOCOL','semantic-v3');monkeypatch.setenv('KERNELAGENT_INVOCATION_PROTOCOL','explicit-state-v1')
    b,r=bridge(tmp_path);o=orchestrator(tmp_path,choose_source(b),True,20.)
    problem=tmp_path/'problem.py';problem.write_text('class Model: pass')
    _,_,metrics=o.optimize_kernel('parent',problem,['from kernelbench_runner.semantic_v3 import validate_case,cases_for\n# CALLING CONTRACT explicit-state-v1'],max_opt_rounds=1)
    evidence=[{'round_num':1,'worker_id':0,'parent_id':'initial','kernel_code':'parent','success':True,'attempts':metrics['attempts']}]
    features={'memory_protocol':'quality-v5'}
    records=attempt_records_from_optimization_evidence(evidence,run_id='run',task_id=2,task_name='target',task_features=features,compatibility={},memory_version='v')
    task={'task_features':features,'correctness_status':'unknown'}
    enrich_records(task,records,{},evidence)
    assert records[0]['source_execution']['outcome']=='rejected_no_runtime_gain'
    assert records[0]['candidate_origin']=='qualified_memory_source'
    assert records[0]['candidate_sha256']==hashlib.sha256(SOURCE.encode()).hexdigest()
    assert records[0]['memory_decision'] is None
    records[0]['memory_namespace_id']='own'
    from kernel_memory.fact_distillation import catalog
    assert any(f['path']=='/source_execution/outcome' for f in catalog(records))
    records[0]['source_execution']=dict(records[0]['source_execution'],source_task_id=2)
    with pytest.raises(ValueError,match='provenance mismatch'):catalog(records)
