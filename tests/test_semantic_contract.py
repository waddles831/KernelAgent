import torch
from kernelbench_runner.semantic_contract import validate_case,cases_for,unchanged


class HSig(torch.nn.Module):
    def forward(self,x):return torch.nn.functional.hardsigmoid(x)


def test_output_match_cannot_hide_input_mutation():
    def bad(x):return x.copy_(torch.nn.functional.hardsigmoid(x))
    r=validate_case(HSig(),bad,lambda:[torch.rand(8)],device='cpu',seed=42)
    assert not r['passed'] and 'input_mutated' in r['error'] and 'alias_mismatch' in r['error']


def test_return_input_is_rejected_but_matching_reference_view_is_allowed():
    class HT(torch.nn.Module):
        def forward(self,x):return torch.nn.functional.hardtanh(x)
    r=validate_case(HT(),lambda x:x,lambda:[torch.rand(8)],device='cpu',seed=42)
    assert not r['passed'] and 'alias_mismatch' in r['error']
    class Identity(torch.nn.Module):
        def forward(self,x):return x.view_as(x)
    assert validate_case(Identity(),lambda x:x.view_as(x),lambda:[torch.rand(8)],device='cpu',seed=42)['passed']


def test_same_shape_signed_probe_catches_identity_clone_on_relu():
    class Relu(torch.nn.Module):
        def forward(self,x):return x.relu()
    make=lambda:[torch.rand(8)]
    assert validate_case(Relu(),lambda x:x.clone(),make,device='cpu',seed=1)['passed']
    r=validate_case(Relu(),lambda x:x.clone(),make,device='cpu',seed=1,case='signed_activation')
    assert not r['passed'] and 'numerical' in r['error']
    assert validate_case(Relu(),lambda x:x.relu(),make,device='cpu',seed=1,case='signed_activation')['passed']


def test_bn_default_tolerance_does_not_validate_unconditional_identity():
    m=torch.nn.BatchNorm2d(2).eval();make=lambda:[torch.rand(2,2,4,4)]
    assert validate_case(m,lambda x:x.clone(),make,device='cpu',seed=1)['passed']
    assert not validate_case(m,lambda x:x.clone(),make,device='cpu',seed=1,case='nontrivial_model_state')['passed']
    def correct(x):return torch.nn.functional.batch_norm(x,m.running_mean,m.running_var,m.weight,m.bias,False,0.,m.eps)
    assert validate_case(m,correct,make,device='cpu',seed=1,case='nontrivial_model_state')['passed']
    assert torch.all(m.weight==1) and torch.all(m.running_mean==0)


def test_dtype_state_mutation_none_and_bitwise_nan_are_checked():
    m=HSig();make=lambda:[torch.rand(8)]
    assert not validate_case(m,lambda x:torch.nn.functional.hardsigmoid(x).half(),make,device='cpu',seed=1)['passed']
    assert not validate_case(m,lambda x:None,make,device='cpu',seed=1)['passed']
    bn=torch.nn.BatchNorm2d(2).eval()
    def mutate(x):
        bn.running_mean.add_(1)
        return x.clone()
    assert 'model_state_mutated' in validate_case(bn,mutate,lambda:[torch.rand(2,2,4,4)],device='cpu',seed=1)['error']
    x=torch.tensor([float('nan'),-0.])
    assert unchanged([x.clone()],[x])
    y=x.clone();y[1]=0.
    assert not unchanged([x],[y])


def test_coverage_is_explicit_and_preserves_legacy_factory_for_other_domains():
    assert cases_for('return torch.relu(x)',HSig(),5)==['factory','signed_activation','factory','factory','factory']
    assert cases_for('return torch.log(x)',HSig(),5)==['factory']*5
    assert 'nontrivial_model_state' in cases_for('',torch.nn.BatchNorm2d(2),5)


def test_generated_and_optimization_tests_use_same_versioned_contract(monkeypatch):
    from kernelbench_runner.project_test import build_kernelagent_test_source
    from kernelbench_runner.optimize_one import build_test_source
    monkeypatch.setenv('KERNELAGENT_EVALUATION_PROTOCOL','semantic-v2')
    monkeypatch.setenv('KERNELAGENT_NUM_CORRECT_TRIALS','5')
    source=build_kernelagent_test_source('class Model: pass')
    compile(source,'semantic_test.py','exec')
    assert 'validate_case' in source and 'model,5)' in source
    assert build_test_source('class Model: pass')==source
    legacy=build_kernelagent_test_source('class Model: pass',evaluation_protocol='legacy')
    assert 'validate_case' not in legacy


def test_explicit_hold_blocks_automatic_launchers(tmp_path):
    import json,pytest
    from scripts.experiment_hold import assert_launch_allowed
    assert_launch_allowed(tmp_path)
    (tmp_path/'runs').mkdir();(tmp_path/'runs/experiment_hold_eval_v2.json').write_text(json.dumps({'automatic_restart_allowed':False}))
    with pytest.raises(RuntimeError,match='explicitly held'):assert_launch_allowed(tmp_path)


def test_chunked_comparison_covers_tail_and_matches_allclose():
    from kernelbench_runner.semantic_contract import compare
    a=torch.zeros((1<<20)+3);b=a.clone()
    assert compare(a,b)[0]
    b[-1]=.01
    assert not compare(a,b)[0]


def test_strict_memory_rejects_unverified_old_records_and_keeps_failed_counterexamples(tmp_path):
    from kernel_memory.store import MemoryStore
    from kernel_memory.quality import code_evidence,consolidate
    from kernel_memory.semantics import enrich_attempt
    from kernel_memory.retrieval import retrieve_measured
    from tests.memory_helpers import make_attempt,compat,task_features
    store=MemoryStore(tmp_path)
    examples=[]
    for tid,verified in ((1,False),(2,True)):
        a=make_attempt(task_id=tid)
        a['memory_protocol']='quality-v4';a['task_features']['memory_protocol']='quality-v4'
        a['code_evidence']=code_evidence('def kernel_function(x): return x+1')
        enrich_attempt(a,'def kernel_function(x): return x+1','def kernel_function(x): return x+2')
        if verified:a.update(verification_contract='semantic-v2',verification_passed=True,verification_test_sha256='a'*64)
        examples.append(a)
    failed=make_attempt(task_id=3,passed=False,local_speedup=None)
    failed.update(memory_protocol='quality-v4',verification_contract='semantic-v2',error_summary='input_mutated',code_evidence=code_evidence('def kernel_function(x): return x'))
    enrich_attempt(failed,'def kernel_function(x): return x+1','def kernel_function(x): return x');examples.append(failed)
    store.append_attempts(examples)
    features=task_features();features.update(memory_protocol='quality-v4',verification_contract='semantic-v2')
    items,stats=retrieve_measured(store,compatibility=compat(),task_features=features,bottleneck_category='unknown',current_task_id=4,max_items=3,phase='generation')
    assert {x['source_task_ids'][0] for x in items}=={2,3}
    assert stats['excluded_verification_contract']==1
    assert any(x['is_failure'] for x in items)


def test_output_cannot_alias_reference_state_unless_reference_does():
    class State(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.ones(3))
        def forward(self,x):return self.weight.clone()
    model=State()
    result=validate_case(model,lambda x:model.weight,lambda:[torch.ones(3)],device='cpu',seed=42)
    assert not result['passed'] and 'output_state_alias_mismatch' in result['error']


def test_strict_configuration_cannot_disable_primary_gate_or_enable_tf32():
    import pytest
    from kernelbench_runner.config import RunnerConfig
    for kwargs in ({'generation_project_contract':False},{'correctness_allow_tf32':True},{'num_correct_trials':2}):
        with pytest.raises(ValueError):RunnerConfig(evaluation_protocol='semantic-v2',**kwargs).validate()


def test_optimizer_rejects_old_test_before_any_profile_or_api_call(monkeypatch,tmp_path):
    import pytest
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationOrchestrator
    monkeypatch.setenv('KERNELAGENT_EVALUATION_PROTOCOL','semantic-v2')
    worker=OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    with pytest.raises(RuntimeError,match='versioned primary'):
        worker.optimize_kernel('def kernel_function(x): return x',tmp_path/'problem.py',["print('PASS')"])
