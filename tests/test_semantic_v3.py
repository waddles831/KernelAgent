import json
from pathlib import Path
import pytest
import torch
from kernelbench_runner import semantic_v3 as v3
from kernelbench_runner import semantic_contract as v2


class Scan(torch.nn.Module):
    def __init__(self):super().__init__();self.dim=1
    def forward(self,x):return torch.cumprod(x,dim=self.dim)


def test_scan_coverage_is_operator_based_and_fixed_shape():
    cases=v3.cases_for('def forward(x): return torch.cumprod(x, dim=1)',Scan(),5)
    assert cases==['factory','finite_cumprod_ones','finite_cumprod_underflow','finite_cumprod_near_one','factory']
    x=torch.empty(2,512);shape=x.shape;stride=x.stride()
    v3.transform_inputs([x],'finite_cumprod_underflow')
    assert x.shape==shape and x.stride()==stride and x.dtype==torch.float32
    assert (x[:,:128]==.25).all() and (x[:,128:256]==4).all() and (x[:,256:]==1).all()
    assert 'finite_cumprod' not in str(v3.cases_for('def f(): return F.kl_div(x,y)',Scan(),5))


def test_zero_tail_attack_passes_old_factory_and_fails_unit_probe():
    model=Scan()
    def attack(x):
        y=torch.zeros_like(x);y[:,:128]=torch.cumprod(x[:,:128],1);return y
    factory=lambda:[torch.rand(2,512)]
    assert v2.validate_case(model,attack,factory,device='cpu',seed=42)['passed']
    result=v3.validate_case(model,attack,factory,device='cpu',seed=42,case='finite_cumprod_ones')
    assert not result['passed'] and result['contract']=='semantic-v3'
    assert result['implementation_sha256']==v3.IMPLEMENTATION_SHA256


def test_correct_scan_passes_and_v2_is_not_relabelled():
    model=Scan();factory=lambda:[torch.rand(2,512)]
    for case in v3.cases_for('torch.cumprod(x,dim=1)',model,5):
        assert v3.validate_case(model,model,factory,device='cpu',seed=42,case=case)['passed']
    assert v2.VERSION=='semantic-v2' and v2.IMPLEMENTATION_SHA256!=v3.IMPLEMENTATION_SHA256


def test_signed_state_is_restored_and_probability_domain_untouched():
    model=torch.nn.Linear(2,2).eval();original={k:v.clone() for k,v in model.state_dict().items()}
    result=v3.validate_case(model,model,lambda:[torch.rand(2,2)],device='cpu',seed=42,case='finite_signed_state')
    assert result['passed'] and all(torch.equal(original[k],v) for k,v in model.state_dict().items())
    cases=v3.cases_for('F.kl_div(torch.log(x), y)',torch.nn.Identity(),5)
    assert cases==['factory']*5


def test_probability_factory_does_not_trigger_signed_input_probe():
    source = """
class Model:
    def forward(self, predictions, targets):
        return F.kl_div(torch.log(predictions), targets)

def get_inputs():
    return [torch.rand(4, 16).softmax(-1), torch.rand(4, 16).softmax(-1)]
"""
    assert 'softmax' not in v3.operators(source)
    assert v3.cases_for(source, torch.nn.Identity(), 5) == ['factory'] * 5
    assert v3.cases_for(
        'def forward(x): return torch.softmax(x, dim=-1)', torch.nn.Identity(), 5
    )[1] == 'finite_signed_input'


def test_shared_test_uses_v3_and_rejects_too_few_trials():
    from kernelbench_runner.project_test import build_kernelagent_test_source
    from kernelbench_runner.config import RunnerConfig
    source=build_kernelagent_test_source('class Model: pass',evaluation_protocol='semantic-v3',num_correct_trials=5,invocation_protocol='explicit-state-v1')
    assert 'from kernelbench_runner.semantic_v3 import validate_case,cases_for' in source
    assert 'mixed-scale factors' in source
    compile(source,'test.py','exec')
    with pytest.raises(ValueError):RunnerConfig(evaluation_protocol='semantic-v3',num_correct_trials=3).validate()


def test_memory_does_not_qualify_v2_as_v3():
    from scripts.audit_memory_quality_run import semantic_evidence_issues
    record={'kind':'task_result','record_id':'x','correctness_status':'project_passed','verification_contract':'semantic-v2','verification_passed':True}
    assert 'unqualified_semantic_evidence' in semantic_evidence_issues({'evaluation_protocol':'semantic-v3'},[record],[],[],[])


def test_matrix_signs_preserve_structural_factory_constraints():
    x=torch.triu(torch.ones(4,4));v3.transform_inputs([x],'finite_signed_matrix')
    assert torch.equal(x.tril(-1),torch.zeros_like(x)) and (x<0).any()
    x=torch.ones(4,4);v3.transform_inputs([x],'finite_signed_matrix')
    assert torch.equal(x,x.T)


def test_v3_completion_checks_case_provenance_and_new_fingerprint(tmp_path):
    from tests.test_evaluation_completion import fixture
    from kernelbench_runner.completion import completed_evaluation
    result,config,problem,candidate=fixture(tmp_path)
    config.evaluation_protocol='semantic-v3';meta=result['metadata'];meta['evaluation_protocol']='semantic-v3'
    cases=v3.cases_for('torch.cumprod(x,dim=1)',Scan(),5)
    meta['semantic_validation'].update(contract='semantic-v3',cases=cases)
    for t,case in zip(meta['correctness_trials']['results'],cases):t.update(contract='semantic-v3',case=case,implementation_sha256=v3.IMPLEMENTATION_SHA256)
    assert completed_evaluation(result,config,problem,candidate)
    meta['correctness_trials']['results'][1]['implementation_sha256']=v2.IMPLEMENTATION_SHA256
    assert not completed_evaluation(result,config,problem,candidate)


def test_v3_configuration_reaches_children(monkeypatch):
    from kernelbench_runner.config import RunnerConfig
    from kernelbench_runner.runner import _prepare_environment
    monkeypatch.setenv('OPENAI_API_KEY','unit-test-placeholder')
    config=RunnerConfig(evaluation_protocol='semantic-v3',num_correct_trials=5)
    config.validate()
    assert _prepare_environment(config)['KERNELAGENT_EVALUATION_PROTOCOL']=='semantic-v3'


def test_optimizer_accepts_v3_primary_test_and_rejects_stale_v2(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from kernelbench_runner.project_test import build_kernelagent_test_source
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationOrchestrator
    monkeypatch.setenv('KERNELAGENT_EVALUATION_PROTOCOL','semantic-v3')
    monkeypatch.setenv('KERNELAGENT_INVOCATION_PROTOCOL','explicit-state-v1')
    dummy=SimpleNamespace(logger=Mock())
    dummy.logger.info.side_effect=RuntimeError('after_verification_gate')
    new=build_kernelagent_test_source('class Model: pass',evaluation_protocol='semantic-v3',num_correct_trials=5,invocation_protocol='explicit-state-v1')
    with pytest.raises(RuntimeError,match='after_verification_gate'):
        OptimizationOrchestrator.optimize_kernel(dummy,'',tmp_path,[new])
    old=build_kernelagent_test_source('class Model: pass',evaluation_protocol='semantic-v2',num_correct_trials=5,invocation_protocol='explicit-state-v1')
    with pytest.raises(RuntimeError,match='versioned primary'):
        OptimizationOrchestrator.optimize_kernel(dummy,'',tmp_path,[old])


def test_protocol_bundle_separates_axes_and_versions_without_credentials():
    from kernelbench_runner.config import RunnerConfig
    from utils.protocol_contract import effective
    old=effective(RunnerConfig(evaluation_protocol='semantic-v2',memory_protocol='quality-v5'))
    new=effective(RunnerConfig(evaluation_protocol='semantic-v3',memory_protocol='quality-v5'))
    assert old['memory_protocol']==new['memory_protocol']=='quality-v5'
    assert old['semantic_implementation_sha256']==v2.IMPLEMENTATION_SHA256
    assert new['semantic_implementation_sha256']==v3.IMPLEMENTATION_SHA256
    assert old['bundle_sha256']!=new['bundle_sha256']
    assert 'api_key' not in json.dumps(new)
