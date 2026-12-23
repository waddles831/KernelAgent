import copy
import hashlib
from types import SimpleNamespace
from kernelbench_runner.completion import completed_evaluation
from kernelbench_runner.semantic_contract import IMPLEMENTATION_SHA256


def fixture(tmp_path):
    problem=tmp_path/'problem.py';problem.write_text('reference')
    candidate=tmp_path/'candidate.py';candidate.write_text('saved candidate')
    config=SimpleNamespace(evaluation_protocol='semantic-v2',invocation_protocol='explicit-state-v1',num_correct_trials=5,random_seed=42,evaluation_timeout_s=300,fair_comparison=True)
    result={'evaluation_complete':True,'compiled':True,'runtime_success':True,'correct':True,'oom':False,'elapsed_time_s':299,
      'baseline_latency_ms':3.,'candidate_latency_ms':1.5,'speedup':2.,'metadata':{
      'problem_sha256':hashlib.sha256(problem.read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest(),
      'evaluation_protocol':'semantic-v2','invocation_protocol':'explicit-state-v1','precision_policy':{'cudnn_allow_tf32':False,'matmul_allow_tf32':False},
      'semantic_validation':{'all_passed':True},'correctness_trials':{'results':[{'seed':42+17171*(i+1),'passed':True,'implementation_sha256':IMPLEMENTATION_SHA256} for i in range(5)]},
      'benchmark_sampling':{'repeats':3,'aggregation':'median','baseline_samples_ms':[2.,3.,4.],'candidate_samples_ms':[1.,1.5,2.]}}}
    return result,config,problem,candidate


def test_complete_payload_within_budget_survives_process_cleanup_timeout(tmp_path):
    args=fixture(tmp_path);assert completed_evaluation(*args)


def test_partial_stale_wrong_protocol_wrong_precision_and_out_of_budget_rejected(tmp_path):
    result,config,problem,candidate=fixture(tmp_path)
    bad=[]
    for field,value in [('evaluation_complete',False),('elapsed_time_s',301),('candidate_latency_ms',float('nan')),('correct',False)]:
        r=copy.deepcopy(result);r[field]=value;bad.append(r)
    r=copy.deepcopy(result);r['metadata']['candidate_sha256']='stale';bad.append(r)
    r=copy.deepcopy(result);r['metadata']['invocation_protocol']='legacy';bad.append(r)
    r=copy.deepcopy(result);r['metadata']['precision_policy']['matmul_allow_tf32']=True;bad.append(r)
    r=copy.deepcopy(result);r['metadata']['correctness_trials']['results'].pop();bad.append(r)
    r=copy.deepcopy(result);r['metadata']['benchmark_sampling']['baseline_samples_ms'].pop();bad.append(r)
    assert all(not completed_evaluation(r,config,problem,candidate) for r in bad)
