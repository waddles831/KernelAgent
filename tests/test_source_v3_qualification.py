import hashlib
import json
from pathlib import Path
import pytest
from kernel_memory.experience_v5 import promotion,qualified_source_hashes
from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def make_qualification(root,name,source):
    d=root/name;d.mkdir();raw=d/'kernel_function.py';raw.write_text(source)
    adapter=d/'ModelNew.py';adapter.write_text(source+'\n# adapter')
    evaluation=d/'evaluation.json';evaluation.write_text(json.dumps({'correct':True,'metadata':{'correctness_only':True,'candidate_sha256':sha(adapter),'problem_sha256':'problem','evaluation_protocol':'semantic-v3','correctness_trials':{'results':[{'passed':True,'implementation_sha256':IMPLEMENTATION_SHA256} for _ in range(5)]}}}))
    q=d/'qualification.json';q.write_text(json.dumps({'resolved':True,'all_passed':True,'evaluation_protocol':'semantic-v3','implementation_sha256':IMPLEMENTATION_SHA256,'problem_sha256':'problem','source_sha256':sha(raw),'evaluation':str(evaluation),'evaluation_sha256':sha(evaluation)}))
    return {'artifact':str(q),'sha256':sha(q)},sha(raw)

def test_old_timing_cannot_promote_v3_without_exact_pair_qualification(tmp_path):
    parent,ph=make_qualification(tmp_path,'parent','parent source');candidate,ch=make_qualification(tmp_path,'candidate','candidate source')
    exp={'verification_contract':'semantic-v3','qualification_problem_sha256':'problem','parent_sha256':ph,'candidate_sha256':ch,'condition_sha256':'condition'}
    repeats=[]
    for i in range(3):
        p=tmp_path/f'session{i}.json';p.write_text(json.dumps({'condition_sha256':'condition','parent_sha256':ph,'candidate_sha256':ch,'precision':'fp32_ieee_v2','semantic_passed':True,'session_id':str(i),'paired_alternating':True,'parent_samples_ms':[10,10,10],'candidate_samples_ms':[5,5,5]}));repeats.append({'artifact':str(p),'sha256':sha(p)})
    assert not promotion(exp,repeats)['reliable_gain_established']
    assert not promotion(exp,repeats,[candidate])['reliable_gain_established']
    result=promotion(exp,repeats,[parent,candidate])
    assert result['reliable_gain_established'] and result['timing_contract_origin']=='semantic-v2_with_separate_v3_pair_qualification'
    assert not promotion(dict(exp,memory_namespace_id='new-private-run'),repeats,[parent,candidate])['reliable_gain_established']
    (tmp_path/'parent/kernel_function.py').write_text('changed')
    assert not promotion(exp,repeats,[parent,candidate])['reliable_gain_established']

def test_qualification_rejects_problem_or_evaluation_corruption(tmp_path):
    proof,_=make_qualification(tmp_path,'case','actual source')
    with pytest.raises(AssertionError):qualified_source_hashes([proof],'another problem')
    (tmp_path/'case/evaluation.json').write_text('{}')
    with pytest.raises(AssertionError):qualified_source_hashes([proof],'problem')

def test_v3_prepare_is_explicit_and_keeps_budgets_and_seeds(tmp_path):
    from dataclasses import asdict
    from kernelbench_runner.config import RunnerConfig
    from scripts.prepare_memory_v5_ablation import prepare
    template=tmp_path/'template.json';template.write_text(json.dumps(asdict(RunnerConfig(candidate_count=4,search_budget=5,fair_comparison=True))))
    plan=prepare(tmp_path/'new',template,evaluation_protocol='semantic-v3')
    assert plan['evaluation_protocol']=='semantic-v3' and not plan['full_run_allowed']
    for run in plan['runs']:
        cfg=json.loads(Path(run['config']).read_text());assert cfg['evaluation_protocol']=='semantic-v3' and cfg['candidate_count']==4 and cfg['search_budget']==5
    with pytest.raises(ValueError):prepare(tmp_path/'bad',template,evaluation_protocol='unknown')
