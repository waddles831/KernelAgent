"""Check evidence quality and non-leakage, rather than merely record counts."""
import hashlib
import json
from pathlib import Path

from kernel_memory.features import extract_task_features
from kernel_memory.quality import code_evidence, consolidate, enrich_features, enrich_records
from kernel_memory.retrieval import retrieve_measured, build_experience_context
from kernel_memory.runtime import describe, geometry, probe
from kernel_memory.store import MemoryStore
from tests.memory_helpers import make_attempt, compat

SOURCE = '''import torch
import triton
import triton.language as tl
@triton.jit
def add(X,Y,N:tl.constexpr):
    i=tl.program_id(0)*32+tl.arange(0,32)
    x=tl.load(X+i,i<N,other=0)
    tl.store(Y+i,x+1,i<N)
def kernel_function(x):
    y=torch.empty_like(x)
    add[(triton.cdiv(x.numel(),32),)](x,y,x.numel())
    return y
def self_test():
    return torch.nn.Linear(10,10)
'''


def features():
    return {'memory_protocol':'quality-v2','op_hints':['layernorm','reduction'],
            'runtime':{'status':'factory_observed','inputs':[{'kind':'tensor','shape':[2,4],'stride':[4,1],'dtype':'torch.float32'}]}}


def test_factory_probe_preserves_noncontiguous_inputs_without_real_allocation(tmp_path):
    import torch
    p=tmp_path/'problem.py';p.write_text('''import torch
class Model(torch.nn.Module):
 def forward(self,x): return x
 def __init__(self,dim): super().__init__(); self.dim=dim
def get_init_inputs(): return [3]
def get_inputs(): return [torch.randn(2,3).t()]
''')
    r=probe(p);expected=describe([torch.randn(2,3).t()])
    assert r['inputs']==expected
    assert r['inputs'][0]['stride']==[1,3]
    assert r['init_inputs']==[3]
    assert r['module_parameters']['']['dim']==3
    assert not r['inputs'][0]['contiguous']


def test_all_l1_families_have_hints():
    # Explicitly check families previously missing, independent of dataset paths.
    for source,expected in [('return torch.cumsum(x,0)','scan'),('return torch.norm(x)','norm'),
                            ('nn.ConvTranspose3d(2,3,3)','conv_transpose'),
                            ('return F.elu(x)','elu'),('nn.InstanceNorm2d(2)','instancenorm'),
                            ('return torch.nn.functional.scaled_dot_product_attention(q,k,v)','attention')]:
        f=enrich_features({'op_hints':[]},source,{'status':'unavailable'})
        assert expected in f['op_hints']


def test_code_excerpt_comes_from_computation_not_reference_harness():
    e=code_evidence(SOURCE)
    assert e['sha256']==hashlib.sha256(SOURCE.encode()).hexdigest()
    assert 'kernel_function' in e['excerpt'] and 'tl.load' in e['excerpt']
    assert 'self_test' not in e['excerpt'] and 'torch.nn.Linear' not in e['excerpt']
    assert 'load' in e['implementation_facts']['triton_primitives']


def test_retrieval_blocks_future_and_same_task_and_generic_generation(tmp_path):
    store=MemoryStore(tmp_path/'mem');attempts=[]
    for tid in (1,2,3):
        a=make_attempt(task_id=tid);a['task_features']=features();a['memory_protocol']='quality-v2';a['code_evidence']=code_evidence(SOURCE);attempts.append(a)
    gen=make_attempt(task_id=1,phase='generation');gen['task_features']=features();attempts.append(gen)
    store.append_attempts(attempts)
    items,stats=retrieve_measured(store,compatibility=compat(),task_features=features(),bottleneck_category='memory',current_task_id=2)
    assert len(items)==1 and items[0]['source_task_ids']==[1]
    assert stats['excluded_future_task']==1 and stats['excluded_same_task']==1
    context=build_experience_context(items,memory_version='v',frozen=False,compatibility=compat(),budget_chars=6000)
    assert 'actual code excerpt' in context and 'tl.load' in context
    assert 'source inputs' in context and 'shape' in context


def test_online_consolidation_preserves_regressions_and_replaces_derived_view(tmp_path):
    store=MemoryStore(tmp_path/'mem')
    a=make_attempt(task_id=1,local_speedup=.8);store.append_attempts([a]);consolidate(store)
    v=store.memory_version();summaries=store.read_summaries()
    assert len(summaries)==1 and summaries[0]['observed_effect']['regressions']==1
    assert summaries[0]['observed_effect']['mean_local_speedup']==.8
    consolidate(store)
    assert len(store.read_summaries())==1
    assert store.memory_version()==v
    assert store.read_attempts()==[a]
    assert store.read_summaries()[0]['support_ids']==[a['record_id']]


def test_exact_failed_candidate_code_and_diff_are_not_promoted(tmp_path):
    k=tmp_path/'kernel.py';k.write_text(SOURCE)
    a=make_attempt(task_id=1,passed=False,local_speedup=None)
    a['provenance']={'worker_local_round_num':1}
    task={'correctness_status':'project_failed'}
    raw=[{'round_num':1,'worker_id':0,'attempts':[{'round_num':1,'candidate_source':SOURCE,'parent_source':SOURCE.replace('x+1','x+2')}]}]
    task,attempts=enrich_records(task,[a],{'artifacts':{'kernel_function':str(k)}},raw)
    assert 'code_evidence' not in task
    assert attempts[0]['candidate_sha256']==hashlib.sha256(SOURCE.encode()).hexdigest()
    assert 'diff' in attempts[0]['code_evidence']
    assert not attempts[0]['measurement']['available']
    assert attempts[0]['correctness_status']=='internal_failed'


def test_v5_no_candidate_preserves_adoption_without_creating_experience():
    a=make_attempt(task_id=17,passed=False,local_speedup=None)
    a['task_features']={'memory_protocol':'quality-v5'}
    a['provenance']={'worker_local_round_num':3}
    task={'correctness_status':'project_failed','task_features':{'memory_protocol':'quality-v5'}}
    decision={'status':'not_generated','candidate_available':False}
    raw=[{'round_num':a['round_num'],'worker_id':a['worker_id'],
          'attempts':[{'round_num':2,'memory_decision':{'status':'wrong_round'}},
                      {'round_num':3,'candidate_source':None,'memory_decision':decision}]}]
    _, records=enrich_records(task,[a],{},raw)
    assert records[0]['memory_decision']==decision
    assert 'experience' not in records[0]
    assert 'code_evidence' not in records[0]
    assert records[0]['correctness_status']=='internal_failed'
    raw[0]['attempts'][1].pop('memory_decision')
    _, records=enrich_records(task,[a],{},raw)
    assert records[0]['memory_decision'] is None


def test_geometry_ignores_device_but_not_stride():
    a={'shape':[2,3],'stride':[3,1],'dtype':'torch.float32','device_type':'cpu'}
    b={**a,'device_type':'cuda'};assert geometry(a)==geometry(b)
    b['stride']=[1,2];assert geometry(a)!=geometry(b)


def test_summaries_do_not_merge_different_recommendations_with_same_tags(tmp_path):
    store=MemoryStore(tmp_path/'mem')
    store.append_attempts([make_attempt(task_id=1,action_summary='increase tile',local_speedup=1.1),
                           make_attempt(task_id=2,action_summary='decrease tile',local_speedup=.5)])
    consolidate(store)
    assert len(store.read_summaries())==2
    assert sorted(s['observed_effect']['mean_local_speedup'] for s in store.read_summaries())==[.5,1.1]


def test_depthwise_query_does_not_retrieve_dense_convolution_program(tmp_path):
    from kernel_memory.retrieval import _applicability_match
    q={'memory_protocol':'quality-v2','op_hints':['conv','depthwise_conv']}
    assert not _applicability_match(q,{'op_hints':['conv']})
    assert _applicability_match(q,{'op_hints':['conv','depthwise_conv']})


def test_prompt_budget_never_reports_empty_code_as_code_evidence():
    from kernel_memory.quality import render_context
    item={'source_id':'x','kind':'task_result','source_task_ids':[1], 'action':'a'*300,
          'observed':'passed','runtime':{'inputs':[{'shape':[2,3]}]},'evidence_ids':['a'],
          'code_evidence':code_evidence(SOURCE)}
    context=render_context([item,item,item],'v',False,compat(),4000)
    assert len(context)<=4000
    assert 'kernel_function' in context and 'tl.load' in context
    assert 'actual code excerpt (truncated):\n\n' not in context
