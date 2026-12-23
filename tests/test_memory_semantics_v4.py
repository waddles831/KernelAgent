"""Regression tests from the actual first-three-task v3 content audit."""
from kernel_memory.semantics import actual_change,enrich_attempt,deduplicate
from kernel_memory.state import build_state,similarity
from tests.memory_helpers import make_attempt


def test_docstrings_do_not_hide_computational_diff():
    before='"""'+('long description\n'*100)+'"""\ndef kernel_function(x):\n return x+1\n'
    after='def kernel_function(x):\n return x+2\n'
    d=actual_change(before,after)
    assert 'long description' not in d['diff']
    assert 'x + 1' in d['diff'] and 'x + 2' in d['diff']


def test_only_comment_or_docstring_change_is_not_a_strategy():
    d=actual_change('"""reference"""\ndef kernel_function(x):\n return x # comment','def kernel_function(x):\n return x')
    assert not d['changed'] and d['status']=='no_semantic_source_change'


def test_forbidden_proposal_is_archived_but_not_actual_action():
    a=make_attempt(action_summary="Use tl.dot input_precision='tf32'",local_speedup=1.00837)
    enrich_attempt(a,'def kernel_function(x): return x+1','def kernel_function(x): return x+2')
    assert not a['proposal_eligibility']['eligible']
    assert 'tf32' in a['proposed_action']['summary']
    assert 'tf32' not in a['action']['summary']
    assert a['effect_evidence']['status']=='uncertain_small_delta'
    assert not a['effect_evidence']['reliable_gain_established']


def test_large_single_gain_still_does_not_establish_reliability():
    a=make_attempt(local_speedup=2)
    enrich_attempt(a,'def kernel_function(x): return x+1','def kernel_function(x): return x+2')
    assert a['effect_evidence']['status']=='single_observation_not_confirmed'
    assert not a['effect_evidence']['reliable_gain_established']


def test_normalized_state_preserves_conflict_but_retrieves_physical_peer():
    raw={'kernel':{'sm__throughput.avg.pct_of_peak_sustained_elapsed':86.98,
                   'dram__throughput.avg.pct_of_peak_sustained_elapsed':3.03,
                   'sm__warps_active.avg.pct_of_peak_sustained_active':12.5,
                   'smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct':0}}
    q=build_state('underutilized',[],raw,'x',normalize=True)
    s=build_state('compute',[],raw,'y',normalize=True)
    assert q['primary']=='compute' and q['diagnosed_primary']=='underutilized' and q['primary_conflict']
    assert q['raw_metric_observations']['load_efficiency_pct']==0
    assert 'load_efficiency_pct' not in q['metrics'] and 'inefficient_loads' not in q['secondary']
    assert similarity(q,s)['score']==1


def test_underlying_evidence_is_not_repeated():
    items=[{'evidence_ids':['a']},{'evidence_ids':['a'],'kind':'summary'},{'evidence_ids':['b']}]
    assert len(deduplicate(items))==2


def test_invalid_candidate_is_failure_evidence_not_a_fabricated_change():
    a=make_attempt(passed=False,local_speedup=None)
    enrich_attempt(a,'def kernel_function(x): return x','def kernel_function(')
    assert a['actual_change']['status']=='unparseable_candidate'
    assert not a['strategy_eligible']
    assert a['effect_evidence']['status']=='unmeasured'


def test_memory_bound_normalization_does_not_fill_missing_memory_with_zero():
    raw={'k':{'sm__throughput.avg.pct_of_peak_sustained_elapsed':20,
              'dram__throughput.avg.pct_of_peak_sustained_elapsed':90}}
    s=build_state('compute',[],raw,'x',normalize=True)
    assert s['primary']=='memory' and s['classification_memory_basis']=='dram_pct_only'
    raw={'k':{'sm__warps_active.avg.pct_of_peak_sustained_active':12,
              'launch__registers_per_thread':170}}
    s=build_state('compute',[],raw,'x',normalize=True)
    assert s['status']=='insufficient_primary_metrics'

def test_autotune_lines_do_not_hide_changed_arithmetic():
    configs=','.join(f'triton.Config({{"BLOCK_M": {i}}})' for i in range(60))
    before=f'@triton.autotune(configs=[{configs}])\ndef kernel(A,B):\n acc = tl.dot(A,B,input_precision="ieee")\n tl.store(A,acc)'
    after=before.replace('"BLOCK_M": 0','"BLOCK_M": 100').replace('tl.dot(A,B,','tl.dot(B,A,')
    d=actual_change(before,after)
    assert 'tl.dot(A, B' in d['diff'][:650]
    assert 'tl.dot(B, A' in d['diff'][:650]


def test_focused_excerpt_contains_operations_before_signature():
    from kernel_memory.semantics import focused_code
    source='def kernel('+','.join(f'arg{i}' for i in range(100))+'):\n x = tl.load(arg0)\n tl.store(arg1,x+1)'
    excerpt=focused_code(source,limit=400)
    assert 'tl.load' in excerpt and 'tl.store' in excerpt
    assert 'arg99' not in excerpt


def test_negative_summary_retains_outcome_for_reserved_slot():
    from kernel_memory.state import summary_outcome
    assert summary_outcome({'observed_effect':{'regressions':1,'improvements':2}})=='regressed'
    assert summary_outcome({'observed_effect':{'failures':1}})=='failed'


def test_negative_summary_survives_evidence_dedup_and_prompt_budget(tmp_path):
    from kernel_memory.store import MemoryStore
    from kernel_memory.quality import code_evidence,consolidate
    from kernel_memory.retrieval import retrieve_measured,build_experience_context
    from tests.memory_helpers import compat
    source='def kernel_function(x):\n return x+1'
    records=[]
    for tid,delta in ((1,1.3),(2,1.4),(3,.8)):
        a=make_attempt(task_id=tid,local_speedup=delta)
        raw={'k':{'sm__throughput.avg.pct_of_peak_sustained_elapsed':80,'dram__throughput.avg.pct_of_peak_sustained_elapsed':5,'sm__warps_active.avg.pct_of_peak_sustained_active':12}}
        a.update(memory_protocol='quality-v4',before_state=build_state('compute',[],raw,source,normalize=True),code_evidence=code_evidence(source))
        a['task_features']['memory_protocol']='quality-v4'
        enrich_attempt(a,source,source.replace('x+1',f'x+{tid+1}'));records.append(a)
    store=MemoryStore(tmp_path);store.append_attempts(records);consolidate(store)
    features=dict(records[0]['task_features'])
    items,_=retrieve_measured(store,compatibility=compat(),task_features=features,bottleneck_category='compute',current_task_id=4,max_items=2,phase='optimization',performance_state=records[0]['before_state'])
    assert len(items)==2
    assert any(i['outcome']=='regressed' for i in items)
    text=build_experience_context(items,memory_version='v',frozen=False,compatibility=compat(),budget_chars=6000)
    assert 'attempt outcome=regressed' in text
    assert 'source_id=' in text
