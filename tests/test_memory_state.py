"""Prove optimization retrieval is state-conditioned rather than operator RAG."""
from kernel_memory.state import build_state,similarity
from kernel_memory.store import MemoryStore
from kernel_memory.retrieval import retrieve_measured,build_experience_context
from kernel_memory.quality import code_evidence,consolidate
from tests.memory_helpers import make_attempt,compat


def state(primary='memory',dram=80,occupancy=20,long=60):
    return build_state(primary,[],{'kernel':{
        'sm__throughput.avg.pct_of_peak_sustained_elapsed':20,
        'dram__throughput.avg.pct_of_peak_sustained_elapsed':dram,
        'sm__warps_active.avg.pct_of_peak_sustained_active':occupancy,
        'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct':long}},'def kernel_function(x): return x')


def feature(ops):return {'memory_protocol':'quality-v3','op_hints':ops}


def attempt(tid,ops,profile,delta=1.2,passed=True,action=None):
    a=make_attempt(task_id=tid,local_speedup=delta,passed=passed,action_summary=action or str(tid))
    a.update(memory_protocol='quality-v3',before_state=profile,task_features=feature(ops),
             code_evidence=code_evidence('def kernel_function(x):\n return x'),error_summary=None if passed else 'invalid mask')
    return a


def retrieve(store,query,ops=['conv'],**kwargs):
    return retrieve_measured(store,compatibility=compat(),task_features=feature(ops),bottleneck_category='memory',
        current_task_id=99,phase='optimization',performance_state=query,**kwargs)


def test_same_operator_wrong_bottleneck_is_rejected(tmp_path):
    s=MemoryStore(tmp_path);s.append_attempts([attempt(1,['conv'],state('compute'))])
    assert retrieve(s,state())[0]==[]


def test_cross_operator_same_state_includes_regressions_and_failures(tmp_path):
    s=MemoryStore(tmp_path);s.append_attempts([attempt(1,['matmul'],state(),.7),attempt(2,['reduction'],state(),None,False)])
    items,stats=retrieve(s,state())
    assert {i['outcome'] for i in items}=={'regressed','failed'}
    assert stats['retrieval_basis']=='profile_state'


def test_same_primary_but_different_secondary_patterns_rejected():
    assert similarity(state(dram=95,occupancy=80,long=0),state(dram=10,occupancy=10,long=90)) is None


def test_missing_and_multi_kernel_profiles_do_not_fallback_to_operator(tmp_path):
    s=MemoryStore(tmp_path);s.append_attempts([attempt(1,['conv'],state())])
    for q in (None,build_state('memory',[],{},''),build_state('memory',[],{'k1':{'a':1},'k2':{'b':2}},'')):
        assert retrieve(s,q)[0]==[]


def test_missing_values_stay_unknown():
    s=build_state('memory',[],{'kernel':{'sm__throughput.avg.pct_of_peak_sustained_elapsed':float('nan')}},'')
    assert s['metrics']=={} and s['status']=='insufficient_metrics'
    assert s['secondary']==[]


def test_state_closeness_dominates_operator_similarity(tmp_path):
    s=MemoryStore(tmp_path);s.append_attempts([attempt(1,['matmul'],state()),attempt(2,['conv'],state(dram=65,occupancy=24,long=45))])
    items,_=retrieve(s,state())
    assert items[0]['source_task_ids']==[1]


def test_negative_example_survives_ranking_and_prompt_budget(tmp_path):
    s=MemoryStore(tmp_path);s.append_attempts([attempt(i,['conv'],state(),1.5) for i in range(1,5)]+[attempt(6,['reduction'],state(dram=78),.5)])
    items,_=retrieve(s,state(),max_items=3)
    assert any(i['outcome']=='regressed' for i in items)
    text=build_experience_context(items,memory_version='v',frozen=False,compatibility=compat(),budget_chars=6000)
    assert 'attempt outcome=regressed' in text
    assert 'source performance state' in text


def test_generation_remains_independent_from_state_matching(tmp_path):
    s=MemoryStore(tmp_path);s.append_attempts([attempt(1,['conv'],state('compute'))])
    items,stats=retrieve_measured(s,compatibility=compat(),task_features=feature(['conv']),bottleneck_category='unknown',current_task_id=2,phase='generation')
    assert items and stats['retrieval_basis']=='task_features'


def test_summaries_group_states_not_just_operator_and_action(tmp_path):
    s=MemoryStore(tmp_path);s.append_attempts([attempt(1,['conv'],state(),action='tile'),attempt(2,['matmul'],state(),action='tile'),attempt(3,['conv'],state('compute'),action='tile')]);consolidate(s)
    summaries=s.read_summaries()
    assert len(summaries)==2
    assert sorted(len(r['support_ids']) for r in summaries)==[1,2]
    assert all(r['before_state']['status']=='observed' for r in summaries)


def test_optimizer_passes_pre_action_state_to_retrieval_and_exports_it(tmp_path):
    import logging
    from types import SimpleNamespace
    from unittest.mock import Mock
    from kernel_perf_agent.kernel_opt.diagnose_prompt.judger_prompt import BottleneckResult
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationOrchestrator
    from kernel_memory.integration import MemoryBridge
    from kernel_memory.store import MemoryConfig
    store=MemoryStore(tmp_path/'memory');store.append_attempts([attempt(1,['matmul'],state(),.7)])
    bridge=MemoryBridge({'mode':'continual','protocol':'quality-v3','store_dir':str(store.directory),
                         'task_id':2,'task_features':feature(['conv']),'compatibility':compat(),
                         'phase':'optimization','prompt_budget_chars':6000},allow_historical_read=True)
    pm=Mock();pm.render_kernel_optimization_prompt.side_effect=lambda **kw:kw['experience_context'] or ''
    worker=OptimizationOrchestrator(profiler=Mock(),benchmarker=Mock(),bottleneck_analyzer=Mock(),
        verification_worker=Mock(),prompt_manager=pm,provider=Mock(),model='test',high_reasoning_effort=False,
        kernel_file=tmp_path/'kernel.py',gpu_specs={},pytorch_baseline_time=20.,artifact_dir=tmp_path,
        output_dir=tmp_path,logger=logging.getLogger('state-test'),roofline_analyzer=Mock(),
        collect_full_trajectory=True,memory_bridge=bridge)
    worker.roofline_analyzer.analyze.return_value=SimpleNamespace(bottleneck='memory',efficiency_pct=80.,compute_sol_pct=20.,memory_sol_pct=80.)
    worker._benchmark_baseline=Mock(return_value=(10.,{'time_ms':10.},20.,0.))
    primary=BottleneckResult('memory','memory stalls','NCU evidence')
    raw={'kernel':{'sm__throughput.avg.pct_of_peak_sustained_elapsed':20,
                   'dram__throughput.avg.pct_of_peak_sustained_elapsed':80,
                   'sm__warps_active.avg.pct_of_peak_sustained_active':20,
                   'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct':60}}
    worker._profile_and_analyze=Mock(return_value=([primary],None,raw))
    worker._generate_optimized_kernel=Mock(return_value=None)
    problem=tmp_path/'problem.py';problem.write_text('reference')
    success,kernel,metrics=worker.optimize_kernel('def kernel_function(x): return x',problem,[],known_kernel_time=10.,max_opt_rounds=1)
    assert not success
    assert 'attempt outcome=regressed' in worker._generate_optimized_kernel.call_args.args[0]
    exported=metrics['attempts'][0]
    assert exported['before_state']['status']=='observed'
    assert exported['parent_source']==kernel
    assert exported['failure_stage']=='generation'
    query=bridge.retrieval_records[0]
    assert query['query']['performance_state']==exported['before_state']
    assert query['retrieved'][0]['state_match']['primary_match']
