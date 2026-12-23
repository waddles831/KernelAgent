import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from kernelbench_runner.config import RunnerConfig
from kernelbench_runner.runner import _prepare_environment
from utils import timeout_contract as t
from utils.providers import phase_policy


def test_all_configured_inner_limits_reach_the_execution_components(monkeypatch,tmp_path):
    monkeypatch.setenv('DEEPSEEK_API_KEY','unit-placeholder')
    cfg=RunnerConfig(api_key_env='DEEPSEEK_API_KEY',fair_comparison=True,memory_protocol='quality-v5',
        response_cache_dir=str(tmp_path/'cache'),llm_policy='phase-v2',optimization_timeout_s=8000,
        optimization_worker_timeout_s=7000,optimization_benchmark_timeout_s=1700,
        optimization_profile_timeout_s=1300,optimization_gpu_lock_timeout_s=1100,
        llm_phase_timeouts_s={'optimization':777},agent_test_timeout_s=900)
    env=_prepare_environment(cfg)
    for k,v in env.items():
        if k.startswith('KERNELAGENT_'):monkeypatch.setenv(k,v)
    from triton_kernel_agent.opt_worker_component.profiling.kernel_profiler import KernelProfiler
    profiler=KernelProfiler(Mock(),tmp_path,tmp_path)
    assert profiler.ncu_timeout_seconds==1300
    assert KernelProfiler(Mock(),tmp_path,tmp_path,ncu_timeout_seconds=17).ncu_timeout_seconds==1300
    assert t.worker_timeout()==7000
    assert phase_policy.profile('optimization')['deadline_s']==777
    assert phase_policy.profile('optimization')['max_tokens']==65536
    report=t.runtime();assert report['optimization_total_s']==8000
    assert report['optimization_benchmark_s']==1700 and report['optimization_lock_wait_s']==1100
    from triton_kernel_agent.opt_worker_component.benchmarking import benchmark as b
    seen=[]
    def child(cmd,**kw):
        seen.append(kw['timeout']);(tmp_path/'benchmark_results.json').write_text(json.dumps({'kernels':{'k':{'time_ms':1}}}))
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(b.subprocess,'run',child)
    b.Benchmark(Mock(),tmp_path,threading.Lock()).benchmark_kernel(tmp_path/'k.py',tmp_path/'p.py')
    assert seen==[1700]
    (tmp_path/'k.py').write_text('def kernel_function(x): return x')
    (tmp_path/'p.py').write_text('def get_inputs(): return []')
    from triton_kernel_agent.opt_worker_component.profiling import kernel_profiler as kp
    observed=[]
    def profile(**kw):
        observed.append(kw['timeout']);raise FileNotFoundError('injected stop after execution arguments')
    monkeypatch.setattr(kp,'profile_triton_kernel',profile)
    profiler.ncu_version='test';profiler.profiling_semaphore=Mock()
    profiler.profile_kernel(tmp_path/'k.py',tmp_path/'p.py',1)
    assert observed==[1300]
    profiler.profiling_semaphore.acquire.assert_called_once_with(timeout=1100)
    assert json.loads((tmp_path/'profiling_timeout_contract.json').read_text())=={'ncu_timeout_s':1300,'lock_wait_timeout_s':1100}
    assert json.loads((tmp_path/'benchmark_timeout_contract.json').read_text())['timeout_s']==1700


def test_default_worker_does_not_silently_cut_a_v5_stage_to_1800(monkeypatch,tmp_path):
    c=RunnerConfig(memory_protocol='quality-v5',optimization_timeout_s=7200,agent_test_timeout_s=900,llm_policy='phase-v2')
    r=t.effective(c)
    assert r['optimization_worker_s']==7200 and r['optimization_total_s']==7200
    assert r['optimization_benchmark_s']==r['optimization_profile_s']==900
    assert r['llm_per_attempt_s']['optimization']==600
    c.llm_timeout_s=2400
    assert t.effective(c)['llm_per_attempt_s']['optimization']==600
    c.llm_phase_timeouts_s={'optimization':900}
    assert t.effective(c)['llm_per_attempt_s']['optimization']==900


@pytest.mark.parametrize('field,value',[
    ('optimization_worker_timeout_s',0),('optimization_profile_timeout_s',float('nan')),
    ('optimization_benchmark_timeout_s',-1),('optimization_gpu_lock_timeout_s',999999),
    ('llm_phase_timeouts_s',{'typo':900}),('llm_phase_timeouts_s',{'optimization':-1}),
])
def test_invalid_overrides_fail_before_spending_requests(field,value):
    c=RunnerConfig(memory_protocol='quality-v5');setattr(c,field,value)
    with pytest.raises(ValueError):t.effective(c)


def test_legacy_does_not_inherit_explicit_v5_overrides(monkeypatch,tmp_path):
    monkeypatch.setenv('DEEPSEEK_API_KEY','unit-placeholder')
    for key in t.ENV_KEYS:monkeypatch.setenv(key,'parent-stale-value')
    c=RunnerConfig(api_key_env='DEEPSEEK_API_KEY',memory_protocol='quality-v4',fair_comparison=True,response_cache_dir=str(tmp_path/'cache'),llm_policy='phase-v2')
    env=_prepare_environment(c)
    assert not any(k in env for k in t.ENV_KEYS)
    assert env['KERNELAGENT_REQUEST_RETRY_POLICY']=='shared-deadline-v1'
    assert t.effective(c)['optimization_worker_s']==1800
    c.timeout_protocol='legacy';c.llm_phase_timeouts_s={'optimization':900}
    with pytest.raises(ValueError,match='silently ignored'):t.effective(c)


def test_benchmark_lock_wait_uses_config_and_does_not_unlock_unowned_lock(monkeypatch):
    from triton_kernel_agent.opt_worker_component.benchmarking.benchmark import BenchmarkLockManager
    monkeypatch.setenv('KERNELAGENT_OPTIMIZATION_LOCK_TIMEOUT_S','111')
    lock=Mock();lock.acquire.return_value=False
    with pytest.raises(TimeoutError,match='111'):
        with BenchmarkLockManager(lock,0,Mock()):pass
    lock.acquire.assert_called_once_with(timeout=111.)
    lock.release.assert_not_called()


def test_fuser_composition_verifier_honors_forwarded_test_timeout(monkeypatch,tmp_path):
    from Fuser import compose_end_to_end as c
    problem=tmp_path/'problem.py';problem.write_text('reference')
    subgraphs=tmp_path/'subgraphs.json';subgraphs.write_text('[]')
    provider=Mock();provider.get_response.return_value=SimpleNamespace(content='```python\ndef kernel_function(x):\n return x\n```',usage=None)
    monkeypatch.setattr(c,'get_model_provider',lambda *a:provider)
    monkeypatch.setattr(c,'get_platform',lambda *a:None)
    monkeypatch.setattr(c,'_load_kernels_from_summary',lambda *a:[])
    monkeypatch.setattr(c,'_build_composition_prompt',lambda *a,**kw:'prompt')
    monkeypatch.setattr(c,'_auto_patch_common_triton_issues',lambda code,platform:(code,False))
    observed=[]
    def verify(**kwargs):
        observed.append(kwargs['timeout_s'])
        return SimpleNamespace(rc=0,passed=True,reason=None,validator_used='test',stdout_path='',stderr_path='')
    monkeypatch.setattr(c,'run_candidate',verify)
    result=c.compose(problem,subgraphs,tmp_path/'unused',tmp_path/'out','test',verify=True,test_timeout_s=1234)
    assert result['success'] and observed==[1234]


def test_cost_report_separates_logical_responses_from_transport_attempts(tmp_path):
    from scripts.analyze_l1_full import request_cost
    (tmp_path/'llm_request_events.jsonl').write_text(json.dumps({'status':'completed','phase':'optimization','transport':{'attempts_started':2,'http_requests_started':2},'usage':{'prompt_tokens':10,'completion_tokens':20}})+'\n')
    result=request_cost(tmp_path)
    assert result['actual_completed_requests']==1
    assert result['transport_http_requests_observed']==2 and result['retried_logical_requests']==1
    assert result['by_phase']['optimization']['prompt_tokens']==10


def test_owned_cleanup_reaches_new_session_child_and_avoids_recycled_pid(tmp_path,monkeypatch):
    import os,signal,subprocess,sys,time
    from pathlib import Path
    from utils.process_tree import snapshot_descendants,signal_snapshot
    pidfile=tmp_path/'child.pid'
    code="import subprocess,sys,time;from pathlib import Path;p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True);Path(sys.argv[1]).write_text(str(p.pid));time.sleep(60)"
    parent=subprocess.Popen([sys.executable,'-c',code,str(pidfile)])
    snapshot={}
    try:
        for _ in range(100):
            if pidfile.exists():break
            time.sleep(.01)
        child=int(pidfile.read_text());snapshot=snapshot_descendants(parent.pid)
        assert child in snapshot and parent.pid not in snapshot
        signal_snapshot(snapshot,signal.SIGTERM)
        for _ in range(100):
            stat=Path('/proc',str(child),'stat')
            if not stat.exists() or stat.read_text().rsplit(')',1)[1].split()[0]=='Z':break
            time.sleep(.01)
        else:pytest.fail('new-session descendant survived cleanup')
        calls=[]
        with monkeypatch.context() as patch:
            patch.setattr('utils.process_tree.os.kill',lambda *args:calls.append(args))
            signal_snapshot({os.getpid():'not-the-current-start-time'},signal.SIGKILL)
            assert not calls
    finally:
        parent.terminate();parent.wait(timeout=5)
