import logging
import threading
from types import SimpleNamespace
from unittest.mock import Mock
import pytest


def test_benchmark_honors_configured_test_limit(monkeypatch,tmp_path):
    import json
    from triton_kernel_agent.opt_worker_component.benchmarking import benchmark as b
    seen=[]
    def child(cmd,**kw):
        seen.append(kw['timeout'])
        (tmp_path/'benchmark_results.json').write_text(json.dumps({'kernels':{'k':{'time_ms':1}}}))
        return SimpleNamespace(returncode=0,stderr='',stdout='')
    monkeypatch.setenv('KERNELAGENT_TEST_TIMEOUT_S','900')
    monkeypatch.setattr(b.subprocess,'run',child)
    bench=b.Benchmark(Mock(),tmp_path,threading.Lock())
    bench.benchmark_kernel(tmp_path/'k.py',tmp_path/'p.py')
    assert seen==[900]


def test_ncu_preserves_error_tail_and_complete_diagnostics(monkeypatch,tmp_path):
    from kernel_perf_agent.kernel_opt.profiler import ncu_profiler as p
    script=tmp_path/'wrapper.py';script.write_text('pass')
    ncu=tmp_path/'ncu';ncu.touch()
    stderr='wrapper frame\n'*300+'REAL_ROOT_CAUSE: CUDA out of memory'
    monkeypatch.setattr(p,'_run_ncu_command',lambda *a,**kw:SimpleNamespace(returncode=1,stdout='diagnostic output',stderr=stderr))
    with pytest.raises(RuntimeError,match='REAL_ROOT_CAUSE'):
        p.profile_triton_kernel(script,tmp_path,ncu_bin=str(ncu),use_sudo=False)
    files=list(tmp_path.glob('*.stderr.txt'));assert len(files)==1 and files[0].read_text()==stderr


def test_profile_failure_cannot_complete_a_fair_round(monkeypatch,tmp_path):
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationOrchestrator
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON','1')
    w=OptimizationOrchestrator(profiler=Mock(),benchmarker=Mock(),bottleneck_analyzer=Mock(),verification_worker=Mock(),prompt_manager=Mock(),provider=Mock(),model='test',high_reasoning_effort=False,kernel_file=tmp_path/'k.py',gpu_specs={},pytorch_baseline_time=20.,artifact_dir=tmp_path,output_dir=tmp_path,logger=logging.getLogger('profile-fail'),roofline_analyzer=Mock())
    (tmp_path/'p.py').write_text('reference')
    w._benchmark_baseline=Mock(return_value=(10.,{'time_ms':10.},20.,0.))
    w._profile_and_analyze=Mock(return_value=(None,None,None))
    with pytest.raises(RuntimeError,match='round was not executed'):
        w.optimize_kernel('initial',tmp_path/'p.py',[],known_kernel_time=10.,max_opt_rounds=1)


def test_ncu_timeout_terminates_profiled_descendants(tmp_path):
    import os,sys,subprocess,time
    from pathlib import Path
    from kernel_perf_agent.kernel_opt.profiler.ncu_profiler import _run_ncu_command
    pidfile=tmp_path/'child.pid'
    source="import subprocess,sys,time; from pathlib import Path; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)"
    with pytest.raises(subprocess.TimeoutExpired):
        _run_ncu_command([sys.executable,'-c',source,str(pidfile)],cwd=str(tmp_path),env=os.environ.copy(),timeout=1)
    pid=int(pidfile.read_text())
    for _ in range(50):
        stat=Path('/proc',str(pid),'stat')
        if not stat.exists() or stat.read_text().rsplit(')',1)[1].split()[0]=='Z':break
        time.sleep(.02)
    else:pytest.fail('NCU descendant survived timeout')


def test_ncu_default_limit_follows_uniform_configuration(monkeypatch,tmp_path):
    from triton_kernel_agent.opt_worker_component.profiling.kernel_profiler import KernelProfiler
    monkeypatch.setenv('KERNELAGENT_TEST_TIMEOUT_S','900')
    assert KernelProfiler(Mock(),tmp_path,tmp_path).ncu_timeout_seconds==900
    assert KernelProfiler(Mock(),tmp_path,tmp_path,ncu_timeout_seconds=17).ncu_timeout_seconds==17
