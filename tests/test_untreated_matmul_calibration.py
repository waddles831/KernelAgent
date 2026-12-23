"""Six fixed mocked slots; a semantic boundary is not a rerun opportunity."""
from pathlib import Path
from types import SimpleNamespace
import subprocess
import pytest
from scripts import untreated_matmul_calibration as m
from scripts import recorded_gpu_preflight as gpu
from scripts.wait_for_idle_gpu import GPUState


@pytest.fixture
def setup(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path);(tmp_path/'runs').mkdir();b=tmp_path/'batch';b.mkdir()
    states=[]
    for t in (2,3):
        src=b/'inputs'/str(t);src.mkdir(parents=True)
        for name,text in [('parent.py','def kernel_function(): pass\n'),('candidate.py','def kernel_function(): return 1\n'),('problem.py','class Model: pass\n')]:
            (src/name).write_text(text)
        states.append(dict(task_id=t,inputs=str(src),reference_sha256=m.sha(src/'parent.py'),candidate_sha256=m.sha(src/'candidate.py'),condition_sha256=m.sha(src/'problem.py')))
    p=dict(states=states,schedule=[dict(name=f't{t}_r{r}',task_id=t,repeat=r,seed=180042+1000*t+r)
        for r in (1,2,3) for t in ((2,3) if r!=2 else (3,2))],gpu_id=3,max_memory_mib=512,cooldown_s=5,
        preflight_reserve_s=35,process_timeout_s=900,batch_timeout_s=6000)
    m.write(b/'plan.json',p);m.write(b/'launch_review.json',dict(passed=True,plan_sha256=m.sha(b/'plan.json')))
    monkeypatch.setattr(m,'frozen_review',lambda _:p)
    sleeps=[];monkeypatch.setattr(m.time,'sleep',lambda s:sleeps.append(s))
    monkeypatch.setattr(gpu,'sample',lambda _:GPUState(0,0,()))
    import kernelbench_runner.project_test as test
    monkeypatch.setattr(test,'build_kernelagent_test_from_path',lambda *a,**k:'test bytes')
    return b,p,sleeps


def processes(monkeypatch,mode='boundary'):
    calls=[]
    def start(cmd,**kwargs):
        calls.append(cmd);ordinal=len(calls);assert ordinal<=6
        out=Path(cmd[cmd.index('--output')+1]);f=out.parent;src=Path(cmd[cmd.index('--parent')+1]).parent
        target=int(src.name);passed=(mode=='all_pass' or target==2)
        mdata=dict(semantic_passed=passed,checks={})
        for role in ('parent','candidate'):
            log=f/f'measurement_{role}.log';log.write_text('PASS' if passed or role=='parent' else 'FAIL')
            wd=f/f'measurement_{role}_semantic';wd.mkdir()
            (wd/'kernel.py').write_bytes((src/('parent.py' if role=='parent' else 'candidate.py')).read_bytes())
            (wd/'contract_test.py').write_text('test bytes')
            mdata['checks'][role]=dict(passed=passed or role=='parent',log=str(log),sha256=m.sha(log))
        if passed:
            mdata.update(session_id=str(ordinal),parent_sha256=m.sha(src/'parent.py'),candidate_sha256=m.sha(src/'candidate.py'),
                condition_sha256=m.sha(src/'problem.py'),seed=int(cmd[cmd.index('--seed')+1]),evaluation_protocol='semantic-v3',
                precision='fp32_ieee_v2',paired_alternating=True,parent_samples_ms=[10.,10.,10.],candidate_samples_ms=[8.,8.,8.])
            m.write(f/'resources.json',dict(source_sha256=m.sha(src/'candidate.py')))
        if mode!='missing':m.write(out,mdata)
        return SimpleNamespace(pid=2000+ordinal,wait=lambda timeout:0 if passed else 1)
    monkeypatch.setattr(m.subprocess,'Popen',start);return calls


def test_full_boundary_plan_no_replacement(setup,monkeypatch):
    b,p,sleeps=setup;calls=processes(monkeypatch)
    m.run(b);m.audit(b);r=m.read(b/'review.json')
    assert len(calls)==6 and sleeps==[5]*6 and r['complete']
    assert r['target_utility_labels']=={'2':'confirmed_positive_exact_option','3':'candidate_semantic_boundary'}
    assert len(list((b/'preflights').glob('*.json')))==6


def test_busy_after_three_records_honest_prefix(setup,monkeypatch):
    b,p,sleeps=setup;calls=processes(monkeypatch);samples=[]
    def sample(_):
        samples.append(1);return GPUState(0,1,()) if len(samples)==4 else GPUState(0,0,())
    monkeypatch.setattr(gpu,'sample',sample)
    with pytest.raises(gpu.PreflightHold):m.run(b)
    m.audit(b);r=m.read(b/'review.json')
    assert len(calls)==3 and len(samples)==4 and sleeps==[5]*4
    assert not r['complete'] and r['target_utility_labels']=={'2':'unknown_incomplete','3':'unknown_incomplete'}
    assert m.read(b/'preflights/t2_r2.json')['reasons']==['nonzero_utilization']


def test_missing_output_preserves_failed_process_without_next_slot(setup,monkeypatch):
    b,p,_=setup;calls=processes(monkeypatch,'missing')
    with pytest.raises(FileNotFoundError):m.run(b)
    m.audit(b);r=m.read(b/'review.json')
    assert len(calls)==1 and not r['complete'] and r['completed_outcomes']==0
    assert len(r['infrastructure_interrupted_slots'])==1 and r['started_processes']==1


def test_query_error_is_recorded_and_holds_before_child(setup,monkeypatch):
    b,p,_=setup;calls=processes(monkeypatch)
    def failed(_):raise OSError('query unavailable')
    monkeypatch.setattr(gpu,'sample',failed)
    with pytest.raises(gpu.PreflightHold):m.run(b)
    m.audit(b)
    assert calls==[] and m.read(b/'preflights/t2_r1.json')['status']=='query_failed'


def test_duplicate_launch_no_query(setup,monkeypatch):
    b,_,_=setup;(b/'launch.json').write_text('{}')
    monkeypatch.setattr(gpu,'sample',lambda _:pytest.fail('duplicate query'))
    with pytest.raises(RuntimeError,match='Existing launch'):m.run(b)


def test_tampered_preflight_rejected(setup,monkeypatch):
    b,_,_=setup;processes(monkeypatch,'all_pass');m.run(b)
    (b/'preflights/t2_r1.json').write_text('{}')
    with pytest.raises(ValueError,match='Changed'):m.audit(b)


def test_wrong_executed_source_rejected(setup,monkeypatch):
    b,_,_=setup;processes(monkeypatch,'all_pass');m.run(b)
    (b/'measurements/t2_r1/measurement_candidate_semantic/kernel.py').write_text('foreign')
    with pytest.raises(AssertionError):m.audit(b)


def test_timeout_preserves_original_pid_without_replacement(setup,monkeypatch):
    b,_,_=setup;calls=processes(monkeypatch);original=m.subprocess.Popen
    def timed_out(cmd,**kwargs):
        child=original(cmd,**kwargs)
        def wait(timeout):raise subprocess.TimeoutExpired(cmd,timeout)
        child.wait=wait;return child
    monkeypatch.setattr(m.subprocess,'Popen',timed_out)
    with pytest.raises(RuntimeError,match='Original child may still live'):m.run(b)
    m.audit(b);r=m.read(b/'review.json')
    assert len(calls)==1 and r['infrastructure_interrupted_slots'][0]['pid']==2001
    assert r['completed_outcomes']==0 and not r['complete']


def test_stage_reservation_holds_before_gpu_query(setup,monkeypatch):
    b,_,_=setup;clock=iter([0.,6000.])
    monkeypatch.setattr(m.time,'monotonic',lambda:next(clock))
    monkeypatch.setattr(gpu,'sample',lambda _:pytest.fail('no budget for query'))
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:pytest.fail('no budget for process'))
    with pytest.raises(RuntimeError,match='wall budget'):m.run(b)
    m.audit(b);assert m.read(b/'review.json')['started_processes']==0
