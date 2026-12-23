"""No real GPU calls: preserve each denial reason and forbid another sample."""
import json
import subprocess
import pytest
from scripts.recorded_gpu_preflight import admit_once,verify,PreflightHold
from scripts.wait_for_idle_gpu import GPUState


def test_idle_certificate_binds_policy_and_state(tmp_path):
    calls=[]
    c=admit_once(3,tmp_path/'idle.json',read=lambda gpu:calls.append(gpu) or GPUState(512,0,()))
    v=verify(c,gpu_id=3)
    assert calls==[3] and v['status']=='idle' and v['state']['memory_mib']==512
    assert v['elapsed_s']>=0 and v['started_utc'] and v['finished_utc']
    with pytest.raises(ValueError,match='Foreign'):verify(c,gpu_id=2)
    with pytest.raises(ValueError,match='Foreign'):verify(c,gpu_id=3,max_memory_mib=256)


@pytest.mark.parametrize('state,expected',[
    (GPUState(513,0,()),['memory_above_limit']),
    (GPUState(0,1,()),['nonzero_utilization']),
    (GPUState(0,0,(42,)),['compute_processes_present']),
    (GPUState(1024,90,(42,43)),['memory_above_limit','nonzero_utilization','compute_processes_present']),
])
def test_busy_state_is_saved_without_retry(tmp_path,state,expected):
    calls=[]
    with pytest.raises(PreflightHold) as e:
        admit_once(3,tmp_path/'busy.json',read=lambda gpu:calls.append(gpu) or state)
    v=verify(e.value.certificate,gpu_id=3)
    assert calls==[3] and v['status']=='busy' and v['reasons']==expected
    assert v['state']['compute_pids']==list(state.compute_pids)


@pytest.mark.parametrize('exc',[subprocess.TimeoutExpired('nvidia-smi',15),OSError('missing binary')])
def test_query_error_is_evidence_not_retry(tmp_path,exc):
    calls=[]
    def read(gpu):calls.append(gpu);raise exc
    with pytest.raises(PreflightHold) as e:admit_once(3,tmp_path/'error.json',read=read)
    v=verify(e.value.certificate,gpu_id=3)
    assert calls==[3] and v['status']=='query_failed' and v['error_type']==type(exc).__name__


@pytest.mark.parametrize('state',[
    GPUState(-1,0,()),GPUState(0,101,()),GPUState(0,0,(0,)),GPUState(True,0,()),GPUState(0,float('nan'),()),
])
def test_invalid_values_never_admit(tmp_path,state):
    with pytest.raises(PreflightHold) as e:admit_once(3,tmp_path/'bad.json',read=lambda _:state)
    assert verify(e.value.certificate,gpu_id=3)['status']=='invalid_state'


def test_existing_snapshot_forbids_new_query(tmp_path):
    p=tmp_path/'already.json';p.write_text('original')
    with pytest.raises(FileExistsError):admit_once(3,p,read=lambda _:pytest.fail('duplicate GPU query'))
    assert p.read_text()=='original'


def test_tampering_is_detected(tmp_path):
    p=tmp_path/'idle.json';c=admit_once(3,p,read=lambda _:GPUState(0,0,()))
    v=json.loads(p.read_text());v['state']['compute_pids']=[999];p.write_text(json.dumps(v))
    with pytest.raises(ValueError,match='Changed'):verify(c,gpu_id=3)


def test_interrupt_reserves_pending_evidence_without_new_sample(tmp_path):
    p=tmp_path/'pending.json'
    def interrupted(_):raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):admit_once(3,p,read=interrupted)
    assert json.loads(p.read_text())['status']=='query_pending'
    with pytest.raises(FileExistsError):admit_once(3,p,read=lambda _:pytest.fail('recovered by new query'))
