"""Calibration must preserve negatives/unknowns and stop without replacement."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts import matmul_opportunity_calibration as m


def outcome(ratio=1.1, reference=True, semantic=True):
    return dict(reference_passed=reference,semantic_passed=semantic,ratio_reference_over_candidate=ratio)


@pytest.mark.parametrize('rows,expected',[
    ([outcome()]*3,'confirmed_positive_exact_option'),
    ([outcome(.8)]*3,'confirmed_negative_exact_option'),
    ([outcome(1.01)]*3,'unknown_mixed_or_near_parity'),
    ([outcome(),outcome(.8),outcome()],'unknown_mixed_or_near_parity'),
    ([outcome(semantic=False)]*3,'candidate_semantic_boundary'),
    ([outcome(reference=False,semantic=False)]*3,'unknown_invalid_reference'),
    ([outcome(float('nan'))]*3,'unknown_invalid_timing'),
    ([outcome()],'unknown_incomplete'),
])
def test_classification_keeps_negatives_and_unknowns(rows,expected):
    assert m.classify(rows)==expected


def test_existing_launch_never_starts_measurement(tmp_path,monkeypatch):
    (tmp_path/'launch.json').write_text('{}')
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:pytest.fail('duplicate process'))
    with pytest.raises(RuntimeError,match='Existing launch'):m.run(tmp_path)


@pytest.fixture
def frozen(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    (tmp_path/'runs').mkdir();b=tmp_path/'batch';b.mkdir()
    states=[]
    for task in (2,6):
        src=b/'inputs'/str(task);src.mkdir(parents=True)
        for name,text in [('parent.py','def kernel_function(): pass\n'),('candidate.py','def kernel_function(): return 1\n'),('problem.py','class Model: pass\n')]:
            (src/name).write_text(text)
        states.append(dict(task_id=task,inputs=str(src),reference_sha256=m.sha(src/'parent.py'),
            candidate_sha256=m.sha(src/'candidate.py'),condition_sha256=m.sha(src/'problem.py')))
    plan=dict(states=states,schedule=[dict(name=f't{t}_r{r}',task_id=t,repeat=r,seed=170042+1000*t+r)
        for r in (1,2,3) for t in ((2,6) if r!=2 else (6,2))],process_timeout_s=900,batch_timeout_s=6000,gpu_id=3)
    monkeypatch.setattr(m,'frozen_review',lambda batch:plan)
    import kernelbench_runner.project_test as contract
    monkeypatch.setattr(contract,'build_kernelagent_test_from_path',lambda *a,**k:'fixed test')
    import scripts.wait_for_idle_gpu as gpu
    monkeypatch.setattr(gpu,'sample',lambda _:gpu.GPUState(0,0,()))
    return b,plan


def fake_processes(monkeypatch,plan,mode='pass'):
    launches=[]
    def start(cmd,**kwargs):
        launches.append(cmd);ordinal=len(launches)
        assert ordinal<=6
        out=Path(cmd[cmd.index('--output')+1]);folder=out.parent
        src=Path(cmd[cmd.index('--parent')+1]).parent
        passed=mode!='semantic' or ordinal!=1
        measurement=dict(semantic_passed=passed,checks={})
        for role in ('parent','candidate'):
            log=folder/f'measurement_{role}.log';log.write_text('PASS' if passed or role=='parent' else 'FAIL')
            work=folder/f'measurement_{role}_semantic';work.mkdir()
            (work/'kernel.py').write_bytes((src/('parent.py' if role=='parent' else 'candidate.py')).read_bytes())
            (work/'contract_test.py').write_text('fixed test')
            measurement['checks'][role]=dict(passed=passed or role=='parent',log=str(log),sha256=m.sha(log))
        if passed:
            measurement.update(session_id=str(ordinal),parent_sha256=m.sha(src/'parent.py'),candidate_sha256=m.sha(src/'candidate.py'),
                condition_sha256=m.sha(src/'problem.py'),seed=int(cmd[cmd.index('--seed')+1]),evaluation_protocol='semantic-v3',
                precision='fp32_ieee_v2',paired_alternating=True,parent_samples_ms=[10.,10.,10.],candidate_samples_ms=[8.,8.,8.])
            m.write(folder/'resources.json',dict(source_sha256=m.sha(src/'candidate.py')))
        if mode!='missing':m.write(out,measurement)
        return SimpleNamespace(pid=1000+ordinal,wait=lambda timeout:0 if passed else 1)
    monkeypatch.setattr(m.subprocess,'Popen',start)
    return launches


def test_exactly_six_mocked_sessions_and_audit(frozen,monkeypatch):
    b,plan=frozen;launches=fake_processes(monkeypatch,plan)
    m.run(b);m.audit(b)
    assert len(launches)==6 and m.read(b/'review.json')['target_utility_labels']['2']=='confirmed_positive_exact_option'
    assert m.read(b/'phase.json')['phase']=='completed_awaiting_review'


def test_semantic_failure_is_retained_without_replacement(frozen,monkeypatch):
    b,plan=frozen;launches=fake_processes(monkeypatch,plan,'semantic')
    m.run(b);m.audit(b)
    assert len(launches)==6 and m.read(b/'review.json')['target_utility_labels']['2']=='candidate_semantic_boundary'


def test_missing_measurement_holds_without_next_process(frozen,monkeypatch):
    b,plan=frozen;launches=fake_processes(monkeypatch,plan,'missing')
    with pytest.raises(FileNotFoundError):m.run(b)
    assert len(launches)==1 and m.read(b/'hold.json')['automatic_restart'] is False


def test_busy_gpu_holds_without_process(frozen,monkeypatch):
    b,_=frozen
    import scripts.wait_for_idle_gpu as gpu
    monkeypatch.setattr(gpu,'sample',lambda _:gpu.GPUState(1024,1,(999,)))
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:pytest.fail('busy launch'))
    with pytest.raises(RuntimeError,match='GPU busy'):m.run(b)
    assert m.read(b/'phase.json')['completed']==0
