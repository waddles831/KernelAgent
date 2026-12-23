import json
from pathlib import Path
from types import SimpleNamespace

from scripts import run_resilient_l1_arm as c


def put(path,row):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(row))


def fixture(tmp_path):
    campaign=tmp_path/'campaign';config=campaign/'legacy/deep/configs/arm.json'
    put(config,{'experiment_name':'arm','output_root':str(campaign/'legacy/deep/experiments'),
                'memory_dir':str(campaign/'legacy/deep/memory'),'gpu_id':3,'llm_policy':'phase-v1','optimization_rounds':3})
    return campaign,config,campaign/'controllers/arm'


def test_multiple_timeouts_use_flat_attempts_and_unrelated_tasks_do_not_cooldown(tmp_path,monkeypatch):
    campaign,config,state=fixture(tmp_path);codes=iter([1,1,1,0]);prepared=[];sleeps=[]
    def spawn(*args,**kwargs):
        code=next(codes);return SimpleNamespace(pid=999,poll=lambda:code)
    tids=iter([73,75,77]);monkeypatch.setattr(c.subprocess,'Popen',spawn)
    monkeypatch.setattr(c,'confirmed_smoke_timeout',lambda config:{'task_id':next(tids)})
    def prepare(parent,cp,timeout,index,name):
        prepared.append((parent,index,name));new=parent/name/'configs/arm.json'
        cfg=json.loads(cp.read_text());cfg['output_root']=str(parent/name/'experiments');put(new,cfg);return new
    monkeypatch.setattr(c,'prepare_recovery',prepare)
    monkeypatch.setattr(c.time,'sleep',lambda seconds:sleeps.append(seconds))
    def idle(gpu,timeout,confirmations,on_sample):
        on_sample(SimpleNamespace(memory_mib=18,utilization=0,compute_pids=[]),4,4)
    monkeypatch.setattr(c,'wait_for_idle',idle)
    assert c.run(config,state,campaign)==0
    assert [n for _,n,_ in prepared]==[1,2,3]
    assert all(parent==campaign/'attempts/arm' for parent,_,_ in prepared)
    assert not sleeps
    assert json.loads((state/'status.json').read_text())['phase']=='completed'
    assert json.loads((state/'effective_config.json').read_text())['config'].endswith('attempt_0003/configs/arm.json')
    events=[json.loads(l) for l in (state/'events.jsonl').read_text().splitlines()]
    assert sum(e['phase']=='waiting_for_idle_gpu' for e in events)==3


def test_restart_adopts_identified_live_monitor_without_duplicate_spawn(tmp_path,monkeypatch):
    campaign,config,state=fixture(tmp_path)
    put(state/'status.json',{'config':str(config),'phase':'running','monitor_pid':123,'recovery_count':2})
    monkeypatch.setattr(c,'alive',lambda pid:True)
    adopted=[]
    def adopt(pid,cp,health):
        adopted.append((pid,cp));return SimpleNamespace(pid=pid,poll=lambda:0)
    monkeypatch.setattr(c,'AdoptedMonitor',adopt)
    monkeypatch.setattr(c.subprocess,'Popen',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('duplicate launch')))
    assert c.run(config,state,campaign)==0
    assert adopted==[(123,config)]


def test_existing_incomplete_output_does_not_launch_another_runner(tmp_path,monkeypatch):
    campaign,config,state=fixture(tmp_path);cfg=json.loads(config.read_text());(Path(cfg['output_root'])/'arm').mkdir(parents=True)
    monkeypatch.setattr(c.subprocess,'Popen',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('duplicate launch')))
    assert c.run(config,state,campaign)==1
    assert json.loads((state/'status.json').read_text())['phase']=='requires_inspection'


def test_restart_finds_monitor_in_launch_window_instead_of_waiting_for_its_own_gpu(tmp_path,monkeypatch):
    campaign,config,state=fixture(tmp_path)
    put(state/'status.json',{'config':str(config),'phase':'waiting_for_idle_gpu','recovery_count':2})
    monkeypatch.setattr(c,'find_monitor',lambda config:321)
    monkeypatch.setattr(c,'AdoptedMonitor',lambda pid,cp,h:SimpleNamespace(pid=pid,poll=lambda:0))
    monkeypatch.setattr(c.subprocess,'Popen',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('duplicate launch')))
    monkeypatch.setattr(c,'wait_for_idle',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('waiting on own live monitor')))
    assert c.run(config,state,campaign)==0


def test_guardian_restarts_only_dead_recoverable_controllers(monkeypatch):
    from scripts import supervise_campaign_controllers as g
    monkeypatch.setattr(g,'alive',lambda pid:pid==123)
    assert not g.restart_needed({'phase':'running'},123)
    assert g.restart_needed({'phase':'running'},456)
    assert not g.restart_needed({'phase':'requires_inspection'},456)
    assert not g.restart_needed({'phase':'completed'},456)


def test_campaign_hold_prevents_new_runner_and_guardian_restart(tmp_path,monkeypatch):
    from scripts import supervise_campaign_controllers as g
    campaign,config,state=fixture(tmp_path)
    put(campaign/'campaign_hold.json',{'automatic_restart_allowed':False})
    monkeypatch.setattr(c.subprocess,'Popen',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('held launch')))
    assert c.run(config,state,campaign)==3
    monkeypatch.setattr(g,'alive',lambda pid:False)
    assert not g.restart_needed({'phase':'held'},123)
