import json
from pathlib import Path

import pytest
from scripts.supervise_semantic_validation import prefix_memory, prepare_recovery


def dump(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def test_memory_recovery_keeps_only_committed_tasks_and_source_unchanged(tmp_path):
    source=tmp_path/'old';source.mkdir()
    for name in ('task_results','retrieval_log'):
        (source/(name+'.jsonl')).write_text(''.join(json.dumps({'task_id':i})+'\n' for i in [1,5,40]))
    (source/'attempts.jsonl').write_text('')
    (source/'summaries.jsonl').write_text('legacy derived evidence must not be copied')
    before={p.name:p.read_bytes() for p in source.iterdir()}
    target=tmp_path/'new'
    result=prefix_memory(source,target,[1,5])
    assert result['retained_task_ids']==[1,5]
    assert [json.loads(r)['task_id'] for r in (target/'task_results.jsonl').read_text().splitlines()]==[1,5]
    assert (target/'summaries.jsonl').read_text()==''
    assert before=={p.name:p.read_bytes() for p in source.iterdir()}
    with pytest.raises(FileExistsError):prefix_memory(source,target,[1])


def test_timeout_recovery_uses_same_candidate_budgets_and_prefix(tmp_path):
    source=tmp_path/'old';kernel=source/'experiments/smoke/kernels/005_example/kernel_function.py'
    kernel.parent.mkdir(parents=True);kernel.write_text('original candidate')
    pinned=tmp_path/'pinned/005_example/kernel_function.py';pinned.parent.mkdir(parents=True);pinned.write_text(kernel.read_text())
    first=kernel.parent.parent/'001_example';first.mkdir();(first/'task_result.json').write_text('{}')
    memory=source/'memory';memory.mkdir()
    (memory/'task_results.jsonl').write_text('{"task_id":1}\n{"task_id":5}\n')
    (memory/'attempts.jsonl').write_text('')
    cfg={'experiment_name':'smoke','starting_kernel_root':str(pinned.parent.parent),
         'memory_dir':str(memory),'optimization_rounds':3,'task_ids':[1,5,40],
         'evaluation_protocol':'semantic-v2','candidate_count':4,'search_budget':5}
    cp=source/'configs/smoke.json';dump(cp,cfg)
    batch=tmp_path/'workflow';batch.mkdir()
    row={'task_id':1,'agent_success':True,'metadata':{'optimization':{'success':True,'optimized':True,'total_rounds':3}}}
    timeout={'prefix':[row],'run':source/'experiments/smoke','kernel':kernel,
             'task_id':5,'health':{'issue':'API timeout'},'failed_result':{'task_id':5},'failures':[]}
    new=prepare_recovery(batch,cp,timeout,1);actual=json.loads(new.read_text())
    for key in ('starting_kernel_root','optimization_rounds','task_ids','candidate_count','search_budget','evaluation_protocol'):
        assert actual[key]==cfg[key]
    assert Path(actual['resume_prefix_dir'],'kernels/001_example').resolve()==first
    assert json.loads(Path(actual['memory_dir'],'task_results.jsonl').read_text())['task_id']==1
    assert kernel.read_text()=='original candidate'
    assert json.loads(cp.read_text())==cfg


def test_smoke_extension_pins_original_task33_in_order_without_changing_legacy_selection(tmp_path):
    from scripts.supervise_semantic_validation import add_smoke_tasks
    source=tmp_path/'original/033_BatchNorm/kernel_function.py'
    source.parent.mkdir(parents=True);source.write_text('saved original candidate')
    target=tmp_path/'pinned';target.mkdir()
    original={'task_ids':[1,5,40], 'candidate_source':str(source.parent.parent),'candidates':[]}
    result=add_smoke_tasks(original,target)
    assert original['task_ids']==[1,5,40]
    assert result['task_ids']==[1,5,33,40]
    assert result['extra_task_ids']==[33]
    assert Path(result['candidates'][0]['pinned']).read_bytes()==source.read_bytes()
    assert add_smoke_tasks(result,target)['task_ids']==result['task_ids']


def test_smoke_fourth_timeout_recovers_instead_of_hitting_global_cap(tmp_path,monkeypatch):
    from scripts import supervise_semantic_validation as s
    from scripts import wait_for_idle_gpu, audit_memory_quality_run
    from types import SimpleNamespace
    cfg=tmp_path/'configs/smoke.json';dump(cfg,{'experiment_name':'smoke'})
    recovered=[];phases=[]
    monkeypatch.setattr(s,'confirmed_smoke_timeout',lambda config:{'task_id':40})
    def recovery(batch,config,timeout,index):
        recovered.append(index);return config
    monkeypatch.setattr(s,'prepare_recovery',recovery)
    monkeypatch.setattr(wait_for_idle_gpu,'wait_for_idle',lambda *a,**kw:None)
    monkeypatch.setattr(s.subprocess,'Popen',lambda *a,**kw:SimpleNamespace(pid=222,poll=lambda:0,returncode=0))
    monkeypatch.setattr(audit_memory_quality_run,'audit',lambda config:{'passed':True})
    process=SimpleNamespace(pid=111,poll=lambda:1,returncode=1)
    assert s.continue_smoke(tmp_path,cfg,lambda name,**kw:phases.append(name),index=3,process=process)==0
    assert recovered==[4]
    assert phases[-1]=='awaiting_content_review'


def test_wall_timeout_recovery_requires_explicit_timed_out_stage(tmp_path,monkeypatch):
    from scripts import supervise_semantic_validation as s
    cp=tmp_path/'configs/smoke.json';run=tmp_path/'experiments/smoke'
    cfg={'experiment_name':'smoke','output_root':str(run.parent),'task_ids':[40]};dump(cp,cfg)
    dump(tmp_path/'smoke_health.json',{'issue':'Optimizer failed on task 40: timed_out','runner_pid':99999999})
    row={'task_id':40,'metadata':{'optimization_stage':{'status':'timed_out'}}}
    path=run/'task_results.jsonl';path.parent.mkdir(parents=True);path.write_text(json.dumps(row)+'\n')
    dump(run/'kernels/040_example/task_result.json',row)
    (run/'kernels/040_example/kernel_function.py').write_text('fixed candidate')
    assert s.confirmed_smoke_timeout(cp)['reason']=='confirmed_optimizer_wall_timeout'
    row['metadata']['optimization_stage']['status']='failed'
    path.write_text(json.dumps(row)+'\n')
    assert s.confirmed_smoke_timeout(cp) is None


def test_api_timeout_recovery_allows_live_scheduler_but_requires_worker_evidence(tmp_path):
    import os
    from scripts import supervise_semantic_validation as s
    cp=tmp_path/'configs/arm.json';run=tmp_path/'experiments/arm'
    dump(cp,{'experiment_name':'arm','output_root':str(run.parent),'task_ids':[40]})
    dump(tmp_path/'arm_health.json',{'issue':'Optimizer failed on task 40: APITimeoutError','runner_pid':99999999})
    (tmp_path/'launcher.pid').write_text(str(os.getpid()))
    row={'task_id':40,'metadata':{'optimization_stage':{'status':'failed'}}}
    result=run/'task_results.jsonl';result.parent.mkdir(parents=True);result.write_text(json.dumps(row)+'\n')
    dump(run/'kernels/040_example/task_result.json',row)
    (run/'kernels/040_example/kernel_function.py').write_text('fixed candidate')
    with pytest.raises(ValueError,match='worker-level'):s.confirmed_smoke_timeout(cp)
    dump(run/'logs/040_example/worker_failures_round_1.json',[{'error_type':'APITimeoutError'}])
    assert s.confirmed_smoke_timeout(cp)['reason']=='confirmed_optimizer_api_timeout'


def test_generated_initial_candidate_is_pinned_for_formal_timeout_recovery(tmp_path):
    from scripts import supervise_semantic_validation as s
    old=tmp_path/'old';kernel=old/'experiments/arm/kernels/040_example/kernel_function.py'
    kernel.parent.mkdir(parents=True);kernel.write_text('generated once')
    memory=old/'memory';memory.mkdir();(memory/'attempts.jsonl').write_text('')
    cp=old/'configs/arm.json'
    dump(cp,{'experiment_name':'arm','starting_kernel_root':None,'memory_dir':str(memory),'optimization_rounds':3,'task_ids':[40,42]})
    batch=tmp_path/'recovery';batch.mkdir()
    timeout={'prefix':[],'run':old/'experiments/arm','kernel':kernel,'task_id':40,
             'health':{},'failed_result':{},'failures':[]}
    config=s.prepare_recovery(batch,cp,timeout,1);cfg=json.loads(config.read_text())
    pinned=Path(cfg['starting_kernel_root'])/'040_example/kernel_function.py'
    assert pinned.read_bytes()==kernel.read_bytes()
    assert cfg['task_ids']==[40,42] and cfg['optimization_rounds']==3
    assert cfg['resume_prefix_dir'] is None
    assert json.loads(cp.read_text())['starting_kernel_root'] is None


def test_fuser_composition_api_timeout_recovers_cached_generation_only(tmp_path):
    from scripts import supervise_semantic_validation as s
    cp=tmp_path/'configs/arm.json';run=tmp_path/'experiments/arm'
    dump(cp,{'experiment_name':'arm','output_root':str(run.parent),'task_ids':[70],
             'optimize':True,'response_cache_dir':str(tmp_path/'cache')})
    dump(tmp_path/'arm_health.json',{'issue':'Infrastructure failure on task 70: Request timed out.','runner_pid':99999999})
    row={'task_id':70,'evaluation_status':'generation_failed'}
    result=run/'task_results.jsonl';result.parent.mkdir(parents=True);result.write_text(json.dumps(row)+'\n')
    evidence=run/'kernels/070_example/kernelagent_result.json'
    dump(evidence,{'success':False,'infrastructure_error':True,'details':{'exception':'APITimeoutError'}})
    timeout=s.confirmed_smoke_timeout(cp)
    assert timeout['kernel'] is None and timeout['prefix']==[]
    assert timeout['reason']=='confirmed_generation_api_timeout_cached_replay'
    dump(evidence,{'success':False,'infrastructure_error':True,'details':{'exception':'ValueError'}})
    assert s.confirmed_smoke_timeout(cp) is None


def test_generation_recovery_keeps_cache_without_inventing_final_candidate(tmp_path):
    from scripts import supervise_semantic_validation as s
    old=tmp_path/'old';memory=old/'memory';memory.mkdir(parents=True)
    cp=old/'configs/arm.json'
    cfg={'experiment_name':'arm','optimize':True,'memory_dir':str(memory),
         'task_ids':[70,71],'response_cache_dir':str(tmp_path/'cache'),
         'starting_kernel_root':None,'generation_timeout_s':5400}
    dump(cp,cfg);batch=tmp_path/'recovery';batch.mkdir()
    timeout={'prefix':[],'run':old/'experiments/arm','kernel':None,'task_id':70,
             'health':{},'failed_result':{},'failures':[],
             'reason':'confirmed_generation_api_timeout_cached_replay'}
    new=s.prepare_recovery(batch,cp,timeout,1);actual=s.read(new)
    assert actual['response_cache_dir']==cfg['response_cache_dir']
    assert actual['starting_kernel_root'] is None
    assert actual['generation_timeout_s']==5400
    evidence=s.read(new.parent.parent/'recovery_evidence.json')
    assert evidence['candidate_sha256'] is None
    assert evidence['generation_recovery_cache']==cfg['response_cache_dir']
