import json
from pathlib import Path

import pytest

from kernelbench_runner.resume_prefix import seed_prefix


def make_prefix(tmp_path, ids):
    root=tmp_path/'prefix'
    rows=[{'task_id':t,'evaluation_status':'passed'} for t in ids]
    for row in rows:
        path=root/'kernels'/f"{row['task_id']:03d}_task"
        path.mkdir(parents=True)
        (path/'task_result.json').write_text(json.dumps(row))
    (root/'task_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return root


def test_prefix_preserves_evidence_and_returns_only_completed_ids(tmp_path):
    source=make_prefix(tmp_path,[1,2]);dest=tmp_path/'new';dest.mkdir()
    before=(source/'task_results.jsonl').read_bytes()
    assert seed_prefix(source,dest,[1,2,3])=={1,2}
    assert (dest/'task_results.jsonl').read_bytes()==before
    assert (dest/'kernels/001_task').is_symlink()
    assert not (dest/'kernels/003_task').exists()
    assert (source/'task_results.jsonl').read_bytes()==before


def test_prefix_rejects_nonprefix_and_conflicting_artifact(tmp_path):
    source=make_prefix(tmp_path,[1,2]);dest=tmp_path/'new';dest.mkdir()
    with pytest.raises(ValueError,match='initial selected'):
        seed_prefix(source,dest,[2,1,3])
    (source/'kernels/002_task/task_result.json').write_text(json.dumps({'task_id':2,'evaluation_status':'oom'}))
    with pytest.raises(ValueError,match='disagreement'):
        seed_prefix(source,dest,[1,2,3])
    assert not (dest/'task_results.jsonl').exists()


def test_missing_prefix_is_a_noop(tmp_path):
    assert seed_prefix(None,tmp_path,[1,2])==set()


def test_versioned_prefix_cannot_relabel_old_protocol(tmp_path):
    source=make_prefix(tmp_path,[1]);dest=tmp_path/'new';dest.mkdir()
    identity={'evaluation_protocol':'semantic-v3','memory_protocol':'quality-v5'}
    with pytest.raises(ValueError,match='Missing prefix protocol'):
        seed_prefix(source,dest,[1],required_protocols=identity)
    (source/'prefix_protocols.json').write_text(json.dumps(dict(identity,evaluation_protocol='semantic-v2')))
    with pytest.raises(ValueError,match='protocol mismatch'):
        seed_prefix(source,dest,[1],required_protocols=identity)
    assert not (dest/'task_results.jsonl').exists()
    (source/'prefix_protocols.json').write_text(json.dumps(identity))
    assert seed_prefix(source,dest,[1],required_protocols=identity)=={1}


def blocked_fixture(tmp_path):
    from kernelbench_runner.config import RunnerConfig
    from kernel_memory.ownership import initialize_run_memory
    from kernel_memory.store import MemoryStore
    from kernel_memory.online_distillation import consolidate_task
    from kernelbench_runner.runner import _blocked_snapshot
    cfg = RunnerConfig(experiment_name='arm', output_root=str(tmp_path),
        task_ids=[53,2,21,8,47,48], memory_folds=[[53,2],[8,47]],
        memory_held_out_ids=[21,48], memory_mode='continual', memory_protocol='quality-v5',
        memory_distillation_protocol='mechanism-facts-v1', evaluation_protocol='semantic-v3',
        llm_policy='phase-v2', pause_after_task_id=21)
    cfg.validate()
    run = tmp_path/'arm'; run.mkdir(); (run/'kernels').mkdir(); (run/'logs').mkdir()
    initialize_run_memory(cfg,run)
    (run/'config.json').write_text(json.dumps(cfg.public_dict()))
    (run/'run_started.json').write_text(json.dumps({'time':100,'run_id':'arm'}))
    store = MemoryStore(cfg.memory_dir,namespace_id=cfg.memory_namespace_id)
    snapshots={}; _blocked_snapshot(store,run,snapshots)
    calls=[]
    def model(prompt):
        packet=json.loads(prompt.split('EVIDENCE:\n')[1]);rid=packet['records'][0]['record_id']
        calls.append(packet['records'][0]['task_id'])
        return json.dumps({'hypotheses':[{'mechanism':'mask may need padding',
            'fact_ids':[packet['fact_catalog'][0]['fact_id']],
            'transformation':'check neutral element','preconditions':['padding exists'],
            'failure_boundaries':['operator dependent'],'alternative_explanations':['wrong axis'],
            'discriminating_test':'vary mask','unknowns':['actual cause']}]}),{}
    def finish(task):
        row={'task_id':task,'evaluation_status':'passed'}
        path=run/'kernels'/f'{task:03d}_task';path.mkdir();(path/'task_result.json').write_text(json.dumps(row))
        with (run/'task_results.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if task not in cfg.memory_held_out_ids:
            store.append_task_results([{'record_id':f'final{task}','task_id':task,'correctness_status':'project_failed'}])
            consolidate_task(store,task,model,protocol=cfg.memory_distillation_protocol)
    for task in (53,2):finish(task)
    _blocked_snapshot(store,run,snapshots)
    finish(21)
    (run/'llm_distillation_events.jsonl').write_text(json.dumps({'transport':{'call_id':'fixture'},
        'status':'completed','usage':{'total_tokens':1234}})+'\n')
    problems=[]
    for task in cfg.task_ids:
        path=tmp_path/f'{task}_task.py';path.write_text('fixture problem');problems.append(path)
    return cfg,run,store,problems,calls,finish


def test_blocked_in_place_keeps_distillation_snapshots_costs_and_skips_prefix(tmp_path,monkeypatch):
    from kernelbench_runner.resume_prefix import save_blocked_checkpoint,restore_blocked_checkpoint,planned_pause
    from kernelbench_runner.config import RunnerConfig
    from kernelbench_runner import runner
    cfg,run,store,problems,calls,finish=blocked_fixture(tmp_path)
    first=save_blocked_checkpoint(cfg,run,problems)
    assert first['completed_task_ids']==[53,2,21] and first['next_task_id']==8
    assert first['cumulative_cost']['observed_usage']['total_tokens']==1234
    original_distillation=(run/'memory/distillation/task_053/response.txt').read_bytes()
    namespace=cfg.memory_namespace_id
    assert planned_pause(run,cfg.public_dict(),[{'task_id':t} for t in [53,2,21]])
    resumed=RunnerConfig.from_json(run/'resume_config.json')
    saved=restore_blocked_checkpoint(resumed,run,problems)
    assert resumed.memory_namespace_id==namespace and saved['run_started']['time']==100
    assert saved['snapshots'][-1]['task_ids']==[53,2]
    from kernel_memory.integration import MemoryBridge
    binding=saved['snapshots'][-1]
    monkeypatch.setenv('KERNELAGENT_RUN_DIR',str(run))
    monkeypatch.setenv('KERNELAGENT_MEMORY_NAMESPACE_ID',namespace)
    bridge=MemoryBridge({'mode':'continual','protocol':'quality-v5',
        'namespace_id':namespace,'store_dir':binding['path'],'run_id':'arm',
        'task_id':8,'blocked_snapshot':binding})
    assert bridge.prior_task_ids==frozenset({53,2}) and 21 not in bridge.prior_task_ids
    # Exercise the real runner's skip loop, stopping before its first new task.
    monkeypatch.setattr(runner,'_l1_task_map',lambda root:dict(zip(cfg.task_ids,problems)))
    monkeypatch.setattr(runner,'_prepare_environment',lambda config:{})
    reached=[]
    def boundary(stop,root,task,*,gpu_id,admission_wait=None):
        reached.append(task);raise RuntimeError('fixture reached new task before GPU')
    monkeypatch.setattr('kernelbench_runner.campaign_budget.check_task_boundary',boundary)
    monkeypatch.setattr('kernel_memory.ownership.initialize_run_memory',lambda *a:pytest.fail('must not allocate new memory'))
    with pytest.raises(RuntimeError,match='reached new task'):
        runner.run_experiment(resumed)
    assert reached==[8] and calls==[53,2]
    import fcntl
    with (tmp_path/'.arm.runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(RuntimeError,match='live runner'):
            runner.run_experiment(resumed)
    # A later clean boundary retains the same namespace and original artifacts.
    for task in (8,47):finish(task)
    second=save_blocked_checkpoint(cfg,run,problems)
    again=RunnerConfig.from_json(run/'resume_config.json')
    saved=restore_blocked_checkpoint(again,run,problems)
    assert saved['next_task_id']==48 and calls==[53,2,8,47]
    assert again.memory_namespace_id==namespace
    assert (run/'memory/distillation/task_053/response.txt').read_bytes()==original_distillation
    assert [r['task_id'] for r in store.read_task_results()]==[53,2,8,47]
    assert not (run/'memory/distillation/task_021').exists()
    assert first['cumulative_cost']==second['cumulative_cost']
    # Rebuild the next immutable snapshot with old indices occupied: no collision.
    cache={b['memory_version']:b for b in saved['snapshots']}
    from kernelbench_runner.runner import _blocked_snapshot
    next_snapshot=_blocked_snapshot(store,run,cache)
    assert next_snapshot['task_ids']==[53,2,8,47]
    assert Path(next_snapshot['path']).name=='2'


def test_blocked_recovery_rejects_partial_fold_changed_state_and_configuration(tmp_path):
    from kernelbench_runner.resume_prefix import save_blocked_checkpoint,restore_blocked_checkpoint
    from kernelbench_runner.config import RunnerConfig
    cfg,run,store,problems,calls,finish=blocked_fixture(tmp_path)
    save_blocked_checkpoint(cfg,run,problems)
    resumed=RunnerConfig.from_json(run/'resume_config.json')
    resumed.random_seed+=1
    with pytest.raises(ValueError,match='configuration: random_seed'):
        restore_blocked_checkpoint(resumed,run,problems)
    resumed=RunnerConfig.from_json(run/'resume_config.json')
    evidence=run/'memory/distillation/task_053/response.txt';original=evidence.read_bytes()
    evidence.write_text('modified')
    with pytest.raises(ValueError,match='evidence/accounting changed'):
        restore_blocked_checkpoint(resumed,run,problems)
    evidence.write_bytes(original)
    finish(8)
    with pytest.raises(ValueError,match='complete block'):
        save_blocked_checkpoint(cfg,run,problems)
    cfg.pause_after_task_id=8
    with pytest.raises(ValueError,match='complete prequential'):
        cfg.validate()


def test_script_monitor_pins_its_own_checkout_without_launching(tmp_path):
    import subprocess
    import sys
    root=Path(__file__).resolve().parents[1]
    code=('import runpy;runpy.run_path('+repr(str(root/'scripts/monitor_l1_run.py'))+
          ',run_name="__offline_check__");import kernelbench_runner.resume_prefix as m;'
          'assert callable(m.planned_pause);print(m.__file__)')
    result=subprocess.check_output([sys.executable,'-c',code],cwd=tmp_path,text=True)
    assert Path(result.strip()).resolve()==root/'kernelbench_runner/resume_prefix.py'
