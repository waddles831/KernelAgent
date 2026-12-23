import hashlib
import json
from pathlib import Path
from scripts.supervise_l1_overnight import confirmed_timeout,optimized,prepare_recovery


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))

def record(tid,success=True,status='passed'):
    return {'task_id':tid,'agent_success':True,'evaluation_status':status,'metadata':{'optimization':{'success':success,'optimized':success,'total_rounds':3 if success else None}}}


def test_timeout_recovery_preserves_ordinary_failure_and_candidate_budget(tmp_path,monkeypatch):
    import kernelbench_runner.config
    monkeypatch.setattr(kernelbench_runner.config.RunnerConfig,'from_json',lambda p:type('Checked',(),{'validate':lambda self:None})())
    root=tmp_path/'repo';old=root/'runs/old';old.mkdir(parents=True);arms=[]
    for optimize in (True,False):
        name='plus' if optimize else 'control';cfg={'output_root':str(old/'experiments'),'experiment_name':name,'task_ids':list(range(1,101)),'optimization_rounds':3,'llm_policy':'phase-v1','candidate_count':4,'search_budget':5,'gpu_id':3,'memory_mode':'off','resume_prefix_dir':str(old/'prefixes/control')}
        cp=old/'configs'/f'{name}.json';write(cp,cfg);arms.append({'name':name,'config':str(cp),'optimize':optimize,'memory_mode':'off','inherited_tasks':0 if optimize else 100})
        source=old/'experiments/plus' if optimize else old/'prefixes/control';results=[record(i,success=(i!=3 or not optimize),status='runtime_failed' if i==2 else 'passed') for i in range(1,4 if optimize else 101)]
        for row in results:
            d=source/'kernels'/f'{row["task_id"]:03d}_task';write(d/'task_result.json',row);(d/'kernel_function.py').write_text(f'def kernel_function(x): return x+{row["task_id"]}')
        (source/'task_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
    write(old/'plus_health.json',{'runner_pid':None,'issue':'Optimizer failed on task 3: APITimeoutError: Request timed out.','runner_exit_code':2})
    failure=old/'experiments/plus/logs/003_task/optimization/worker_failures_round_001.json';write(failure,[{'error_type':'APITimeoutError'}])
    for f in ('ncu_probe.py','task_type_manifest.json','watch_full.py'):(old/f).write_text('{}')
    plan={'runs':arms};write(old/'plan.json',plan);locator=root/'runs/active_full_repair.json';write(locator,{'batch':str(old),'source_batch':'original'})
    timeout=confirmed_timeout(old,arms[0]);assert timeout['task_id']==3
    new=prepare_recovery(root,locator,old,plan,timeout);p=json.loads((new/'plan.json').read_text());assert all(a['memory_mode']=='off' for a in p['runs'])
    prefix=[json.loads(l) for l in (new/'prefixes/plus/task_results.jsonl').read_text().splitlines()];assert len(prefix)==2 and prefix[1]['evaluation_status']=='runtime_failed'
    cfg=json.loads((new/'configs/plus.json').read_text());assert (cfg['candidate_count'],cfg['search_budget'],cfg['optimization_rounds'],cfg['llm_policy'])==(4,5,3,'phase-v1')
    pin=next(Path(cfg['starting_kernel_root']).glob('*/kernel_function.py'));assert pin.read_bytes()==timeout['kernel'].read_bytes()
    assert json.loads(locator.read_text())['batch']==str(new)
    write(old/'plus_health.json',{'runner_pid':None,'issue':'Optimizer failed on task 3: candidate compilation failed','runner_exit_code':2})
    assert confirmed_timeout(old,arms[0]) is None


def test_incomplete_optimizer_is_invalid_even_when_evaluation_passes():
    assert not optimized(record(72,False))
    assert optimized(record(76,status='runtime_failed'))


def test_live_runner_never_causes_duplicate_restart(tmp_path,monkeypatch):
    import scripts.supervise_l1_overnight as supervisor
    write(tmp_path/'plus_health.json',{'runner_pid':123,'issue':'Optimizer failed on task 72: APITimeoutError: Request timed out.'})
    monkeypatch.setattr(supervisor,'alive',lambda pid: True)
    assert supervisor.confirmed_timeout(tmp_path,{'name':'plus'}) is None
