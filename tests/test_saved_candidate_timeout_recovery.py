import json
from types import SimpleNamespace

from scripts import validate_semantic_saved_candidates as validator


def test_timeout_is_unresolved_and_next_candidate_still_checked(tmp_path, monkeypatch):
    root=tmp_path/'KernelAgent-memory-v2';root.mkdir()
    monkeypatch.setattr(validator,'ROOT',root)
    def put(path,data):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))
    for name in ('semantic_contract.py','evaluate_one.py','project_test.py'):
        path=root/'kernelbench_runner'/name;path.parent.mkdir(exist_ok=True);path.write_text('# archived source')
    batch=tmp_path/'KernelAgent/runs/batch'
    put(tmp_path/'KernelAgent/runs/active_full_repair.json',{'batch':str(batch)})
    put(root/'runs/active_memory_quality_v4.json',{'batch':str(tmp_path/'unused_plus')})
    for tid in (45,46):
        candidate=batch/'experiments/r01_o_plus_m_minus/kernels'/f'{tid:03d}_task/ModelNew.py'
        candidate.parent.mkdir(parents=True);candidate.write_text('saved candidate')
        put(candidate.parent/'task_result.json',{'artifacts':{'modelnew':str(candidate)}})
        problem=tmp_path/f'KernelBench/KernelBench/level1/{tid}_task.py'
        problem.parent.mkdir(parents=True,exist_ok=True);problem.write_text('original problem')
    killed=[]
    monkeypatch.setattr(validator.os,'killpg',lambda pid,sig:killed.append(pid))
    from scripts import wait_for_idle_gpu
    monkeypatch.setattr(wait_for_idle_gpu,'sample',lambda gpu:SimpleNamespace(compute_pids=[],memory_mib=0))
    class Process:
        def __init__(self,cmd,**kwargs):
            self.timeout='45_task.py' in cmd[cmd.index('--problem')+1]
            self.pid=123456 if self.timeout else 123457
            if not self.timeout:
                result={'correct':True,'runtime_success':True,'metadata':{'correctness_trials':{'results':[
                    {'implementation_sha256':validator.IMPLEMENTATION_SHA256,'passed':True} for _ in range(5)]}}}
                put(__import__('pathlib').Path(cmd[cmd.index('--output')+1]),result)
        def wait(self,timeout=None):
            if self.timeout and timeout is not None:raise validator.subprocess.TimeoutExpired('fake',timeout)
            return 0
    monkeypatch.setattr(validator.subprocess,'Popen',Process)
    ticks=iter(range(0,100,2));monkeypatch.setattr(validator.time,'monotonic',lambda:next(ticks))
    output=root/'out'
    monkeypatch.setattr(validator.sys,'argv',['validate','--output',str(output),'--tasks','45,46','--arms','minus','--case-timeout','1'])
    validator.main()
    audit=json.loads((output/'audit.json').read_text())
    assert audit['complete'] and not audit['all_resolved']
    assert [r['task_id'] for r in audit['rows']]==[45,46]
    assert audit['rows'][0]['correct'] is None
    assert audit['rows'][0]['qualification_status']=='unresolved_timeout'
    assert audit['rows'][1]['correct'] is True
    assert killed==[123456]
