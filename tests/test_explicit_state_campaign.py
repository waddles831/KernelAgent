import json
from dataclasses import asdict
from pathlib import Path
from kernelbench_runner.config import RunnerConfig
from scripts import run_explicit_state_campaign as c


def test_new_campaign_is_four_fresh_arms_and_only_issue_task_regression(tmp_path,monkeypatch):
    root=tmp_path/'KernelAgent-memory-v2';root.mkdir();monkeypatch.setattr(c,'ROOT',root)
    old=tmp_path/'KernelAgent/runs/l1_2x2_full_v10_20261020T022739Z_2743523';old.mkdir(parents=True)
    dataset=tmp_path/'KernelBench';(dataset/'KernelBench/level1').mkdir(parents=True)
    arms=[]
    for optimize in [False,True]:
        for memory in ['off','continual']:
            name=f'r01_o_{"plus" if optimize else "minus"}_m_{"plus" if memory=="continual" else "minus"}'
            cfg=RunnerConfig(experiment_name=name,kernelbench_path=str(dataset),model='deepseek-flash',api_base_url='https://api.deepseek.com',api_key_env='DEEPSEEK_API_KEY',task_ids=list(range(1,101)),optimize=optimize,memory_mode=memory,fair_comparison=True,response_cache_dir=str(tmp_path/'old_cache'))
            cp=old/f'{name}.json';cp.write_text(json.dumps(asdict(cfg)));arms.append({'name':name,'config':str(cp),'optimize':optimize,'memory_mode':memory})
    (old/'plan.json').write_text(json.dumps({'runs':arms,'task_ids':list(range(1,101))}))
    for f in ['ncu_probe.py','watch_full.py','task_type_manifest.json']:(old/f).write_text('fixture')
    monkeypatch.setattr(c.subprocess,'check_output',lambda *a,**kw:'test-commit')
    output=root/'runs/new';c.prepare(output)
    full=json.loads((output/'full/plan.json').read_text());assert len(full['runs'])==4
    stores=[]
    for arm in full['runs']:
        cfg=json.loads(Path(arm['config']).read_text());assert cfg['task_ids']==list(range(1,101))
        assert cfg['invocation_protocol']=='explicit-state-v1' and cfg['llm_policy']=='phase-v2'
        assert cfg['starting_kernel_root'] is None and cfg['resume_prefix_dir'] is None
        assert cfg['agent_test_timeout_s']==900 and cfg['evaluation_timeout_s']==1200
        assert not Path(cfg['memory_dir']).exists()
        stores.append(cfg['memory_dir'])
    assert len(set(stores))==4
    regression=json.loads((output/'validation/plan.json').read_text());assert regression['task_ids']==[39,40,45,56,79,80,82,97]
    assert len(regression['runs'])==2
    assert json.loads(Path(regression['runs'][0]['config']).read_text())['response_cache_dir']!=json.loads(Path(full['runs'][0]['config']).read_text())['response_cache_dir']
