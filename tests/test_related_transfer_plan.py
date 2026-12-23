import json
from dataclasses import asdict
from kernelbench_runner.config import RunnerConfig
from scripts.prepare_related_transfer_study import prepare


def test_two_families_three_repetitions_have_independent_fair_configs(tmp_path):
    template=tmp_path/'template.json'
    template.write_text(json.dumps(asdict(RunnerConfig(memory_protocol='quality-v5',
        evaluation_protocol='semantic-v3',invocation_protocol='explicit-state-v1',
        llm_policy='phase-v2',fair_comparison=True))))
    plan=prepare(tmp_path/'study',template)
    configs=[json.loads(open(r['config']).read()) for r in plan['runs']]
    assert len(configs)==9 and plan['holdout_primary']==[16,59]
    assert all(c['task_ids']==[1,16,54,59] and c['optimization_rounds']==3 for c in configs)
    assert len({c['response_cache_dir'] for c in configs})==9
    for c in configs:
        assert all(c[k] is None for k in ['memory_namespace_id','memory_snapshot_dir','resume_prefix_dir','starting_kernel_root'])
        if c['memory_mode']=='off':
            assert c['memory_distillation_protocol']==c['memory_semantic_selection_protocol']=='off'
    for repeat in [1,2,3]:
        rows=[r for r in plan['runs'] if r['repeat']==repeat]
        assert len({r['gpu_id'] for r in rows})==1
        assert {r['arm'] for r in rows}=={'normal','random_history','disabled'}
    assert [next(r for r in plan['runs'] if r['repeat']==i and r['position']==0)['arm'] for i in [1,2,3]]==['normal','random_history','disabled']
    assert not plan['launch_allowed'] and not plan['full_run_allowed']
