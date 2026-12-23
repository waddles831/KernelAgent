import json
from pathlib import Path
from scripts.watch_active_l1_paths import update


def test_stable_result_link_follows_recovery_config(tmp_path):
    def put(path,row):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(row))
    root=tmp_path/'root';anchor=tmp_path/'original';anchor.mkdir();batch=tmp_path/'batch';cp=batch/'configs/plus.json'
    put(root/'runs/active_semantic_m_plus_full.json',{'batch':str(batch),'source_batch':str(anchor)})
    put(batch/'plan.json',{'runs':[{'name':'plus','config':str(cp),'optimize':True}]})
    put(cp,{'output_root':str(batch/'experiments'),'experiment_name':'plus','memory_dir':str(batch/'memory')})
    first=update(root);assert Path(first['arms']['plus']['stable_result_link']).resolve()==batch/'experiments/plus'
    recovery=batch/'recovery/configs/plus.json';put(recovery,{'output_root':str(batch/'recovery/experiments'),'experiment_name':'plus','memory_dir':str(batch/'recovery/memory')})
    put(batch/'arm_recoveries/plus/status.json',{'config':str(recovery),'health':{'completed':75,'total':100,'issue':None}})
    second=update(root);assert (anchor/'current_o_plus_m_plus').resolve()==batch/'recovery/experiments/plus'
    assert second['arms']['plus']['completed']==75
    assert json.loads(cp.read_text())['output_root']==str(batch/'experiments')


def test_hold_is_visible_even_when_last_health_was_running(tmp_path):
    def put(path,row):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(row))
    root=tmp_path/'root';campaign=tmp_path/'campaign';campaign.mkdir();cp=campaign/'configs/plus.json'
    put(root/'runs/active_semantic_m_plus_full.json',{'batch':str(campaign),'source_batch':str(campaign),'execution':'flat-arm-controller-v1'})
    put(campaign/'plan.json',{'runs':[{'name':'plus','config':str(cp),'optimize':True}]})
    put(cp,{'output_root':str(campaign/'experiments'),'experiment_name':'plus','memory_dir':str(campaign/'memory')})
    put(campaign/'campaign_hold.json',{'automatic_restart_allowed':False})
    update(root)
    assert json.loads((campaign/'phase.json').read_text())['phase']=='held_for_failure_audit'
