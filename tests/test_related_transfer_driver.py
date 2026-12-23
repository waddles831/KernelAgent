import json
from pathlib import Path
from scripts.run_related_transfer_study import audit_off,hold


def fixture(tmp_path):
    config={'experiment_name':'off','output_root':str(tmp_path),'task_ids':[1,16,54,59],
            'memory_mode':'off','memory_distillation_protocol':'off','memory_semantic_selection_protocol':'off'}
    run=tmp_path/'off';run.mkdir();(run/'config.json').write_text(json.dumps(config))
    (run/'task_results.jsonl').write_text(''.join(json.dumps({'task_id':t,'metadata':{}})+'\n' for t in config['task_ids']))
    return config,run


def test_real_off_audit_does_not_create_or_require_a_memory_store(tmp_path):
    config,run=fixture(tmp_path)
    assert audit_off(config)['passed']
    assert not (run/'memory').exists()
    (run/'llm_distillation_events.jsonl').write_text('')
    assert 'memory_off_llm_events' in audit_off(config)['issues']


def test_off_audit_retains_coverage_and_ingestion_failures(tmp_path):
    config,run=fixture(tmp_path)
    (run/'task_results.jsonl').write_text(json.dumps({'task_id':1,'metadata':{'memory':{'enabled':True}}})+'\n')
    issues=audit_off(config)['issues']
    assert 'incomplete_outcome_coverage' in issues and 'memory_off_ingestion' in issues


def test_hold_disables_automatic_controller_restart(tmp_path):
    hold(tmp_path,'test')
    assert json.loads((tmp_path/'campaign_hold.json').read_text())['automatic_restart_allowed'] is False
    assert json.loads((tmp_path/'stop_after_task.json').read_text())['reason']=='test'
