from dataclasses import asdict
import json
from pathlib import Path

from kernelbench_runner.config import RunnerConfig
from scripts.prepare_memory_facts_study import EXPOSED_V5, prepare
from scripts.analyze_memory_facts_study import analyze


def prepared(tmp_path):
    config = RunnerConfig(experiment_name='template', model='deepseek-flash',
                           fair_comparison=True, response_cache_dir='placeholder',
                           generation_project_contract=True, num_correct_trials=5)
    template = tmp_path / 'template.json'
    template.write_text(json.dumps(asdict(config)))
    batch = tmp_path / 'study'
    return batch, prepare(batch, template)


def test_factorial_configs_isolate_delivery_and_preserve_private_empty_repetitions(tmp_path):
    batch, plan = prepared(tmp_path)
    assert len(plan['runs']) == 27 and plan['task_executions_planned'] == 162
    assert not set(plan['holdout_primary']).intersection(EXPOSED_V5)
    configs = [json.loads(Path(entry['config']).read_text()) for entry in plan['runs']]
    assert len({c['memory_dir'] for c in configs}) == 27
    assert len({c['response_cache_dir'] for c in configs}) == 27
    assert all(c['memory_namespace_id'] is None and c['resume_prefix_dir'] is None for c in configs)
    assert all(c['memory_distillation_protocol'] == 'mechanism-facts-v1' for c in configs)
    for repeat in (1, 2, 3):
        subset = {entry['arm']: json.loads(Path(entry['config']).read_text()) for entry in plan['runs']
                  if entry['stage'] == 'development' and entry['repeat'] == repeat}
        for selector in ('rule', 'semantic'):
            cases, facts = subset['cases_' + selector], subset['facts_' + selector]
            assert cases['memory_hypothesis_delivery'] is False and facts['memory_hypothesis_delivery'] is True
            ignored = {'experiment_name', 'memory_dir', 'response_cache_dir', 'memory_hypothesis_delivery'}
            assert {k:v for k,v in cases.items() if k not in ignored} == {k:v for k,v in facts.items() if k not in ignored}


def test_analysis_retains_missing_primary_denominator_and_compares_candidate_latencies(tmp_path):
    batch, plan = prepared(tmp_path)
    for arm, latency, baseline in [('facts_semantic', 5, 10), ('cases_semantic', 10, 30)]:
        entry = next(e for e in plan['runs'] if e['stage'] == 'development' and e['repeat'] == 1 and e['arm'] == arm)
        config = json.loads(Path(entry['config']).read_text())
        run = Path(config['output_root']) / config['experiment_name']
        run.mkdir(parents=True)
        records = [{'task_id': task, 'evaluation_status': 'passed', 'correct': True,
                    'speedup': baseline/latency, 'baseline_latency_ms': baseline,
                    'candidate_latency_ms': latency} for task in (1, 14)]
        (run/'task_results.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
    report = analyze(batch, 'development')
    assert report['complete'] is False
    comparison = next(r for r in report['comparisons'] if r['contrast'] == 'facts_semantic/cases_semantic' and r['repeat'] == 1)
    assert comparison['geomean_ratio'] == 2
    assert comparison['planned'] == 3 and comparison['jointly_valid'] == 1 and comparison['unavailable'] == 2
    empty = next(r for r in report['comparisons'] if r['contrast'] == comparison['contrast'] and r['repeat'] == 2)
    assert empty['geomean_ratio'] is None and empty['unavailable'] == 3


def test_budget_continuation_reuses_only_unaffected_completed_controls(tmp_path, monkeypatch):
    from scripts.prepare_memory_facts_budget_continuation import prepare_continuation
    old, plan = prepared(tmp_path)
    (old/'preflight_review_input.json').write_text('{}')
    eligible = next(e for e in plan['runs'] if e['stage']=='development' and e['repeat']==1 and e['arm']=='cases_rule')
    affected = next(e for e in plan['runs'] if e['stage']=='development' and e['repeat']==2 and e['arm']=='cases_semantic')
    (old/'progress.json').write_text(json.dumps({eligible['name']:{'phase':'completed'},affected['name']:{'phase':'completed'}}))
    config = json.loads(Path(eligible['config']).read_text())
    run = Path(config['output_root'])/config['experiment_name']
    run.mkdir(parents=True)
    (run/'config.json').write_text(json.dumps(config))
    (run/'task_results.jsonl').write_text('')
    (old/(eligible['name']+'_audit.json')).write_text('{"passed":true}')
    original = (old/'plan.json').read_bytes()
    monkeypatch.setattr('scripts.prepare_memory_facts_budget_continuation.audit',lambda _: {'passed':True})
    new = tmp_path/'continuation'
    revised = prepare_continuation(old,new,tmp_path/'template.json')
    assert revised['amendment']['reused_unaffected_controls'] == [eligible['name']]
    assert revised['holdout_primary'] == plan['holdout_primary']
    assert len(revised['runs']) == 27
    semantic = next(e for e in revised['runs'] if e['name']==affected['name'])
    assert not semantic.get('reused_evidence')
    revised_config = json.loads(Path(semantic['config']).read_text())
    assert revised_config['memory_semantic_selection_protocol']=='semantic-applicability-v3'
    assert revised_config['memory_namespace_id'] is None
    assert (old/'plan.json').read_bytes() == original
