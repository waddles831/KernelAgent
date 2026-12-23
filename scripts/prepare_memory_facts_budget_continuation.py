"""Prospective v3 continuation; reuse only completed unaffected control evidence."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.audit_memory_facts_run import audit
from scripts.prepare_memory_facts_study import prepare


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_continuation(old, new, template):
    old, new = Path(old).resolve(), Path(new).resolve()
    original = json.loads((old/'plan.json').read_text())
    progress = json.loads((old/'progress.json').read_text())
    plan = prepare(new,template,semantic_protocol='semantic-applicability-v3')
    assert plan['development_primary'] == original['development_primary']
    assert plan['holdout_primary'] == original['holdout_primary']
    old_entries = {entry['name']:entry for entry in original['runs']}
    reused = []
    for entry in plan['runs']:
        before = old_entries[entry['name']]
        cp = Path(before['config'])
        config = json.loads(cp.read_text())
        if (progress.get(entry['name'],{}).get('phase') != 'completed'
                or config['memory_semantic_selection_protocol'] != 'off'):
            continue
        checked = audit(config)
        if not checked['passed']:
            raise ValueError('Completed unaffected evidence failed re-audit')
        run = Path(config['output_root'])/config['experiment_name']
        artifacts = [cp,run/'config.json',run/'task_results.jsonl',
                     old/(entry['name']+'_audit.json'),old/'preflight_review_input.json']
        artifacts.extend(path for path in (run/'memory').rglob('*') if path.is_file())
        new_config = Path(entry['config'])
        archive = new/'unused_new_control_specs'
        archive.mkdir(exist_ok=True)
        new_config.rename(archive/new_config.name)
        entry.update(config=str(cp),sha256=sha(cp),reused_evidence={
            'source_batch':str(old),'source_run':str(run),
            'reason':'Completed semantic-off control; semantic budget repair is on an unexecuted branch for this arm. Reuse is explicit, not a new independent repeat or imported runtime memory.',
            'artifacts':{str(path):sha(path) for path in artifacts}})
        reused.append(entry['name'])
    plan['amendment'] = {
        'cause':'Confirmed full semantic-prompt accounting defect; old model retrieval failed before request, not performance-triggered resampling.',
        'source_batch':str(old),'old_plan_sha256':sha(old/'plan.json'),
        'reused_unaffected_controls':reused,
        'retained_failed_semantic_evidence':str(old/'analysis/semantic_budget_failure'),
        'affected_semantic_arms':'All cases_semantic/facts_semantic use v3, fresh own empty namespace/cache, original planned seeds/tasks. No v2 semantic trajectory enters v3 primary effects.',
        'source_identity_caveat':'Reused controls have original frozen bundle. Generator/optimizer/evaluator/distiller behavior must be verified unchanged; only semantic-only budget/dispatch and acceptance changes allowed. Disclose mixed source bundles and temporal repair boundary.',
        'no_history_import':'Completed evidence is reused for analysis only; never injected into another trajectory memory.',
        'new_executions_required':plan['task_executions_planned']-6*len(reused),
        'not_new_repetitions':'Reused rows count once in their original repeat, never as extra independent observations.'}
    (new/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    return plan


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--old',type=Path,required=True)
    parser.add_argument('--new',type=Path,required=True)
    parser.add_argument('--template',type=Path,required=True)
    args=parser.parse_args()
    plan=prepare_continuation(args.old,args.new,args.template)
    print(json.dumps(plan['amendment'],indent=2))


if __name__=='__main__':main()
