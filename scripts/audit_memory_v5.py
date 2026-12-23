"""Evidence gate for v5: attribution, applicable retrieval, and honest adoption."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


def run_queries(run, store, config):
    """Read held-out delivery artifacts without ingesting them into memory."""
    records = store.read_retrievals()
    if not config.get('memory_folds'):
        return records
    by_id = {r['retrieval_id']: r for r in records}
    paths = list((run/'kernels').glob('*/generation_memory_retrievals.jsonl'))
    paths += list((run/'logs').glob('*/optimization/optimization_retrievals.jsonl'))
    for path in sorted(paths):
        if path.is_symlink():raise ValueError('External query artifact')
        for query in rows(path):
            if query.get('task_id') not in config['task_ids'] or query.get('memory_namespace_id') != store.namespace_id:
                raise ValueError('Foreign query artifact')
            key = query['retrieval_id']
            if key in by_id and by_id[key] != query:raise ValueError('Conflicting query artifacts')
            by_id[key] = query
    return list(by_id.values())


def query_view(config, run, query, store):
    """Reopen exactly the owned fold snapshot visible at this evaluation."""
    if not config.get('memory_folds'):
        return store, None
    from kernel_memory.store import MemoryStore
    positions = {task: i for i, task in enumerate(config['task_ids'])}
    current = query['task_id']
    expected = [task for fold in config['memory_folds']
                if max(positions[t] for t in fold) < positions[current] for task in fold]
    root = (run/'memory_snapshots').resolve()
    manifests = [json.loads(p.read_text()) for p in root.glob('*.json') if not p.is_symlink()]
    matches = [b for b in manifests if b['memory_version'] == query['memory_version']]
    if len(matches) != 1:raise ValueError('Missing or ambiguous query snapshot')
    binding = matches[0]; directory = Path(binding['path'])
    if directory.is_symlink() or directory.resolve().parent != root:
        raise ValueError('External query snapshot')
    entries = list(directory.rglob('*'))
    if any(p.is_symlink() for p in entries):raise ValueError('External query snapshot file')
    actual = {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in entries if p.is_file()}
    if actual != binding['files']:raise ValueError('Query snapshot hash mismatch')
    view = MemoryStore(directory, read_only=True, namespace_id=store.namespace_id)
    ids = [r['task_id'] for r in view.read_task_results()]
    if (ids != expected or ids != binding['task_ids'] or view.memory_version() != query['memory_version']
            or view.owner.get('origin_run_dir') != str(run.resolve())):
        raise ValueError('Query snapshot schedule/owner mismatch')
    return view, frozenset(ids)


def rendered_metadata(query,item):
    """Recover only explicitly rendered fields from old, hash-pinned logs.

    This never edits the store or invents full experience/conditions. Missing
    metadata in an old serialization is distinct from an actual legacy source.
    """
    text=query.get('prompt_context','')
    if hashlib.sha256(text.encode()).hexdigest()!=query.get('prompt_sha256'):
        raise ValueError('untrusted_prompt_hash')
    if not text.startswith('CROSS-TASK EXPERIENCE quality-v5:'):
        raise ValueError('not_a_v5_rendered_prompt')
    sid=item['source_id']
    matches=list(re.finditer(r'^\[source_id=([^\]]+)\] role=([^;\n]+); task=(\d+)\s*$',text,re.M))
    selected=[(i,m) for i,m in enumerate(matches) if m.group(1)==sid]
    if len(selected)!=1:raise ValueError('missing_or_duplicate_rendered_source')
    i,m=selected[0];block=text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)]
    app=re.search(r'^applicability=(\{[^\n]+\})$',block,re.M)
    change=re.search(r'^transformation_kind=([^;\n]+); actual_change=',block,re.M)
    if not app or not change:raise ValueError('incomplete_rendered_metadata')
    return {'experience':{'version':'quality-v5','task_id':int(m.group(3)),
            'role':m.group(2),'transformation':{'kind':change.group(1)}},
            'applicability':json.loads(app.group(1)),
            'metadata_provenance':'exact_hash_verified_rendered_prompt_partial_fields'}


def audit(config):
    run=Path(config['output_root'])/config['experiment_name']
    actual=json.loads((run/'config.json').read_text()) if (run/'config.json').exists() else config
    if actual.get('memory_namespace_id'):config=dict(config,memory_dir=actual['memory_dir'],memory_namespace_id=actual['memory_namespace_id'])
    store=Path(config['memory_dir'])
    tasks=rows(run/'task_results.jsonl');attempts=rows(store/'attempts.jsonl');queries=rows(store/'retrieval_log.jsonl');issues=[];missing=0;invalid=0
    if actual.get('memory_folds'):
        from kernel_memory.store import MemoryStore
        queries = run_queries(run, MemoryStore(store, read_only=True, namespace_id=actual['memory_namespace_id']), actual)
    namespace=config.get('memory_namespace_id')
    if namespace:
        from kernel_memory.ownership import owner
        value=owner(store,namespace)
        if store.resolve()!=run.resolve()/'memory' or value['origin_experiment_name']!=config['experiment_name']:issues.append('memory_not_owned_by_runtime')
        if any(r.get('memory_namespace_id')!=namespace for r in rows(store/'task_results.jsonl')+attempts+queries+rows(store/'summaries.jsonl')):issues.append('foreign_namespace_record')
    by_query={q['retrieval_id']:q for q in queries};observability={'not_applicable':0,'not_generated':0,'reported_with_delivery':0,'missing_with_delivery':0,'invalid_with_delivery':0,'unavailable':0,'legacy_reports':0,'executed_source_not_model_report':0}
    def inspect_report(decision):
        if decision.get('schema_version')!=2:observability['legacy_reports']+=1;return
        exposure=decision.get('exposure') or {};q=by_query.get(exposure.get('retrieval_id'))
        if namespace and exposure.get('memory_namespace_id')!=namespace:issues.append('adoption_namespace_mismatch')
        if decision.get('status')=='unavailable':observability['unavailable']+=1;issues.append('adoption_delivery_unavailable');return
        if not q or exposure.get('context_sha256')!=q.get('prompt_sha256') or exposure.get('delivered_source_ids')!=[x['source_id'] for x in q['retrieved']]:issues.append('adoption_exposure_mismatch');return
        from kernel_memory.parent_relative import dispositions, binding_errors
        evidence_errors = binding_errors(q['retrieved'], namespace_id=namespace, task_id=q['task_id'], parent_sha256=decision.get('parent_code_sha256'))
        evidence_errors += dispositions((decision.get('raw_model_report') or {}).get('decision'), q['retrieved'])
        if evidence_errors and decision.get('status') == 'reported':
            issues.append('unvalidated_parent_proposal_report')
        if decision['status']=='not_generated':
            if decision.get('candidate_available') is not False:issues.append('adoption_false_generation_failure')
            observability['not_generated']+=1
        elif decision['status']=='not_applicable':
            if q['retrieved']:issues.append('adoption_skipped_despite_delivery')
            observability['not_applicable']+=1
        elif q['retrieved'] and decision['status'] in ('reported','missing','invalid'):observability[decision['status']+'_with_delivery']+=1
        else:issues.append('invalid_adoption_exposure_status')
    if [r['task_id'] for r in tasks]!=config['task_ids']:issues.append('incomplete_run')
    for a in attempts:
        if a.get('memory_protocol')!='quality-v5':issues.append('wrong_protocol')
        if a.get('phase')!='optimization':continue
        state=a.get('before_state') or {};meta=state.get('profile_attribution') or {}
        if state.get('status')=='observed':
            if state.get('version')!='bottleneck-state-v3' or not meta.get('capture_complete') or not meta.get('duration_known') or meta.get('selected_duration_fraction',0)<.8:issues.append('unqualified_observed_profile')
        e=a.get('experience')
        if a.get('code_evidence') and not e:issues.append('missing_conditional_experience')
        if e and e.get('reliable_gain_established'):issues.append('raw_case_promoted_without_external_validation')
        if a.get('source_execution') is not None or a.get('candidate_origin')=='qualified_memory_source':
            observability['executed_source_not_model_report']+=1
            continue  # Independently checked below, never salvaged as an LLM report.
        decision=a.get('memory_decision') or {};missing+=decision.get('status')=='missing';invalid+=decision.get('status')=='invalid'
        inspect_report(decision)
        if decision.get('status') not in ('reported','missing','invalid','not_applicable','not_generated','unavailable'):issues.append('missing_adoption_observability')
    for task in rows(store/'task_results.jsonl'):
        decision=task.get('memory_decision') or {}
        if decision.get('schema_version')==2:inspect_report(decision)
    delivered=0;reconstructed=0
    for q in queries:
        prior = None
        if actual.get('memory_folds'):
            try:_, prior = query_view(actual, run, q, MemoryStore(store, read_only=True, namespace_id=namespace))
            except (ValueError, KeyError, OSError) as exc:
                issues.append('invalid_query_snapshot:' + str(exc));continue
        text=q.get('prompt_context','');phase=q['query']['phase'];policy=q.get('_retrieval_stats',{}).get('retrieval_policy','normal')
        if hashlib.sha256(text.encode()).hexdigest()!=q['prompt_sha256']:issues.append('prompt_hash_mismatch')
        if policy=='disabled' and (text or q['retrieved']):issues.append('disabled_retrieval_not_empty')
        seen=set();negative=0
        for item in q['retrieved']:
            if namespace and item.get('memory_namespace_id')!=namespace:issues.append('foreign_retrieved_namespace')
            if not isinstance(item.get('experience'),dict) or not isinstance(item.get('applicability'),dict):
                try:
                    item={**item,**rendered_metadata(q,item)};reconstructed+=1
                except (ValueError,KeyError,TypeError):
                    issues.append('missing_v5_retrieval_metadata');continue
            delivered+=1;e=item.get('experience') or {}
            if e.get('version')!='quality-v5':issues.append('legacy_experience_injected')
            source_task = e.get('task_id',q['task_id'])
            if source_task == q['task_id'] or (source_task not in prior if prior is not None else source_task >= q['task_id']):issues.append('same_or_future_task')
            if policy=='normal' and not item.get('applicability',{}).get('eligible'):issues.append('inapplicable_normal_retrieval')
            key=(e.get('task_id'),e.get('transformation',{}).get('kind'))
            if key in seen:issues.append('duplicate_task_transform')
            seen.add(key);negative+=e.get('role')=='counterexample'
            if '[source_id='+item['source_id']+']' not in text:issues.append('retrieval_not_in_rendered_prompt')
        if negative>1:issues.append('negative_slots_exceeded')
        if phase=='optimization' and text:
            taskdir=next((run/'logs').glob(f'{q["task_id"]:03d}_*'))
            if not any(text in p.read_text() for p in taskdir.rglob('*opt_prompt.txt')):issues.append('context_not_delivered')
    if actual.get('memory_source_candidate_protocol', 'off')!='off' or observability['executed_source_not_model_report']:
        from scripts.audit_executable_source_slots import audit as audit_sources
        source_audit=audit_sources(actual)
        issues.extend(source_audit['issues'])
    else:source_audit=None
    return {'source_execution_checks':source_audit,'passed':not issues,'issues':sorted(set(issues)),'tasks':len(tasks),'optimization_attempts':sum(a.get('phase')=='optimization' for a in attempts),'queries':len(queries),'delivered_items':delivered,'rendered_metadata_recoveries':reconstructed,'missing_decisions':missing,'invalid_decisions':invalid,'adoption_observability':observability,'adoption_observability_passed':None if observability['legacy_reports'] else not any(observability[k] for k in ('missing_with_delivery','invalid_with_delivery','unavailable')),'adoption_claim_scope':'Self-report only; actual changes and measurements are separate. Missing/invalid reports retained, no extra model retry. Legacy reports are not regraded.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(json.loads(a.config.read_text()));a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));return 0 if r['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
