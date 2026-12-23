"""Gate a fresh quality-v2 run on evidence integrity, not speedup quality."""
import argparse
import hashlib
import json
from pathlib import Path


def records(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def semantic_evidence_issues(config, tasks, attempts, summaries, retrievals):
    """Independent strict gate; legacy campaigns retain their original contract."""
    if config.get('evaluation_protocol', 'legacy') not in ('semantic-v2','semantic-v3'):
        return []
    issues=[]
    evidence={r.get('record_id',r.get('summary_id')):r for r in tasks+attempts+summaries}
    def check(record):
        if config.get('invocation_protocol')=='explicit-state-v1' and record.get('invocation_protocol')!='explicit-state-v1':
            issues.append('unqualified_invocation_evidence')
        if record.get('verification_contract')!=config['evaluation_protocol']:
            issues.append('unqualified_semantic_evidence')
        favorable=record.get('correctness_status') in ('internal_passed','project_passed')
        if favorable and record.get('verification_passed') is not True:
            issues.append('missing_semantic_pass')
        if record.get('phase')=='optimization' and record.get('verification_passed') is True and not record.get('verification_test_sha256'):
            issues.append('missing_semantic_test_hash')
    for record in tasks+[a for a in attempts if a.get('phase')=='optimization']:
        if (record.get('kind')=='task_result'
            and record.get('correctness_status') not in ('internal_passed','project_passed')
            and not record.get('code_evidence')
            and not record.get('artifacts',{}).get('kernel_function')
            and not record.get('measurement',{}).get('available')):
            continue  # A code-free failed task is archived, never qualified for reuse.
        # No implementation exists to verify after an empty/incomplete response.
        # Keep this raw failure archived; referenced/retrieved records below still
        # require actual semantic provenance and cannot use this exception.
        if (record.get('phase')=='optimization'
            and record.get('provenance',{}).get('failure_stage')=='generation'
            and record.get('correctness_status')=='internal_failed'
            and not record.get('code_evidence')
            and not record.get('measurement',{}).get('available')):
            continue
        check(record)
    for summary in summaries:
        check(summary)
        if summary.get('verification_passed') is not True:
            continue  # Archived negative/mixed summaries remain valid evidence.
        for ref in summary.get('support_ids',[]):
            source=evidence.get(ref,{})
            check(source)
            if source.get('verification_passed') is not True:
                issues.append('unqualified_semantic_summary_support')
    for query in retrievals:
        if query.get('query_task_features',{}).get('verification_contract')!=config['evaluation_protocol']:
            issues.append('unqualified_semantic_query')
        for item in query.get('retrieved',[]):
            source=evidence.get(item.get('source_id'),{})
            if item.get('kind')=='summary' and source.get('verification_passed') is not True:
                issues.append('unqualified_semantic_summary_retrieved')
            for ref in set(item.get('evidence_ids',[])+[item.get('source_id')]):
                check(evidence.get(ref,{}))
    return issues


def audit(config):
    run=Path(config['output_root'])/config['experiment_name'];store=Path(config['memory_dir'])
    tasks=records(store/'task_results.jsonl');attempts=records(store/'attempts.jsonl');retrievals=records(store/'retrieval_log.jsonl');summaries=records(store/'summaries.jsonl');results=records(run/'task_results.jsonl')
    issues=semantic_evidence_issues(config,tasks,attempts,summaries,retrievals);expected=config['task_ids'];ids=[r['task_id'] for r in results]
    if ids!=expected:issues.append('incomplete_run')
    if [r['task_id'] for r in tasks]!=expected:issues.append('incomplete_store')
    if not all(r.get('memory_protocol')==config['memory_protocol'] for r in tasks+attempts+summaries):issues.append('wrong_memory_protocol')
    all_records={r.get('record_id',r.get('summary_id')):r for r in tasks+attempts+summaries}
    if len(all_records)!=len(tasks+attempts+summaries):issues.append('duplicate_evidence_ids')
    for r in tasks:
        f=r['task_features'];runtime=f.get('runtime') or {}
        if not f.get('op_hints') or runtime.get('status')!='factory_observed':issues.append(f'missing_features:{r["task_id"]}')
        if r['correctness_status']=='project_passed':
            if not r.get('code_evidence'):issues.append(f'missing_verified_code:{r["task_id"]}')
            if r.get('runtime_probe_matches_evaluation') is not True:issues.append(f'factory_vs_evaluator_mismatch:{r["task_id"]}')
            source=Path(r['artifacts']['kernel_function']).read_text()
            if hashlib.sha256(source.encode()).hexdigest()!=r['code_evidence']['sha256']:issues.append('source_hash_mismatch')
    for r in results:
        opt=r['metadata'].get('optimization',{})
        if config['optimize'] and r.get('agent_success') and (not opt.get('success') or opt.get('total_rounds')!=config['optimization_rounds']):issues.append(f'incomplete_optimizer:{r["task_id"]}')
    measured=[a for a in attempts if a['phase']=='optimization' and a['measurement']['available']]
    for a in attempts:
        if a['phase']!='optimization':continue
        if not a.get('code_evidence') and a['provenance'].get('failure_stage')!='generation':issues.append(f'missing_attempt_code:{a["record_id"]}')
        if a['measurement']['available'] and a['correctness_status'] not in ('internal_passed','project_passed'):issues.append('unverified_measurement')
    if config['memory_protocol'] in ('quality-v3','quality-v4'):
        for a in attempts:
            if a['phase']!='optimization':continue
            before=a.get('before_state') or {}
            if not before:issues.append('missing_pre_action_state')
            parent=(a.get('code_evidence') or {}).get('parent_sha256')
            if parent and parent!=before.get('source_sha256'):issues.append('state_source_mismatch')
        state_queries=[r for r in retrievals if r['query'].get('phase')=='optimization']
        if config['optimize'] and not state_queries:issues.append('no_state_queries')
        for r in state_queries:
            if r.get('_retrieval_stats',{}).get('retrieval_basis')!='profile_state':issues.append('operator_fallback_in_optimization')
            for item in r['retrieved']:
                if not item.get('state_match'):issues.append('unmatched_state_retrieved')
                if item.get('kind')=='task_result':issues.append('final_program_used_as_optimization_state')
    if config['memory_protocol']=='quality-v4':
        for a in attempts:
            if a['phase']!='optimization':continue
            if a.get('code_evidence') and not a.get('actual_change'):issues.append('missing_actual_change')
            if a.get('effect_evidence',{}).get('reliable_gain_established'):issues.append('unsupported_reliable_gain_claim')
            if a.get('before_state',{}).get('version')!='bottleneck-state-v2':issues.append('unnormalized_primary_state')
        for summary in summaries:
            if summary.get('confidence')!=0 or summary.get('lesson_status')!='conditional_implementation_case':issues.append('unconfirmed_strategy_promoted')
        for r in retrievals:
            seen=set()
            for item in r['retrieved']:
                if seen.intersection(item.get('evidence_ids',[])):issues.append('duplicate_underlying_evidence')
                seen.update(item.get('evidence_ids',[]))
            if r['query'].get('phase')=='optimization':
                matching=[a for a in attempts if a['phase']=='optimization' and a['task_id']==r['task_id'] and a['round_num']==r['round_num'] and a['worker_id']==r['worker_id']]
                if not matching or not any(a.get('before_state')==r['query'].get('performance_state') for a in matching):issues.append('retrieval_attempt_round_state_mismatch')
            context=r.get('prompt_context','').lower()
            if 'proposed_action_not_causal_proof=' in context:issues.append('raw_proposal_injected')
    for r in retrievals:
        text=r.get('prompt_context','')
        if r.get('prompt_sha256')!=hashlib.sha256(text.encode()).hexdigest():issues.append('prompt_hash_mismatch')
        for item in r['retrieved']:
            if f"[source_id={item['source_id']}]" not in text:issues.append('logged_item_not_in_prompt')
            for ref in item.get('evidence_ids',[]):
                if ref not in all_records:issues.append('missing_reference')
                elif all_records[ref].get('task_id',-1)>=r['task_id']:issues.append('same_or_future_task_reference')
        if text and r.get('worker_id') is not None:
            task_dir=next((run/'logs').glob(f"{r['task_id']:03d}_*"),None)
            prompts=list(task_dir.rglob('*opt_prompt.txt')) if task_dir else []
            if not any(text in p.read_text() for p in prompts):issues.append('retrieval_not_delivered_to_optimizer_prompt')
    for s in summaries:
        for ref in s['support_ids']+s['counterexample_ids']:
            if ref not in all_records:issues.append('summary_missing_reference')
    nonempty=sum(bool(r['retrieved']) for r in retrievals)
    if config['optimize'] and not measured:issues.append('no_measured_optimization_evidence')
    if len(tasks)>1 and not nonempty:issues.append('no_actual_cross_task_retrieval')
    return {'issues':sorted(set(issues)),'passed':not issues,'tasks':len(tasks),'optimization_attempts':sum(a['phase']=='optimization' for a in attempts),'measured_optimization_attempts':len(measured),'summaries':len(summaries),'queries':len(retrievals),'nonempty_queries':nonempty,'code_bearing_contexts':sum(any(marker in r.get('prompt_context','') for marker in ('actual code excerpt','actual statement excerpts')) for r in retrievals),'scope':'Evidence/data-flow gate. Poor performance and correctly recorded ordinary candidate failures are retained; this does not prove learning benefit.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();r=audit(json.loads(a.config.read_text()));a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));return 0 if r['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
