"""Audit direct source executions separately from fallible LLM declarations."""
import hashlib,json,math
from collections import Counter
from pathlib import Path
from kernel_memory.source_implementation import attach_final_sources
from kernel_memory.store import MemoryStore


def rows(path):return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []
def digest_text(text):return hashlib.sha256(text.encode()).hexdigest()
def positive(value):return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>0


def record_issues(record,raw,returned,source,namespace,outer_round,outer_worker):
    issues=[];e=record.get('source_execution') or {}
    if (record.get('candidate_origin')!='qualified_memory_source' or e.get('protocol')!='source-slot-v1'
            or e.get('model_generated') is not False):issues.append('invalid_source_execution_origin')
    if (record.get('memory_namespace_id')!=namespace or e.get('memory_namespace_id')!=namespace
            or source.get('memory_namespace_id')!=namespace):issues.append('foreign_source_execution_namespace')
    if (e.get('target_task_id')!=record.get('task_id') or type(e.get('source_task_id')) is not int
            or e['source_task_id']>=record['task_id'] or source.get('task_id')!=e.get('source_task_id')
            or source.get('record_id')!=e.get('source_record_id')):issues.append('invalid_source_execution_cutoff')
    if (outer_round!=1 or outer_worker!=0 or record.get('round_num')!=1 or record.get('worker_id')!=0
            or e.get('global_round')!=1 or e.get('worker_index')!=0):issues.append('source_execution_outside_reserved_slot')
    sha=e.get('source_sha256');code=raw.get('candidate_source') or ''
    if (not sha or sha!=(source.get('code_evidence') or {}).get('sha256')
            or sha!=(record.get('code_evidence') or {}).get('sha256') or digest_text(code)!=sha
            or record.get('candidate_sha256')!=sha):issues.append('source_execution_code_mismatch')
    if (source.get('verification_contract')!='semantic-v3' or source.get('verification_passed') is not True
            or source.get('invocation_protocol')!='explicit-state-v1'):issues.append('unqualified_executable_source')
    if record.get('memory_decision') is not None or raw.get('memory_decision') is not None:
        issues.append('source_execution_claimed_as_model_report')
    if (raw.get('source_execution')!=e or raw.get('candidate_origin')!='qualified_memory_source'
            or record.get('verification_contract')!='semantic-v3'
            or record.get('invocation_protocol')!='explicit-state-v1'
            or not record.get('verification_test_sha256')
            or raw.get('verification_test_sha256')!=record.get('verification_test_sha256')):
        issues.append('source_execution_raw_evidence_mismatch')
    before=raw.get('time_before_ms');after=raw.get('time_after_ms');passed=raw.get('passed_verification') is True
    if not positive(before):issues.append('invalid_source_incumbent_reference')
    outcome=e.get('outcome')
    if outcome in ('accepted','rejected_no_runtime_gain'):
        accepted=outcome=='accepted'
        if (not passed or not positive(after) or not positive(before) or accepted!=(after<before)
                or bool(raw.get('is_improvement'))!=accepted
                or record.get('verification_passed') is not True
                or not (record.get('measurement') or {}).get('available')):issues.append('invalid_source_acceptance_decision')
    elif outcome=='target_verification_failed':
        if passed or raw.get('failure_stage')!='verification' or (record.get('measurement') or {}).get('available'):
            issues.append('invalid_source_verification_failure')
    elif outcome=='target_timing_failed':
        if not passed or raw.get('failure_stage')!='benchmark' or positive(after) or (record.get('measurement') or {}).get('available'):
            issues.append('invalid_source_timing_failure')
    else:issues.append('missing_source_execution_outcome')
    expected=code if outcome=='accepted' else raw.get('parent_source')
    if returned!=expected:issues.append('source_incumbent_not_preserved')
    return issues


def audit(config):
    run=Path(config['output_root'])/config['experiment_name'];actual=json.loads((run/'config.json').read_text())
    store=MemoryStore(actual['memory_dir'],read_only=True,namespace_id=actual['memory_namespace_id'])
    attempts=store.read_attempts();direct=[r for r in attempts if r.get('source_execution') is not None or r.get('candidate_origin')=='qualified_memory_source']
    issues=[];counts=Counter();raw_map={}
    for path in (run/'logs').glob('*/optimization/optimization_attempts.jsonl'):
        task=int(path.parent.parent.name.split('_')[0])
        for payload in rows(path):
            for raw in payload.get('attempts') or []:
                key=(task,payload.get('round_num'),payload.get('worker_id'),raw.get('round_num'))
                raw_map.setdefault(key,[]).append((payload,raw,path.parent/'workers'/f'w{payload.get("worker_id")}'/f'r{payload.get("round_num")}'))
    sources={r['record_id']:r for r in store.read_task_results()}
    for record in direct:
        counts[record['task_id']]+=1
        if actual.get('memory_source_candidate_protocol')!='source-slot-v1':issues.append('unconfigured_source_execution')
        key=(record['task_id'],record.get('round_num'),record.get('worker_id'),(record.get('provenance') or {}).get('worker_local_round_num'))
        match=raw_map.get(key,[])
        if len(match)!=1:issues.append('missing_or_ambiguous_raw_source_execution');continue
        payload,raw,workdir=match[0];e=record.get('source_execution') or {};source=sources.get(e.get('source_record_id'),{})
        issues.extend(record_issues(record,raw,payload.get('kernel_code'),source,store.namespace_id,payload.get('round_num'),payload.get('worker_id')))
        try:
            loaded=attach_final_sources(store,[{'kind':'task_result','source_id':source['record_id'],'source_task_ids':[source['task_id']],
                'memory_namespace_id':store.namespace_id,'code_evidence':source.get('code_evidence')}],record['task_id'])
            if loaded[0]['source_implementation']['status']!='complete':issues.append('source_artifact_unavailable')
        except (ValueError,KeyError,OSError):issues.append('source_artifact_not_revalidated')
        primary=workdir/'test_kernel.py';problem=workdir/'problem.py'
        if not primary.exists() or digest_text(primary.read_text())!=record.get('verification_test_sha256'):
            issues.append('source_primary_test_artifact_mismatch')
        expected=(record.get('task_features') or {}).get('source_sha256')
        if not problem.exists() or hashlib.sha256(problem.read_bytes()).hexdigest()!=expected:
            issues.append('source_target_problem_artifact_mismatch')
        if list((workdir/'artifacts').glob('*opt_prompt.txt')) or list((workdir/'artifacts').glob('*opt_reply.txt')):
            issues.append('model_proposal_artifact_in_source_slot')
    if any(n>1 for n in counts.values()):issues.append('source_slot_count_exceeded')
    raw_direct=sum(raw.get('source_execution') is not None for values in raw_map.values() for _,raw,_ in values)
    if raw_direct!=len(direct):issues.append('source_execution_ingestion_count_mismatch')
    expected_slots={}
    if actual.get('memory_source_candidate_protocol')=='source-slot-v1':
        from types import SimpleNamespace
        from kernel_memory.store import MemoryConfig
        from kernel_memory.executable_candidate import choose_source
        completed={r['task_id']:r for r in rows(run/'task_results.jsonl')}
        for target in store.read_task_results():
            result=completed.get(target['task_id'],{})
            if not (result.get('metadata') or {}).get('optimization',{}).get('total_rounds'):
                continue
            bridge=SimpleNamespace(enabled=True,phase='optimization',task_id=target['task_id'],store=store,
                task_features=target.get('task_features') or {},compatibility=target.get('compatibility') or {},
                config=MemoryConfig(mode='continual',protocol='quality-v5',retrieval_policy='normal',namespace_id=store.namespace_id,
                    extra={'source_candidate_protocol':'source-slot-v1','source_candidate_slot_allowed':True,
                           'source_candidate_global_round':1,'source_candidate_worker_index':0}))
            try:chosen=choose_source(bridge)
            except (ValueError,KeyError,OSError):issues.append('cannot_reconstruct_source_selection');continue
            if chosen:
                expected_slots[target['task_id']]=chosen['execution']['source_record_id']
                matching=[r for r in direct if r['task_id']==target['task_id']]
                if len(matching)!=1 or (matching[0].get('source_execution') or {}).get('source_record_id')!=expected_slots[target['task_id']]:
                    issues.append('expected_source_slot_not_executed')
    return {'expected_source_records':expected_slots,'passed':not issues,'issues':sorted(set(issues)),'source_slots':len(direct),'per_task':dict(counts),
        'scope':'Source ownership, exact code, reserved slot, target-test artifacts and measured acceptance provenance. Ordinary source failures/regressions remain outcomes; no reasoning, performance benefit or billing claim.'}
