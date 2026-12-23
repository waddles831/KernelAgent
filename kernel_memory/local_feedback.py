"""Bounded current-task observations for semantic selection, never causal labels."""
import copy
import hashlib
import json
import math

from kernel_memory.code_structure import loop_structure

VERSION = 'target-adaptation-feedback-v1'


def feedback_for(attempts, *, task_id, namespace_id):
    """Input is prior optimizer history, not the cross-task memory store.

    Only current-task/current-namespace exposure envelopes bind an observation.
    Declarations stay fallible; no source is automatically rejected.
    """
    records = []
    excluded = 0
    for attempt in attempts:
        m = attempt.get('memory_decision') or {}
        e = m.get('exposure') or {}
        execution = attempt.get('source_execution') or {}
        executed = (attempt.get('candidate_origin') == 'qualified_memory_source'
            and execution.get('protocol') == 'source-slot-v1'
            and execution.get('target_task_id') == task_id
            and execution.get('memory_namespace_id') == namespace_id
            and type(execution.get('source_task_id')) is int
            and execution['source_task_id'] < task_id
            and execution.get('source_sha256') == hashlib.sha256((attempt.get('candidate_source') or '').encode()).hexdigest())
        if executed:
            e = {'task_id':task_id, 'memory_namespace_id':namespace_id,
                 'delivered_source_ids':[execution['source_record_id']]}
        if (not namespace_id or e.get('task_id') != task_id
                or e.get('memory_namespace_id') != namespace_id
                or not e.get('delivered_source_ids')):
            excluded += 1
            continue
        source = attempt.get('candidate_source') or ''
        sha = hashlib.sha256(source.encode()).hexdigest() if source else None
        def latency(key):
            v = attempt.get(key)
            return v if isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 else None
        resource = attempt.get('compiler_resources') or {}
        launches = []
        if sha and resource.get('source_sha256') == sha:
            launches = [{k: v for k, v in launch.items() if k in (
                'kernel', 'registers_per_thread', 'local_memory_bytes_per_thread',
                'shared_bytes', 'num_warps', 'num_stages')}
                for launch in resource.get('launches', [])[:4]]
        records.append({'retrieval_id': e.get('retrieval_id'),
            'round': attempt.get('round_num'), 'worker_id': attempt.get('worker_id'),
            'delivered_source_ids': copy.deepcopy(e['delivered_source_ids']),
            'declaration_status': m.get('status'),
            'declaration': copy.deepcopy(m.get('decision')),
            'candidate_sha256': sha,
            'parent_sha256': hashlib.sha256((attempt.get('parent_source') or '').encode()).hexdigest(),
            'timing_reference_sha256': hashlib.sha256((attempt.get('timing_reference_source') or '').encode()).hexdigest(),
            'before_ms': latency('time_before_ms'), 'after_ms': latency('time_after_ms'),
            'passed_verification': attempt.get('passed_verification'),
            'failure_stage': attempt.get('failure_stage'),
            'candidate_loop_structure': loop_structure(source) if source else None,
            'candidate_compiler_launches': launches})
        if executed:
            records[-1]['executed_source_ids'] = records[-1].pop('delivered_source_ids')
            records[-1]['source_observation_kind'] = 'qualified_source_execution_not_model_delivery'
            records[-1]['source_execution'] = copy.deepcopy(execution)
    total = len(records)
    records = records[-3:]
    result = {'version': VERSION, 'task_id': task_id, 'records': records,
              'eligible_count': total, 'omitted_count': total-len(records),
              'excluded_unbound_count': excluded,
              'scope': 'Prior current-task optimizer observations. Exposure and declarations are not proof of adoption or causal effect. Timing is internal incumbent-relative, not evaluator speedup. Missing data remain unknown. Static local footprint is not dynamic traffic.'}
    while records and len(json.dumps(result, ensure_ascii=False, allow_nan=False)) > 12000:
        records.pop(0)
        result['omitted_count'] += 1
    return result


def ordinary_feedback_for(attempts):
    """Provide the selector with the same task-local history both branches see."""
    from triton_kernel_agent.opt_worker_component.orchestrator.source_feedback import source_feedback

    records = []
    for attempt in attempts[-5:]:
        if ((attempt.get('memory_decision') or {}).get('exposure') or {}).get('delivered_source_ids'):
            continue
        records.append({
            'round': attempt.get('round_num'),
            'passed_verification': attempt.get('passed_verification'),
            'failure_stage': attempt.get('failure_stage'),
            'before_ms': attempt.get('time_before_ms'),
            'after_ms': attempt.get('time_after_ms'),
            'actual_change': source_feedback(attempt.get('parent_source'), attempt.get('candidate_source'), max_chars=800),
        })
    return records
