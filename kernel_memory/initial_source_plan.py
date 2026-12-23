"""Read-only qualification/reservation for a future initial-generation source slot.

This module does not execute candidates or enable a runner protocol. In particular,
the current lowest-passing-index generation selector must not consume this plan.
"""
import ast
import copy

from kernel_memory.features import task_similarity
from kernel_memory.source_implementation import attach_final_sources

VERSION = 'initial-source-plan-v1'


def build_plan(bridge, candidate_count, *, protocol='off',
               verification_contract=None, invocation_protocol=None):
    """Reserve at most one existing slot; preserve independent model exploration.

    Qualification establishes owned, unchanged, previously verified code only.
    Operator overlap ranks opportunities, not target ABI/correctness or utility.
    Corrupt evidence raises; missing artifacts are recorded and skipped without
    model calls. No target outcome participates in source selection.
    """
    if type(candidate_count) is not int or candidate_count < 1:
        raise ValueError('candidate_count must be a positive integer')
    if protocol not in ('off', VERSION):
        raise ValueError('Unknown initial-source planning protocol')
    plan = {
        'protocol': protocol, 'status': 'disabled', 'candidate_count': candidate_count,
        'model_seed_count': candidate_count, 'source_candidate': None,
        'unavailable_sources': [], 'runtime_enabled': False,
    }
    if protocol == 'off':
        return plan
    if candidate_count < 2:
        raise ValueError('Initial source slot requires an independent model slot')
    if (verification_contract != 'semantic-v3'
            or invocation_protocol != 'explicit-state-v1'):
        raise ValueError('Initial source slot requires semantic-v3/explicit-state-v1')
    if (bridge is None or not bridge.enabled or bridge.config is None
            or bridge.phase != 'generation'
            or bridge.config.protocol != 'quality-v5'
            or bridge.config.normalized_mode() != 'continual'
            or bridge.config.retrieval_policy != 'normal'):
        raise ValueError('Initial source slot requires normal continual generation memory')
    if (not bridge.config.namespace_id
            or bridge.store.namespace_id != bridge.config.namespace_id
            or type(bridge.task_id) is not int or bridge.task_id < 1):
        raise ValueError('Invalid initial-source owner/target')
    plan['status'] = 'no_qualified_source'
    ops = set(bridge.task_features.get('op_hints') or [])
    key = bridge.compatibility.get('compatibility_key')
    if not ops or not key:
        return plan
    eligible = []
    for record in bridge.store.read_task_results():
        features = record.get('task_features') or {}
        if (record.get('memory_namespace_id') != bridge.config.namespace_id
                or type(record.get('task_id')) is not int
                or not 1 <= record['task_id'] < bridge.task_id
                or record.get('verification_passed') is not True
                or record.get('verification_contract') != verification_contract
                or record.get('invocation_protocol') != invocation_protocol
                or (record.get('compatibility') or {}).get('compatibility_key') != key
                or not ops.intersection(features.get('op_hints') or [])):
            continue
        eligible.append((task_similarity(bridge.task_features, features), record))
    eligible.sort(key=lambda pair: (-pair[0], -pair[1]['task_id'], pair[1]['record_id']))
    for score, record in eligible:
        item = {'kind': 'task_result', 'source_id': record['record_id'],
                'source_task_ids': [record['task_id']],
                'memory_namespace_id': bridge.config.namespace_id,
                'code_evidence': record.get('code_evidence')}
        qualified = attach_final_sources(bridge.store, [item], bridge.task_id)[0]['source_implementation']
        reason = qualified.get('reason')
        if qualified['status'] == 'complete':
            try:
                tree = ast.parse(qualified['source'])
                has_wrapper = any(isinstance(node, ast.FunctionDef)
                                  and node.name == 'kernel_function' for node in tree.body)
                reason = None if has_wrapper else 'no_top_level_kernel_function'
            except SyntaxError:
                reason = 'source_syntax_error'
        if reason:
            plan['unavailable_sources'].append({'source_record_id': record['record_id'],
                                                'reason': reason})
            continue
        plan.update(status='reserved_pending_target_validation', model_seed_count=candidate_count - 1)
        plan['source_candidate'] = {
            'source': qualified['source'], 'candidate_index': candidate_count - 1,
            'candidate_origin': 'qualified_memory_source',
            'source_execution': {
                'protocol': VERSION, 'phase': 'generation', 'model_generated': False,
                'memory_namespace_id': bridge.config.namespace_id,
                'source_task_id': record['task_id'], 'target_task_id': bridge.task_id,
                'source_record_id': record['record_id'],
                'source_sha256': qualified['source_sha256'], 'selection_similarity': score,
                'outcome': 'not_executed', 'refinement_budget': 0,
            },
        }
        # A consumer must implement this contract, not merely insert a seed.
        plan['required_selection'] = 'all_planned_candidates_target_verified_and_timed'
        plan['required_cost_accounting'] = ['model_calls', 'tokens', 'compile_autotune', 'target_measurements']
        break
    return copy.deepcopy(plan)
