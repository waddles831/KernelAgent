"""One owned qualified source candidate can consume an existing optimizer slot."""
from kernel_memory.features import task_similarity
from kernel_memory.source_implementation import attach_final_sources

VERSION = 'source-slot-v1'


def scheduled_worker_kwargs(kwargs, global_round, worker_index):
    payload = kwargs.get('memory_config') or {}
    if payload.get('source_candidate_protocol', 'off') == 'off':
        return kwargs
    if payload['source_candidate_protocol'] != VERSION:
        raise ValueError('Unknown executable-source protocol')
    result = dict(kwargs)
    result['memory_config'] = dict(payload,
        source_candidate_slot_allowed=global_round == 1 and worker_index == 0,
        source_candidate_global_round=global_round,
        source_candidate_worker_index=worker_index)
    return result


def choose_source(bridge):
    if not bridge.enabled or bridge.config is None:
        return None
    extra = bridge.config.extra
    if (bridge.config.retrieval_policy != 'normal' or bridge.config.protocol != 'quality-v5'
            or bridge.config.normalized_mode() != 'continual' or bridge.phase != 'optimization'
            or extra.get('source_candidate_protocol', 'off') != VERSION
            or extra.get('source_candidate_slot_allowed') is not True
            or extra.get('source_candidate_global_round') != 1
            or extra.get('source_candidate_worker_index') != 0):
        return None
    target_ops = set(bridge.task_features.get('op_hints') or [])
    key = bridge.compatibility.get('compatibility_key')
    if not target_ops or not key:
        return None
    eligible = []
    for record in bridge.store.read_task_results():
        features = record.get('task_features') or {}
        if (record.get('memory_namespace_id') != bridge.config.namespace_id
                or type(record.get('task_id')) is not int or record['task_id'] >= bridge.task_id
                or record.get('verification_passed') is not True
                or record.get('verification_contract') != 'semantic-v3'
                or record.get('invocation_protocol') != 'explicit-state-v1'
                or (record.get('compatibility') or {}).get('compatibility_key') != key
                or not target_ops.intersection(features.get('op_hints') or [])):
            continue
        eligible.append((task_similarity(bridge.task_features, features), record))
    eligible.sort(key=lambda pair:(-pair[0], -pair[1]['task_id'], pair[1]['record_id']))
    if not eligible:
        return None
    score, record = eligible[0]
    item = {'kind':'task_result', 'source_id':record['record_id'],
            'source_task_ids':[record['task_id']], 'memory_namespace_id':bridge.config.namespace_id,
            'code_evidence':record.get('code_evidence')}
    qualified = attach_final_sources(bridge.store, [item], bridge.task_id)[0]['source_implementation']
    if qualified['status'] != 'complete':
        return None
    return {'source':qualified['source'], 'execution':{
        'protocol':VERSION, 'source_record_id':record['record_id'],
        'source_task_id':record['task_id'], 'target_task_id':bridge.task_id,
        'memory_namespace_id':bridge.config.namespace_id,
        'source_sha256':qualified['source_sha256'], 'global_round':1, 'worker_index':0,
        'selection_similarity':score, 'model_generated':False,
        'measurement_basis':'existing_optimizer_incumbent_reference',
        'scope':'Earlier owned qualified final code. Target correctness and timing must decide acceptance; source qualification/operator similarity is not transfer proof.'}}
