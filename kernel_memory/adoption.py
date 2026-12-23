"""Separate trusted current exposure from optional, fallible model declarations."""
import hashlib
import json
import re
import copy

REPORT_SCHEMA_VERSION=2
MARKER='MEMORY_DECISION_JSON:'


def strip_inherited_reports(text):
    """Prompt-copy hygiene only: never mutate candidate/evidence files."""
    return re.sub(r'(?m)^[ \t]*# MEMORY_DECISION_JSON:.*(?:\n|$)','',text)


def retrieve_scoped(bridge,**kwargs):
    before=len(bridge.retrieval_records)
    try:context=bridge.build_context(**kwargs)
    except Exception as exc:return None,None,type(exc).__name__+': '+str(exc)
    if len(bridge.retrieval_records)!=before+1:return context,None,'missing_or_ambiguous_new_delivery_record'
    return context,copy.deepcopy(bridge.retrieval_records[-1]),None


def instructions(source_ids):
    ids=list(source_ids)
    if not ids:
        return ('CURRENT CROSS-TASK RETRIEVAL: empty. No memory adoption report is required. '
                'Continue using local attempts/reflections as normal optimization feedback; '
                'they and inherited code comments are not current cross-task retrieval. '
                'Do not invent source IDs or copy an old MEMORY_DECISION_JSON comment.\n')
    example={'memory_decision':{'decision':'reject_all','items':[{'source_id':sid,'decision':'reject','reason':'explain the concrete mismatch','planned_change':'','preconditions_checked':[]} for sid in ids]}}
    return ('CURRENT CROSS-TASK SOURCE IDS: '+json.dumps(ids)+'\n'
            'Report exactly ONE # MEMORY_DECISION_JSON: JSON comment inside the returned Python code. '
            'Do not emit a separate JSON fence. Cover every current ID exactly once with adopt, adapt or reject. '
            'Overall decision: adopt, adapt or reject_all. Give a concrete reason; adopt/adapt also require '
            'a specific planned_change and a nonempty list preconditions_checked (include unknowns). '
            'You may reject all. Continue using local attempts/reflections normally; only exclude them '
            'and IDs inherited from parent code from this cross-task source report. '
            'Example below illustrates format only; choose actions from actual applicability, not this example:\n'
            '# MEMORY_DECISION_JSON: '+json.dumps(example,separators=(',',':'))+'\n'
            'Intent is not implementation or causal proof. Actual source changes and measurements are recorded separately.\n')


def _declarations(text):
    comments=re.findall(r'(?m)^[ \t]*# MEMORY_DECISION_JSON:[ \t]*(.+)$',text)
    fences=re.findall(r'```json\s*(.*?)```',text,re.S|re.I)
    found=[];malformed=0
    for mode,blocks in [('code_comment',comments),('legacy_json_fence',fences)]:
        for block in blocks:
            try:
                value=json.loads(block)
                if isinstance(value,dict) and 'memory_decision' in value:found.append((mode,value['memory_decision']))
            except (ValueError,TypeError):
                if mode=='code_comment' or 'memory_decision' in block:malformed+=1
    return found,malformed


def declaration(text,source_ids):
    from kernel_memory.experience_v5 import parse_decision
    found,malformed=_declarations(text);ids=set(source_ids)
    if not found:return {'status':'invalid' if malformed else 'missing','errors':['malformed_json' if malformed else 'no_structured_decision'],'decision':None,'serialization_count':0}
    canonical={json.dumps(value,sort_keys=True) for _,value in found}
    if len(canonical)!=1:return {'status':'invalid','errors':['conflicting_structured_decisions'],'decision':None,'declarations':[value for _,value in found],'serialization_count':len(found)}
    value=found[0][1]
    if not isinstance(value,dict):return {'status':'invalid','errors':['malformed_decision'],'decision':value,'serialization_count':len(found)}
    if isinstance(value.get('items'),list) and any(isinstance(v,dict) and not isinstance(v.get('source_id'),str) for v in value['items']):
        return {'status':'invalid','errors':['invalid_source_id_type'],'decision':value,'serialization_count':len(found)}
    result=parse_decision('```json\n'+json.dumps({'memory_decision':value})+'\n```',ids)
    errors=list(result['errors']);unknown=[];duplicate=[];seen=set()
    if malformed:errors.append('malformed_structured_report')
    for item in value.get('items',[]) if isinstance(value,dict) and isinstance(value.get('items'),list) else []:
        if not isinstance(item,dict):continue
        sid=item.get('source_id')
        if not isinstance(sid,str):errors.append('invalid_source_id_type');continue
        if sid not in ids:unknown.append(sid)
        if sid in seen:duplicate.append(sid)
        seen.add(sid)
        if not isinstance(item.get('reason'),str) or not item['reason'].strip():errors.append('invalid_reason')
        elif item['reason'].strip().lower() in ('explain the concrete mismatch','why applicable or rejected','reason','...'):errors.append('placeholder_reason')
        if item.get('decision') in ('adopt','adapt'):
            checks=item.get('preconditions_checked')
            if not isinstance(item.get('planned_change'),str) or not item['planned_change'].strip():errors.append('invalid_planned_change')
            if not isinstance(checks,list) or not checks or any(not isinstance(v,str) or not v.strip() for v in checks):errors.append('invalid_preconditions')
    missing=sorted(ids-seen)
    if missing:errors.append('missing_source_dispositions')
    result.update(status='invalid' if errors else 'reported',errors=sorted(set(errors)),unknown_source_ids=sorted(set(unknown)),duplicate_source_ids=sorted(set(duplicate)),missing_source_ids=missing,serialization_count=len(found),serialization_modes=sorted({mode for mode,_ in found}))
    return result


def report(text,delivery,*,assembled_prompt=None,worker_local_round_num=None,retrieval_error=None,parent_source='',candidate_available=True):
    delivery=delivery or {};ids=[i['source_id'] for i in delivery.get('retrieved',[])]
    raw=declaration(text,ids)
    exposure={'retrieval_id':delivery.get('retrieval_id'),'task_id':delivery.get('task_id'),
              'memory_namespace_id':delivery.get('memory_namespace_id'),
              'phase':delivery.get('query',{}).get('phase'),'global_round_num':delivery.get('round_num') if delivery.get('query',{}).get('phase')=='generation' else None,
              'worker_local_round_num':worker_local_round_num,'worker_id':delivery.get('worker_id'),
              'delivered_source_ids':ids,'context_sha256':delivery.get('prompt_sha256'),
              'assembled_prompt_sha256':hashlib.sha256(assembled_prompt.encode()).hexdigest() if assembled_prompt is not None else None,
              'retrieval_error':retrieval_error}
    if retrieval_error:status='unavailable';errors=['retrieval_failed']
    elif not delivery:status='unavailable';errors=['missing_delivery_record']
    elif not candidate_available:status='not_generated';errors=[]
    elif not ids:status='not_applicable';errors=[]
    else:status=raw['status'];errors=raw['errors']
    from kernel_memory.parent_relative import dispositions, binding_errors
    proposal_errors = dispositions(raw.get('decision'), delivery.get('retrieved', [])) if ids and candidate_available else []
    proposal_errors += binding_errors(delivery.get('retrieved', []), namespace_id=delivery.get('memory_namespace_id'), task_id=delivery.get('task_id'), parent_sha256=hashlib.sha256(parent_source.encode()).hexdigest() if parent_source else None)
    if proposal_errors and status not in ('unavailable', 'not_generated'):
        status='invalid';errors=sorted(set(errors+proposal_errors))
    inherited=[]
    for _,value in _declarations(parent_source)[0]:
        if isinstance(value,dict) and isinstance(value.get('items'),list):
            inherited.extend(v['source_id'] for v in value['items'] if isinstance(v,dict) and isinstance(v.get('source_id'),str))
    return {'schema_version':REPORT_SCHEMA_VERSION,'status':status,'errors':errors,
            'candidate_available':candidate_available,
            'decision':raw.get('decision') if ids and status=='reported' else None,
            'exposure':exposure,'raw_model_report':raw,
            'reply_sha256':hashlib.sha256(text.encode()).hexdigest(),
            'parent_code_sha256':hashlib.sha256(parent_source.encode()).hexdigest() if parent_source else None,
            'parent_declared_source_ids':sorted(set(inherited)),
            'scope':'Current retrieval only. Empty does not prove absence of inherited memory influence. Self-report is not proof of implementation or causality.'}


def compare_implementation(report, delivery, parent_source, candidate_source):
    """Attribute matching code, and preserve the scope of amended experiments."""
    from kernel_memory.parent_relative import apply_changes, parent_for
    from kernel_memory.semantics import actual_change, normalized_source

    target = parent_for(parent_source, delivery['memory_namespace_id'], delivery['task_id'])
    if normalized_source(candidate_source) is None:
        return []
    decisions = (report.get('decision') or {}).get('items', [])
    proposed = {item['source_id']: item.get('semantic_adaptation_proposal') or {}
                for item in delivery.get('retrieved', [])}
    comparisons = []
    for item in decisions:
        if item['decision'] not in ('adopt', 'adapt'):
            continue
        sid = item['source_id']
        changes = (proposed[sid].get('parent_relative_evidence') or {}).get('changes')
        if not changes:
            continue
        planned = apply_changes(target, changes)
        difference = actual_change(planned, candidate_source)
        comparisons.append({
            'source_id': sid,
            'status': 'matches_selected_edit' if not difference['changed'] else 'differs_from_selected_edit',
            'difference_action_key': difference['action_key'],
            'difference_summary': difference['summary'],
            'difference_excerpt': difference['diff'][:600],
            'scope': 'Comparison to the selector edit. An amended or combined edit has its own measured outcome.',
        })
    return comparisons


def has_paired_source_gain(item):
    """Qualify a specific measured source transition for a new target trial."""
    experience = item.get('experience') or {}
    timing = experience.get('paired_source_timing') or {}
    ratios = timing.get('candidate_over_parent') or []
    return (experience.get('role') == 'implementation_case'
            and bool(experience.get('parent_sha256')) and bool(experience.get('candidate_sha256'))
            and timing.get('parent_sha256') == experience['parent_sha256']
            and timing.get('candidate_sha256') == experience['candidate_sha256']
            and len(ratios) == 2 and all(type(value) in (float, int) and 0 < value < 1 for value in ratios))


def rank_literal_proposals(packet, decisions):
    """Prefer exact matches to an isolated, measured tile edit over bundled rewrites."""
    from kernel_memory.experience_v5 import transformation_kind
    from kernel_memory.parent_relative import apply_changes
    from kernel_memory.semantics import source_facts

    def changed_tiles(before, after):
        return {name: (before[name], after[name]) for name in before.keys() & after.keys()
                if before[name] != after[name]}

    target = packet['target']
    target_ops = set(target['task_features']['experience_conditions']['ops'])
    parent = target['parent_relative_evidence']
    parent_source = target['candidate_source']
    original_tiles = source_facts(parent_source)['static_constants']
    by_id = {item['source_id']: item for item in packet['candidates']}
    ranked = []
    for decision in decisions:
        if decision['decision'] != 'adapt':
            continue
        item = by_id[decision['source_id']]
        if not has_paired_source_gain(item):
            continue
        experience = item['experience']
        source_ops = set(experience['conditions'].get('ops') or [])
        same_ops = bool(target_ops and source_ops == target_ops)
        candidate = apply_changes(parent, decision['parent_relative_evidence']['changes'])
        isolated_target_tile = transformation_kind(parent_source, candidate) == 'tile_configuration'
        if isolated_target_tile and target_ops and source_ops and not target_ops.intersection(source_ops):
            continue
        isolated_match = False
        transformation = experience['transformation']
        if same_ops and isolated_target_tile and transformation['kind'] == 'tile_configuration':
            updates = transformation.get('parameter_updates') or {}
            source_tiles = changed_tiles(updates.get('before', {}), updates.get('after', {}))
            target_tiles = changed_tiles(original_tiles, source_facts(candidate)['static_constants'])
            isolated_match = len(source_tiles) == 1 and source_tiles == target_tiles
        ranked.append(((isolated_match, same_ops), decision['source_id']))
    ranked.sort(key=lambda row: row[0], reverse=True)
    return [source_id for _, source_id in ranked]


def execute_proposal(delivery, parent_source, round_num):
    """Apply the selected edit to its exact parent, recording execution instead of intent."""
    from kernel_memory.parent_relative import apply_changes, identity, parent_for, validate
    from kernel_memory.semantics import normalized_source

    items = delivery.get('retrieved') or []
    if not items:
        return None
    item, = items
    proposal = item['semantic_adaptation_proposal']
    source_id = item['source_id']
    if proposal.get('source_id') != source_id or proposal.get('decision') != 'adapt' or not has_paired_source_gain(item):
        raise ValueError('Literal target trial requires one measured source and its adaptation')
    parent = parent_for(parent_source, delivery['memory_namespace_id'], delivery['task_id'])
    edit = proposal['parent_relative_evidence']
    validate(edit, parent, 'adapt')
    candidate = apply_changes(parent, edit['changes'])
    normalized = normalized_source(candidate)
    if normalized is None or normalized == normalized_source(parent_source):
        raise ValueError('Literal target trial requires a changed executable candidate')
    record = report('', delivery, worker_local_round_num=round_num, parent_source=parent_source)
    record.update(status='executed_edit', errors=[], raw_model_report=None, reply_sha256=None,
                  implementation=[{'source_id': source_id, 'status': 'matches_selected_edit'}],
                  proposal_execution={'source_id': source_id, 'proposal_sha256': identity(proposal),
                                      'candidate_sha256': hashlib.sha256(candidate.encode()).hexdigest()},
                  scope='The runtime applied the selector edit. Its correctness and value are measured on this target.')
    return candidate, record


def bind_global_scope(value,global_round_num,worker_id):
    """Only the manager knows beam/global round ownership."""
    if isinstance(value,dict) and value.get('schema_version')==REPORT_SCHEMA_VERSION:
        value['exposure']['global_round_num']=global_round_num
        value['exposure']['worker_id']=worker_id
