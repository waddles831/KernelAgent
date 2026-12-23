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


def bind_global_scope(value,global_round_num,worker_id):
    """Only the manager knows beam/global round ownership."""
    if isinstance(value,dict) and value.get('schema_version')==REPORT_SCHEMA_VERSION:
        value['exposure']['global_round_num']=global_round_num
        value['exposure']['worker_id']=worker_id
