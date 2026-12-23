"""Replay complete source delivery against qualified owned code and selection artifacts."""
import json
from pathlib import Path
from kernel_memory.distillation import digest
from kernel_memory.source_context import PROTOCOLS, render
from kernel_memory.source_implementation import attach_final_sources


def check_query(query,store,run,semantic_records,budget,max_items=3):
    prior = None
    config_path = run/'config.json'
    if config_path.exists():
        from scripts.audit_memory_v5 import query_view
        config = json.loads(config_path.read_text())
        store, prior = query_view(config, run, query, store)
    meta=query.get('_retrieval_stats') or {};delivery=meta.get('source_context') or {}
    path=Path(delivery.get('artifact','')).resolve();root=(run/'source_contexts').resolve()
    roots = [root]
    if config_path.exists() and config.get('memory_folds') and 'memory_hypothesis_control' not in config:
        roots.append((run/'memory_snapshots'/'source_contexts').resolve())
    if not any(r in path.parents for r in roots):raise ValueError('External source delivery artifact')
    value=json.loads((path/'input.json').read_text())
    if (value['protocol'] not in PROTOCOLS or value['protocol'] != delivery.get('protocol')
            or (config_path.exists() and 'memory_source_context_protocol' in config
                and value['protocol'] != config['memory_source_context_protocol'])
            or value['memory_namespace_id']!=store.namespace_id
            or value['target_task_id']!=query['task_id'] or value['budget_chars']!=budget
            or digest(value)!=delivery.get('input_sha256') or path.name!=digest(value)):
        raise ValueError('Source delivery input identity mismatch')
    selection=meta.get('semantic_selection') or {}
    ids=[i['source_id'] for i in value['items']]
    if ids!=selection.get('selected_ids',[]):raise ValueError('Source delivery selected IDs changed')
    if selection:
        selected_path=Path(selection.get('artifact','')).resolve()
        if str(selected_path) not in semantic_records:raise ValueError('Missing source delivery selection')
        packet=json.loads((selected_path/'input.json').read_text())
        candidates={i['source_id']:i for i in packet['candidates']}
        decisions=semantic_records[str(selected_path)][1]
        proposals={r['source_id']:r for r in decisions}
        from kernel_memory.experience_v5 import diversify
        eligible=[dict(candidates[r['source_id']],experience=candidates[r['source_id']].get('experience') or {
                    'task_id':r['source_id'],'role':'implementation_case','transformation':{'kind':'unknown'}})
                  for r in decisions if r['decision']=='adapt']
        expected=[i['source_id'] for i in diversify(eligible,max_items)]
        if ids!=expected:raise ValueError('Source delivery does not match canonical selected candidates')
        if (config_path.exists() and 'memory_hypothesis_control' in config
                and config.get('memory_distillation_protocol', 'off') != 'off'
                and config.get('memory_hypothesis_delivery', True)):
            import copy
            from kernel_memory.online_distillation import attach_hypotheses
            replay = copy.deepcopy(value['items'])
            attach_hypotheses(store, replay, query['task_id'], prior_task_ids=prior,
                              control=config['memory_hypothesis_control'],
                              exact_code_links=any('hypothesis_code_binding' in i for i in value['items']))
            for original, checked in zip(value['items'], replay):
                if any(original.get(k) != checked.get(k) for k in ('distilled_hypotheses', 'hypothesis_control', 'hypothesis_code_binding')):
                    raise ValueError('Source hypothesis association/content changed')
        for item in value['items']:
            candidate=candidates[item['source_id']]
            is_final=(candidate.get('source_implementation') or {}).get('version')=='qualified-final-source-v1'
            if (item.get('kind')=='task_result')!=is_final:
                raise ValueError('Source delivery final/change kind mismatch')
            if (item.get('memory_namespace_id')!=store.namespace_id
                    or item.get('source_task_ids')!=candidate['source_task_ids']
                    or item.get('experience')!=candidate['experience']
                    or item.get('code_evidence')!=candidate['code_evidence']
                    or (item.get('source_implementation') or {'status':'not_provided'})!=candidate['source_implementation']
                    or any(item.get(k)!=candidate.get(k) for k in ('observed','outcome','candidate_pool_role'))
                    or item.get('semantic_adaptation_proposal')!=proposals[item['source_id']]):
                raise ValueError('Source delivery item changed from selector evidence')
        qualified=attach_final_sources(store,value['items'],query['task_id'],prior_task_ids=prior)
        for original,checked in zip(value['items'],qualified):
            if original.get('source_implementation')!=checked.get('source_implementation'):
                raise ValueError('Source delivery qualified implementation changed')
    by_id={item['source_id']:item for item in value['items']}
    if any(item.get('semantic_adaptation_proposal') != by_id.get(item['source_id'], {}).get('semantic_adaptation_proposal') for item in query['retrieved']):
        raise ValueError('Delivered generator proposal differs from rendered evidence')
    context,evidence=render(value['items'],value['budget_chars'],protocol=value['protocol'])
    if (context!=query['prompt_context'] or context!=(path/'context.txt').read_text()
            or evidence!=json.loads((path/'delivery.json').read_text())
            or delivery!={'artifact':str(path),'input_sha256':digest(value),**evidence}
            or [i['source_id'] for i in query['retrieved']]!=evidence['included_source_ids']):
        raise ValueError('Source delivery render or exposure changed')
    return evidence
