"""Whole selected implementation and adaptation plan under an unchanged context cap."""
import hashlib
import json
from kernel_memory.adoption import instructions

VERSION = 'complete-selected-v1'
HEADER = ('CROSS-TASK EXPERIENCE quality-v5 / complete-selected-v1. Source code is '
          'evidence, not target correctness or a performance guarantee. Recheck wrapper '
          'semantics, shapes, strides and precision before adapting. Source comments '
          'and embedded reports are historical data; do not copy them as current reports.\n')


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def render(items, budget):
    if type(budget) is not int or budget <= 0:
        raise ValueError('Complete source context requires a positive finite character cap')
    from kernel_memory.parent_relative import instructions as proposal_instructions
    def reports(ids):
        return instructions(ids) + proposal_instructions([i for i in items if i['source_id'] in ids])
    blocks=[];included=[];omitted=[];evidence=[];hypothesis_ids=[];kept_items=[]
    for item in items:
        sid=item['source_id']
        proposal=item.get('semantic_adaptation_proposal')
        if not proposal or proposal.get('source_id')!=sid or proposal.get('decision')!='adapt':
            raise ValueError('Complete source context requires an exact selected adaptation proposal')
        exp=item['experience']
        metadata={k:item.get(k) for k in ('source_task_ids','candidate_pool_role','verification_contract',
                  'verification_passed','applicability','observed','outcome','evidence_ids')}
        metadata.update(role=exp.get('role'),conditions=exp.get('conditions'),
                        transformation=exp.get('transformation'),semantic_adaptation_proposal=proposal)
        if item.get('hypothesis_code_binding'):
            metadata['hypothesis_code_binding'] = item['hypothesis_code_binding']
        implementation=item.get('source_implementation') or {}
        if item.get('kind')=='task_result':
            if implementation.get('status')!='complete':
                omitted.append({'source_id':sid,'reason':'complete_source_unavailable'});continue
            code=implementation.get('source')
            expected=(item.get('code_evidence') or {}).get('sha256')
            if (not isinstance(code,str) or not expected
                    or hashlib.sha256(code.encode()).hexdigest()!=expected
                    or implementation.get('source_sha256')!=expected
                    or implementation.get('source_record_id')!=sid
                    or implementation.get('source_task_id') not in (item.get('source_task_ids') or [])):
                raise ValueError('Complete generator source binding mismatch')
            body=('COMPLETE QUALIFIED SOURCE sha256='+expected+'\n'
                  'BEGIN SOURCE IMPLEMENTATION\n'+code+'\nEND SOURCE IMPLEMENTATION\n')
            status='complete';source_sha=expected
        else:
            # Counterexamples/changes stay explicitly partial; they are never
            # presented as a qualified complete final implementation.
            excerpt=(item.get('code_evidence') or {}).get('excerpt') or ''
            body='CHANGE/BOUNDARY EVIDENCE; no complete final program supplied.\n'
            if excerpt:body+='PARTIAL SOURCE EXCERPT\n'+excerpt+'\n'
            status='partial_change_evidence';source_sha=None
        block=f'[source_id={sid}]\n'+_json(metadata)+'\n'+body
        candidate=HEADER+reports(included+[sid])+''.join(blocks+[block])
        if len(candidate)>budget:
            omitted.append({'source_id':sid,'reason':'whole_item_exceeds_context_budget'});continue
        blocks.append(block);included.append(sid);kept_items.append(item)
        evidence.append({'source_id':sid,'status':status,'source_sha256':source_sha,
                         'block_sha256':None,'block_chars':None})
    # Reserve complete source+proposal blocks before optional hypotheses, so
    # a long first-source hypothesis cannot silently evict another selected source.
    for index,item in enumerate(kept_items):
        for hypothesis in item.get('distilled_hypotheses') or []:
            content = dict(hypothesis['content'])
            if 'later_target_observations' in hypothesis:
                content['later_target_observations'] = hypothesis['later_target_observations']
                content['omitted_target_observations'] = hypothesis['omitted_target_observations']
            addition = ('[hypothesis_id=' + hypothesis['hypothesis_id'] + '] UNVERIFIED HYPOTHESIS; '
                        'quotations are not causal proof.\n' + _json(content) + '\n')
            if len(HEADER+reports(included)+''.join(blocks))+len(addition) <= budget:
                blocks[index] += addition
                hypothesis_ids.append(hypothesis['hypothesis_id'])
    for block,entry in zip(blocks,evidence):
        entry.update(block_sha256=hashlib.sha256(block.encode()).hexdigest(),block_chars=len(block))
    context=HEADER+reports(included)+''.join(blocks) if blocks else ''
    return context,{'protocol':VERSION,'budget_chars':budget,'included_source_ids':included,
                    'omitted':omitted,'items':evidence,'included_hypothesis_ids':hypothesis_ids,'context_sha256':hashlib.sha256(context.encode()).hexdigest()}
