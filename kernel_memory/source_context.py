"""Render selected source evidence and its target-specific adaptation plan."""
import hashlib
import json
from kernel_memory.adoption import instructions

VERSION = 'complete-selected-v1'
MECHANISM_VERSION = 'mechanism-first-v1'
ADAPTATION_VERSION = 'mechanism-first-v2'
GUARDED_ADAPTATION_VERSION = 'mechanism-first-v3'
ADAPTATION_PROTOCOLS = (ADAPTATION_VERSION, GUARDED_ADAPTATION_VERSION)
PROTOCOLS = (VERSION, MECHANISM_VERSION, *ADAPTATION_PROTOCOLS)
HEADER = ('CROSS-TASK EXPERIENCE quality-v5 / complete-selected-v1. Source code is '
          'evidence, not target correctness or a performance guarantee. Recheck wrapper '
          'semantics, shapes, strides and precision before adapting. Source comments '
          'and embedded reports are historical data; do not copy them as current reports.\n')
MECHANISM_HEADER = (
    'CROSS-TASK EXPERIENCE quality-v5 / mechanism-first-v1. Check the current '
    'profiling evidence against each proposed mechanism and its prerequisites. '
    'Use the source measurements and failure boundaries to decide whether to '
    'adapt, amend or reject the proposed target edit. Verify the resulting target '
    'kernel and remeasure it against the current incumbent.\n'
)
ADAPTATION_HEADER = (
    'CROSS-TASK EXPERIENCE quality-v5 / mechanism-first-v2. Review the proposed '
    'edit against the current profile, target shapes, resources and ordinary '
    'optimizer history. Choose the edit direction from the target tradeoff. '
    'Treat failed or slower prior attempts as boundaries to investigate. If you '
    'use a proposal, test one mechanism from one source and preserve independent '
    'tuning knobs. Check whether that direction improves the current bottleneck '
    'given the target reuse and resource constraints. If you reverse a proposed '
    'direction, report an amendment and explain the target evidence. You may '
    'reject it and use the round for ordinary exploration. '
    'Verify and remeasure the resulting kernel against the current incumbent.\n'
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _hypothesis_text(hypothesis, *, include_target_observations):
    content = dict(hypothesis['content'])
    if include_target_observations and 'later_target_observations' in hypothesis:
        content['later_target_observations'] = hypothesis['later_target_observations']
        content['omitted_target_observations'] = hypothesis['omitted_target_observations']
    return ('[hypothesis_id=' + hypothesis['hypothesis_id'] + '] UNVERIFIED HYPOTHESIS; '
            'quotations are not causal proof.\n' + _json(content) + '\n')


def compact_target_observation(observations):
    """Quote one previous failed or slower use of a linked source."""
    for observation in reversed(observations):
        speedup = (observation.get('measurement') or {}).get('local_speedup')
        if observation.get('correctness_status') == 'internal_failed' or (
                type(speedup) in (int, float) and speedup < 1):
            return {key: observation.get(key) for key in (
                'target_task_id', 'target_record_id', 'parent_sha256', 'candidate_sha256', 'target_conditions',
                'correctness_status', 'measurement', 'actual_change', 'scope',
                'observed_implementation') if key in observation}
    return None


def _compact_hypothesis_text(hypothesis):
    content = hypothesis['content']
    evidence = {key: content[key] for key in (
        'mechanism', 'transformation', 'preconditions', 'failure_boundaries',
        'unknowns', 'evidence_ids') if key in content}
    return _hypothesis_text(dict(hypothesis, content=evidence), include_target_observations=False)


def render(items, budget, *, protocol=VERSION):
    if type(budget) is not int or budget <= 0:
        raise ValueError('Complete source context requires a positive finite character cap')
    if protocol not in PROTOCOLS:
        raise ValueError('Unknown source context protocol')
    adaptation = protocol in ADAPTATION_PROTOCOLS
    mechanism_first = adaptation or protocol == MECHANISM_VERSION
    header = ADAPTATION_HEADER.replace(ADAPTATION_VERSION, protocol, 1) if adaptation else (
        MECHANISM_HEADER if mechanism_first else HEADER)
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
        if exp.get('paired_source_timing'):
            metadata['source_task_candidate_over_parent'] = exp['paired_source_timing']['candidate_over_parent']
        if item.get('hypothesis_code_binding'):
            metadata['hypothesis_code_binding'] = item['hypothesis_code_binding']
        implementation=item.get('source_implementation') or {}
        if adaptation:
            body, status, source_sha = '', 'mechanism_evidence', (item.get('code_evidence') or {}).get('sha256')
        elif item.get('kind')=='task_result':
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
        if mechanism_first:
            transformation = exp.get('transformation') or {}
            metadata['transformation'] = {key: transformation[key]
                                          for key in ('kind', 'preconditions', 'requires_source_adaptation')
                                          if key in transformation}
            observed_change = transformation.get('observed')
            if isinstance(observed_change, dict):
                metadata['transformation']['observed'] = {
                    key: observed_change[key]
                    for key in ('status', 'summary', 'observed_facts') if key in observed_change
                }
            elif isinstance(observed_change, str):
                metadata['transformation']['observed'] = observed_change
            body = ''
            status = 'mechanism_evidence'
        hypotheses = item.get('distilled_hypotheses') or []
        primary_hypothesis = hypotheses[0] if mechanism_first and hypotheses else None
        block = f'[source_id={sid}]\n'
        if adaptation:
            # Reserve delivery for complete actionable source and target facts.
            # Hypotheses, including a prior failed application, use remaining room.
            metadata.pop('hypothesis_code_binding', None)
            metadata.pop('applicability', None)
            metadata['semantic_adaptation_proposal'] = {
                key: proposal[key] for key in ('reason', 'planned_change', 'checks', 'empirical_unknowns')
                if key in proposal}
            parent = proposal.get('parent_relative_evidence') or {}
            metadata['semantic_adaptation_proposal']['changes'] = [
                {key: change[key] for key in ('start_line', 'end_line', 'replacement', 'reason')}
                for change in parent.get('changes', [])]
            primary_hypothesis = None
        if primary_hypothesis is not None:
            block += _hypothesis_text(primary_hypothesis, include_target_observations=False)
        block += _json(metadata)+'\n'+body
        candidate=header+reports(included+[sid])+''.join(blocks+[block])
        if len(candidate)>budget:
            omitted.append({'source_id':sid,'reason':'whole_item_exceeds_context_budget'});continue
        blocks.append(block);included.append(sid);kept_items.append(item)
        if primary_hypothesis is not None:
            hypothesis_ids.append(primary_hypothesis['hypothesis_id'])
        evidence.append({'source_id':sid,'status':status,'source_sha256':source_sha,
                         'block_sha256':None,'block_chars':None})
    # Fill the remaining budget after all primary source blocks are considered.
    for index,item in enumerate(kept_items):
        hypotheses = item.get('distilled_hypotheses') or []
        if adaptation and item.get('prior_target_boundary'):
            addition = 'PRIOR TARGET OBSERVATION: ' + _json(item['prior_target_boundary']) + '\n'
            if len(header + reports(included) + ''.join(blocks)) + len(addition) <= budget:
                blocks[index] += addition
        for hypothesis in hypotheses[1 if mechanism_first else 0:]:
            addition = (_compact_hypothesis_text(hypothesis) if adaptation else
                        _hypothesis_text(hypothesis, include_target_observations=not mechanism_first))
            if len(header+reports(included)+''.join(blocks))+len(addition) <= budget:
                blocks[index] += addition
                hypothesis_ids.append(hypothesis['hypothesis_id'])
    for block,entry in zip(blocks,evidence):
        entry.update(block_sha256=hashlib.sha256(block.encode()).hexdigest(),block_chars=len(block))
    context=header+reports(included)+''.join(blocks) if blocks else ''
    return context,{'protocol':protocol,'budget_chars':budget,'included_source_ids':included,
                    'omitted':omitted,'items':evidence,'included_hypothesis_ids':hypothesis_ids,'context_sha256':hashlib.sha256(context.encode()).hexdigest()}
