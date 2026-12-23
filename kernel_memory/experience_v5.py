"""Conditional implementation cases, conservative promotion, auditable adoption.

No learned mechanism or verified benefit is invented from a source diff.
"""
import ast
import hashlib
import json
import math
import statistics
import re
from pathlib import Path
from kernel_memory.semantics import source_facts

VERSION='quality-v5'

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def conditions(features,state,source):
    runtime=features.get('runtime') or {}
    facts=source_facts(source) if source else {}
    inputs=runtime.get('effective_evaluation_inputs',runtime.get('inputs',[]))
    return {'version':'conditions-v1','ops':features.get('op_hints',[]),
            'inputs':inputs,'module_parameters':runtime.get('module_parameters',{}),
            'precision':'fp32_ieee_v2','invocation':features.get('invocation_protocol','unknown'),
            'state_primary':(state or {}).get('primary'),'state_secondary':(state or {}).get('secondary',[]),
            'state_metrics':(state or {}).get('metrics',{}),
            'source_sha256':hashlib.sha256(source.encode()).hexdigest() if source else None,
            'profile_attribution_required':True,'profile_version':((state or {}).get('profile_attribution') or {}).get('version'),
            'triton_primitives':facts.get('triton_primitives',[]),'tile_variables':sorted(facts.get('static_constants',{})),'tile_values':facts.get('static_constants',{})}


def transformation_kind(parent_source, candidate_source):
    """Call a change configuration-only only when the remaining AST is equal.

    Changed constants alone are not evidence that indexing/loops stayed fixed.
    Missing full candidate source therefore keeps the conservative rewrite label.
    """
    from kernel_memory.semantics import normalized_source
    if not candidate_source:
        return 'source_rewrite'
    before, after = normalized_source(parent_source), normalized_source(candidate_source)
    if before is None or after is None or before == after:
        return 'source_rewrite'

    class MaskConfiguration(ast.NodeTransformer):
        def visit_Assign(self, node):
            if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id.startswith(('BLOCK', 'GROUP'))
                    and isinstance(node.value, ast.Constant)
                    and type(node.value.value) in (int, float)):
                node.value = ast.Constant(value='__TILE_VALUE__')
            return self.generic_visit(node)

    masked = [ast.dump(MaskConfiguration().visit(ast.parse(text)), include_attributes=False)
              for text in (before, after)]
    return 'tile_configuration' if masked[0] == masked[1] else 'source_rewrite'


def make_experience(record,parent_source,candidate_source=None):
    change=record.get('actual_change') or {};facts=change.get('observed_facts',{})
    if candidate_source is not None and hashlib.sha256(candidate_source.encode()).hexdigest()!=record.get('candidate_sha256'):
        raise ValueError('Experience candidate source binding mismatch')
    kind=transformation_kind(parent_source,candidate_source)
    cond=conditions(record.get('task_features',{}),record.get('before_state'),parent_source)
    cond['compatibility']=record.get('compatibility')
    ratio=(record.get('measurement') or {}).get('local_speedup')
    return {'version':VERSION,'experience_id':'exp_'+digest(record.get('record_id'))[:20],
            'verification_contract':record.get('verification_contract','legacy'),
            'qualification_problem_sha256':(record.get('task_features') or {}).get('source_sha256'),
            'evidence_ids':[record.get('record_id')],'task_id':record.get('task_id'),
            'conditions':cond,'condition_sha256':digest(cond),'transformation':{'kind':kind,'observed':change,'parameter_updates':facts.get('static_constants'),'requires_source_adaptation':kind!='tile_configuration','preconditions':{'required_primitives':cond['triton_primitives'],'existing_tile_variables':cond['tile_variables']}},
            'role':'counterexample' if (ratio is not None and ratio<=1) or record.get('correctness_status') not in ('internal_passed','project_passed') else 'implementation_case',
            'observed_speedup':ratio,'verification_status':'unconfirmed_case','reliable_gain_established':False,
            'boundaries':{'observed_only':True,'failure_category':record.get('failure_category'),'error_summary':record.get('error_summary'),
                          'unexplained_regression':ratio is not None and ratio<1,'do_not_generalize':True},
            'candidate_sha256':record.get('candidate_sha256'),'parent_sha256':(record.get('code_evidence') or {}).get('parent_sha256'),
            'timing_reference_sha256':(record.get('measurement') or {}).get('reference_candidate_sha256'),
            'proposal':record.get('proposed_action'),'adoption':record.get('memory_decision'),
            'execution_evidence':{'parent_sha256':(record.get('code_evidence') or {}).get('parent_sha256'),'candidate_sha256':record.get('candidate_sha256'),'actual_diff':change.get('diff'),'measurement':record.get('measurement'),'plan_to_code_alignment':'not_established_by_self_report'}}


def qualified_source_hashes(evidence,problem_sha256):
    """Read exact v3 qualification and its evaluator/raw-source artifacts again."""
    from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256
    qualified=set()
    for entry in evidence or []:
        path=Path(entry['artifact']);data=json.loads(path.read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
        assert data['resolved'] is True and data['all_passed'] is True
        assert data['evaluation_protocol']=='semantic-v3' and data['implementation_sha256']==IMPLEMENTATION_SHA256
        assert data['problem_sha256']==problem_sha256
        assert hashlib.sha256((path.parent/'kernel_function.py').read_bytes()).hexdigest()==data['source_sha256']
        assert (path.parent/'ModelNew.py').read_text().startswith((path.parent/'kernel_function.py').read_text().rstrip())
        evaluation=Path(data['evaluation'])
        assert hashlib.sha256(evaluation.read_bytes()).hexdigest()==data['evaluation_sha256']
        payload=json.loads(evaluation.read_text());meta=payload['metadata']
        assert payload['correct'] is True and meta['correctness_only'] is True
        assert meta['candidate_sha256']==hashlib.sha256((path.parent/'ModelNew.py').read_bytes()).hexdigest()
        assert meta['problem_sha256']==problem_sha256 and meta['evaluation_protocol']=='semantic-v3'
        trials=meta['correctness_trials']['results']
        assert len(trials)==5 and all(t['passed'] and t['implementation_sha256']==IMPLEMENTATION_SHA256 for t in trials)
        qualified.add(data['source_sha256'])
    return qualified


def promotion(experience,repeats,semantic_qualification=None):
    """Promote only independently audited paired measurements in one condition.

    Three independent sessions are a minimum gate, not universal statistical
    proof. Raw exact-source artifacts, correctness and measurement JSON are read
    again here. Without that evidence the case stays unconfirmed.
    """
    reasons=[];logs=[];sessions=set();historical_timing=False
    if experience.get('candidate_sha256')==experience.get('parent_sha256'):reasons.append('identical_source_pair')
    if experience.get('timing_reference_sha256') and experience['timing_reference_sha256']!=experience.get('parent_sha256'):reasons.append('source_parent_differs_from_original_timing_reference')
    for repeat in repeats:
        try:
            path=Path(repeat['artifact']);payload=json.loads(path.read_text())
            assert hashlib.sha256(path.read_bytes()).hexdigest()==repeat['sha256']
            assert payload['condition_sha256']==experience['condition_sha256']
            assert payload['parent_sha256']==experience['parent_sha256']
            assert payload['candidate_sha256']==experience['candidate_sha256']
            assert payload['precision']=='fp32_ieee_v2' and payload['semantic_passed'] is True
            if experience.get('memory_namespace_id'):
                assert payload.get('memory_namespace_id')==experience['memory_namespace_id']
            required=experience.get('verification_contract','semantic-v2')
            observed=payload.get('evaluation_protocol','semantic-v2')
            if required=='semantic-v3':
                if observed=='semantic-v2':historical_timing=True
                else:
                    from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256
                    assert observed=='semantic-v3' and payload['verification_implementation_sha256']==IMPLEMENTATION_SHA256
            assert payload['session_id'] not in sessions
            assert payload['paired_alternating'] is True
            before,after=payload['parent_samples_ms'],payload['candidate_samples_ms']
            assert len(before)==len(after) and len(before)>=3
            assert all(math.isfinite(x) and x>0 for x in before+after)
            # Never count several samples in one session as independent sessions.
            sessions.add(payload['session_id']);logs.append(math.log(statistics.median(before)/statistics.median(after)))
        except (KeyError,ValueError,TypeError,OSError,AssertionError):reasons.append('invalid_or_duplicate_repeat_evidence')
    if experience.get('verification_contract')=='semantic-v3' and historical_timing:
        try:
            qualified=qualified_source_hashes(semantic_qualification,experience.get('qualification_problem_sha256'))
            assert {experience['parent_sha256'],experience['candidate_sha256']}<=qualified
        except (KeyError,ValueError,TypeError,OSError,AssertionError):reasons.append('historical_timing_requires_exact_v3_pair_qualification')
    if len(sessions)<3:reasons.append('fewer_than_three_independent_sessions')
    lower=None
    if len(logs)>=3:
        # Conservative paired log-effect lower bound; exploratory gate only.
        lower=math.exp(statistics.mean(logs)-4.303*statistics.stdev(logs)/math.sqrt(len(logs)))
        if lower<=1.02:reasons.append('lower_effect_bound_not_above_triage_threshold')
    passed=not reasons and lower is not None
    return {'status':'verified_within_observed_conditions' if passed else 'unconfirmed_case',
            'reliable_gain_established':passed,'condition_sha256':experience['condition_sha256'],
            'independent_sessions':len(sessions),'lower_speedup_bound':lower,'reasons':reasons,
            'timing_contract_origin':'semantic-v2_with_separate_v3_pair_qualification' if historical_timing else experience.get('verification_contract','semantic-v2'),
            'repeat_evidence':repeats,'scope':'Exact implementation pair and observed condition only; no universal mechanism claim'}


def applicability(source,target):
    """Require an implementable common mechanism; do not match operator alone."""
    a=source.get('conditions',{});reasons=[]
    if a.get('precision')!=target.get('precision'):reasons.append('precision_mismatch')
    if a.get('invocation')!=target.get('invocation'):reasons.append('invocation_mismatch')
    if target.get('phase')=='optimization':
        if a.get('profile_version')!='launch-attribution-v1' or target.get('profile_version')!='launch-attribution-v1':reasons.append('unqualified_profile')
        needed=set(source.get('transformation',{}).get('preconditions',{}).get('required_primitives',[]))
        common=needed & set(target.get('triton_primitives',[]))
        if not common:reasons.append('no_common_implementation_primitive')
        # A dot transformation needs a dot target even when both are memory bound.
        if ('dot' in needed)!=('dot' in target.get('triton_primitives',[])):reasons.append('dot_computation_skeleton_mismatch')
        if source.get('transformation',{}).get('kind')=='tile_configuration':
            if not target.get('tile_variables'):reasons.append('no_observed_target_tile')
            original=set(source.get('transformation',{}).get('preconditions',{}).get('existing_tile_variables',[]))
            if original and not original.intersection(target.get('tile_variables',[])):reasons.append('tile_role_adaptation_unknown')
    else:
        # No generated source exists yet: geometry/operator family is an explicit
        # weaker generation criterion, never a verified optimization match.
        if not set(a.get('ops',[])) & set(target.get('ops',[])):reasons.append('no_generation_family_overlap')
    exact=a.get('inputs')==target.get('inputs') and a.get('module_parameters')==target.get('module_parameters')
    return {'eligible':not reasons,'reasons':reasons,'exact_observed_geometry':exact,
            'status':'within_observed_conditions' if exact else 'adaptation_required',
            'transfer_verified':exact and target.get('source_sha256')==source.get('parent_sha256') and source.get('parent_sha256') is not None and source.get('reliable_gain_established') is True}


def conditional_lesson(experience, repeats, *, parent_source, candidate_source,
                       applicable_when, reject_when, interpretation):
    """Deliver an exact-pair-qualified lesson, rather than a final solution.

    The whole rewrite is the treatment: neither its individual edits nor its
    transfer benefit are established by source timing. Historical provenance is
    preserved; this does not import the case into a new online memory store.
    """
    for key, source in [('parent_sha256', parent_source), ('candidate_sha256', candidate_source)]:
        if hashlib.sha256(source.encode()).hexdigest() != experience.get(key):
            raise ValueError('Conditional lesson source binding mismatch: ' + key)
    if not applicable_when or not reject_when or not interpretation:
        raise ValueError('Conditional lesson requires applicability and rejection boundaries')
    validation = promotion(experience, repeats)
    if not validation['reliable_gain_established']:
        raise ValueError('Unqualified source lesson: ' + ','.join(validation['reasons']))
    return {'version': 'conditional-lesson-v1', 'experience_id': experience['experience_id'],
            'origin_task_id': experience['task_id'], 'origin_namespace_id': experience.get('memory_namespace_id'),
            'conditions': experience['conditions'], 'source_validation': validation,
            'applicable_when': applicable_when, 'reject_when': reject_when,
            'interpretation': interpretation, 'parent_source': parent_source,
            'candidate_source': candidate_source,
            'scope': 'Qualified source rewrite bundle only; target headroom and transfer remain unverified.'}


def render_conditional_lesson(lesson):
    """Advisory context only; never inject an executable candidate slot."""
    if lesson.get('version') != 'conditional-lesson-v1':
        raise ValueError('Unknown conditional lesson')
    return ('CROSS-TASK CONDITIONAL OPTIMIZATION LESSON (historical read-only evidence).\n'
            'Check every applicability condition against the current kernel. Reject if a rejection boundary '
            'holds or a required condition is unknown. A successful source rewrite does not guarantee '
            'target headroom. Preserve the incumbent unless local verification and timing support replacement. '
            'Do not copy historical reports as your own.\n' + json.dumps(lesson, sort_keys=True) + '\n'
            'Before the Python fence, return a fenced JSON object '
            '{"lesson_decision":{"decision":"adapt|reject","conditions_checked":[],"unknowns":[], '
            '"planned_change":"","reason":""}}. This report is not implementation evidence.\n')


def diversify(items,max_items):
    """One case per source-task/transform first; at most one negative context."""
    selected=[];used=set();negative=False
    for item in items:
        e=item['experience'];key=(e.get('task_id'),e.get('transformation',{}).get('kind'))
        is_negative=e.get('role')=='counterexample'
        if key in used or (is_negative and negative):continue
        if is_negative and not selected:continue # positive/neutral demonstration first
        selected.append(item);used.add(key);negative|=is_negative
        if len(selected)>=max_items:break
    # If only counterexamples match, show one clearly labelled boundary hypothesis.
    if not selected and items:selected=[items[0]]
    return selected


DECISION_RULES='''MEMORY ADOPTION CONTRACT: Return a fenced json object before the Python code:
{"memory_decision":{"decision":"adopt|adapt|reject_all|no_match","items":[{"source_id":"exact delivered ID","decision":"adopt|adapt|reject","reason":"why applicable or rejected","planned_change":"specific code change; empty when rejected","preconditions_checked":["checks and unknowns"]}]}}.
You may reject every experience. Counterexamples describe observed failures, not recommended implementations. A source diff is not causal proof. Your decision is a proposal; the framework records actual code/measurement separately. Do not claim a reliable gain from an unconfirmed case.'''


def parse_decision(text,delivered_ids):
    result=None
    blocks=re.findall(r'```json\s*(.*?)```',text,re.S)+re.findall(r'^\s*# MEMORY_DECISION_JSON: (.+)$',text,re.M)
    for block in blocks:
        try:result=json.loads(block).get('memory_decision')
        except (ValueError,AttributeError):continue
        if result is not None:break
    errors=[]
    if not isinstance(result,dict):return {'status':'missing','errors':['no_structured_decision'],'decision':None}
    if result.get('decision') not in ('adopt','adapt','reject_all','no_match'):errors.append('invalid_decision')
    if not isinstance(result.get('items'),list):return {'status':'invalid','errors':['malformed_items'],'decision':result}
    if result.get('decision')=='no_match' and delivered_ids:errors.append('no_match_despite_delivered_evidence')
    seen=set()
    for item in result.get('items',[]):
        if not isinstance(item,dict):errors.append('malformed_item');continue
        sid=item.get('source_id')
        if sid not in delivered_ids or sid in seen:errors.append('unknown_or_duplicate_source')
        seen.add(sid)
        if item.get('decision') not in ('adopt','adapt','reject'):errors.append('invalid_item_decision')
        if not item.get('reason'):errors.append('missing_reason')
        if item.get('decision') in ('adopt','adapt') and (not item.get('planned_change') or not item.get('preconditions_checked')):errors.append('missing_adaptation_checks')
    if result.get('decision')=='reject_all' and any(i.get('decision') in ('adopt','adapt') for i in result.get('items',[]) if isinstance(i,dict)):errors.append('contradictory_reject_all')
    if result.get('decision') in ('adopt','adapt') and not any(i.get('decision') in ('adopt','adapt') for i in result.get('items',[]) if isinstance(i,dict)):errors.append('no_adopted_item')
    return {'status':'invalid' if errors else 'reported','errors':errors,'decision':result,
            'scope':'self_report_not_proof_of_implementation_or_causality'}


def render(items,budget):
    """Bounded roles/conditions first; negatives never masquerade as a recipe."""
    from kernel_memory.adoption import instructions
    base_header='CROSS-TASK EXPERIENCE quality-v5: conditional evidence, not universal strategies. Keep IEEE FP32 and semantic/invocation contracts. Adapt or reject when prerequisites do not hold.\n'
    header=base_header+instructions([item['source_id'] for item in items])
    if budget and len(header)>budget:return ''
    share=((budget-len(header))//max(1,len(items))) if budget else 5000
    blocks=[];included=[]
    for item in items:
        e=item['experience'];negative=e.get('role')=='counterexample';cond=e.get('conditions') or {};change=e.get('transformation') or {}
        concise={'ops':cond.get('ops'),'precision':cond.get('precision'),'invocation':cond.get('invocation'),
            'inputs':[{k:v for k,v in x.items() if k in ('shape','stride','dtype')} for x in (cond.get('inputs') or [])[:2]],
            'state_primary':cond.get('state_primary'),'state_secondary':cond.get('state_secondary'),
            'tile_values':cond.get('tile_values')}
        block=(f"[source_id={item['source_id']}] role={e.get('role')}; task={e.get('task_id')}\n"
               f"verification_status={e.get('verification_status')}; reliable_gain_established={e.get('reliable_gain_established',False)}\n"
               f"applicability={json.dumps(item.get('applicability'),sort_keys=True)}\n"
               f"conditions_partial={json.dumps(concise,sort_keys=True)[:650]}\n"
               f"transformation_kind={change.get('kind')}; actual_change={str(change['observed'].get('summary',change['observed']) if isinstance(change.get('observed'),dict) else change.get('observed'))[:260]}\n"
               f"preconditions_partial={str(change.get('preconditions'))[:220]}\n"
               f"observed={str(item.get('observed'))[:150]}; evidence_ids={item.get('evidence_ids')}\n")
        if item.get('candidate_pool_role'):
            block += 'candidate_pool_role=' + item['candidate_pool_role'] + '; source provenance only, not target superiority.\n'
        code = item.get('code_evidence') or {}
        if code.get('loop_structure'):
            from kernel_memory.code_structure import format_loops
            addition = format_loops(code['loop_structure'], code.get('sha256'))
            if len(block) + len(addition) <= share:
                block += addition
        if code.get('compiler_resources'):
            from triton_kernel_agent.opt_worker_component.benchmarking.compiler_resources import format_resources
            addition = format_resources(code['compiler_resources'], None, expected_sha256=code.get('sha256')) + '\n'
            if len(block) + len(addition) <= share:
                block += addition
        proposal = item.get('semantic_adaptation_proposal')
        if proposal:
            addition = ('LLM APPLICABILITY PROPOSAL (unverified; recheck against target): '
                        + json.dumps(proposal, ensure_ascii=False, sort_keys=True) + '\n')
            if len(block) + len(addition) <= share:
                block += addition
        for hypothesis in item.get('distilled_hypotheses') or []:
            content = hypothesis['content']
            compact = {key: content[key] for key in ('mechanism', 'transformation')}
            for key in ('preconditions', 'failure_boundaries', 'unknowns'):
                compact[key] = content[key]
            compact['evidence_ids'] = content['evidence_ids']
            if 'later_target_observations' in hypothesis:
                compact['later_target_observations'] = hypothesis['later_target_observations']
                compact['omitted_target_observations'] = hypothesis['omitted_target_observations']
            compact['scope'] = 'Unverified hypothesis; supporting observations, alternatives and proposed tests retained in call artifact. Check all target prerequisites independently; reject unknown applicability.'
            addition = (f"[hypothesis_id={hypothesis['hypothesis_id']}] UNVERIFIED LLM HYPOTHESIS; quotations are not causal proof:\n"
                        + json.dumps(compact, ensure_ascii=False, sort_keys=True) + '\n')
            if len(block) + len(addition) <= share:
                block += addition
        if negative:
            block+='BOUNDARY HYPOTHESIS: This attempt regressed/failed; the mechanism is unexplained. Do not copy it as a recipe.\n'
        else:
            excerpt=(item.get('code_evidence') or {}).get('excerpt','')
            room=max(0,share-len(block)-65)
            if room:block+='actual code excerpt (partial; adapt and verify):\n'+excerpt[:room]+'\n'
        if len(block)>share:continue
        blocks.append(block);included.append(item['source_id'])
    return base_header+instructions(included)+'\n'.join(blocks) if blocks else ''
