"""Opt-in quality-v2 evidence enrichment; no calls to LLMs or candidate execution."""
import ast
import difflib
import hashlib
import json
import os
import re
from pathlib import Path
from kernel_memory.code_structure import loop_structure

PROTOCOL = 'quality-v2'
# Operation hints are source evidence, never claims about measured bottlenecks.
EXTRA_OPS = (
 ('leaky_relu',r'leaky_relu|LeakyReLU'),
 ('selu',r'\bselu\b|\bSELU\b'),
 ('hardsigmoid',r'hardsigmoid|HardSigmoid'),
 ('softplus',r'softplus|Softplus'),
 ('elu',r'\belu\b|\bELU\b'),
 ('instancenorm',r'InstanceNorm|instance_norm'),
 ('attention',r'scaled_dot_product_attention'),
 ('kl_div',r'KLDivLoss|kl_div'),
 ('mse',r'MSELoss|mse_loss'),
 ('triplet_margin',r'TripletMarginLoss|triplet_margin_loss'),
 ('cosine_similarity',r'CosineSimilarity|cosine_similarity'),
 ('hinge',r'HingeEmbeddingLoss|hinge_embedding_loss'),
 ('cumsum',r'cumsum'), ('cumprod',r'cumprod'),
 ('conv_transpose',r'ConvTranspose[123]d|conv_transpose[123]d'),
 ('norm',r'\.norm\(|torch\.norm\(|vector_norm|linalg\.norm'),
 ('scan',r'cumsum|cumprod'), ('argmax',r'argmax'), ('argmin',r'argmin'),
 ('loss',r'[A-Za-z]+Loss|cosine_similarity|triplet_margin_loss|hinge_embedding_loss'),
 ('elementwise',r'\breturn\s+[^\n]+[+*/-]|torch\.(?:abs|clamp|exp|log|sqrt)|\.(?:clamp|exp|sqrt)\('),
 ('matmul',r'torch\.matmul|torch\.bmm|torch\.einsum|torch\.mm|\s@\s'),
)


def enrich_features(features, source, runtime, protocol=PROTOCOL):
    features=dict(features)
    hints=set(features.get('op_hints') or [])
    for tag,pattern in EXTRA_OPS:
        if re.search(pattern,source):hints.add(tag)
    modules=runtime.get('module_parameters') or {}
    if 'conv' in hints and any(m.get('groups',1)==m.get('in_channels') and m.get('groups',1)>1 for m in modules.values()):
        hints.add('depthwise_conv')
    features.update(memory_protocol=protocol,op_hints=sorted(hints),runtime=runtime)
    if runtime.get('status')=='factory_observed':
        features['unknown_features']=[]
        features['unknown_reason']='Factory descriptors observed with fake tensors; evaluator records real effective descriptors separately.'
    return features


def code_evidence(source, limit=1800):
    """Bounded actual Triton/wrapper source with full-source provenance."""
    try:
        tree=ast.parse(source)
    except SyntaxError:
        return {'sha256':hashlib.sha256(source.encode()).hexdigest(), 'excerpt':source[:limit],
                'truncated':len(source)>limit, 'scope':'invalid Python candidate; failure evidence only'}
    definitions=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))
                 and (n.name=='kernel_function' or any(
                     isinstance(d,ast.Attribute) and d.attr in ('jit','autotune','heuristics')
                     or isinstance(d,ast.Call) and isinstance(d.func,ast.Attribute) and d.func.attr in ('jit','autotune','heuristics')
                     for d in n.decorator_list))]
    # Put wrapper first so its launch geometry survives the bounded excerpt.
    definitions.sort(key=lambda n:n.name!='kernel_function')
    def selected_lines(node):
        lines=(ast.get_source_segment(source,node) or '').splitlines()
        positions={i for i,line in enumerate(lines) if re.search(r'tl\.(?:load|store|dot|sum|max|exp|sqrt|rsqrt)|BLOCK|num_warps|num_stages|grid|\]\(',line)}
        selected={0}
        for i in positions:
            selected.update(range(max(0,i-1), min(len(lines),i+2)))
        return '\n'.join(line for i,line in enumerate(lines) if i in selected)
    pieces=[selected_lines(n) for n in definitions]
    full_text='\n\n'.join(pieces)
    share=max(1,limit//max(1,len(pieces)))
    text='\n# ... excerpt boundary ...\n'.join(p[:share] for p in pieces)
    primitives = sorted({n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                         and n.func.value.id == 'tl'})
    configs = {target.id: ast.literal_eval(n.value) for n in ast.walk(tree)
               if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
               for target in n.targets if isinstance(target, ast.Name) and target.id.startswith('BLOCK')}
    return {'sha256':hashlib.sha256(source.encode()).hexdigest(),
            'loop_structure':loop_structure(source),
            'implementation_facts': {'triton_primitives': primitives, 'block_constants': configs},
            'excerpt':text[:limit], 'truncated':len(full_text)>limit,
            'scope':'actual source excerpt, not an inferred transformation'}


def enrich_records(task_record, attempts, result, raw_evidence):
    protocol=(task_record.get('task_features') or {}).get('memory_protocol',PROTOCOL)
    task_record['memory_protocol']=protocol
    if protocol=='quality-v5':task_record['memory_decision']=result.get('metadata',{}).get('kernelagent',{}).get('memory_decision')
    generation = result.get('metadata', {}).get('kernelagent', {})
    if generation.get('route') == 'kernelagent_timed_all':
        task_record['generation_provenance'] = {
            'protocol': 'timed-all-v1',
            'candidate_origin': generation.get('selected_candidate_origin'),
            'source_execution': generation.get('selected_source_execution'),
            'scope': 'Selected initial candidate origin; later optimization may change the final program.'}
    validation=result.get('metadata',{}).get('benchmark',{}).get('metadata',{}).get('semantic_validation') or {}
    if validation.get('contract') in ('semantic-v2','semantic-v3'):
        task_record['verification_contract']=validation['contract']
        task_record['verification_passed']=bool(validation.get('all_passed'))
        task_record['invocation_protocol']=result.get('metadata',{}).get('benchmark',{}).get('metadata',{}).get('invocation_protocol','legacy')
    path=Path((result.get('artifacts') or {}).get('kernel_function',''))
    if path.is_file() and task_record['correctness_status']=='project_passed':
        task_record['code_evidence']=code_evidence(path.read_text())
        if protocol in ('quality-v4', 'quality-v5'):
            from kernel_memory.semantics import focused_code
            task_record['code_evidence'].update(excerpt=focused_code(path.read_text()),excerpt_format='ranked_normalized_statements_v2')
    task_record['runtime_evaluation']=(result.get('metadata',{}).get('benchmark',{}).get('metadata',{}).get('runtime_inputs'))
    if task_record.get('runtime_evaluation') is not None:
        from kernel_memory.runtime import geometry
        observed = task_record['runtime_evaluation']
        expected = task_record['task_features']['runtime']['inputs']
        task_record['runtime_probe_matches_evaluation'] = geometry(observed) == geometry(expected)
        task_record['task_features']['runtime']['effective_evaluation_inputs'] = observed
    for record in attempts:
        record['memory_protocol']=protocol
        if record['phase']=='generation':
            if protocol=='quality-v5':record['memory_decision']=task_record.get('memory_decision')
            record['action']['summary']='Generation internal-test evidence only; use the task-level verified implementation for code and final measurements.'
        # Match exact per-attempt exported code by global/local round + worker.
        for payload in raw_evidence:
            if payload.get('round_num')!=record.get('round_num') or payload.get('worker_id')!=record.get('worker_id'):continue
            for attempt in payload.get('attempts') or []:
                if attempt.get('round_num')!=record['provenance'].get('worker_local_round_num'):continue
                # Exposure and adoption exist even when generation yields no code.
                # Keep the upstream report verbatim; do not invent missing reports.
                if protocol=='quality-v5':
                    record['memory_decision']=attempt.get('memory_decision')
                if protocol in ('quality-v3','quality-v4','quality-v5'):
                    if attempt.get('verification_contract') in ('semantic-v2','semantic-v3'):
                        record['verification_contract']=attempt['verification_contract']
                        record['invocation_protocol']=attempt.get('invocation_protocol','legacy')
                        record['verification_passed']=bool(attempt.get('passed_verification'))
                        record['verification_test_sha256']=attempt.get('verification_test_sha256')
                    record['before_state']=attempt.get('before_state')
                    record['after_state']=attempt.get('after_state')
                source=attempt.get('candidate_source')
                saved_best=payload.get('kernel_code')
                if not source and saved_best and record.get('candidate_sha256') == hashlib.sha256(saved_best.encode()).hexdigest():
                    source=saved_best
                if source:
                    record['code_evidence']=code_evidence(source)
                    record['candidate_sha256']=record['code_evidence']['sha256']
                    resources = attempt.get('compiler_resources')
                    if resources is not None:
                        if resources.get('source_sha256') != record['candidate_sha256']:
                            raise ValueError('Compiler resource evidence source mismatch')
                        record['code_evidence']['compiler_resources'] = resources
                    from kernel_memory.collector import detect_transformation_tags
                    record['transformation_tags'] = detect_transformation_tags(attempt, source)
                    reference = attempt.get('timing_reference_source')
                    if reference:
                        record['measurement']['reference_candidate_sha256'] = hashlib.sha256(reference.encode()).hexdigest()
                        record['measurement']['note'] += ('; reference is the optimizer incumbent; source diff uses the execution parent; candidate copied unchanged from owned source, not model-generated' if attempt.get('source_execution') is not None else '; reference is the measured optimizer incumbent; source diff uses the input to code generation')
                    before=attempt.get('parent_source')
                    if before:
                        record['code_evidence']['parent_sha256'] = hashlib.sha256(before.encode()).hexdigest()
                        diff='\n'.join(difflib.unified_diff(before.splitlines(),source.splitlines(),fromfile='parent',tofile='candidate',lineterm=''))
                        record['code_evidence']['diff']=diff[:1600]
                        record['code_evidence']['diff_truncated']=len(diff)>1600
                    if protocol in ('quality-v4', 'quality-v5') and before:
                        from kernel_memory.semantics import enrich_attempt
                        enrich_attempt(record,before,source)
                    if protocol=='quality-v5' and before:
                        from kernel_memory.experience_v5 import make_experience
                        record['experience']=make_experience(record,before,source)
                    record['provenance']['candidate_code_available']=True
                    record['provenance']['candidate_code_note']=('Exact candidate exported per attempt, including regressions/failures.' if attempt.get('candidate_source') else 'Historical returned best source recovered by matching the already-established candidate SHA256.')
    return task_record, attempts


def consolidate(store):
    """Replace the derived summary view after task commit; raw evidence immutable."""
    from kernel_memory.summary import build_summaries
    groups={}
    for a in store.read_attempts():
        if a.get('phase')!='optimization':continue
        if a.get('memory_protocol') in ('quality-v4', 'quality-v5'):
            if not a.get('strategy_eligible'):continue
            before=a.get('before_state') or {}
            if before.get('status')!='observed':continue
            key=('state',before['state_id'],a['actual_change']['action_key'],a.get('verification_contract','legacy'),a.get('invocation_protocol','legacy'))
            if a.get('memory_protocol')=='quality-v5':key=(*key,(a.get('experience') or {}).get('condition_sha256'))
        elif a.get('memory_protocol')=='quality-v3':
            before=a.get('before_state') or {}
            if before.get('status')!='observed':continue
            key=('state',before['state_id'],(a.get('action') or {}).get('summary'))
        else:
            key=(tuple(a['task_features'].get('op_hints') or []), (a.get('action') or {}).get('summary'))
        groups.setdefault(key,[]).append(a)
    summaries=[]
    for group in groups.values():
        for summary in build_summaries(group):
            summary['memory_protocol']=group[0].get('memory_protocol',PROTOCOL)
            if group and len({a.get('verification_contract') for a in group})==1 and group[0].get('verification_contract') in ('semantic-v2','semantic-v3'):
                summary['verification_contract']=group[0]['verification_contract']
                summary['invocation_protocol']=group[0].get('invocation_protocol','legacy')
                summary['verification_passed']=all(a.get('verification_passed') is True and bool(a.get('verification_test_sha256')) for a in group)
            if summary['memory_protocol'] in ('quality-v3','quality-v4','quality-v5'):
                exemplar=next((a for a in group if a.get('code_evidence')),group[0])
                summary['before_state']=exemplar['before_state']
                summary['after_state']=exemplar.get('after_state')
            if summary['memory_protocol'] in ('quality-v4', 'quality-v5'):
                summary['confidence']=0.0
                summary['confidence_basis']='No independent repeated-timing confirmation; not a reliable-gain probability'
                summary['lesson_status']='conditional_implementation_case'
                summary['effect_evidence']={'reliable_gain_established':False,'status':('uncertain_small_delta' if all(a.get('effect_evidence',{}).get('status')=='uncertain_small_delta' for a in group) else 'single_observation_not_confirmed')}
                summary['action']=group[0]['action']['summary']
            if summary['memory_protocol']=='quality-v5':
                summary['experience']=group[0].get('experience')
            summary['created_at']=max(a['created_at'] for a in group)
            summaries.append(summary)
    store.directory.mkdir(parents=True,exist_ok=True)
    tmp=store.summaries_path.with_suffix('.tmp')
    with tmp.open('w') as f:
        for s in summaries:f.write(json.dumps(store.prepare_record(s),ensure_ascii=False)+'\n')
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,store.summaries_path)
    return len(summaries)


def compact_input_descriptors(runtime):
    inputs=runtime.get('effective_evaluation_inputs',runtime.get('inputs')) or []
    visible=[]
    for descriptor in inputs[:3]:
        if isinstance(descriptor,dict):
            visible.append({k:descriptor[k] for k in ('kind','shape','stride','dtype','value') if k in descriptor})
        else:visible.append(descriptor)
    return json.dumps({'inputs':visible,'omitted_inputs':max(0,len(inputs)-len(visible))},separators=(',',':'))


def render_context(items, memory_version, frozen, compatibility, budget):
    """Bound each evidence block, never silently cut off an item's identity."""
    if items and items[0].get('memory_protocol')=='quality-v5':
        from kernel_memory.experience_v5 import render
        return render(items,budget)
    header=(f'CROSS-TASK EXPERIENCE {items[0].get("memory_protocol",PROTOCOL)} (memory_version={memory_version}, frozen={frozen}):\n'
            'Prior tasks only. Final speedup is vs torch.compile; optimization gain is vs its measured incumbent. '
            'Recommendations are hypotheses; actual code and measurements are distinct evidence. '
            'Different shapes/layouts require adaptation and local verification.\n')
    if any(item.get('verification_contract')=='semantic-v2' for item in items):
        header+='semantic-v2: preserve reference input/state side effects and output aliasing. Failed semantic checks are counterexamples, not reusable implementations.\n'
    available=(budget-len(header)) if budget else 100000
    max_blocks=max(1,available//2100)
    chosen=items[:max_blocks]
    if max_blocks>=2:
        negative=next((i for i in items if i.get("outcome") in ("failed","regressed")),None)
        if negative and negative not in chosen:chosen=chosen[:max_blocks-1]+[negative]
    items=chosen
    share=available//max(1,len(items))
    blocks=[]
    for item in items:
        runtime=item.get('runtime') or {};code=item.get('code_evidence') or {}
        block=(f"[source_id={item['source_id']}] kind={item['kind']}; source_tasks={item['source_task_ids']}\n"
               f"{'verified_implementation_facts' if item['kind']=='task_result' else ('actual_source_change_not_causal_proof' if item.get('memory_protocol') in ('quality-v4', 'quality-v5') else 'proposed_action_not_causal_proof')}={str(item.get('action'))[:300]}\n"
               f"observed={str(item.get('observed'))[:220]}\n"
               + (f"verification_contract=semantic-v2; passed={item.get('verification_passed')}; error={str(item.get('error_summary') or 'none')[:180]}\n" if item.get('verification_contract')=='semantic-v2' else '')
               + (f"effect_evidence={item.get('effect_evidence')}; reliable_gain_not_established\n" if item.get('memory_protocol') in ('quality-v4', 'quality-v5') and item['kind']!='task_result' else '')
               + f"source inputs={compact_input_descriptors(runtime) if item.get('memory_protocol') in ('quality-v4', 'quality-v5') else json.dumps(runtime.get('effective_evaluation_inputs',runtime.get('inputs')),separators=(',',':'))[:330]}\n"
               f"source_ops={item.get('source_op_hints')}; init={json.dumps(runtime.get('init_inputs'),separators=(',',':'))[:180]}; geometry_match={item.get('same_input_geometry')}\n"
               f"module_parameters={json.dumps(runtime.get('module_parameters'),separators=(',',':'))[:280]}\n"
               f"caveat={str(item.get('caveat'))[:180]}\n"
               f"evidence_ids={(item.get('evidence_ids') or [])[:3]} (total={len(item.get('evidence_ids') or [])})\n")
        if item.get("state_match"):
            before=item["before_state"]
            state_view={k:before[k] for k in ("primary","secondary","metrics","profile_scope")}
            block+=("source performance state="+json.dumps(state_view,separators=(",",":"))+"\n"
                    +"state similarity="+str(item["state_match"]["score"])+"; shared signals="+str(item["state_match"]["shared_secondary"])+"\n"
                    +"attempt outcome="+str(item.get("outcome"))+"; failure="+str(item.get("error_summary") or "none")[:220]+"\n")
        if code:
            prefix=f"source_sha256={code.get('sha256')}; example_task={item.get('example_task_id',item.get('source_task_ids'))}\n" + ('' if item.get('memory_protocol') in ('quality-v4', 'quality-v5') else 'actual code excerpt (truncated):\n')
            overhead=len('observed parent-to-candidate diff (truncated):\n\nactual statement excerpts (partial, normalized line numbers):\n\n') if item.get('memory_protocol') in ('quality-v4', 'quality-v5') else 100
            remaining=max(0,share-len(block)-len(prefix)-overhead-5)
            if remaining < 250:
                continue
            excerpt=code.get('excerpt','');diff=code.get('diff','')
            if diff:
                if item.get('memory_protocol') in ('quality-v4', 'quality-v5'):
                    diff_share=remaining*3//4
                    block+=prefix+'observed parent-to-candidate diff (truncated):\n'+diff[:diff_share]+'\nactual statement excerpts (partial, normalized line numbers):\n'+excerpt[:remaining-diff_share]+'\n'
                else:
                    block+=prefix+excerpt[:remaining//2]+'\nobserved parent-to-candidate diff (truncated):\n'+diff[:remaining//2]+'\n'
            else:block+=prefix+excerpt[:remaining]+'\n'
        else:block+='Code evidence unavailable; do not infer an implemented change.\n'
        if budget and len(header)+sum(map(len,blocks))+len(blocks)+len(block)>budget:
            continue
        blocks.append(block)
    return header+'\n'.join(blocks) if blocks else ''
