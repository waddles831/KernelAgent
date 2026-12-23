"""quality-v4: verifiable code facts, separate proposals, conservative effects.

No LLM is consulted. Source changes are observations, not causal explanations.
A single timing delta never establishes a reliable reusable optimization gain.
"""
import ast
import difflib
import hashlib
import re

from kernel_memory.code_structure import dot_load_strides


def normalized_source(source):
    class StripDocstrings(ast.NodeTransformer):
        def clean(self,node):
            self.generic_visit(node)
            if node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
                node.body=node.body[1:] or [ast.Pass()]
            return node
        visit_Module=clean
        visit_FunctionDef=clean
        visit_AsyncFunctionDef=clean
        visit_ClassDef=clean
    try:return ast.unparse(StripDocstrings().visit(ast.parse(source)))
    except SyntaxError:return None


def source_facts(source):
    try:tree=ast.parse(source)
    except SyntaxError:return {'parseable':False}
    primitives=sorted({n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='tl'})
    # Keep call occurrences as well as names: a grid can change its axes while
    # still using the same set of Triton primitives.
    program_coordinates = sorted(
        ast.unparse(node) for node in ast.walk(tree)
        if isinstance(node, ast.Call) and (
            isinstance(node.func, ast.Attribute) and node.func.attr in ('program_id', 'num_programs')
            or isinstance(node.func, ast.Name) and node.func.id in ('program_id', 'num_programs')
        )
    )
    compile_time_parameters = {}
    for function in tree.body:
        if isinstance(function, ast.FunctionDef):
            parameters = function.args.posonlyargs + function.args.args + function.args.kwonlyargs
            specialized = [arg.arg for arg in parameters if arg.annotation is not None
                           and ast.unparse(arg.annotation) == 'tl.constexpr']
            if specialized:
                compile_time_parameters[function.name] = specialized
    # All static choices, not a claim about Triton's selected autotune winner.
    configurations=[]
    for n in ast.walk(tree):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='Config':
            configurations.append(ast.unparse(n))
    constants={}
    for n in ast.walk(tree):
        if isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant):
            for target in n.targets:
                if isinstance(target,ast.Name) and target.id.startswith(('BLOCK','GROUP')):constants[target.id]=n.value.value
    return {'parseable':True,'triton_primitives':primitives,'static_constants':constants,
            'program_coordinates':program_coordinates,
            'compile_time_parameters':compile_time_parameters,
            'dot_load_strides':dot_load_strides(tree),
            'autotune_choices':sorted(configurations)}


def evidence_line_rank(line):
    if re.search(r'tl\.(?:dot|load|store|sum|max|exp|sqrt|rsqrt|atomic_\w+)\(',line):return 4
    if re.search(r'\]\(|tl\.(?:range|arange)|(?:acc|ptr|offs)\w*\s*[+*]?=',line):return 3
    if 'triton.Config(' in line or '@triton.autotune' in line:return 1
    if re.search(r'BLOCK|GROUP|num_warps|num_stages',line):return 2
    return 0


def bounded_evidence_line(line,limit=240):
    return line if len(line)<=limit else line[:limit]+' ... [line truncated; full source retained]'


def focused_code(source,limit=1800):
    """Partial normalized source statements, with original full-source hash elsewhere."""
    normalized=normalized_source(source)
    if normalized is None:return source[:limit]
    rows=[(i,line) for i,line in enumerate(normalized.splitlines(),1) if evidence_line_rank(line)>=2 and not line.lstrip().startswith(('def ','@'))]
    rows.sort(key=lambda row:evidence_line_rank(row[1]),reverse=True)
    selected=[];used=0
    for number,line in rows:
        row=f'L{number}: '+bounded_evidence_line(line.strip(),180)
        if used+len(row)+1>limit:continue
        selected.append(row);used+=len(row)+1
    return '\n'.join(selected)


def actual_change(before,after):
    left,right=normalized_source(before),normalized_source(after)
    valid=left is not None and right is not None
    diff='\n'.join(difflib.unified_diff((left or before).splitlines(),(right or after).splitlines(),fromfile='parent_ast',tofile='candidate_ast',lineterm='',n=0))
    # Rank changed operations, not context or long decorator lines. A config
    # list can otherwise consume the entire prompt before any arithmetic.
    hunks=re.split(r'(?=^@@)',diff,flags=re.MULTILINE)[1:]
    def rank(hunk):
        changed='\n'.join(line[1:] for line in hunk.splitlines() if line.startswith(('+','-')))
        return evidence_line_rank(changed)
    ordered=sorted(hunks,key=rank,reverse=True)
    focused='\n'.join('\n'.join(bounded_evidence_line(line) for line in h.splitlines()) for h in ordered) if ordered else diff
    bf,af=source_facts(before),source_facts(after)
    facts={k:{'before':bf.get(k),'after':af.get(k)} for k in (
        'triton_primitives', 'static_constants', 'autotune_choices',
        'program_coordinates', 'compile_time_parameters', 'dot_load_strides',
    ) if valid and bf.get(k)!=af.get(k)}
    changed=valid and left!=right
    descriptions=[]
    for key,change in facts.items():
        if key=='autotune_choices':
            added=sorted(set(change['after'])-set(change['before']));removed=sorted(set(change['before'])-set(change['after']))
            descriptions.append(f'autotune search choices: +{len(added)} -{len(removed)}; added={added[:1]}; removed={removed[:1]}')
        else:descriptions.append(f'{key}: {change}')
    return {'status':'observed_source_change' if changed else 'no_semantic_source_change' if valid else 'unparseable_candidate',
            'changed':changed,'observed_facts':facts,'diff':focused[:2400], 'diff_truncated':len(focused)>2400 or any(len(line)>240 for line in diff.splitlines()),
            'diff_scope':'AST-normalized source; changed operations ranked first; long lines explicitly abbreviated; comments/docstrings removed; not proof of semantic equivalence or runtime-selected configuration', 'evidence_revision':'v4r2',
            'action_key':hashlib.sha256(diff.encode()).hexdigest()[:16],
            'summary':('Observed changes: '+'; '.join(descriptions)[:900]) if facts else 'Source structure changed; no specific optimization mechanism established' if changed else 'No executable-source change established'}


def proposal_eligibility(text):
    # The fixed experiment disallows these mechanisms, even if accompanied by
    # a conditional "if allowed". Retain raw text, never inject it as a lesson.
    disallowed=re.findall(r'\b(?:(?:3x)?tf32\w*|fp16|bf16|float16|bfloat16|fp8|fp64|float64)\b',text.lower())
    return {'eligible':not disallowed,'reason':'outside_fixed_fp32_ieee_contract' if disallowed else 'proposal_only_not_verified_implementation',
            'disallowed_terms':sorted(set(disallowed))}


def enrich_attempt(record,before,after):
    proposal=record.get('action',{})
    text=' '.join(str(proposal.get(k) or '') for k in ('summary','recommended_fix','root_cause'))
    record['proposed_action']=proposal
    record['proposal_eligibility']=proposal_eligibility(text)
    change=actual_change(before,after);record['actual_change']=change
    record['transformation_tags']=sorted(change['observed_facts']) or (['actual_source_change'] if change['changed'] else [])
    if record.get('before_state'):
        record['diagnosed_bottleneck_category']=record.get('bottleneck_category')
        record['bottleneck_category']=record['before_state']['primary']
    record['action']={'summary':change['summary'],'basis':'observed_source_change_only','config_changes':change['observed_facts']}
    measured=record['measurement'];delta=measured.get('local_speedup')
    if not measured.get('available') or delta is None:effect='unmeasured'
    elif abs(delta-1)<.02:effect='uncertain_small_delta'
    else:effect='single_observation_not_confirmed'
    record['effect_evidence']={'status':effect,'relative_delta_threshold':.02,'independent_repetitions':1 if measured.get('available') else 0,
                               'reliable_gain_established':False,'note':'2% is a triage threshold, not a statistical significance test. Confirmation needs separately audited repeated timing.'}
    if measured.get('paired_regression'):
        record['effect_evidence'] = {
            'status': 'paired_regression', 'independent_repetitions': 2,
            'reliable_gain_established': False,
            'note': 'Repeated slowdown on the exact source pair under the observed conditions.',
        }
    record['strategy_eligible']=bool(change['changed'] and record['correctness_status'] in ('internal_passed','project_passed') and measured.get('available'))
    if record.get('code_evidence'):
        record['code_evidence'].update(excerpt=focused_code(after), excerpt_format='ranked_normalized_statements_v2', diff=change['diff'],diff_truncated=change['diff_truncated'],diff_scope=change['diff_scope'])
    return record


def deduplicate(items):
    """Reserve slots for independent underlying evidence, not record types."""
    result=[];used=set()
    for item in items:
        evidence=set(item.get('evidence_ids') or [])
        if evidence & used:continue
        used.update(evidence);result.append(item)
    return result
