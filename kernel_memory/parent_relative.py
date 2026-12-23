"""Quotation and provenance checks, not semantic novelty or benefit proof."""
import hashlib
import io
import json
import tokenize
VERSION = 'parent-relative-v1'

def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()

def tokens(text):
    try:
        return [(t.type,t.string) for t in tokenize.generate_tokens(io.StringIO(text).readline)
                if t.type not in (tokenize.COMMENT,tokenize.NL,tokenize.NEWLINE,tokenize.INDENT,tokenize.DEDENT,tokenize.ENDMARKER)]
    except (tokenize.TokenError,IndentationError) as exc:
        raise ValueError('Malformed code evidence') from exc

def span_has_code(parent,start,end):
    """Inspect a quote in its original lexical context, including partial lines.

    A valid span may start inside a suite, open call, or multiline string. It
    need not tokenize independently. The complete parent remains authoritative.
    """
    try:
        return any(t.type not in (tokenize.COMMENT,tokenize.NL,tokenize.NEWLINE,
                       tokenize.INDENT,tokenize.DEDENT,tokenize.ENDMARKER)
                   and t.start[0] <= end and t.end > (start,0)
                   for t in tokenize.generate_tokens(
                       io.StringIO(''.join(parent['lines'])).readline))
    except (tokenize.TokenError,IndentationError) as exc:
        raise ValueError('Malformed parent code evidence') from exc

def parent_for(source,namespace_id,task_id):
    return dict(protocol=VERSION,namespace_id=namespace_id,task_id=task_id,
                status='current_parent' if source else 'no_parent',sha256=sha(source) if source else None,
                lines=source.splitlines(keepends=True))

def anchor(value,parent):
    if not isinstance(value,dict):raise ValueError('Parent anchor required')
    start,end=value.get('start_line'),value.get('end_line')
    if (type(start) is not int or type(end) is not int or start<1 or end<start
            or end>len(parent['lines']) or value.get('parent_sha256')!=parent['sha256']):
        raise ValueError('Stale or unavailable parent span')
    quote=''.join(parent['lines'][start-1:end])
    if value.get('quote')!=quote or not span_has_code(parent,start,end):raise ValueError('Invented or empty parent quotation')
    return quote

def validate(value,parent,decision):
    if not isinstance(value,dict) or value.get('protocol')!=VERSION:raise ValueError('Versioned parent evidence required')
    if any(value.get(k)!=parent[k] for k in ('namespace_id','task_id','sha256','status')):raise ValueError('Foreign or stale parent evidence')
    retained,changes=value.get('retained'),value.get('changes')
    if not isinstance(retained,list) or not isinstance(changes,list):raise ValueError('Retained structure and proposed changes required')
    if parent['status']=='no_parent':
        if retained or changes:raise ValueError('Generation has no parent anchors')
        return
    for item in retained:anchor(item,parent)
    for item in changes:
        anchor(item,parent);replacement=item.get('replacement')
        if not isinstance(replacement,str):raise ValueError('Textual no-op proposal')
        # Compare in the whole parent: isolated spans can have incomplete
        # indentation/brackets/strings even when their replacement is valid.
        source=''.join(parent['lines'])
        changed=''.join(parent['lines'][:item['start_line']-1])+replacement+''.join(parent['lines'][item['end_line']:])
        if tokens(source)==tokens(changed):raise ValueError('Textual no-op proposal')
        if not isinstance(item.get('reason'),str) or not item['reason'].strip():raise ValueError('Change reason required')
    if decision=='adapt' and not changes:raise ValueError('Adapt requires a parent-relative change')

def apply_changes(parent, changes):
    """Apply non-overlapping parent-bound edits without shifting line numbers."""
    for change in changes:
        anchor(change, parent)
    lines = parent['lines'].copy()
    boundary = len(lines)
    for change in sorted(changes, key=lambda row: row['start_line'], reverse=True):
        start, end = change['start_line'] - 1, change['end_line']
        if end > boundary:
            raise ValueError('Overlapping target edit spans')
        lines[start:end] = [change['replacement']]
        boundary = start
    return ''.join(lines)


def identity(proposal):
    return sha(json.dumps(proposal,sort_keys=True,ensure_ascii=False,allow_nan=False))

def instructions(items):
    proposals={i['source_id']:i['semantic_adaptation_proposal'] for i in items if 'parent_relative_evidence' in i.get('semantic_adaptation_proposal',{})}
    if not proposals:return ''
    return ('PARENT-RELATIVE PROPOSAL HASHES '+json.dumps({s:identity(p) for s,p in proposals.items()})+
            '\nEach MEMORY_DECISION_JSON source item requires proposal_disposition: '
            '{"protocol":"parent-relative-v1","proposal_sha256":"supplied hash","disposition":"accept|amend|reject",'
            '"reason":"concrete reason","amendment":"revised plan for amend; otherwise empty"}. '
            'Use reject with source reject, accept/amend with adopt/adapt. You may amend or reject. '
            'Quotations and textual differences do not establish semantic novelty or benefit.\n')

def dispositions(decision,items):
    errors=[]
    decision=decision if isinstance(decision,dict) else {}
    entries=decision.get('items',[])
    rows={r['source_id']:r for r in entries if isinstance(r,dict) and isinstance(r.get('source_id'),str)} if isinstance(entries,list) else {}
    for item in items:
        p=item.get('semantic_adaptation_proposal') or {}
        if 'parent_relative_evidence' not in p:continue
        row=rows.get(item['source_id'],{});d=row.get('proposal_disposition')
        if (not isinstance(d,dict) or d.get('protocol')!=VERSION or d.get('proposal_sha256')!=identity(p)
                or d.get('disposition') not in ('accept','amend','reject')
                or not isinstance(d.get('reason'),str) or not d['reason'].strip()
                or not isinstance(d.get('amendment'),str)
                or (d.get('disposition')=='amend')!=bool(d.get('amendment','').strip())
                or (d.get('disposition')=='reject')!=(row.get('decision')=='reject')):
            errors.append('invalid_parent_proposal_disposition:'+item['source_id'])
    return errors


def binding_errors(items, *, namespace_id, task_id, parent_sha256):
    errors=[]
    for item in items:
        evidence=(item.get('semantic_adaptation_proposal') or {}).get('parent_relative_evidence')
        if evidence is not None and (not isinstance(evidence,dict)
                or evidence.get('namespace_id')!=namespace_id or evidence.get('task_id')!=task_id
                or evidence.get('sha256')!=parent_sha256):
            errors.append('parent_proposal_binding_mismatch:'+item['source_id'])
    return errors
