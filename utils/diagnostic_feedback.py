"""Bound compiler/test diagnostics in prompts while retaining raw evidence."""
import hashlib
import re


def verifier_feedback(text: str) -> str:
    """Keep verifier coordinates and errors while removing local clock and path data."""
    text = re.sub(r'^(VERIFY: trial [1-9][0-9]* \w+) [0-9]+\.[0-9]{6}(?=\r?$)',
                  r'\1', text, flags=re.MULTILINE)
    return re.sub(
        r'^([ \t]*)/[^:\r\n]*/(?=[^/:\r\n]+\.py:\d+:\d+: (?:error|warning|note|remark):)',
        r'\1', text, flags=re.MULTILINE,
    )


def bounded_diagnostic(text,limit=12000):
    if not isinstance(text,str) or len(text)<=limit:return text
    if limit<1024:raise ValueError('Diagnostic limit must allow useful error context')
    digest=hashlib.sha256(text.encode()).hexdigest()
    header=f'[Diagnostic abbreviated: {len(text)} characters; sha256={digest}; full output archived locally.]\n'
    head=text[:limit//4];tail=text[-limit//4:]
    budget=limit-len(header)-len(head)-len(tail)-100
    important=[]
    for line in text.splitlines():
        if re.search(r'error|failed|exception|outofmemory|resource|unsupported|invalid',line,re.I):
            excerpt=line if len(line)<=480 else line[:240]+' ... '+line[-235:]
            if sum(len(x)+1 for x in important)+len(excerpt)>budget:break
            important.append(excerpt)
    return (header+head+'\n[... selected diagnostic lines ...]\n'+'\n'.join(important)+'\n[... diagnostic tail ...]\n'+tail)[:limit]


def diagnostic_summary(text, limit=400):
    """Keep an actionable compiler cause before truncating traceback boilerplate."""
    if not text or len(text) <= limit:
        return text
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # PTXAS's concrete rejection precedes a large generated-code dump. Prefer
    # it over generic CompilationError/traceback headings, retaining raw logs.
    causes = [line for line in lines if re.search(
        r"ptxas .*error\s*:|(?:TypeError|ValueError|RuntimeError|OutOfResources|AssertionError):", line)]
    if not causes:
        return text[:limit]
    return (causes[-1] if not any('ptxas ' in x for x in causes)
            else next(x for x in causes if 'ptxas ' in x))[:limit]


def incompatible_triton_cache_policy(source):
    """Recognize only literal load options on an imported Triton language name.

    This is an early compiler diagnostic, not a source rewrite or correctness
    check. Dynamic options and unknown bindings are left to the real compiler.
    """
    import ast
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    names = {alias.asname or 'triton' for node in tree.body
             if isinstance(node, ast.Import) for alias in node.names
             if alias.name == 'triton.language'}
    aliases = {alias.asname or alias.name for node in tree.body
               if isinstance(node, ast.ImportFrom) and node.module == 'triton'
               for alias in node.names if alias.name == 'language'}
    aliases.update(alias.asname for node in tree.body if isinstance(node, ast.Import)
                   for alias in node.names if alias.name == 'triton.language' and alias.asname)
    # An assigned/parameter name might shadow an import. Do not guess its type.
    shadowed = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Store)}
    shadowed.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
    aliases -= shadowed
    names -= shadowed
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != 'load':
            continue
        owner = node.func.value
        imported = (isinstance(owner, ast.Name) and owner.id in aliases) or (
            isinstance(owner, ast.Attribute) and owner.attr == 'language'
            and isinstance(owner.value, ast.Name) and owner.value.id in names)
        options = {kw.arg: kw.value.value for kw in node.keywords if isinstance(kw.value, ast.Constant)}
        if imported and options.get('cache_modifier') == '.cg' and options.get('eviction_policy') == 'evict_first':
            return (f'CompilationError: line {node.lineno}: NVIDIA PTXAS rejects '
                    'tl.load(cache_modifier=".cg", eviction_policy="evict_first"). '
                    'Omit eviction_policy when using ".cg"; preserve masks and numerical semantics.')
    return None
