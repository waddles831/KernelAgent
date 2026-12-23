"""Bounded, code-derived feedback; diagnoses are not implementation evidence."""
import ast
import difflib
import hashlib
from itertools import islice

PROTOCOL = 'source-diff-resources-v2'


def source_feedback(parent, candidate, max_chars=1600):
    if not parent or not candidate:
        return 'Actual source change unavailable (missing parent or candidate).'
    digest = lambda source: hashlib.sha256(source.encode()).hexdigest()
    header = f"Parent SHA256: {digest(parent)}\nCandidate SHA256: {digest(candidate)}\n"
    try:
        before = ast.unparse(ast.parse(parent))
        after = ast.unparse(ast.parse(candidate))
        mode = 'Python AST-normalized source (comments/formatting omitted)'
    except (SyntaxError, ValueError, RecursionError):
        before, after = parent, candidate
        mode = 'raw source (AST normalization unavailable)'
    if before == after:
        return header + f'No change in {mode}; this is not proof of identical compiled behavior.'
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(),
                                fromfile='parent', tofile='candidate', n=2)
    excerpt = '\n'.join(islice(diff, 81))
    truncated = len(excerpt) > max_chars or len(excerpt.splitlines()) > 80
    excerpt = '\n'.join(excerpt.splitlines()[:80])[:max_chars]
    return header + f'{mode}:\n```diff\n{excerpt}\n```' + (
        '\n[Partial diff; consult archived exact sources for omitted changes.]' if truncated else '')
