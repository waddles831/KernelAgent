"""Bounded exact-source loop syntax observations, never compiler/causal claims."""
import ast
import hashlib

VERSION = 'loop-structure-v1'


def loop_structure(source, limit=32):
    source = source or ''
    result = {'version':VERSION, 'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
              'status':'observed_source_syntax', 'loops':[], 'truncated':False,
              'scope':'For loops in top-level wrapper/JIT functions only; other control flow not summarized. Syntax is not proof of invocation, compiler unrolling, trip count or causal benefit.'}
    if not source:
        result['status'] = 'no_candidate_source'; return result
    try: tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        result['status'] = 'unparseable'; return result
    jit_names = {'jit'}
    for node in tree.body:
        if isinstance(node,ast.ImportFrom) and node.module == 'triton':
            jit_names.update(a.asname or a.name for a in node.names if a.name == 'jit')
    def jit_decorator(d):
        node = d.func if isinstance(d,ast.Call) else d
        return isinstance(node,ast.Attribute) and node.attr in ('jit','autotune','heuristics') or isinstance(node,ast.Name) and node.id in jit_names
    for fn in tree.body:
        if not isinstance(fn,(ast.FunctionDef,ast.AsyncFunctionDef)) or not (
                fn.name == 'kernel_function' or any(jit_decorator(d) for d in fn.decorator_list)):
            continue
        class Visitor(ast.NodeVisitor):
            depth = 0
            def visit_FunctionDef(self,node): pass  # Nested helpers have separate/unknown scope.
            visit_AsyncFunctionDef = visit_FunctionDef
            def visit_For(self,node):
                if len(result['loops']) >= limit:
                    result['truncated'] = True; return
                expression = ast.unparse(node.iter)
                call = ast.unparse(node.iter.func) if isinstance(node.iter,ast.Call) else None
                row = {'function':fn.name, 'line':node.lineno, 'nesting_depth':self.depth,
                       'iterator_call_syntax':call, 'iterator_expression':expression[:160],
                       'expression_truncated':len(expression)>160,
                       'iterator_expression_sha256':hashlib.sha256(expression.encode()).hexdigest()}
                result['loops'].append(row)
                self.depth += 1
                for child in node.body + node.orelse: self.visit(child)
                self.depth -= 1
        visitor = Visitor()
        for node in fn.body: visitor.visit(node)
    return result


def format_loops(observation, source_hash):
    if not observation or observation.get('source_sha256') != source_hash:
        return 'Loop syntax unavailable or source mismatch.'
    rows = observation.get('loops', [])
    text = 'Source loop syntax (not proof of invocation or compiler unrolling): ' + '; '.join(
        f"{r['function']} depth{r['nesting_depth']}: {r['iterator_expression']}" for r in rows[:6])
    if len(rows)>6 or observation.get('truncated'): text += '; [partial loop list]'
    return text + '\n'
