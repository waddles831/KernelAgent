"""Bounded exact-source loop syntax observations, never compiler/causal claims."""
import ast
import hashlib
import operator
from collections import Counter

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


def _dot_address_coefficients(node, definitions):
    """Return (base, row, column) for an affine 2-D load address, or None."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value, 0, 0
    if (isinstance(node, ast.Call) and ast.unparse(node.func) in ('tl.program_id', 'tl.num_programs')
            and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)
            and type(node.args[0].value) is int and not node.keywords):
        return ast.unparse(node), 0, 0
    if isinstance(node, ast.Name):
        if node.id not in definitions:
            return node.id, 0, 0
        binding = definitions[node.id]
        if len(binding) == 1 and binding[0].lineno < node.lineno:
            return _dot_address_coefficients(binding[0], definitions)
        return None
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        binding = definitions.get(node.value.id, ())
        if len(binding) != 1 or binding[0].lineno >= node.lineno:
            return None
        origin = _unit_lane_origin(binding[0], definitions)
        if origin is None:
            return None
        if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 2:
            for axis, item in enumerate(node.slice.elts):
                other = node.slice.elts[1 - axis]
                if (isinstance(item, ast.Slice) and item.lower is item.upper is item.step is None
                        and isinstance(other, ast.Constant) and other.value is None):
                    return origin, int(axis == 0), int(axis == 1)
        return None
    if not isinstance(node, ast.BinOp) or type(node.op) not in _ADDRESS_OPERATORS:
        return None
    left = _dot_address_coefficients(node.left, definitions)
    right = _dot_address_coefficients(node.right, definitions)
    if left is None or right is None:
        return None
    if isinstance(node.op, ast.Mult):
        if left[1:] == (0, 0):
            return tuple(_multiply_stride(left[0], value) for value in right)
        if right[1:] == (0, 0):
            return tuple(_multiply_stride(value, right[0]) for value in left)
        return None
    symbol, operation = _ADDRESS_OPERATORS[type(node.op)]
    return tuple(_address_sum(a, b, symbol, operation) for a, b in zip(left, right))


_ADDRESS_OPERATORS = {ast.Add: ('+', operator.add), ast.Sub: ('-', operator.sub),
                      ast.Mult: ('*', operator.mul)}


def _address_sum(a, b, symbol, operation):
    if type(a) is type(b) is int:
        return operation(a, b)
    if b == 0:
        return a
    if a == 0 and symbol == '+':
        return b
    return f'({a} {symbol} {b})'


def _multiply_stride(a, b):
    if a == 0 or b == 0:
        return 0
    if a == 1 or b == 1:
        return b if a == 1 else a
    return a * b if type(a) is type(b) is int else f'({a} * {b})'


def _unit_lane_origin(node, definitions):
    def is_range(value):
        return (isinstance(value, ast.Call) and ast.unparse(value.func) == 'tl.arange'
                and len(value.args) == 2 and not value.keywords)

    def scalar(value):
        terms = _dot_address_coefficients(value, definitions)
        return terms[0] if terms is not None and terms[1:] == (0, 0) else None

    if is_range(node):
        return scalar(node.args[0])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        for base, vector in ((node.left, node.right), (node.right, node.left)):
            if is_range(vector):
                offset, start = scalar(base), scalar(vector.args[0])
                if offset is not None and start is not None:
                    return _address_sum(offset, start, '+', operator.add)
    return None


def dot_load_strides(tree, limit=8):
    """Trace affine addresses feeding direct 2-D dot operands in Triton source."""
    records = []
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or not any(
            ast.unparse(decorator) == 'triton.jit' for decorator in function.decorator_list
        ):
            continue
        definitions = {}
        nodes = list(ast.walk(function))
        dots = [node for node in nodes if isinstance(node, ast.Call)
                and ast.unparse(node.func) == 'tl.dot' and len(node.args) >= 2]
        if not dots:
            continue
        writes = Counter(node.id for node in nodes
                         if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
        loop_indices = {node.target.id for node in nodes
                        if isinstance(node, ast.For) and isinstance(node.target, ast.Name)
                        and isinstance(node.iter, ast.Call)
                        and ast.unparse(node.iter.func) in ('range', 'tl.range', 'tl.static_range')}
        for node in nodes:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                target = node.target
            else:
                continue
            if isinstance(target, ast.Name):
                definitions.setdefault(target.id, []).append(node.value)
        for name, count in writes.items():
            if name in loop_indices and count == 1:
                continue
            if count != len(definitions.get(name, ())):
                definitions[name] = []
        for dot in dots:
            for side, operand in zip(('left', 'right'), dot.args[:2]):
                if isinstance(operand, ast.Name):
                    binding = definitions.get(operand.id, ())
                    if len(binding) != 1 or binding[0].lineno >= operand.lineno:
                        continue
                    operand = binding[0]
                if not isinstance(operand, ast.Call) or ast.unparse(operand.func) != 'tl.load' or not operand.args:
                    continue
                address = _dot_address_coefficients(operand.args[0], definitions)
                if address is None or not all(address[1:]):
                    continue
                row, column = address[1:]
                records.append({'function': function.name, 'operand': side,
                                'row_stride_elements': row, 'column_stride_elements': column,
                                'reduction_stride_elements': column if side == 'left' else row})
                if len(records) == limit:
                    return records
    return records


def format_loops(observation, source_hash):
    if not observation or observation.get('source_sha256') != source_hash:
        return 'Loop syntax unavailable or source mismatch.'
    rows = observation.get('loops', [])
    text = 'Source loop syntax (not proof of invocation or compiler unrolling): ' + '; '.join(
        f"{r['function']} depth{r['nesting_depth']}: {r['iterator_expression']}" for r in rows[:6])
    if len(rows)>6 or observation.get('truncated'): text += '; [partial loop list]'
    return text + '\n'
