"""Executable edits for single-load streaming reductions over the middle axis."""

import ast
import hashlib
import json

from . import verified_extrema, verified_reduction_mask


KIND = "streaming-reduction-edits-v1"
PROTOCOL = "verified-streaming-and-split-reduction-profiled-warm-start-v7"
OPS = {"sum", "mean", "min", "max", "amin", "amax"}


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


def _call(node, name):
    return isinstance(node, ast.Call) and ast.unparse(node.func) == name


def workload(problem_source, runtime):
    """Use factory facts and the reference operation to guard applicability."""
    inputs = runtime.get("inputs") or []
    if len(inputs) != 1:
        return None
    tensor = inputs[0]
    shape = tensor.get("shape") or []
    if (len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape)
            or tensor.get("dtype") != "torch.float32" or not tensor.get("contiguous")
            or runtime.get("module_parameters", {}).get("", {}).get("dim") != 1):
        return None
    operations = {op for op in OPS if any(_call(n, f"torch.{op}") for n in ast.walk(ast.parse(problem_source)))}
    if not operations:
        return None
    return {"dtype": "torch.float32", "axis": 1, "extents": shape[1:]}


def _stream(source):
    """Locate edits by code role, including differently named source/target tiles."""
    tree = ast.parse(source)
    matching = []
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or not any(
            ast.unparse(decorator) == "triton.jit" for decorator in function.decorator_list
        ):
            continue
        nodes = list(ast.walk(function))
        for loop in nodes:
            if not isinstance(loop, ast.For) or not any(_call(loop.iter, name) for name in ("range", "tl.range")):
                continue
            if len(loop.iter.args) != 3 or not isinstance(loop.iter.args[2], ast.Name):
                continue
            body = list(ast.walk(loop))
            loads = [n for n in body if _call(n, "tl.load")]
            if len(loads) != 1 or not any(_call(n, f"tl.{op}") for n in body for op in ("sum", "min", "max")):
                continue
            accumulators = [n.args[0].elts[0].id for n in nodes
                            if any(_call(n, name) for name in ("tl.full", "tl.zeros"))
                            and n.args and isinstance(n.args[0], ast.Tuple)
                            and len(n.args[0].elts) == 1 and isinstance(n.args[0].elts[0], ast.Name)]
            if len(accumulators) != 1:
                continue
            inner, reduction = accumulators[0], loop.iter.args[2].id
            if inner == reduction or not all(any(
                _call(n, "tl.arange") and len(n.args) == 2
                and isinstance(n.args[1], ast.Name) and n.args[1].id == tile
                for n in nodes
            ) for tile in (inner, reduction)):
                continue
            matching.append((inner, reduction, loop.iter, loads[0]))
    if len(matching) != 1:
        return None
    inner, reduction, loop_range, load = matching[0]
    wrapper = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kernel_function"), None)
    if wrapper is None:
        return None
    tiles = {}
    for role, name in (("inner_tile", inner), ("reduction_tile", reduction)):
        assigns = [n for n in ast.walk(wrapper) if isinstance(n, ast.Assign)
                   and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name]
        if len(assigns) != 1 or not isinstance(assigns[0].value, ast.Constant):
            return None
        value = assigns[0].value.value
        if type(value) is not int or value <= 0 or value > 4096 or value & (value - 1):
            return None
        tiles[role] = assigns[0]
    if any(k.arg != "num_stages" for k in loop_range.keywords) or any(k.arg in (None, "cache_modifier") for k in load.keywords):
        return None
    stages = next((k.value for k in loop_range.keywords if k.arg == "num_stages"), ast.Constant(None))
    eviction = next((k.value for k in load.keywords if k.arg == "eviction_policy"), ast.Constant(None))
    if (not isinstance(stages, ast.Constant) or not isinstance(eviction, ast.Constant)
            or (stages.value is not None and (type(stages.value) is not int or not 1 <= stages.value <= 8))
            or eviction.value not in (None, "evict_first", "evict_last")):
        return None
    values = {key: node.value.value for key, node in tiles.items()}
    values.update(loop_stages=stages.value, eviction_policy=eviction.value)
    return tree, tiles, loop_range, load, values


def extract(parent_source, optimized_source, condition, *, operator=None):
    """Take only the edits both source implementations actually exhibit."""
    if condition is None or parent_source == optimized_source:
        return None
    template = verified_extrema.extract(optimized_source, condition, operator)
    if template is not None and verified_extrema.apply(template, parent_source, condition, operator) is not None:
        return template
    before, after = _stream(parent_source), _stream(optimized_source)
    if before is not None and after is not None:
        changes = {key: [value, after[-1][key]] for key, value in before[-1].items() if value != after[-1][key]}
        if changes and all(after_value is not None for _, after_value in changes.values()):
            return {"kind": KIND, "workload": condition, "changes": changes}
    return verified_reduction_mask.extract(parent_source, optimized_source, condition)


def apply(rule, source, condition, *, operator=None):
    """Apply an entire verified bundle or abstain if a required role differs."""
    if rule["kind"] == verified_extrema.KIND:
        return verified_extrema.apply(rule, source, condition, operator)
    if rule["kind"] == verified_reduction_mask.KIND:
        return verified_reduction_mask.apply(rule, source, condition)
    if condition is None or rule["kind"] != KIND or rule["workload"] != condition:
        return None
    stream = _stream(source)
    if stream is None:
        return None
    _, tiles, loop_range, load, values = stream
    changes = rule["changes"]
    # A plain range has no staging annotation; it can receive a verified explicit one.
    def compatible(key, before):
        return values[key] == before or (
            key == "loop_stages" and values[key] is None and changes[key][1] is not None
        )
    if not all(compatible(key, before) for key, (before, _) in changes.items()):
        return None
    if all(values[key] == after for key, (_, after) in changes.items()):
        return None
    raw = source.encode()
    starts = [0]
    for line in raw.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    edits = []

    def replace(node, value):
        start = starts[node.lineno - 1] + node.col_offset
        end = starts[node.end_lineno - 1] + node.end_col_offset
        edits.append((start, end, value.encode()))

    def set_keyword(call, name, value):
        existing = next((keyword for keyword in call.keywords if keyword.arg == name), None)
        literal = json.dumps(value)
        if existing is not None:
            replace(existing.value, literal)
        else:
            last = call.keywords[-1] if call.keywords else call.args[-1]
            pos = starts[last.end_lineno - 1] + last.end_col_offset
            edits.append((pos, pos, f", {name}={literal}".encode()))

    for key, (_, after) in changes.items():
        if key in tiles:
            replace(tiles[key].value, str(after))
        elif key == "loop_stages":
            if isinstance(loop_range.func, ast.Name):
                replace(loop_range.func, "tl.range")
            set_keyword(loop_range, "num_stages", after)
        elif key == "eviction_policy":
            set_keyword(load, key, after)
    for start, end, replacement in sorted(edits, reverse=True):
        raw = raw[:start] + replacement + raw[end:]
    candidate = raw.decode()
    result = _stream(candidate)
    if result is None or any(result[-1][key] != after for key, (_, after) in changes.items()):
        raise RuntimeError("Executable rule did not realize every recorded edit")
    return candidate


def identity(record):
    return digest(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False))
