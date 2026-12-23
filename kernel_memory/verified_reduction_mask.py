"""Recognize and replay the guarded row-mask optimization for streaming reductions."""

import ast
from dataclasses import dataclass


KIND = "streaming-reduction-tail-mask-v1"
FLAG = "_MEMORY_FULL_REDUCTION_TILES"


def _name(node, value):
    return isinstance(node, ast.Name) and node.id == value


def _constant(node, value):
    return isinstance(node, ast.Constant) and type(node.value) is type(value) and node.value == value


def _call(node, function):
    return isinstance(node, ast.Call) and ast.unparse(node.func) == function


def _keyword(call, name):
    return next((item for item in call.keywords if item.arg == name), None)


def _definitions(kernel):
    assignments = {}
    for node in ast.walk(kernel):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            # An ambiguous definition cannot establish a mask precondition.
            assignments[name] = None if name in assignments else node.value
    return assignments


@dataclass
class Stream:
    tree: ast.Module
    kernel: ast.FunctionDef
    launch: ast.Call
    loop: ast.For
    extent: ast.Name
    tile: ast.Name
    definitions: dict

    def host_arg(self, name):
        keyword = _keyword(self.launch, name)
        if keyword is not None:
            return keyword.value
        for index, arg in enumerate(self.kernel.args.args):
            if arg.arg == name and index < len(self.launch.args):
                return self.launch.args[index]
        return None

    def guard(self):
        extent = self.host_arg(self.extent.id)
        tile = self.host_arg(self.tile.id)
        if not isinstance(extent, ast.Name) or not isinstance(tile, ast.Name):
            return None
        return ast.Compare(ast.BinOp(extent, ast.Mod(), tile), [ast.Eq()], [ast.Constant(0)])


def _stream(source):
    tree = ast.parse(source)
    kernels = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
               and any(ast.unparse(d) == "triton.jit" for d in node.decorator_list)}
    wrapper = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kernel_function"), None)
    if wrapper is None:
        return None
    launches = [n for n in ast.walk(wrapper) if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)
                and isinstance(n.func.value, ast.Name) and n.func.value.id in kernels]
    if len(launches) != 1:
        return None
    launch = launches[0]
    kernel = kernels[launch.func.value.id]
    if kernel.args.posonlyargs or kernel.args.defaults or kernel.args.kwonlyargs or kernel.args.vararg or kernel.args.kwarg:
        return None
    loops = [n for n in ast.walk(kernel) if isinstance(n, ast.For)]
    if len(loops) != 1:
        return None
    loop = loops[0]
    if (not isinstance(loop.target, ast.Name) or not any(_call(loop.iter, name) for name in ("range", "tl.range"))
            or len(loop.iter.args) != 3 or not _constant(loop.iter.args[0], 0)
            or not all(isinstance(arg, ast.Name) for arg in loop.iter.args[1:])):
        return None
    if not any(_call(n, name) for n in ast.walk(loop) for name in ("tl.min", "tl.max", "tl.sum")):
        return None
    return Stream(tree, kernel, launch, loop, *loop.iter.args[1:], _definitions(kernel))


def _broadcast(node, row):
    if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Tuple) or len(node.slice.elts) != 2:
        return False
    full, singleton = node.slice.elts[::(1 if row else -1)]
    return isinstance(full, ast.Slice) and full.lower is full.upper is full.step is None and _constant(singleton, None)


def _resolve(node, definitions):
    return definitions.get(node.id, node) if isinstance(node, ast.Name) else node


def _row_mask(node, stream):
    if not _broadcast(node, row=True):
        return False
    comparison = _resolve(node.value, stream.definitions)
    if (not isinstance(comparison, ast.Compare) or len(comparison.ops) != 1
            or not isinstance(comparison.ops[0], ast.Lt) or not _name(comparison.comparators[0], stream.extent.id)):
        return False
    offsets = _resolve(comparison.left, stream.definitions)
    if not isinstance(offsets, ast.BinOp) or not isinstance(offsets.op, ast.Add):
        return False
    for base, lanes in ((offsets.left, offsets.right), (offsets.right, offsets.left)):
        lanes = _resolve(lanes, stream.definitions)
        if (_name(base, stream.loop.target.id) and _call(lanes, "tl.arange") and len(lanes.args) == 2
                and _constant(lanes.args[0], 0) and _name(lanes.args[1], stream.tile.id)):
            return True
    return False


def _inner_mask(stream, load):
    keyword = _keyword(load, "mask")
    mask = _resolve(keyword.value, stream.definitions) if keyword else None
    if not isinstance(mask, ast.BinOp) or not isinstance(mask.op, ast.BitAnd):
        return None
    for row, inner in ((mask.left, mask.right), (mask.right, mask.left)):
        if _row_mask(row, stream) and _broadcast(inner, row=False):
            return inner
    return None


def _baseline(stream):
    if stream is None or stream.guard() is None:
        return None
    loads = [n for n in ast.walk(stream.loop) if _call(n, "tl.load")]
    if len(loads) != 1 or any(kw.arg is None for kw in loads[0].keywords):
        return None
    inner = _inner_mask(stream, loads[0])
    return (loads[0], inner) if inner is not None else None


def extract(parent_source, optimized_source, condition):
    original = _stream(parent_source)
    candidate = _stream(optimized_source)
    if condition is None or _baseline(original) is None or candidate is None:
        return None
    guard = candidate.guard()
    loads = [n for n in ast.walk(candidate.loop) if _call(n, "tl.load")]
    if guard is None or len(loads) != 2:
        return None
    flags = {arg.arg for arg in candidate.kernel.args.args
             if arg.annotation is not None and ast.unparse(arg.annotation) == "tl.constexpr"}
    wrapper = next(n for n in candidate.tree.body if isinstance(n, ast.FunctionDef) and n.name == "kernel_function")
    definitions = _definitions(wrapper)
    for branch in ast.walk(candidate.loop):
        if not isinstance(branch, ast.If) or not isinstance(branch.test, ast.Name) or branch.test.id not in flags:
            continue
        host_guard = candidate.host_arg(branch.test.id)
        if not isinstance(host_guard, ast.Name):
            continue
        definition = _resolve(host_guard, definitions)
        if definition is None or ast.dump(definition) != ast.dump(guard):
            continue
        fast = [n for stmt in branch.body for n in ast.walk(stmt) if _call(n, "tl.load")]
        tail = [n for stmt in branch.orelse for n in ast.walk(stmt) if _call(n, "tl.load")]
        if len(fast) != 1 or len(tail) != 1:
            continue
        fast_mask = _keyword(fast[0], "mask")
        tail_inner = _inner_mask(candidate, tail[0])
        if fast_mask is not None and tail_inner is not None and ast.dump(fast_mask.value) == ast.dump(tail_inner):
            return {"kind": KIND, "workload": condition}
    return None


def apply(rule, source, condition):
    if condition is None or rule["kind"] != KIND or rule["workload"] != condition:
        return None
    stream = _stream(source)
    match = _baseline(stream)
    if match is None or FLAG in source:
        return None
    load, inner = match
    mask = _keyword(load, "mask")
    mask.value = ast.IfExp(ast.Name(FLAG, ast.Load()), inner, mask.value)
    stream.kernel.args.args.append(ast.arg(FLAG, ast.Attribute(ast.Name("tl", ast.Load()), "constexpr", ast.Load())))
    stream.launch.keywords.append(ast.keyword(FLAG, stream.guard()))
    return ast.unparse(ast.fix_missing_locations(stream.tree)) + "\n"
