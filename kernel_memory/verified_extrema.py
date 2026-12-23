"""Transfer a verified value-extrema kernel between matched min/max workloads."""

import ast


KIND = "value-extrema-template-v1"
REDUCTIONS = {"min": ("min", "minimum"), "max": ("max", "maximum")}
IDENTITIES = {"min": "inf", "max": "-inf"}


def operator(problem_source):
    """Accept torch.min/max over the constructor axis returning values only."""
    tree = ast.parse(problem_source)
    model = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Model"), None)
    if model is None:
        return None
    forward = next((node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "forward"), None)
    if forward is None:
        return None
    statements = forward.body
    if (statements and isinstance(statements[0], ast.Expr)
            and isinstance(statements[0].value, ast.Constant) and isinstance(statements[0].value.value, str)):
        statements = statements[1:]
    if len(statements) != 1 or not isinstance(statements[0], ast.Return):
        return None
    result = statements[0].value
    if (not isinstance(result, ast.Subscript) or not isinstance(result.slice, ast.Constant)
            or type(result.slice.value) is not int or result.slice.value != 0):
        return None
    call = result.value
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute)
            or ast.unparse(call.func.value) != "torch" or call.func.attr not in REDUCTIONS
            or len(forward.args.args) != 2 or len(call.args) != 1
            or not isinstance(call.args[0], ast.Name) or call.args[0].id != forward.args.args[1].arg
            or [(keyword.arg, ast.unparse(keyword.value)) for keyword in call.keywords] != [("dim", "self.dim")]):
        return None
    return call.func.attr


def _call(node, name):
    return isinstance(node, ast.Call) and ast.unparse(node.func) == name


def _depends(node, names):
    return any(isinstance(item, ast.Name) and item.id in names for item in ast.walk(node))


def _assignments(function):
    pairs = []
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            pairs.extend((target.id, node.value) for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            pairs.append((node.target.id, node.value))
    return pairs


def _closure(assignments, seeds, source):
    names = set(seeds)
    while True:
        expanded = names | {name for name, value in assignments if source(value) or _depends(value, names)}
        if expanded == names:
            return names
        names = expanded


def _split_stages(wrapper, kernels):
    """Recognize a producer/consumer scratch buffer, with an optional direct path."""
    allocations = {name for name, value in _assignments(wrapper) if _call(value, "torch.empty")}
    returns = {node.value.id for node in ast.walk(wrapper)
               if isinstance(node, ast.Return) and isinstance(node.value, ast.Name)}
    launches = [node for node in ast.walk(wrapper) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Subscript) and ast.unparse(node.func.value) in kernels]
    if {ast.unparse(node.func.value) for node in launches} != set(kernels):
        return None
    if any(len(node.args) < 2 or not all(isinstance(arg, ast.Name) for arg in node.args[:2]) for node in launches):
        return None
    chains = []
    for node in ast.walk(wrapper):
        for body in (getattr(node, "body", None), getattr(node, "orelse", None)):
            if not isinstance(body, list):
                continue
            calls = [stmt.value for stmt in body if isinstance(stmt, ast.Expr) and stmt.value in launches]
            for first, second in zip(calls, calls[1:]):
                scratch = first.args[1].id
                if (scratch in allocations - returns and scratch == second.args[0].id
                        and second.args[1].id in allocations & returns
                        and first.args[0].id not in allocations
                        and ast.unparse(first.func.value) != ast.unparse(second.func.value)):
                    chains.append((first, second))
    if len(chains) != 1:
        return None
    first, second = chains[0]
    if any(node not in (first, second) and
           (node.args[0].id != first.args[0].id or node.args[1].id != second.args[1].id)
           for node in launches):
        return None
    return [kernels[name] for name in sorted(kernels)]


def _stage_sites(kernel, op):
    """Trace reduction operands from loads and neutral fills, leaving index clamps intact."""
    params = kernel.args.args
    if len(params) < 2:
        return None
    assignments = _assignments(kernel)
    nodes = list(ast.walk(kernel))
    loads = [node for node in nodes if _call(node, "tl.load")]
    stores = [node for node in nodes if _call(node, "tl.store")]
    src = _closure(assignments, [params[0].arg], lambda _: False)
    dst = _closure(assignments, [params[1].arg], lambda _: False)
    if (not loads or not stores
            or any(not load.args or not _depends(load.args[0], src) for load in loads)
            or any(len(store.args) < 2 or not _depends(store.args[0], dst) for store in stores)):
        return None
    neutral_sites = {node.args[1] for node in nodes if _call(node, "tl.full") and len(node.args) > 1}
    neutral_sites.update(kw.value for load in loads for kw in load.keywords if kw.arg == "other")
    neutral_sites.update(arg for node in nodes if _call(node, "tl.where") for arg in node.args[1:3])
    while True:
        aliases = {value for name, value in assignments
                   if any(isinstance(site, ast.Name) and site.id == name for site in neutral_sites)}
        if aliases <= neutral_sites:
            break
        neutral_sites.update(aliases)
    neutral_calls = [node for node in nodes if _call(node, "float") and len(node.args) == 1
                     and isinstance(node.args[0], ast.Constant) and node.args[0].value in IDENTITIES.values()]
    if not neutral_calls or any(node not in neutral_sites or node.args[0].value != IDENTITIES[op] for node in neutral_calls):
        return None
    identities = [node.args[0] for node in neutral_calls]
    def provides_value(node):
        return any(item in loads or item in identities for item in ast.walk(node))
    values = _closure(assignments, (), provides_value)
    def data(node):
        return _depends(node, values) or provides_value(node)
    if (any(not data(store.args[1]) or data(store.args[0]) for store in stores)
            or any(data(load.args[0]) for load in loads)
            or any(isinstance(node, ast.Compare) and data(node) for node in nodes)):
        return None
    reductions = []
    attrs = {attr for group in REDUCTIONS.values() for attr in group}
    for node in nodes:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if ast.unparse(node.func.value) != "tl" or node.func.attr not in attrs:
            continue
        argc = 2 if node.func.attr in ("minimum", "maximum") else 1
        operands = node.args[:argc]
        if not any(data(x) for x in operands):
            continue
        if len(operands) != argc or not all(data(x) for x in operands) or node.func.attr not in REDUCTIONS[op]:
            return None
        reductions.append(node.func)
    return (reductions, identities) if reductions else None


def _sites(source, op):
    tree = ast.parse(source)
    kernels = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and any(ast.unparse(decorator) == "triton.jit" for decorator in node.decorator_list)]
    if len(kernels) not in (1, 2, 3):
        return None
    wrappers = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "kernel_function"]
    if len(wrappers) != 1:
        return None
    if len(kernels) > 1:
        stages = _split_stages(wrappers[0], {kernel.name: kernel for kernel in kernels})
        if stages is None:
            return None
        extrema, identities = [], []
        for stage in stages:
            sites = _stage_sites(stage, op)
            if sites is None:
                return None
            stage_extrema, stage_identities = sites
            extrema.extend(stage_extrema)
            identities.extend(stage_identities)
        return tree, extrema, identities
    kernel = kernels[0]
    launches = [node for node in ast.walk(wrappers[0]) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Subscript) and ast.unparse(node.func.value) == kernel.name]
    if len(launches) != 1 or not any(isinstance(node, ast.For) for node in ast.walk(kernel)):
        return None
    sites = _stage_sites(kernel, op)
    return (tree, *sites) if sites is not None else None


def extract(source, condition, op):
    if condition is None or op not in REDUCTIONS or _sites(source, op) is None:
        return None
    return {"kind": KIND, "workload": condition, "source_operator": op, "source_kernel": source}


def apply(rule, starting_kernel, condition, target_op):
    if (condition is None or rule["kind"] != KIND or condition != rule["workload"]
            or target_op not in REDUCTIONS or _sites(starting_kernel, target_op) is None):
        return None
    original = rule["source_kernel"]
    source_op = rule["source_operator"]
    if source_op == target_op:
        return original if original != starting_kernel else None
    sites = _sites(original, source_op)
    if sites is None:
        return None
    tree, extrema, identities = sites
    mapping = dict(zip(REDUCTIONS[source_op], REDUCTIONS[target_op]))
    for attribute in extrema:
        attribute.attr = mapping[attribute.attr]
    for literal in identities:
        literal.value = IDENTITIES[target_op]
    return ast.unparse(tree) + "\n"
