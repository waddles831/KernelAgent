"""Suggest one compiler launch setting on an already optimized extrema kernel."""

import ast
from hashlib import sha256

from .verified_extrema import REDUCTIONS, _stage_sites


OPTIONS = {"num_warps": (1, 2, 4, 8, 16, 32), "num_stages": tuple(range(1, 9))}


def primary_launch(source, capture, op):
    """Bind a unique source launch to the observed input-reduction kernel."""
    if (op not in REDUCTIONS or not capture or capture.get("status") != "observed"
            or capture.get("source_sha256") != sha256(source.encode()).hexdigest()):
        return None
    records = capture.get("launches") or []
    if not records or len(records) > 2 or any(
        row.get("backend") != "cuda" or row.get("probe_invocations") != 1 for row in records
    ):
        return None
    observed = records[0]
    tree = ast.parse(source)
    kernel = next((node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == observed.get("kernel")
                   and any(ast.unparse(d) == "triton.jit" for d in node.decorator_list)), None)
    wrapper = next((node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "kernel_function"), None)
    if kernel is None or wrapper is None or _stage_sites(kernel, op) is None:
        return None
    matches = []
    for node in ast.walk(wrapper):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Subscript):
            continue
        if not isinstance(node.func.value, ast.Name) or node.func.value.id != kernel.name:
            continue
        if any(k.arg is None for k in node.keywords):
            continue
        settings = {k.arg: k.value for k in node.keywords if k.arg in OPTIONS}
        if all(not isinstance(value, ast.Constant) or value.value == observed.get(name)
               for name, value in settings.items()):
            matches.append((node, settings))
    if len(matches) != 1:
        return None
    return *matches[0], observed


def _override(source, call, current, setting, value):
    """Modify the selected launch keyword while preserving all other bytes."""
    raw = source.encode()
    offsets = [0]
    for line in raw.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    if setting in current:
        node = current[setting]
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        replacement = str(value)
    else:
        final = call.keywords[-1] if call.keywords else call.args[-1]
        start = end = offsets[final.end_lineno - 1] + final.end_col_offset
        replacement = f", {setting}={value}"
    candidate = (raw[:start] + replacement.encode() + raw[end:]).decode()
    ast.parse(candidate)
    return candidate


def paired_edits(incumbent, incumbent_capture, target_op, *, source=None, source_capture=None, source_op=None):
    """Compare a source-observed value with a predetermined adjacent target setting."""
    target = primary_launch(incumbent, incumbent_capture, target_op)
    if target is None:
        return {"status": "unmatched_incumbent"}, {}
    call, settings, observed = target
    origin = primary_launch(source, source_capture, source_op) if source is not None else None
    available = [knob for knob, values in OPTIONS.items() if observed.get(knob) in values]
    if not available:
        return {"status": "unknown_incumbent_settings"}, {}
    borrowed = None
    setting = available[0]
    if origin is not None:
        for knob in available:
            value = origin[2].get(knob)
            if value in OPTIONS[knob] and value != observed[knob]:
                setting, borrowed = knob, value
                break
    original = observed[setting]
    values = OPTIONS[setting]
    index = values.index(original)
    generic = values[index - 1] if index else values[1]
    if borrowed is None:
        borrowed = generic
        status = "shared_local_trial"
    else:
        status = "source_setting_trial" if generic != borrowed else "same_setting_trial"
    intent = {"status": status, "kernel": observed["kernel"], "setting": setting,
              "incumbent_value": original, "control_value": generic, "memory_value": borrowed}
    control = _override(incumbent, call, settings, setting, generic)
    memory = control if generic == borrowed else _override(incumbent, call, settings, setting, borrowed)
    return intent, {"control": control, "memory": memory}
