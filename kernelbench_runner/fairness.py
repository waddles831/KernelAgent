"""Explicit opt-in FP32/IEEE policy for fair-comparison experiments.

This is a source contract for ordinary generated Python/Triton, not a security
sandbox or a proof of arbitrary code's numerical behavior.
"""
import ast
import os

FAIRNESS_PROTOCOL = 'replay-ordered-fp32-ieee-v10'
PRECISION_POLICY = 'fp32_ieee_v2'


def fp32_to_device(value, device):
    """Preserve structure and integer/bool tensors under the FP32 contract."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.float32) if value.is_floating_point() else value.to(device=device)
    if isinstance(value, (list, tuple)):
        return type(value)(fp32_to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {key: fp32_to_device(item, device) for key, item in value.items()}
    return value


PRECISION_INSTRUCTION = (
    '\nEXPERIMENT PRECISION CONTRACT: All floating-point computation must stay '
    'FP32. No FP16/BF16/FP8 casts or TF32. Every Triton dot must explicitly use '
    'input_precision="ieee" (or omit it under the enforced IEEE default). '
    'Do not override precision settings or use inline assembly/dot_scaled.\n'
)


def enabled():
    return os.environ.get('KERNELAGENT_FAIR_COMPARISON') == '1'


def validate_fp32_source(source):
    tree = ast.parse(source)
    dot_names = {'dot'}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == 'triton.language':
            dot_names.update(a.asname or a.name for a in node.names if a.name == 'dot')
    forbidden = {'float16', 'bfloat16', 'half', 'float64', 'double', 'float8e4nv', 'float8e5',
                 'float8_e4m3fn', 'float8_e5m2', 'dot_scaled', 'inline_asm_elementwise'}
    for node in ast.walk(tree):
        name = (node.attr if isinstance(node, ast.Attribute) else
                node.id if isinstance(node, ast.Name) else None)
        if name in forbidden or (name and name.startswith('float8')):
            raise ValueError(f'FP32 precision contract forbids {name}')
        if isinstance(node, ast.ImportFrom):
            if any(a.name in forbidden or a.name.startswith('float8') for a in node.names):
                raise ValueError('FP32 precision contract forbids reduced precision imports')
        if isinstance(node, ast.Call):
            function = (node.func.attr if isinstance(node.func, ast.Attribute) else
                        node.func.id if isinstance(node.func, ast.Name) else '')
            if function in dot_names:
                for index, allowed in ((3, ('ieee', None)), (4, (False, None))):
                    if len(node.args) > index and not (
                        isinstance(node.args[index], ast.Constant)
                        and node.args[index].value in allowed
                    ):
                        raise ValueError('FP32 precision contract forbids relaxed positional dot precision')
            if function == 'to':
                for value in node.args + [k.value for k in node.keywords if k.arg == 'dtype']:
                    if isinstance(value, ast.Constant) and isinstance(value.value, str) and any(
                        token in value.value for token in ('float16', 'bfloat16', 'float64', 'float8', 'half', 'double')
                    ):
                        raise ValueError('FP32 precision contract forbids reduced precision dtype strings')
            for keyword in node.keywords:
                if keyword.arg == 'input_precision' and not (
                    isinstance(keyword.value, ast.Constant) and keyword.value.value == 'ieee'):
                    raise ValueError('FP32 precision contract requires literal input_precision="ieee"')
                if keyword.arg == 'allow_tf32' and not (
                    isinstance(keyword.value, ast.Constant) and keyword.value.value is False):
                    raise ValueError('FP32 precision contract requires allow_tf32=False')
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'set_float32_matmul_precision':
                if not (len(node.args) == 1 and isinstance(node.args[0], ast.Constant)
                        and node.args[0].value == 'highest'):
                    raise ValueError('FP32 precision contract forbids relaxed matmul precision')
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Attribute) and target.attr in ('allow_tf32', 'fp32_default'):
                    expected = False if target.attr == 'allow_tf32' else 'ieee'
                    if not (isinstance(node.value, ast.Constant) and node.value.value == expected):
                        raise ValueError('FP32 precision contract forbids overriding runtime defaults')


def enforce_runtime():
    if not enabled():
        return
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    import torch
    import triton
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    triton.knobs.language.fp32_default = 'ieee'


def check_candidate_file(path):
    if enabled():
        from pathlib import Path
        source=Path(path).read_text()
        validate_fp32_source(source)
        if os.environ.get('KERNELAGENT_INVOCATION_PROTOCOL')=='explicit-state-v1':
            from .invocation import validate_source
            validate_source(source.split('# ModelNew adapter generated by kernelbench_runner.')[0])
        enforce_runtime()
