"""Versioned explicit tensor-state API shared by tests and final adapters."""
import ast
import inspect
import os

VERSION='explicit-state-v1'
RULES=(
 'CALLING CONTRACT explicit-state-v1: runtime positional arguments begin with get_inputs(). '
 'If the reference Model has parameters/buffers, declare every state tensor you need as an explicit REQUIRED positional argument '
 '(no default=None, no hiding it in *args/**kwargs). State is appended in registration order: list(model.parameters()) then '
 'list(model.buffers()); declare the required PREFIX in that order, using placeholders for earlier unused state. '
 'For example kernel_function(x, weight, bias, eps=1e-5). Constructor scalars configure Model and are NOT appended as runtime inputs; '
 'use the task constructor values as explicit defaults/configuration in the wrapper. '
 'No model/module object, reference output or ambient globals is passed. Do not use GC, module/global scans, reflection or caller frames '
 'to discover tensors or model configuration. Tests and final evaluation use the SAME invocation helper.'
)


def protocol(value=None):return value or os.environ.get('KERNELAGENT_INVOCATION_PROTOCOL','legacy')


def validate_source(source):
    # The trusted generated adapter is validated separately from raw kernel code.
    tree=ast.parse(source)
    if any(isinstance(n,ast.ClassDef) and n.name=='ModelNew' for n in tree.body):
        raise ValueError(VERSION+': provide kernel_function only; ModelNew is framework-owned')
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            names=[a.name.split('.')[0] for a in n.names] if isinstance(n,ast.Import) else [(n.module or '').split('.')[0]]
            if set(names)&{'gc','inspect'}:raise ValueError(VERSION+': GC/reflection-based model or tensor discovery is forbidden; use explicit state arguments')
        if isinstance(n,ast.Attribute) and n.attr in ('modules','_getframe','f_locals','f_globals','__globals__'):
            # nn.Module.modules() cannot be needed: no module object is part of this API.
            raise ValueError(VERSION+': ambient module/frame access is forbidden')
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('globals','locals','eval','exec','__import__'):
            raise ValueError(VERSION+': dynamic ambient state access is forbidden')


def state_arguments(kernel,model,inputs,invocation_protocol=None):
    count=sum(p.default is inspect.Parameter.empty for p in inspect.signature(kernel).parameters.values()
              if p.kind in (inspect.Parameter.POSITIONAL_ONLY,inspect.Parameter.POSITIONAL_OR_KEYWORD))
    state=list(model.parameters())+list(model.buffers());additional=max(0,count-len(inputs))
    if additional>len(state):raise TypeError('kernel_function requires more state tensors than the reference model provides')
    if protocol(invocation_protocol)==VERSION and state and additional==0:
        raise TypeError(VERSION+': stateful task requires explicit REQUIRED positional state arguments; optional weight=None or *args does not request state. '+RULES)
    return state[:additional]


def invoke_kernel(kernel,model,inputs,invocation_protocol=None):
    return kernel(*inputs,*state_arguments(kernel,model,inputs,invocation_protocol))
