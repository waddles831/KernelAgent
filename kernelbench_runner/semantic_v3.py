"""Versioned finite-value coverage on fixed task shapes; no task-ID rules."""
import ast
import hashlib
from pathlib import Path
import torch
from . import semantic_contract as base

VERSION='semantic-v3'
IMPLEMENTATION_SHA256=hashlib.sha256(Path(__file__).read_bytes()+Path(base.__file__).read_bytes()).hexdigest()
RULES=('semantic-v3 adds fixed-shape finite-value tests: cumulative product must '
       'handle unit and mixed-scale factors against the same-device reference; '
       'eligible real-valued operators use signed inputs and nondefault signed state. '
       'Probability-domain inputs keep their original domain. '
       'Do not assume factory uniform[0,1) values or default parameters. All v2 '
       'mutation, alias, structure, FP32 and tolerance requirements remain in force.')


def operators(source):
    names = set()
    for definition in ast.parse(source).body:
        if (isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef))
                and definition.name in {'get_inputs', 'get_init_inputs'}):
            continue
        for node in ast.walk(definition):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    names.add(node.func.attr)
                elif isinstance(node.func, ast.Name):
                    names.add(node.func.id)
    return names


def cases_for(source,model,count):
    if count<5:raise ValueError('semantic-v3 requires at least five correctness trials')
    cases=base.cases_for(source,model,count);ops=operators(source)
    if 'cumprod' in ops:
        cases[1:4]=['finite_cumprod_ones','finite_cumprod_underflow','finite_cumprod_near_one']
    else:
        signed_ops={'Conv1d','Conv2d','Conv3d','ConvTranspose1d','ConvTranspose2d','ConvTranspose3d',
                    'conv1d','conv2d','conv3d','relu','leaky_relu','elu','hardtanh','hardsigmoid',
                    'sigmoid','softmax','log_softmax','gelu','softplus','tanh','softsign',
                    'ReLU','LeakyReLU','ELU','Hardtanh','Hardsigmoid','GELU','Softplus','Tanh',
                    'BatchNorm1d','BatchNorm2d','BatchNorm3d','GroupNorm','LayerNorm'}
        if ops & {'kl_div', 'KLDivLoss'}:
            cases[1] = 'factory'
        elif ops & signed_ops:cases[1]='finite_signed_input'
        elif ops & {'matmul','mm','bmm'}:cases[1]='finite_signed_matrix'
        if any(t.is_floating_point() and t.numel() for t in base.state_owner(model).state_dict().values()):
            cases[2]='finite_signed_state'
    return cases


def transform_inputs(value,case,dim=1):
    for _,t in base.tensors(value):
        if not t.is_floating_point():continue
        if case=='finite_signed_input':t.mul_(2).sub_(1)
        elif case=='finite_signed_matrix':
            # Diagonal sign conjugation preserves zeros, triangularity and
            # symmetry, unlike subtracting a constant from factory matrices.
            if t.dim()>=2:t[...,::2,:].neg_();t[...,:,::2].neg_()
            elif t.dim()==1:t[::2].neg_()
        elif case.startswith('finite_cumprod_'):
            if t.dim()==0:raise ValueError('cumprod coverage needs a scan axis')
            d=dim%t.dim();length=t.shape[d]
            if case=='finite_cumprod_ones':t.fill_(1)
            elif case=='finite_cumprod_underflow':
                # Exact powers of two avoid ambiguous input rounding. Long rows
                # expose scan reassociation/zero-tail assumptions in frozen code.
                width=min(128,length//2);t.fill_(1)
                if width:t.narrow(d,0,width).fill_(.25);t.narrow(d,width,width).fill_(4)
            elif case=='finite_cumprod_near_one':t.mul_(.002).add_(.999)
            else:raise ValueError('Unknown finite cumprod case')
    return value


def validate_case(reference_model,candidate,input_factory,*,device,seed,case='factory',candidate_model=None,rtol=1e-3,atol=1e-3):
    ref=base.state_owner(reference_model);cand=base.state_owner(candidate_model) if candidate_model is not None else ref
    original=base.cpu_copy(ref.state_dict());other=base.cpu_copy(cand.state_dict())
    try:
        if case=='finite_signed_state':
            generator=torch.Generator().manual_seed(seed+9187)
            chosen=base.cpu_copy(original)
            for name,t in chosen.items():
                if t.is_floating_point():
                    u=torch.rand(t.shape,generator=generator,dtype=t.dtype)
                    t.copy_(.3+1.4*u if 'running_var' in name else .4*u-.2)
            ref.load_state_dict(chosen);cand.load_state_dict(chosen)
        def inputs():return transform_inputs(input_factory(),case,getattr(ref,'dim',1))
        result=base.validate_case(reference_model,candidate,inputs,device=device,seed=seed,
            case='factory' if case.startswith('finite_') else case,candidate_model=candidate_model,rtol=rtol,atol=atol)
        result.update(contract=VERSION,implementation_sha256=IMPLEMENTATION_SHA256,case=case,
                      coverage_scope='original shape/layout/dtype/config; versioned finite values and state')
        return result
    finally:
        ref.load_state_dict(original);cand.load_state_dict(other)
