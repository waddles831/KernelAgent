"""Explicit semantic-v2 acceptance, shared by generation, optimization and eval.

An extension of the pinned experiment contract, not a claim to be upstream's
unmodified evaluator. Timing never includes these checks. Legacy runs opt out.
"""
from __future__ import annotations
import copy
import hashlib
from pathlib import Path
import math
import random
import torch

VERSION='semantic-v2'
IMPLEMENTATION_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def tensors(value,path='value'):
    if isinstance(value,torch.Tensor):yield path,value
    elif isinstance(value,(tuple,list)):
        for i,v in enumerate(value):yield from tensors(v,f'{path}[{i}]')
    elif isinstance(value,dict):
        for k,v in value.items():yield from tensors(v,f'{path}[{k!r}]')


def cpu_copy(value):
    if isinstance(value,torch.Tensor):return value.detach().to('cpu',copy=True)
    if isinstance(value,list):return [cpu_copy(x) for x in value]
    if isinstance(value,tuple):return tuple(cpu_copy(x) for x in value)
    if isinstance(value,dict):return {k:cpu_copy(v) for k,v in value.items()}
    return copy.deepcopy(value)


def aliases(output,inputs):
    return [(op,ip) for op,o in tensors(output,'output') for ip,i in tensors(inputs,'inputs')
            if o.numel() and i.numel() and torch._C._is_alias_of(o,i)]


def unchanged(before,after):
    left,right=list(tensors(before)),list(tensors(after))
    if [p for p,_ in left]!=[p for p,_ in right]:return False
    for (_,a),(_,b) in zip(left,right):
        if a.shape!=b.shape or a.dtype!=b.dtype:return False
        # Byte equality recognizes unchanged NaNs and catches signed-zero writes.
        if not torch.equal(a.contiguous().reshape(-1).view(torch.uint8),b.detach().cpu().contiguous().reshape(-1).view(torch.uint8)):return False
    return True


def specs(value):return [(p,list(t.shape),list(t.stride()),str(t.dtype),str(t.device)) for p,t in tensors(value)]


def compare(reference,candidate,rtol=1e-3,atol=1e-3,path='output'):
    if isinstance(reference,torch.Tensor) or isinstance(candidate,torch.Tensor):
        if not isinstance(reference,torch.Tensor) or not isinstance(candidate,torch.Tensor):return False,path+': tensor type mismatch',None
        if reference.shape!=candidate.shape or reference.dtype!=candidate.dtype:return False,path+': shape/dtype mismatch',None
        if reference.is_floating_point() or reference.is_complex():
            # Bound host scratch space for original multi-GiB task shapes.
            # Chunking is exactly the same elementwise allclose predicate.
            a,b=reference.reshape(-1),candidate.reshape(-1);maximum=0.
            for start in range(0,a.numel(),1<<20):
                x,y=a[start:start+(1<<20)],b[start:start+(1<<20)]
                if not torch.allclose(x,y,rtol=rtol,atol=atol):return False,path+': numerical mismatch',None
                maximum=max(maximum,float((x-y).abs().max()))
            return True,None,maximum
        return (True,None,0.) if torch.equal(reference,candidate) else (False,path+': integer mismatch',None)
    if isinstance(reference,(tuple,list,dict)):
        if type(reference) is not type(candidate):return False,path+': container mismatch',None
        keys=list(reference) if isinstance(reference,dict) else list(range(len(reference)))
        if len(reference)!=len(candidate) or (isinstance(reference,dict) and reference.keys()!=candidate.keys()):return False,path+': structure mismatch',None
        delta=0.
        for k in keys:
            ok,error,diff=compare(reference[k],candidate[k],rtol,atol,f'{path}[{k!r}]')
            if not ok:return ok,error,diff
            delta=max(delta,diff or 0.)
        return True,None,delta
    if type(reference) is not type(candidate):return False,path+': scalar type mismatch',None
    if isinstance(reference,float):
        ok=math.isfinite(reference) and math.isfinite(candidate) and abs(reference-candidate)<=atol+rtol*abs(reference)
    else:ok=reference==candidate
    return bool(ok),None if ok else path+': scalar mismatch',None


def state_owner(model):return getattr(model,'_kernelbench_reference_model',model)


def cases_for(problem_source,model,count):
    if count<3:raise ValueError('semantic-v2 requires at least three correctness trials')
    # Signed/boundary probes are explicit for real-valued activation domains;
    # never feed negatives to probability/log tasks or destroy structured GEMMs.
    activation=any(x in problem_source for x in ('torch.relu(', 'leaky_relu(', 'F.elu(', 'F.hardtanh('))
    stateful=any(t.is_floating_point() and t.numel() for t in state_owner(model).state_dict().values())
    cases=['factory']*count
    if activation:cases[1]='signed_activation'
    if stateful:cases[2]='nontrivial_model_state'
    return cases


def sync(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize(device)


def validate_case(reference_model,candidate,input_factory,*,device,seed,case='factory',candidate_model=None,rtol=1e-3,atol=1e-3):
    """Fresh deterministic inputs, no overlapping reference/candidate GPU outputs.

    Input shapes and factory configuration stay fixed. Supplemental coverage
    cases deliberately change eligible values/state and are recorded separately.
    """
    ref=state_owner(reference_model);cand=state_owner(candidate_model) if candidate_model is not None else ref
    original=cpu_copy(ref.state_dict());candidate_original=cpu_copy(cand.state_dict())
    if original.keys()!=candidate_original.keys():raise ValueError('Model state mapping differs; explicit adapter required')
    result={'contract':VERSION,'implementation_sha256':IMPLEMENTATION_SHA256,'case':case,'seed':seed,'passed':False,'error':None}
    def fresh_inputs():
        random.seed(seed);torch.manual_seed(seed)
        try:
            import numpy as np
            np.random.seed(seed%(2**32))
        except ImportError:pass
        if torch.device(device).type=='cuda':torch.cuda.manual_seed_all(seed)
        value=input_factory()
        if case=='signed_activation':
            for _,t in tensors(value):
                if t.is_floating_point():t.mul_(4.).sub_(2.)
        return value
    try:
        chosen=cpu_copy(original)
        if case=='nontrivial_model_state':
            generator=torch.Generator(device='cpu').manual_seed(seed+9187)
            for name,t in chosen.items():
                if not t.is_floating_point():continue
                u=torch.rand(t.shape,generator=generator,dtype=t.dtype)
                t.copy_(.5+u if 'running_var' in name else .7+.6*u if name.endswith('weight') else .6*u-.3)
        ref.load_state_dict(chosen);cand.load_state_dict(chosen)
        with torch.inference_mode():
            inputs=fresh_inputs();before=cpu_copy(inputs);before_specs=specs(inputs)
            expected=reference_model(*inputs);sync(device)
            expected_aliases=aliases(expected,inputs)
            expected_state_aliases=aliases(expected,ref.state_dict())
            expected_output_specs=[(p,list(t.shape),str(t.dtype),str(t.device)) for p,t in tensors(expected,'output')]
            if specs(inputs)!=before_specs or not unchanged(before,inputs):raise ValueError('Reference mutates inputs; this contract needs an explicit task-specific mutation policy')
            if not unchanged(chosen,ref.state_dict()):raise ValueError('Reference mutates state; explicit state policy required')
            expected_cpu=cpu_copy(expected);del expected,inputs,before
            if torch.device(device).type=='cuda':torch.cuda.empty_cache()
            cand.load_state_dict(chosen)
            inputs=fresh_inputs();before=cpu_copy(inputs);before_specs=specs(inputs);state_before=cpu_copy(cand.state_dict())
            actual=candidate(*inputs);sync(device)
            actual_aliases=aliases(actual,inputs)
            actual_state_aliases=aliases(actual,cand.state_dict())
            result.update(reference_aliases=expected_aliases,candidate_aliases=actual_aliases,reference_state_aliases=expected_state_aliases,candidate_state_aliases=actual_state_aliases)
            errors=[]
            actual_output_specs=[(p,list(t.shape),str(t.dtype),str(t.device)) for p,t in tensors(actual,'output')]
            if expected_output_specs!=actual_output_specs:errors.append('output_metadata_mismatch')
            if specs(inputs)!=before_specs or not unchanged(before,inputs):errors.append('input_mutated')
            if not unchanged(state_before,cand.state_dict()):errors.append('model_state_mutated')
            if expected_aliases!=actual_aliases:errors.append('output_input_alias_mismatch')
            if expected_state_aliases!=actual_state_aliases:errors.append('output_state_alias_mismatch')
            actual_cpu=cpu_copy(actual);del actual,inputs,before
            ok,error,diff=compare(expected_cpu,actual_cpu,rtol,atol)
            if not ok:errors.append(error)
            result.update(passed=not errors,error='; '.join(errors) or None,max_abs_diff=diff)
            del expected_cpu,actual_cpu
    except Exception as exc:result.update(error=f'{type(exc).__name__}: {exc}',exception=type(exc).__name__)
    finally:
        ref.load_state_dict(original);cand.load_state_dict(candidate_original)
    return result
