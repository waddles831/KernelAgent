"""Task-factory metadata without allocating real tensors or executing forward.

FakeTensorMode executes the trusted task's constructors/factories, preserving
shapes/strides. This is explicitly not a measured execution or profiling result.
Real evaluator metadata is recorded separately and checked against the probe.
"""
import argparse
import importlib.util
import json
import random
from pathlib import Path


def describe(value):
    import torch
    if torch.is_tensor(value):
        return {'kind': 'tensor', 'shape': list(value.shape),
                'stride': list(value.stride()), 'dtype': str(value.dtype),
                'device_type': value.device.type,
                'contiguous': value.is_contiguous(),
                'channels_last': value.ndim == 4 and value.is_contiguous(memory_format=torch.channels_last),
                'channels_last_3d': value.ndim == 5 and value.is_contiguous(memory_format=torch.channels_last_3d)}
    if isinstance(value, (tuple, list)):
        return [describe(x) for x in value]
    if isinstance(value, dict):
        return {str(k): describe(v) for k, v in value.items()}
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    return {'kind': type(value).__name__, 'unsupported': True}


def geometry(value):
    """Compare geometry/dtype/layout across CPU factories and GPU execution."""
    if isinstance(value, dict):
        return {k: geometry(v) for k,v in value.items() if k != "device_type"}
    if isinstance(value, list):
        return [geometry(v) for v in value]
    return value


def probe(path, seed=42):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    random.seed(seed)
    torch.manual_seed(seed)
    spec = importlib.util.spec_from_file_location('_memory_task_probe', path)
    mod = importlib.util.module_from_spec(spec)
    with FakeTensorMode():
        spec.loader.exec_module(mod)
        init = getattr(mod, 'get_init_inputs', lambda: [])()
        model = mod.Model(*init).to(dtype=torch.float32).eval()
        inputs = mod.get_inputs()
        state = {k: describe(v) for k,v in model.state_dict().items()}
        scalars = {name: {k: describe(v) for k,v in vars(module).items()
                         if not k.startswith('_') and isinstance(v, (int,float,str,bool,tuple))}
                   for name,module in model.named_modules()}
        result = {'status': 'factory_observed', 'method': 'FakeTensorMode',
                  'seed': seed, 'inputs': describe(inputs), 'init_inputs': describe(init),
                  'model_state': state, 'module_parameters': scalars,
                  'tolerance': {'rtol': 1e-3, 'atol': 1e-3, 'source': 'project_contract'},
                  'scope': 'Task factory metadata; not forward execution or performance evidence'}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--problem',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    try: result=probe(a.problem,a.seed)
    except Exception as exc: result={'status':'unavailable','error':f'{type(exc).__name__}: {exc}'}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    return 0 if result['status']=='factory_observed' else 1

if __name__ == '__main__':
    raise SystemExit(main())
