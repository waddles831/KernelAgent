import pytest
import torch
from kernelbench_runner.invocation import validate_source,invoke_kernel,RULES
from kernelbench_runner.adapter import wrap_kernel_as_modelnew,bind_kernel_to_model
from kernelbench_runner.project_test import build_kernelagent_test_source

REF='''import torch
class Model(torch.nn.Module):
 def __init__(self):
  super().__init__()
  self.weight=torch.nn.Parameter(torch.arange(4,dtype=torch.float32).reshape(2,2))
  self.bias=torch.nn.Parameter(torch.tensor([.3,-.2]))
 def forward(self,x):return x@self.weight.t()+self.bias
'''
KERNEL='def kernel_function(x, arbitrary_weight, arbitrary_bias): return x@arbitrary_weight.t()+arbitrary_bias\n'


def test_primary_and_final_use_same_explicit_state_call_with_nondefault_parameters():
    scope={};exec(REF,scope);ref=scope['Model']();kernel={};exec(KERNEL,kernel)
    code=wrap_kernel_as_modelnew(REF,KERNEL,invocation_protocol='explicit-state-v1');final={};exec(code,final);model=final['ModelNew']()
    x=torch.tensor([[.1,.8]])
    a=bind_kernel_to_model(kernel['kernel_function'],ref,invocation_protocol='explicit-state-v1')(x)
    b=model(x)
    assert torch.equal(a,ref(x)) and torch.equal(a,b)
    assert 'invoke_kernel(kernel_function' in code


@pytest.mark.parametrize('signature',['x,weight=None,bias=None','x,*args,**kwargs'])
def test_stateful_task_rejects_implicit_or_optional_state(signature):
    scope={};exec(REF,scope);fn={};exec(f'def kernel_function({signature}): return x',fn)
    with pytest.raises(TypeError,match='explicit REQUIRED'):
        invoke_kernel(fn['kernel_function'],scope['Model'](),[torch.ones(1,2)],'explicit-state-v1')


@pytest.mark.parametrize('source',['import gc\ndef kernel_function(x):return gc.get_objects()',
 'import inspect\ndef kernel_function(x):return inspect.currentframe()',
 'import sys\ndef kernel_function(x):return sys.modules',
 'def kernel_function(x):return globals()',
 'class ModelNew: pass\ndef kernel_function(x):return x'])
def test_ambient_discovery_and_custom_adapters_rejected(source):
    with pytest.raises(ValueError):validate_source(source)


def test_generated_test_explains_and_executes_versioned_api():
    test=build_kernelagent_test_source(REF,evaluation_protocol='semantic-v2',invocation_protocol='explicit-state-v1')
    assert RULES in test and "invocation_protocol='explicit-state-v1'" in test
    compile(test,'test.py','exec')
