"""GPU integration canary of the actual generated primary test and final adapter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from kernelbench_runner.project_test import build_kernelagent_test_source,run_contract_test
from kernelbench_runner.adapter import wrap_kernel_as_modelnew
from kernelbench_runner.config import RunnerConfig
from kernelbench_runner.completion import completed_evaluation
from scripts.wait_for_idle_gpu import sample

REFERENCE='''import torch
class Model(torch.nn.Module):
 def __init__(self):
  super().__init__();self.linear=torch.nn.Linear(8,8)
 def forward(self,x):return self.linear(x)
def get_inputs():return [torch.rand(4,8)]
def get_init_inputs():return []
'''
KERNEL='''import torch
import triton
import triton.language as tl
@triton.jit
def linear(X,W,B,Y):
 i=tl.program_id(0);row=i//8;c=i%8;k=tl.arange(0,8)
 value=tl.sum(tl.load(X+row*8+k)*tl.load(W+c*8+k),0)+tl.load(B+c)
 tl.store(Y+i,value)
def kernel_function(x,weight,bias):
 y=torch.empty_like(x);linear[(32,)](x,weight,bias,y);return y
'''

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,default=3);a=p.parse_args()
    s=sample(a.gpu)
    if s.compute_pids or s.memory_mib>512:raise RuntimeError('Canary GPU occupied')
    a.output.mkdir(parents=True,exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),KERNELAGENT_FAIR_COMPARISON='1',KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1')
    test=build_kernelagent_test_source(REFERENCE,evaluation_protocol='semantic-v2',invocation_protocol='explicit-state-v1')
    cases=[]
    for name,source,expected in [('explicit',KERNEL,True),('implicit','def kernel_function(x,*args): return x',False),('ambient','import gc\ndef kernel_function(x): return gc.get_objects()',False)]:
        passed,output=run_contract_test(source,test,timeout_s=900,workdir=a.output/name)
        (a.output/(name+'.log')).write_text(output);cases.append({'name':name,'passed':passed,'expected':expected})
        if passed!=expected:raise RuntimeError(f'Primary canary mismatch: {name}')
    problem=a.output/'problem.py';problem.write_text(REFERENCE);modelnew=a.output/'ModelNew.py';modelnew.write_text(wrap_kernel_as_modelnew(REFERENCE,KERNEL,invocation_protocol='explicit-state-v1'))
    result=a.output/'final.json'
    cmd=[sys.executable,'-m','kernelbench_runner.evaluate_one','--problem',str(problem),'--modelnew',str(modelnew),'--output',str(result),'--seed','42','--num-correct-trials','5','--gpu-lock-id',str(a.gpu),'--gpu-arch','Ampere','--evaluation-protocol','semantic-v2','--invocation-protocol','explicit-state-v1','--benchmark-cache-policy','preallocate','--warmup-ms','1000','--rep-ms','100']
    with (a.output/'final.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
    cfg=RunnerConfig(evaluation_protocol='semantic-v2',invocation_protocol='explicit-state-v1',fair_comparison=True,evaluation_timeout_s=1200)
    payload=json.loads(result.read_text());complete=completed_evaluation(payload,cfg,problem,modelnew)
    if not complete:raise RuntimeError('Final completion proof rejected')
    # Simulate parent cleanup timeout: acceptance validates exactly the same completed payload.
    (a.output/'audit.json').write_text(json.dumps({'passed':True,'primary_cases':cases,'final_complete_payload_accepted':complete,'primary_test_sha256':hashlib.sha256(test.encode()).hexdigest(),'scope':'Synthetic integration canary; not a changed KernelBench task or formal result.'},indent=2)+'\n')


if __name__=='__main__':main()
