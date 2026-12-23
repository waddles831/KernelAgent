"""Check both saved task76 JIT bodies reject the known half-channel configuration."""
import argparse
import importlib.util
import hashlib
import json
from pathlib import Path
import torch
import triton
from scripts.wait_for_idle_gpu import sample


def main():
    p=argparse.ArgumentParser();p.add_argument('--sources',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    s=sample(1)
    if s.compute_pids or s.memory_mib>512:raise RuntimeError('Negative-control GPU1 occupied')
    import os
    os.environ['CUDA_VISIBLE_DEVICES']='1'
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(42);x=torch.rand(2,64,129,device='cuda');w=torch.rand(128,64,3,device='cuda')-.5;expected=torch.nn.functional.conv1d(x,w,stride=3,dilation=4);lo=expected.shape[-1];rows=[]
    for i,source in enumerate(json.loads(a.sources.read_text())):
        path=Path(source['kernel'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=source['sha256']:raise ValueError('Saved source changed')
        spec=importlib.util.spec_from_file_location(f'negative76_{i}',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);plus='o_plus' in source['arm'];fn=(m._conv1d_fused_kernel if plus else m._conv1d_forward_kernel).fn
        for block in [64,128]:
            y=torch.full_like(expected,float('nan'))
            args=(x,w,y,129,lo,3,4,128,64,3,x.stride(0),x.stride(1),y.stride(0),y.stride(1)) if plus else (x,w,y,129,lo,3,4,128,3,x.stride(0),x.stride(1),y.stride(0),y.stride(1))
            fn[(triton.cdiv(lo,64),2)](*args,K_TOTAL=192,BLOCK_M=block,BLOCK_N=64,BLOCK_K=64,num_warps=4,num_stages=2);torch.cuda.synchronize()
            match=torch.allclose(y,expected,rtol=1e-3,atol=1e-3);unwritten=bool(torch.isnan(y[:,64:]).all());rows.append({'arm':source['arm'],'block_m':block,'correct':match,'last64_unwritten':unwritten})
            if block==64 and (match or not unwritten):raise ValueError('Known invalid configuration escaped negative control')
            if block==128 and not match:raise ValueError('Control configuration mismatch')
    a.output.write_text(json.dumps({'passed':True,'rows':rows,'scope':'Small-shape diagnostic of unchanged saved bodies; isolates existing configurations, no new candidate and not a replacement formal task76 result.'},indent=2)+'\n')


if __name__=='__main__':main()
