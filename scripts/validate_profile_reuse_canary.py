"""Real GPU exact-profile reuse canary; use an idle, explicitly selected GPU."""
import argparse
import os
from pathlib import Path
import logging, time, json, shutil
from triton_kernel_agent.opt_worker_component.profiling.kernel_profiler import KernelProfiler
root=Path.cwd();out=root/'runs/profile_reuse_canary_20261028'
from scripts.wait_for_idle_gpu import wait_for_idle

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--gpu",type=int,required=True)
    args=parser.parse_args()
    wait_for_idle(args.gpu,86400,confirmations=4)
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    os.environ["KERNELAGENT_FAIR_COMPARISON"]="1"
    os.environ["KERNELAGENT_INVOCATION_PROTOCOL"]="explicit-state-v1"
    logging.basicConfig(level=logging.INFO)
    source=root/'runs/explicit_state_v1_canary_20261028'
    shutil.copy2(source/'explicit/kernel.py',out/'kernel.py');shutil.copy2(source/'problem.py',out/'problem.py')
    p=KernelProfiler(logging.getLogger('gpu-profile-reuse'),out,out)
    t=time.monotonic();a=p.profile_kernel(out/'kernel.py',out/'problem.py',1);first=time.monotonic()-t
    assert a and a.metrics
    shutil.copy2(out/'kernel.py',out/'kernel_sol.py')
    t=time.monotonic();b=p.profile_kernel(out/'kernel_sol.py',out/'problem.py',2);second=time.monotonic()-t
    assert b and b.metadata.reused_from and a.metrics==b.metrics
    assert b.metadata.cache_key==a.metadata.cache_key
    (out/'kernel_sol.py').write_text((out/'kernel_sol.py').read_text()+'\n# distinct source must reprofile\n')
    c=p.profile_kernel(out/'kernel_sol.py',out/'problem.py',3)
    assert c and c.metrics and not c.metadata.reused_from and c.metadata.cache_key!=a.metadata.cache_key
    (out/'audit.json').write_text(json.dumps({'passed':True,'gpu':args.gpu,'actual_first_profile_s':first,'reuse_s':second,'identical_metrics':True,'changed_source_reprofiled':True,'first_key':a.metadata.cache_key,'changed_key':c.metadata.cache_key},indent=2)+'\n')

if __name__=="__main__":main()
