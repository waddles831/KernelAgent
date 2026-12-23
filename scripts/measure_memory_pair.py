"""One independent exact-source semantic check + alternating paired timing session."""
import argparse
import hashlib
import json
import runpy
import uuid
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--problem',type=Path,required=True);p.add_argument('--parent',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--condition-sha256',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--evaluation-protocol',choices=['semantic-v2','semantic-v3'],default='semantic-v2');p.add_argument('--memory-dir',type=Path);p.add_argument('--compiler-resources-output',type=Path);a=p.parse_args()
    namespace=None
    if a.memory_dir:
        from kernel_memory.ownership import owner
        from kernel_memory.store import MemoryStore
        namespace=owner(a.memory_dir)['namespace_id'];store=MemoryStore(a.memory_dir,read_only=True,namespace_id=namespace)
        parent_hash=hashlib.sha256(a.parent.read_bytes()).hexdigest();candidate_hash=hashlib.sha256(a.candidate.read_bytes()).hexdigest()
        if not any((r.get('experience') or {}).get('parent_sha256')==parent_hash and r.get('candidate_sha256')==candidate_hash for r in store.read_attempts()):raise ValueError('Measured pair is not an experience from this run')
    import torch
    import triton.testing as tt
    from kernelbench_runner.fairness import enforce_runtime,fp32_to_device
    from kernelbench_runner.project_test import build_kernelagent_test_from_path,run_contract_test
    from kernelbench_runner.invocation import validate_source
    from kernelbench_runner.adapter import bind_kernel_to_model
    from kernelbench_runner.evaluate_one import _measure_pair
    from kernelbench_runner.benchmark_memory import benchmark_cache_scope
    enforce_runtime();a.output.parent.mkdir(parents=True,exist_ok=True)
    test=build_kernelagent_test_from_path(a.problem,seed=a.seed,evaluation_protocol=a.evaluation_protocol,invocation_protocol='explicit-state-v1',num_correct_trials=5)
    paths={'parent':a.parent,'candidate':a.candidate};functions={};checks={}
    for name,path in paths.items():
        source=path.read_text();validate_source(source)
        passed,text=run_contract_test(source,test,timeout_s=900,workdir=a.output.parent/(a.output.stem+'_'+name+'_semantic'))
        log=a.output.with_name(a.output.stem+'_'+name+'.log');log.write_text(text);checks[name]={'passed':passed,'log':str(log),'sha256':hashlib.sha256(log.read_bytes()).hexdigest()}
        if not passed:
            a.output.write_text(json.dumps({'semantic_passed':False,'checks':checks})+'\n');return 1
        functions[name]=runpy.run_path(str(path))['kernel_function']
    problem_namespace=runpy.run_path(str(a.problem));torch.manual_seed(a.seed);model=problem_namespace['Model'](*problem_namespace['get_init_inputs']()).to('cuda',torch.float32).eval()
    inputs=fp32_to_device(problem_namespace['get_inputs'](),'cuda')
    bound={n:bind_kernel_to_model(fn,model,'explicit-state-v1') for n,fn in functions.items()}
    if a.compiler_resources_output:
        from triton_kernel_agent.opt_worker_component.benchmarking.compiler_resources import capture_launches
        with torch.inference_mode(),capture_launches(a.candidate.read_text()) as resources:
            probe_output=bound['candidate'](*inputs)
            torch.cuda.synchronize()
        del probe_output
        torch.cuda.empty_cache()
        a.compiler_resources_output.write_text(json.dumps(resources,indent=2)+'\n')
    with torch.inference_mode(),benchmark_cache_scope('preallocate'):
        _,_,sampling=_measure_pair(lambda:bound['parent'](*inputs),lambda:bound['candidate'](*inputs),tt.do_bench,warmup=1000,rep=100,repeats=3)
    payload={'session_id':uuid.uuid4().hex,'condition_sha256':a.condition_sha256,'parent_sha256':hashlib.sha256(a.parent.read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256(a.candidate.read_bytes()).hexdigest(),
             'memory_namespace_id':namespace,
             'evaluation_protocol':a.evaluation_protocol,
             'precision':'fp32_ieee_v2','semantic_passed':True,'checks':checks,'seed':a.seed,'paired_alternating':True,
             'parent_samples_ms':sampling['baseline_samples_ms'],'candidate_samples_ms':sampling['candidate_samples_ms'],
             'gpu':torch.cuda.get_device_name(0),'torch_version':torch.__version__,'scope':'One new process; three within-session samples do not count as independent sessions'}
    if a.evaluation_protocol=='semantic-v3':
        from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256
    else:
        from kernelbench_runner.semantic_contract import IMPLEMENTATION_SHA256
    payload['verification_implementation_sha256']=IMPLEMENTATION_SHA256
    a.output.write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload));return 0


if __name__=='__main__':raise SystemExit(main())
