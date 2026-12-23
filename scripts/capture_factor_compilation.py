"""Capture actual invoked Triton compilation artifacts; no performance/model calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy

from scripts.wait_for_idle_gpu import wait_for_idle


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def capture(batch, output):
    manifest=json.loads((batch/'manifest.json').read_text())
    if output.exists():raise FileExistsError(output)
    # Check physical GPU before exposing only that device to the child runtime.
    wait_for_idle(manifest['gpu_id'],86400,confirmations=4)
    os.environ['CUDA_VISIBLE_DEVICES']=str(manifest['gpu_id'])
    import torch
    import triton
    from triton.runtime.jit import JITFunction
    from kernelbench_runner.fairness import enforce_runtime,fp32_to_device
    from kernelbench_runner.adapter import bind_kernel_to_model
    from kernelbench_runner.invocation import validate_source
    enforce_runtime();torch.manual_seed(31042)
    problem=runpy.run_path(manifest['problem'])
    model=problem['Model'](*problem['get_init_inputs']()).to('cuda',torch.float32).eval()
    inputs=fp32_to_device(problem['get_inputs'](),'cuda')
    output.mkdir(parents=True)
    sources=[{'name':'parent','candidate':manifest['parent'],'candidate_sha256':manifest['parent_sha256']}]+manifest['variants']
    all_rows=[]
    for variant in sources:
        if sha(variant['candidate'])!=variant['candidate_sha256']:raise ValueError('Frozen source changed')
        source=Path(variant['candidate']).read_text();validate_source(source)
        folder=output/variant['name'];folder.mkdir()
        records=[];original=JITFunction.run

        def observed_run(self,*args,**kwargs):
            compiled=original(self,*args,**kwargs)
            prefix=folder/f'{len(records):02d}_{self.__name__}'
            artifacts={}
            for kind in ('ptx','llir','ttgir','cubin'):
                data=compiled.asm.get(kind)
                if data is None:continue
                path=prefix.with_suffix('.'+kind)
                if isinstance(data,str):path.write_text(data)
                else:path.write_bytes(bytes(data))
                artifacts[kind]={'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size}
            metadata=compiled.metadata._asdict() if hasattr(compiled.metadata,'_asdict') else str(compiled.metadata)
            records.append({'kernel':self.__name__,'metadata':metadata,
                            'registers_per_thread':getattr(compiled,'n_regs',None),
                            'compiler_spill_count':getattr(compiled,'n_spills',None),
                            'artifacts':artifacts})
            return compiled

        JITFunction.run=observed_run
        try:
            function=runpy.run_path(variant['candidate'])['kernel_function']
            bound=bind_kernel_to_model(function,model,'explicit-state-v1')
            with torch.inference_mode():bound(*inputs)
            torch.cuda.synchronize()
        finally:JITFunction.run=original
        if not records:raise RuntimeError('No observed Triton launch; do not invent metadata')
        row={'variant':variant['name'],'source_sha256':variant['candidate_sha256'],'launches':records}
        (folder/'compilation.json').write_text(json.dumps(row,indent=2,default=str)+'\n')
        all_rows.append(row)
    report={'problem_sha256':sha(manifest['problem']),'seed':31042,
            'gpu':torch.cuda.get_device_name(0),'torch_version':torch.__version__,
            'triton_version':triton.__version__,'variants':all_rows,
            'scope':'Metadata/IR/cubin captured from actual launched exact-source variants. Compiler spill counts and static code sizes are not runtime spill traffic, instruction counts, occupancy or timing. No model calls or memory writes; earlier semantic/timing evidence is separate.'}
    (output/'compilation_capture.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(json.dumps({'captured_variants':len(all_rows),'output':str(output)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    capture(args.batch.resolve(),args.output.resolve())
