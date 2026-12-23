"""One independent exact-source semantic check + alternating paired timing session."""
import argparse
import hashlib
import json
import runpy
import uuid
from pathlib import Path


SEMANTIC_CHECK_TIMEOUT_S = 900
PAIRED_TIMING_TIMEOUT_S = 2 * SEMANTIC_CHECK_TIMEOUT_S + 120


def _reuse_check(proofs, source_sha256, test, seed, implementation_sha256, gpu):
    """Reuse correctness evidence for this exact semantic-v3 contract and code."""
    for proof in proofs:
        raw = proof.read_bytes()
        proof_data = json.loads(raw)
        if (proof_data.get('semantic_passed') is not True
                or proof_data.get('evaluation_protocol') != 'semantic-v3'
                or proof_data.get('precision') != 'fp32_ieee_v2'
                or proof_data.get('seed') != seed or proof_data.get('gpu') != gpu
                or proof_data.get('verification_implementation_sha256') != implementation_sha256):
            continue
        for side in ('parent', 'candidate'):
            if proof_data.get(f'{side}_sha256') != source_sha256:
                continue
            check = proof_data.get('checks', {}).get(side, {})
            if check.get('passed') is not True or check.get('reused_from'):
                continue
            log = proof.with_name(f'{proof.stem}_{side}.log')
            work = proof.parent / f'{proof.stem}_{side}_semantic'
            if Path(check.get('log', '')).resolve() != log.resolve():
                continue
            if any(path.is_symlink() for path in (proof, log, work, work/'kernel.py', work/'contract_test.py')):
                continue
            if (hashlib.sha256((work/'kernel.py').read_bytes()).hexdigest() != source_sha256
                    or (work/'contract_test.py').read_bytes() != test.encode()):
                continue
            log_bytes = log.read_bytes()
            if (hashlib.sha256(log_bytes).hexdigest() != check.get('sha256')
                    or not any(line.startswith(b'PASS: semantic-v3 ') for line in log_bytes.splitlines())):
                continue
            return dict(check, proof_path=str(proof.resolve()), proof_sha256=hashlib.sha256(raw).hexdigest())
    raise ValueError(f'No matching semantic-v3 verification for kernel {source_sha256}, seed {seed}')


def main():
    p=argparse.ArgumentParser();p.add_argument('--problem',type=Path,required=True);p.add_argument('--parent',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--condition-sha256',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--evaluation-protocol',choices=['semantic-v2','semantic-v3'],default='semantic-v2');p.add_argument('--memory-dir',type=Path);p.add_argument('--compiler-resources-output',type=Path)
    p.add_argument('--reuse-identical-check', action='store_true')
    verification = p.add_mutually_exclusive_group()
    verification.add_argument('--checks-only', action='store_true',
                              help='Write semantic-v3 correctness evidence without timing.')
    verification.add_argument('--reuse-semantic-checks', type=Path, action='append', default=[],
                              help='Use explicit existing semantic-v3 evidence for both exact kernels. Repeat for additional evidence files.')
    a=p.parse_args()
    namespace=None
    if a.memory_dir:
        from kernel_memory.ownership import owner
        from kernel_memory.store import MemoryStore
        namespace=owner(a.memory_dir)['namespace_id'];store=MemoryStore(a.memory_dir,read_only=True,namespace_id=namespace)
        parent_hash=hashlib.sha256(a.parent.read_bytes()).hexdigest();candidate_hash=hashlib.sha256(a.candidate.read_bytes()).hexdigest()
        if not any((r.get('experience') or {}).get('parent_sha256')==parent_hash and r.get('candidate_sha256')==candidate_hash for r in store.read_attempts()):raise ValueError('Measured pair is not an experience from this run')
    import torch
    import triton.testing as tt
    from kernelbench_runner.fairness import enabled,enforce_runtime,fp32_to_device,validate_fp32_source
    from kernelbench_runner.project_test import build_kernelagent_test_from_path,run_contract_test
    from kernelbench_runner.invocation import validate_source
    from kernelbench_runner.adapter import bind_kernel_to_model
    from kernelbench_runner.evaluate_one import _measure_pair
    from kernelbench_runner.benchmark_memory import benchmark_cache_scope
    if a.checks_only or a.reuse_semantic_checks:
        if a.evaluation_protocol != 'semantic-v3' or not enabled():
            p.error('Separate verification requires semantic-v3 and KERNELAGENT_FAIR_COMPARISON=1')
    if a.evaluation_protocol == 'semantic-v3':
        from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256
    else:
        from kernelbench_runner.semantic_contract import IMPLEMENTATION_SHA256
    enforce_runtime();a.output.parent.mkdir(parents=True,exist_ok=True)
    test=build_kernelagent_test_from_path(a.problem,seed=a.seed,evaluation_protocol=a.evaluation_protocol,invocation_protocol='explicit-state-v1',num_correct_trials=5)
    paths={'parent':a.parent,'candidate':a.candidate};functions={};checks={}
    session = {'condition_sha256':a.condition_sha256,'seed':a.seed,
               'evaluation_protocol':a.evaluation_protocol,
               **{name+'_sha256':hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()}}
    for name,path in paths.items():
        source=path.read_text();validate_source(source)
        if a.reuse_semantic_checks:
            validate_fp32_source(source)
            checks[name] = _reuse_check(a.reuse_semantic_checks, session[f'{name}_sha256'], test,
                                        a.seed, IMPLEMENTATION_SHA256, torch.cuda.get_device_name(0))
            passed = True
        elif (a.reuse_identical_check and name == 'candidate'
                and session['parent_sha256'] == session['candidate_sha256']):
            checks[name] = dict(checks['parent'], reused_from='parent')
            passed = checks[name]['passed']
        else:
            passed,text=run_contract_test(source,test,timeout_s=SEMANTIC_CHECK_TIMEOUT_S,workdir=a.output.parent/(a.output.stem+'_'+name+'_semantic'))
            log=a.output.with_name(a.output.stem+'_'+name+'.log');log.write_text(text);checks[name]={'passed':passed,'log':str(log),'sha256':hashlib.sha256(log.read_bytes()).hexdigest()}
        if not passed:
            a.output.write_text(json.dumps(dict(session, semantic_passed=False, checks=checks))+'\n');return 1
        if not a.checks_only:
            functions[name]=runpy.run_path(str(path))['kernel_function']
    if a.checks_only:
        payload = dict(session, semantic_passed=True, checks=checks, precision='fp32_ieee_v2',
                       gpu=torch.cuda.get_device_name(0), verification_implementation_sha256=IMPLEMENTATION_SHA256,
                       verification_only=True)
        a.output.write_text(json.dumps(payload,indent=2)+'\n')
        print(json.dumps(payload))
        return 0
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
    payload={**session,'session_id':uuid.uuid4().hex,
             'memory_namespace_id':namespace,
             'precision':'fp32_ieee_v2','semantic_passed':True,'checks':checks,'paired_alternating':True,
             'parent_samples_ms':sampling['baseline_samples_ms'],'candidate_samples_ms':sampling['candidate_samples_ms'],
             'gpu':torch.cuda.get_device_name(0),'torch_version':torch.__version__,'scope':'One new process; three within-session samples do not count as independent sessions'}
    payload['verification_implementation_sha256']=IMPLEMENTATION_SHA256
    a.output.write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload));return 0


def retime_primary_stage(batch, stage_number, plan, amendment):
    """Measure frozen M+/M− finalists together, without regenerating either."""
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace
    import math
    import os
    from statistics import median
    import sys
    from kernelbench_runner.campaign_budget import check_task_boundary, gpu_ownership_monitor
    from kernelbench_runner.config import REPO_ROOT, RunnerConfig
    from kernelbench_runner.resume_prefix import effective_campaign_config, _sha
    from kernelbench_runner.runner import _l1_task_map, _run_child
    from scripts.supervise_semantic_validation import read, rows, utc, write
    from scripts.wait_for_idle_gpu import sample

    batch = Path(batch)
    amendment_path = batch/'FOUR_GPU_STAGE_AMENDMENT.json'
    output = batch/f'stage{stage_number}_paired_timings.json'
    directory = batch/'paired_retiming'/f'stage{stage_number}'
    directory.mkdir(parents=True, exist_ok=True)
    current = plan['stages'][stage_number-1]
    begin = 0 if stage_number == 1 else plan['stages'][stage_number-2]['tasks_per_trajectory']
    tasks = plan['task_order'][begin:current['tasks_per_trajectory']]
    by_arm = {}
    for entry in plan['runs']:
        cfg = RunnerConfig.from_json(effective_campaign_config(batch, entry))
        run = cfg.resolved_output_root()/entry['name']
        by_arm[(entry['seed'],entry['arm'])] = (run, {r['task_id']:r for r in rows(run/'task_results.jsonl')})
    problems = _l1_task_map(cfg.resolved_kernelbench_root())
    jobs = [[] for _ in range(4)]
    for index, task in enumerate(tasks, begin):
        for seed in plan['seeds']:
            jobs[index % 4].append((task, seed))
    amendment_sha = _sha(amendment_path)

    def lane(gpu):
        gpu_uuid = amendment['gpu_uuid_by_index'][str(gpu)]
        if sample(gpu).uuid != gpu_uuid:
            raise RuntimeError(f'Retiming GPU {gpu} differs from the approved A30')
        monitor_config = replace(cfg, gpu_id=gpu, output_root=str(directory), experiment_name=f'gpu{gpu}')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), KERNELAGENT_FAIR_COMPARISON='1',
                   TRITON_F32_DEFAULT='ieee', TRITON_CACHE_DIR=str(directory/f'gpu{gpu}_compiler_cache'))
        records = []
        with gpu_ownership_monitor(monitor_config, wait_for_admission=True) as admission_wait:
            for task, seed in jobs[gpu]:
                config_stop = monitor_config.campaign_stop_file
                check_task_boundary(config_stop, directory, task)
                path = directory/f'task{task:03d}_seed{seed}.json'
                base = {'task_id':task,'seed':seed,'gpu_id':gpu,'gpu_uuid':gpu_uuid}
                arms = [by_arm[(seed, arm)] for arm in ('memory_off','memory_on')]
                rows_for_pair = [table[task] for _, table in arms]
                if not all(row.get('correct') is True and row['evaluation_status']=='passed'
                           for row in rows_for_pair):
                    records.append(dict(base,status='original_endpoint_unavailable'))
                    continue
                kernels = [Path(row['artifacts']['kernel_function']).resolve() for row in rows_for_pair]
                if any(not kernel.is_relative_to(run/'kernels') for kernel,(run,_) in zip(kernels, arms)):
                    raise RuntimeError(f'Final kernel is outside the frozen trajectory on task {task}')
                problem = problems[task]
                hashes = dict(parent_sha256=_sha(kernels[0]),candidate_sha256=_sha(kernels[1]))
                manifest = dict(base, **hashes, problem_sha256=_sha(problem), amendment_sha256=amendment_sha)
                condition = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
                if not path.exists():
                    check_task_boundary(config_stop, directory, task, gpu_id=gpu, admission_wait=admission_wait)
                    command = [sys.executable,'-m','scripts.measure_memory_pair',
                               '--evaluation-protocol','semantic-v3','--problem',str(problem),
                               '--parent',str(kernels[0]),'--candidate',str(kernels[1]),
                               '--seed',str(seed),'--condition-sha256',condition,'--output',str(path)]
                    code, timed_out = _run_child(
                        command, cwd=REPO_ROOT, env=env,
                        log_path=path.with_suffix('.process.log'),
                        timeout_s=PAIRED_TIMING_TIMEOUT_S,
                    )
                    if admission_wait is not None:
                        admission_wait.set()
                    if timed_out:
                        raise RuntimeError(f'Paired timing timed out after {PAIRED_TIMING_TIMEOUT_S}s: {path}')
                    if code not in (0, 1) or not path.exists():
                        raise RuntimeError(f'Paired timing did not produce a result (exit {code}): {path}')
                stop = Path(config_stop)
                if stop.exists():
                    raise RuntimeError(f'Stopped before accepting paired timing: {stop}')
                value = read(path)
                evidence = dict(manifest, measurement=str(path), measurement_sha256=_sha(path))
                if (value.get('condition_sha256') != condition or value.get('seed') != seed
                        or value.get('evaluation_protocol') != 'semantic-v3'
                        or any(value.get(k) != v for k,v in hashes.items())):
                    raise RuntimeError(f'Paired timing evidence differs from inputs: {path}')
                if value.get('semantic_passed') is not True:
                    logs = [Path(check['log']) for check in value.get('checks',{}).values() if check['log']]
                    if not logs or any(marker in p.read_text().lower() for p in logs
                                       for marker in ('out of memory','contract test timed out','cuda driver error')):
                        raise RuntimeError(f'Infrastructure failure during paired validation: {path}')
                    records.append(dict(evidence,status='paired_semantic_failure'))
                    continue
                if value.get('paired_alternating') is not True or value.get('gpu') != 'NVIDIA A30':
                    raise RuntimeError(f'Paired timing evidence lacks same-device alternation: {path}')
                off, on = [median(value[k]) for k in ('parent_samples_ms','candidate_samples_ms')]
                if not all(math.isfinite(v) and v>0 for v in (off,on)):
                    raise RuntimeError(f'Invalid paired times: {path}')
                records.append(dict(evidence,status='measured',memory_off_ms=off,memory_on_ms=on))
        return records

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = [record for group in pool.map(lane,range(4)) for record in group]
    write(output,{'utc':utc(),'stage':stage_number,'amendment_sha256':amendment_sha,
                  'expected_pairs':2*len(tasks),'records':sorted(records,key=lambda r:(r['task_id'],r['seed']))})
    return output


if __name__=='__main__':raise SystemExit(main())
