"""Validate an atomically completed evaluation before accepting cleanup timeout."""
import hashlib
import math
import statistics
from pathlib import Path


def completed_evaluation(result,config,problem,candidate,*,allow_legacy=False):
    try:
        if not allow_legacy and result.get('evaluation_complete') is not True:return False
        if not all(result.get(k) is True for k in ('compiled','runtime_success','correct')) or result.get('oom'):return False
        if result.get('error') or result.get('fatal_error'):return False
        meta=result['metadata']
        for key,path in [('problem_sha256',problem),('candidate_sha256',candidate)]:
            if meta.get(key)!=hashlib.sha256(Path(path).read_bytes()).hexdigest():return False
        if meta.get('evaluation_protocol','legacy')!=config.evaluation_protocol:return False
        if meta.get('invocation_protocol','legacy')!=config.invocation_protocol:return False
        precision=meta['precision_policy']
        if precision.get('cudnn_allow_tf32') is not False or precision.get('matmul_allow_tf32') is not False:return False
        trials=meta['correctness_trials']['results']
        if len(trials)!=config.num_correct_trials or any(t.get('passed') is not True for t in trials):return False
        if [t.get('seed') for t in trials]!=[config.random_seed+17171*(i+1) for i in range(config.num_correct_trials)]:return False
        if config.evaluation_protocol in ('semantic-v2','semantic-v3'):
            if config.evaluation_protocol=='semantic-v3':
                from .semantic_v3 import IMPLEMENTATION_SHA256
            else:
                from .semantic_contract import IMPLEMENTATION_SHA256
            if config.evaluation_protocol=='semantic-v3' and any(t.get('contract')!=config.evaluation_protocol for t in trials):return False
            if config.evaluation_protocol=='semantic-v3':
                validation=meta.get('semantic_validation',{})
                if validation.get('contract')!='semantic-v3' or validation.get('cases')!=[t.get('case') for t in trials]:return False
            if any(t.get('implementation_sha256')!=IMPLEMENTATION_SHA256 for t in trials):return False
            if meta.get('semantic_validation',{}).get('all_passed') is not True:return False
        elapsed=float(result['elapsed_time_s'])
        if not math.isfinite(elapsed) or not 0<=elapsed<=config.evaluation_timeout_s:return False
        baseline=float(result['baseline_latency_ms']);candidate_ms=float(result['candidate_latency_ms']);speedup=float(result['speedup'])
        if any(not math.isfinite(x) or x<=0 for x in (baseline,candidate_ms,speedup)):return False
        if not math.isclose(speedup,baseline/candidate_ms,rel_tol=1e-6):return False
        sampling=meta['benchmark_sampling'];expected=3 if config.fair_comparison else 1
        if sampling.get('repeats')!=expected or sampling.get('aggregation')!='median':return False
        for key,value in [('baseline_samples_ms',baseline),('candidate_samples_ms',candidate_ms)]:
            samples=sampling[key]
            if len(samples)!=expected or any(not math.isfinite(x) or x<=0 for x in samples):return False
            if not math.isclose(statistics.median(samples),value,rel_tol=1e-6):return False
        return True
    except (KeyError,ValueError,TypeError,OSError):return False
