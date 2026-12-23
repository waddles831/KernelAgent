"""Explicit timeout wiring and a public, credential-free effective contract."""
import json
import math
import os
from utils.providers import phase_policy

ENV_KEYS=(
 'KERNELAGENT_OPTIMIZATION_TIMEOUT_S','KERNELAGENT_OPTIMIZATION_WORKER_TIMEOUT_S',
 'KERNELAGENT_OPTIMIZATION_BENCHMARK_TIMEOUT_S','KERNELAGENT_OPTIMIZATION_PROFILE_TIMEOUT_S',
 'KERNELAGENT_OPTIMIZATION_LOCK_TIMEOUT_S','KERNELAGENT_PHASE_TIMEOUTS',
)


def explicit(config):
    overrides=any(getattr(config,name,None) is not None for name in (
        'optimization_worker_timeout_s','optimization_benchmark_timeout_s',
        'optimization_profile_timeout_s','optimization_gpu_lock_timeout_s')) or bool(config.llm_phase_timeouts_s)
    return config.timeout_protocol=='explicit-v1' or config.timeout_protocol=='auto' and (config.memory_protocol=='quality-v5' or overrides)


def positive(value,name):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
        raise ValueError(f'{name} must be finite positive seconds')
    return float(value)


def validate(config):
    if config.timeout_protocol not in ('auto','legacy','explicit-v1'):raise ValueError('Unknown timeout_protocol')
    if config.llm_retry_policy not in ('auto','shared-deadline-v1','per-attempt-v1','single-attempt-v1'):raise ValueError('Unknown llm_retry_policy')
    for key in ('generation_timeout_s','optimization_timeout_s','evaluation_timeout_s','agent_test_timeout_s','llm_timeout_s'):
        positive(getattr(config,key),key)
    for key in ('optimization_worker_timeout_s','optimization_benchmark_timeout_s','optimization_profile_timeout_s','optimization_gpu_lock_timeout_s'):
        value=getattr(config,key)
        if value is not None:
            positive(value,key)
            if value>config.optimization_timeout_s:raise ValueError(f'{key} exceeds optimization_timeout_s')
    if not isinstance(config.llm_phase_timeouts_s,dict):raise ValueError('llm_phase_timeouts_s must be a mapping')
    for key,value in config.llm_phase_timeouts_s.items():
        if key not in phase_policy.PROFILES:raise ValueError(f'Unknown timeout phase: {key}')
        positive(value,'llm_phase_timeouts_s.'+key)
    if config.timeout_protocol=='legacy' and (config.llm_phase_timeouts_s or any(getattr(config,k) is not None for k in ('optimization_worker_timeout_s','optimization_benchmark_timeout_s','optimization_profile_timeout_s','optimization_gpu_lock_timeout_s'))):
        raise ValueError('Explicit timeout overrides cannot be silently ignored under legacy protocol')


def effective(config):
    validate(config);new=explicit(config)
    defaults=phase_policy.PROFILES_V2 if config.llm_policy=='phase-v2' else phase_policy.PROFILES
    phases={k:min(config.llm_phase_timeouts_s.get(k,v['deadline_s']),config.llm_timeout_s) for k,v in defaults.items()} if config.llm_policy in ('phase-v1','phase-v2') else None
    retry=config.llm_retry_policy if config.llm_retry_policy!='auto' else ('per-attempt-v1' if config.memory_protocol=='quality-v5' else 'shared-deadline-v1')
    return {'protocol':'explicit-v1' if new else 'legacy','generation_s':config.generation_timeout_s,
        'optimization_total_s':config.optimization_timeout_s,'evaluation_s':config.evaluation_timeout_s,
        'correctness_test_s':config.agent_test_timeout_s,
        'optimization_worker_s':(config.optimization_worker_timeout_s or config.optimization_timeout_s) if new else 1800,
        'optimization_benchmark_s':config.optimization_benchmark_timeout_s or config.agent_test_timeout_s,
        'optimization_profile_s':config.optimization_profile_timeout_s or config.agent_test_timeout_s,
        'optimization_lock_wait_s':(config.optimization_gpu_lock_timeout_s or config.optimization_timeout_s) if new else 900,
        'llm_policy':config.llm_policy,'llm_per_attempt_s':phases,'llm_request_cap_s':config.llm_timeout_s,
        'llm_retry_policy':retry,'llm_retry_attempts':1 if retry=='single-attempt-v1' else 2,
        'note':'Versioned phase defaults are explicitly capped by llm_timeout_s. Use llm_phase_timeouts_s to change a phase; raising only the cap does not change its default. Whole-stage deadlines remain authoritative.'}


def environment(config):
    contract=effective(config)
    if contract['protocol']!='explicit-v1':return {}
    return {
        'KERNELAGENT_OPTIMIZATION_TIMEOUT_S':str(contract['optimization_total_s']),
        'KERNELAGENT_OPTIMIZATION_WORKER_TIMEOUT_S':str(contract['optimization_worker_s']),
        'KERNELAGENT_OPTIMIZATION_BENCHMARK_TIMEOUT_S':str(contract['optimization_benchmark_s']),
        'KERNELAGENT_OPTIMIZATION_PROFILE_TIMEOUT_S':str(contract['optimization_profile_s']),
        'KERNELAGENT_OPTIMIZATION_LOCK_TIMEOUT_S':str(contract['optimization_lock_wait_s']),
        'KERNELAGENT_PHASE_TIMEOUTS':json.dumps(config.llm_phase_timeouts_s,sort_keys=True),
    }


def worker_timeout():
    # Fallback lets already-started v5 runners adopt the fix in newly spawned
    # workers. Explicit new runners always supply the actual configured value.
    return float(os.environ.get('KERNELAGENT_OPTIMIZATION_WORKER_TIMEOUT_S',
        os.environ.get('KERNELAGENT_OPTIMIZATION_TIMEOUT_S','7200' if os.environ.get('KERNELAGENT_MEMORY_PROTOCOL')=='quality-v5' else '1800')))


def runtime():
    return {'protocol':'explicit-v1' if os.environ.get('KERNELAGENT_OPTIMIZATION_TIMEOUT_S') else 'environment_fallback',
        'optimization_worker_s':worker_timeout(),
        'optimization_total_s':float(os.environ['KERNELAGENT_OPTIMIZATION_TIMEOUT_S']) if 'KERNELAGENT_OPTIMIZATION_TIMEOUT_S' in os.environ else None,
        'optimization_benchmark_s':float(os.environ.get('KERNELAGENT_OPTIMIZATION_BENCHMARK_TIMEOUT_S',os.environ.get('KERNELAGENT_TEST_TIMEOUT_S','300'))),
        'optimization_profile_s':float(os.environ.get('KERNELAGENT_OPTIMIZATION_PROFILE_TIMEOUT_S',os.environ.get('KERNELAGENT_TEST_TIMEOUT_S','300'))),
        'optimization_lock_wait_s':float(os.environ.get('KERNELAGENT_OPTIMIZATION_LOCK_TIMEOUT_S','900')),
        'llm_per_attempt_s':{k:min(phase_policy.profile(k)['deadline_s'],float(os.environ.get('KERNELAGENT_LLM_TIMEOUT_S','1200'))) for k in phase_policy.PROFILES} if os.environ.get('KERNELAGENT_LLM_POLICY') in ('phase-v1','phase-v2') else None,
        'llm_retry_policy':phase_policy.retry_policy()}
