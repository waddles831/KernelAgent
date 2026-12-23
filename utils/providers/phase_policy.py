"""Versioned DeepSeek phase budgets and cancellable, wall-clock-bounded calls."""
import asyncio
import contextvars
import fcntl
import json
import os
from pathlib import Path
import time
import uuid
from urllib.parse import urlparse

POLICY_VERSION = 'phase-v1'
# Token budgets include reasoning. Short structured tasks explicitly disable it.
PROFILES = {
    'generation': {'max_tokens': 65536, 'reasoning_effort': 'low', 'deadline_s': 240},
    'optimization': {'max_tokens': 65536, 'reasoning_effort': 'low', 'deadline_s': 240},
    'refinement': {'max_tokens': 32768, 'reasoning_effort': 'low', 'deadline_s': 180},
    'analysis': {'max_tokens': 8192, 'reasoning_effort': 'none', 'deadline_s': 90},
    'reflexion': {'max_tokens': 4096, 'reasoning_effort': 'none', 'deadline_s': 45},
    'test_generation': {'max_tokens': 8192, 'reasoning_effort': 'none', 'deadline_s': 90},
    'memory_distillation': {'max_tokens': 16384, 'reasoning_effort': 'low', 'deadline_s': 180},
    'memory_selection': {'max_tokens': 8192, 'reasoning_effort': 'low', 'deadline_s': 120},
    'memory_distillation_facts_v1': {'max_tokens': 24576, 'reasoning_effort': 'low', 'deadline_s': 240},
    'memory_selection_facts_v2': {'max_tokens': 16384, 'reasoning_effort': 'low', 'deadline_s': 180},
}


PROFILES_V2={phase:dict(settings) for phase,settings in PROFILES.items()}
for _phase in ('generation','optimization'):PROFILES_V2[_phase]['deadline_s']=600
PROFILES_V2['refinement']['deadline_s']=360
PROFILES_V2['memory_selection_facts_v2']['max_tokens']=32768


def active_version():
    return os.environ.get('KERNELAGENT_LLM_POLICY',POLICY_VERSION)


def enabled(endpoint):
    return (os.environ.get('KERNELAGENT_LLM_POLICY') in ('phase-v1','phase-v2')
            and urlparse(endpoint).hostname == 'api.deepseek.com')


def profile(phase):
    profiles=PROFILES_V2 if active_version()=='phase-v2' else PROFILES
    if phase not in profiles:
        raise ValueError(f'Unknown LLM phase: {phase}')
    result=dict(profiles[phase])
    overrides=json.loads(os.environ.get('KERNELAGENT_PHASE_TIMEOUTS','{}'))
    if phase in overrides:
        value=float(overrides[phase])
        if not __import__('math').isfinite(value) or value<=0:raise ValueError('Phase deadline must be finite positive seconds')
        result['deadline_s']=value
    return result


async def bounded_completion(client, params, deadline_s):
    # Cancels the actual async HTTP operation, including SDK retries, instead of
    # abandoning a blocking thread or waiting for keep-alive/read timeouts.
    return await asyncio.wait_for(client.chat.completions.create(**params), timeout=deadline_s)


def _create_completion_shared(sync_client, params, deadline_s):
    from openai import AsyncOpenAI, APITimeoutError
    import httpx

    async def run():
        started=time.monotonic();call_id=uuid.uuid4().hex;attempt=0
        target=os.environ.get('KERNELAGENT_LLM_EVENTS')
        transport_log=str(Path(target).with_name(Path(target).stem+'_transport.jsonl')) if target else None
        def diagnostic(stage,**fields):
            if transport_log:
                record_event({'call_id':call_id,'stage':stage,'attempt':attempt,
                    'elapsed_s':time.monotonic()-started,'deadline_s':deadline_s,
                    'transport_revision':'read-aligned-with-phase-deadline-v1',
                    'read_timeout_s':deadline_s,'connect_timeout_s':min(15.,deadline_s),
                    'sdk_max_retries':1,**fields},target=transport_log)
        async def on_request(request):
            nonlocal attempt
            attempt+=1
            diagnostic('http_request_started')
        async def on_response(response):
            # Headers only: never log credentials, URLs, prompts or model text.
            diagnostic('http_response_headers',status_code=response.status_code)
        async with AsyncOpenAI(
            api_key=sync_client.api_key, base_url=str(sync_client.base_url),
            # A shorter read timer can restart an accepted slow response even
            # though the logical phase still has time left. The outer bound
            # remains authoritative across connection, reads and SDK retries.
            timeout=httpx.Timeout(deadline_s, connect=min(15., deadline_s)),
            max_retries=1,
        ) as client:
            if transport_log:
                client._client.event_hooks.setdefault('request',[]).append(on_request)
                client._client.event_hooks.setdefault('response',[]).append(on_response)
            try:
                response=await bounded_completion(client, params, deadline_s)
                diagnostic('completion_finished')
                return response
            except asyncio.TimeoutError as exc:
                diagnostic('wall_deadline_exceeded',error_type=type(exc).__name__)
                request = httpx.Request('POST', str(sync_client.base_url).rstrip('/') + '/chat/completions')
                raise APITimeoutError(request=request) from exc
            except Exception as exc:
                diagnostic('completion_failed',error_type=type(exc).__name__,
                    cause_type=type(exc.__cause__).__name__ if exc.__cause__ else None)
                raise
    return asyncio.run(run())


def record_event(event, target=None):
    target = target or os.environ.get('KERNELAGENT_LLM_EVENTS')
    if not target:
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps({'time': time.time(), **event}) + '\n')


# Retry transport revision is independent of phase token/reasoning profiles.
# Completed historical v1-v4 experiments keep their original shared deadline.
_LAST_TRANSPORT = contextvars.ContextVar('kernelagent_last_transport', default=None)
RETRY_BACKOFF_S = 2.


def retry_policy():
    return os.environ.get('KERNELAGENT_REQUEST_RETRY_POLICY') or (
        'per-attempt-v1' if os.environ.get('KERNELAGENT_MEMORY_PROTOCOL')=='quality-v5' else 'shared-deadline-v1')


def clear_transport_metadata():
    _LAST_TRANSPORT.set(None)


def last_transport_metadata():
    return dict(_LAST_TRANSPORT.get() or {})


def _retryable(exc):
    from openai import APIConnectionError, APIStatusError
    return (isinstance(exc, (asyncio.TimeoutError, APIConnectionError))
            or isinstance(exc, APIStatusError) and (exc.status_code in (408,409,429) or exc.status_code>=500))


def _create_completion_per_attempt(sync_client,params,deadline_s,*,max_attempts=2):
    """Bounded transport attempts with fresh deadlines and no SDK nesting.

    Default two preserves per-attempt-v1; single-attempt-v1 explicitly passes one.

    A completed response (including empty/truncated code) is never retried here.
    The enclosing generation/optimization subprocess still enforces its original
    stage deadline. Cancellation must propagate, not create another request.
    """
    from openai import AsyncOpenAI, APITimeoutError
    import httpx
    policy='single-attempt-v1' if max_attempts==1 else 'per-attempt-v1'
    summary={'retry_policy':policy,'max_attempts':max_attempts,'attempts_started':0,
             'attempt_deadline_s':deadline_s,'sdk_max_retries':0,
             'logical_budget_upper_bound_s':max_attempts*deadline_s+(max_attempts-1)*RETRY_BACKOFF_S}
    async def run():
        started=time.monotonic();call_id=uuid.uuid4().hex;summary['call_id']=call_id
        target=os.environ.get('KERNELAGENT_LLM_EVENTS')
        transport_log=str(Path(target).with_name(Path(target).stem+'_transport.jsonl')) if target else None
        attempt=0;attempt_started=started
        def diagnostic(stage,**fields):
            if transport_log:
                record_event({'call_id':call_id,'stage':stage,'attempt':attempt,
                    'elapsed_s':time.monotonic()-started,
                    'attempt_elapsed_s':time.monotonic()-attempt_started,
                    'deadline_s':deadline_s,'transport_revision':'per-attempt-deadline-v1',
                    'retry_policy':policy,'sdk_max_retries':0,
                    'read_timeout_s':deadline_s,'connect_timeout_s':min(15.,deadline_s),
                    'max_attempts':max_attempts,**fields},target=transport_log)
        async def on_request(request):
            summary['http_requests_started']=summary.get('http_requests_started',0)+1
            diagnostic('http_request_started')
        async def on_response(response):diagnostic('http_response_headers',status_code=response.status_code)
        try:
            for attempt in range(1,max_attempts+1):
                hold = os.environ.get('KERNELAGENT_TRANSPORT_HOLD_FILE')
                if hold and Path(hold).exists():
                    summary['status']='campaign_transport_hold'
                    diagnostic('campaign_transport_hold')
                    raise RuntimeError('Campaign transport hold: no new HTTP request')
                attempt_started=time.monotonic();summary['attempts_started']=attempt
                diagnostic('attempt_started')
                try:
                    async def execute_attempt():
                        async with AsyncOpenAI(api_key=sync_client.api_key,base_url=str(sync_client.base_url),
                            timeout=httpx.Timeout(deadline_s,connect=min(15.,deadline_s)),max_retries=0) as client:
                            if transport_log:
                                client._client.event_hooks.setdefault('request',[]).append(on_request)
                                client._client.event_hooks.setdefault('response',[]).append(on_response)
                            return await client.chat.completions.create(**params)
                    response=await asyncio.wait_for(execute_attempt(),timeout=deadline_s)
                    diagnostic('completion_finished');summary['status']='completed'
                    return response
                except Exception as exc:
                    retryable=_retryable(exc)
                    diagnostic('attempt_failed',error_type=type(exc).__name__,retryable=retryable,
                               status_code=getattr(exc,'status_code',None))
                    status_code=getattr(exc,'status_code',None)
                    if hold and isinstance(status_code,int) and status_code>=500:
                        path=Path(hold);path.parent.mkdir(parents=True,exist_ok=True)
                        try:
                            with path.open('x') as f:
                                json.dump({'reason':'server_error','status_code':status_code,'call_id':call_id,
                                           'policy':'first-server-error-hold-v1','usage_unknown':True},f)
                        except FileExistsError:pass
                        summary['status']='campaign_transport_hold'
                        diagnostic('campaign_transport_hold',status_code=status_code)
                        raise
                    if not retryable or attempt==max_attempts:
                        summary['status']='retry_exhausted' if retryable else 'nonretryable_error'
                        diagnostic(summary['status'])
                        if isinstance(exc,asyncio.TimeoutError):
                            request=httpx.Request('POST',str(sync_client.base_url).rstrip('/')+'/chat/completions')
                            raise APITimeoutError(request=request) from exc
                        raise
                    diagnostic('retry_scheduled',retry_delay_s=RETRY_BACKOFF_S,next_attempt_deadline_s=deadline_s)
                    await asyncio.sleep(RETRY_BACKOFF_S)
        finally:
            if 'status' not in summary:
                summary['status']='cancelled'
                diagnostic('cancelled')
            summary['elapsed_s']=time.monotonic()-started
    try:return asyncio.run(run())
    finally:_LAST_TRANSPORT.set(dict(summary))


# Keep the original implementation available for versioned historical configs.


def create_completion(sync_client,params,deadline_s):
    from kernelbench_runner.generation_control import from_environment, OPTIMIZATION_VERSION
    control = from_environment()
    if control and control.policy['protocol'] == OPTIMIZATION_VERSION:
        if os.environ.get('KERNELAGENT_REQUEST_RETRY_POLICY') != 'single-attempt-v1':
            control.hold('Bounded HTTP requires single-attempt transport')
            raise RuntimeError('Bounded HTTP requires single-attempt transport')
        control.authorize_transport(params)
    clear_transport_metadata()
    policy=retry_policy()
    if policy=='single-attempt-v1':return _create_completion_per_attempt(sync_client,params,deadline_s,max_attempts=1)
    if policy=='per-attempt-v1':return _create_completion_per_attempt(sync_client,params,deadline_s)
    if policy!='shared-deadline-v1':raise ValueError('Unknown request retry policy')
    try:return _create_completion_shared(sync_client,params,deadline_s)
    finally:_LAST_TRANSPORT.set({'retry_policy':policy,'attempt_deadline_s':deadline_s,'sdk_max_retries':1,
                                'logical_budget_upper_bound_s':deadline_s})
