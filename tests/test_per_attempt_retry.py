import asyncio
import json
from types import SimpleNamespace
import httpx
import openai
import pytest
from utils.providers import phase_policy as p


def client_factory(monkeypatch,tmp_path,behavior):
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY','per-attempt-v1')
    monkeypatch.setenv('KERNELAGENT_LLM_EVENTS',str(tmp_path/'events.jsonl'))
    monkeypatch.setattr(p,'RETRY_BACKOFF_S',0.)
    options=[];closed=[];received=[]
    class Client:
        def __init__(self,**kwargs):
            self.number=len(options)+1;options.append(kwargs);self._client=SimpleNamespace(event_hooks={})
            self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
        async def __aenter__(self):return self
        async def __aexit__(self,*args):closed.append(self.number)
        async def create(self,**params):
            received.append(params)
            request=httpx.Request('POST','https://api.deepseek.com',headers={'Authorization':'private-key'})
            for hook in self._client.event_hooks.get('request',[]):await hook(request)
            for hook in self._client.event_hooks.get('response',[]):await hook(httpx.Response(200,request=request))
            return await behavior(self.number)
    monkeypatch.setattr(openai,'AsyncOpenAI',Client)
    return SimpleNamespace(api_key='private-key',base_url='https://api.deepseek.com'),options,closed,received


def test_retry_gets_new_full_deadline_and_identical_parameters(monkeypatch,tmp_path):
    cancelled=[]
    async def behavior(attempt):
        if attempt==1:
            try:await asyncio.sleep(10)
            finally:cancelled.append(attempt)
        await asyncio.sleep(.02)
        return 'valid-response'
    sync,options,closed,received=client_factory(monkeypatch,tmp_path,behavior)
    params={'messages':['private-prompt'],'max_tokens':65536,'reasoning_effort':'low'}
    assert p.create_completion(sync,params,.06)=='valid-response'
    assert cancelled==[1] and closed==[1,2]
    assert received==[params,params] and all(o['max_retries']==0 for o in options)
    meta=p.last_transport_metadata();assert meta['attempts_started']==2 and meta['http_requests_started']==2
    assert meta['elapsed_s']>.06 and meta['attempt_deadline_s']==.06
    data=(tmp_path/'events_transport.jsonl').read_text();assert 'private-key' not in data and 'private-prompt' not in data
    events=[json.loads(l) for l in data.splitlines()]
    assert [r['attempt'] for r in events if r['stage']=='attempt_started']==[1,2]
    assert next(r for r in events if r['stage']=='retry_scheduled')['next_attempt_deadline_s']==.06


def test_second_timeout_exhausts_after_two_cancellations(monkeypatch,tmp_path):
    cancelled=[]
    async def behavior(attempt):
        try:await asyncio.sleep(10)
        finally:cancelled.append(attempt)
    sync,_,closed,_=client_factory(monkeypatch,tmp_path,behavior)
    with pytest.raises(openai.APITimeoutError):p.create_completion(sync,{},.02)
    assert cancelled==[1,2] and closed==[1,2]
    assert p.last_transport_metadata()['status']=='retry_exhausted'


@pytest.mark.parametrize('failure', ['timeout', 'status'])
def test_explicit_single_attempt_never_resends_retryable_failure(monkeypatch,tmp_path,failure):
    async def behavior(attempt):
        if failure=='timeout':await asyncio.sleep(10)
        response=httpx.Response(503,request=httpx.Request('POST','https://api.deepseek.com'))
        raise openai.APIStatusError('transient',response=response,body=None)
    sync,options,closed,received=client_factory(monkeypatch,tmp_path,behavior)
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY','single-attempt-v1')
    with pytest.raises((openai.APIStatusError,openai.APITimeoutError)):
        p.create_completion(sync,{'messages':[]},.03)
    assert len(options)==len(closed)==len(received)==1
    meta=p.last_transport_metadata()
    assert meta['max_attempts']==meta['http_requests_started']==meta['attempts_started']==1
    assert meta['retry_policy']=='single-attempt-v1' and meta['sdk_max_retries']==0
    assert not any(json.loads(line)['stage']=='retry_scheduled'
                   for line in (tmp_path/'events_transport.jsonl').read_text().splitlines())


@pytest.mark.parametrize('status',[400,401,403,404])
def test_nonretryable_api_status_is_not_resent(monkeypatch,tmp_path,status):
    async def behavior(attempt):
        response=httpx.Response(status,request=httpx.Request('POST','https://api.deepseek.com'))
        raise openai.APIStatusError('do not log response body',response=response,body=None)
    sync,options,closed,_=client_factory(monkeypatch,tmp_path,behavior)
    with pytest.raises(openai.APIStatusError):p.create_completion(sync,{},.1)
    assert len(options)==1 and closed==[1]
    assert p.last_transport_metadata()['status']=='nonretryable_error'


@pytest.mark.parametrize('status',[408,409,429,500,503])
def test_transient_status_retries_once(monkeypatch,tmp_path,status):
    async def behavior(attempt):
        if attempt==1:
            response=httpx.Response(status,request=httpx.Request('POST','https://api.deepseek.com'))
            raise openai.APIStatusError('transient',response=response,body=None)
        return 'ok'
    sync,options,_,_=client_factory(monkeypatch,tmp_path,behavior)
    assert p.create_completion(sync,{},.1)=='ok' and len(options)==2


def test_outer_cancellation_does_not_restart_request(monkeypatch,tmp_path):
    async def behavior(attempt):raise asyncio.CancelledError()
    sync,options,closed,_=client_factory(monkeypatch,tmp_path,behavior)
    with pytest.raises(asyncio.CancelledError):p.create_completion(sync,{},.1)
    assert len(options)==1 and closed==[1]
    assert p.last_transport_metadata()['status']=='cancelled'


def test_opted_in_server_error_holds_other_requests_without_retry(monkeypatch,tmp_path):
    async def behavior(attempt):
        response=httpx.Response(500,request=httpx.Request('POST','https://api.deepseek.com'))
        raise openai.APIStatusError('server error',response=response,body=None)
    sync,options,_,_=client_factory(monkeypatch,tmp_path,behavior)
    hold=tmp_path/'transport_hold.json';monkeypatch.setenv('KERNELAGENT_TRANSPORT_HOLD_FILE',str(hold))
    with pytest.raises(openai.APIStatusError):p.create_completion(sync,{},.1)
    assert len(options)==1 and hold.exists()
    assert json.loads(hold.read_text())['status_code']==500
    with pytest.raises(RuntimeError,match='transport hold'):p.create_completion(sync,{},.1)
    assert len(options)==1
    assert p.last_transport_metadata()['attempts_started']==0


def test_completed_empty_or_truncated_response_is_not_resampled(monkeypatch,tmp_path):
    response=SimpleNamespace(choices=[SimpleNamespace(finish_reason='length',message=SimpleNamespace(content=''))])
    async def behavior(attempt):return response
    sync,options,_,_=client_factory(monkeypatch,tmp_path,behavior)
    assert p.create_completion(sync,{},.1) is response and len(options)==1


def test_legacy_keeps_shared_deadline_and_v5_selects_fresh_attempts(monkeypatch):
    monkeypatch.delenv('KERNELAGENT_REQUEST_RETRY_POLICY',raising=False)
    monkeypatch.setenv('KERNELAGENT_MEMORY_PROTOCOL','quality-v4');assert p.retry_policy()=='shared-deadline-v1'
    monkeypatch.setenv('KERNELAGENT_MEMORY_PROTOCOL','quality-v5');assert p.retry_policy()=='per-attempt-v1'
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY','shared-deadline-v1');assert p.retry_policy()=='shared-deadline-v1'


def test_real_sdk_times_out_live_http_body_then_starts_fresh_attempt(monkeypatch,tmp_path):
    import threading,time
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            self.rfile.read(int(self.headers.get('Content-Length',0)))
            seen.append(time.monotonic());number=len(seen)
            self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers()
            try:
                if number==1:
                    # Active body bytes avoid an idle read timeout. The enclosing
                    # attempt timer must still cancel this otherwise-live stream.
                    for _ in range(300):self.wfile.write(b' ');self.wfile.flush();time.sleep(.02)
                else:
                    response={'id':'local-test','object':'chat.completion','created':0,'model':'test',
                              'choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':'kernel'}}]}
                    self.wfile.write(json.dumps(response).encode());self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    # Use the real SDK with an explicitly local, non-TLS HTTP client. Avoid
    # loading system proxy/CA bundles inside a tiny test deadline.
    real_client=openai.AsyncOpenAI
    def local_client(**kwargs):
        return real_client(**kwargs,http_client=httpx.AsyncClient(verify=False,trust_env=False))
    monkeypatch.setattr(openai,'AsyncOpenAI',local_client)
    monkeypatch.setenv('NO_PROXY','127.0.0.1')
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY','per-attempt-v1')
    monkeypatch.setenv('KERNELAGENT_LLM_EVENTS',str(tmp_path/'events.jsonl'))
    monkeypatch.setattr(p,'RETRY_BACKOFF_S',0.)
    try:
        sync=SimpleNamespace(api_key='local-placeholder',base_url=f'http://127.0.0.1:{server.server_port}/v1')
        response=p.create_completion(sync,{'model':'test','messages':[]},2.)
        assert response.choices[0].message.content=='kernel'
        assert len(seen)==2 and seen[1]-seen[0]>.8
        metadata=p.last_transport_metadata()
        assert metadata['http_requests_started']==2 and metadata['attempts_started']==2
        assert metadata['status']=='completed'
    finally:server.shutdown();server.server_close();thread.join(timeout=2)
