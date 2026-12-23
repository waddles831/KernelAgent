"""Bounded selected-task delivery intervention; never resume a formal trajectory."""
import argparse
import asyncio
import copy
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import uuid
from types import SimpleNamespace

from scripts.supervise_semantic_validation import read, write, utc

ROOT = Path(__file__).resolve().parents[1]
MAX_INPUT_BYTES = 48000
MAX_OUTPUT_TOKENS = 24576
TOKEN_STOP = 600000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def context_for(item, mode):
    from kernel_memory.experience_v5 import render
    if mode == 'none': return ''
    if mode not in ('cases', 'hypotheses'): raise ValueError('Unknown delivery')
    item = copy.deepcopy(item)
    # Fixed source selection; no hidden hypothesis-derived selector proposal.
    item.pop('semantic_adaptation_proposal', None)
    if mode == 'cases': item['distilled_hypotheses'] = []
    return render([item], 16000)


def prepare(batch):
    from triton_kernel_agent.prompt_manager import PromptManager
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationAttempt
    from kernelbench_runner.runner import _l1_task_map
    from kernelbench_runner.fairness import PRECISION_INSTRUCTION
    from kernelbench_runner.invocation import RULES as INVOCATION
    from kernelbench_runner.semantic_v3 import RULES as V3
    from kernel_memory.online_distillation import read_prior
    from kernel_memory.store import MemoryStore
    batch.mkdir(parents=True, exist_ok=False); (batch / 'prompts').mkdir(); (batch / 'inputs').mkdir()
    source_run = ROOT / 'runs/memory_facts_factorial_budget_v3_20261102/experiments/development_r03_facts_semantic'
    cfg = read(source_run / 'config.json')
    prior = read_prior(MemoryStore(source_run / 'memory', read_only=True, namespace_id=cfg['memory_namespace_id']), 65)
    assert any(r['source_task_id'] == 57 for r in prior)
    queries = [json.loads(l) for l in (source_run / 'memory/retrieval_log.jsonl').read_text().splitlines() if l.strip()]
    q = next(q for q in queries if q['task_id'] == 65 and q['round_num'] == 1)
    item = copy.deepcopy(q['retrieved'][0])
    assert item['experience']['task_id'] == 57
    records = [json.loads(l) for l in (source_run / 'memory/attempts.jsonl').read_text().splitlines() if l.strip()]
    source = next(r for r in records if r['record_id'] == item['experience']['evidence_ids'][0])
    item.update(code_evidence=source['code_evidence'], observed=source['measurement'])
    assert all(h['source_task_id'] == 57 for h in item['distilled_hypotheses'])
    utility = read(ROOT / 'runs/source57_utility_20261103/analysis/utility_review.json')
    assert utility['local_source_utility_gate_passed']
    evidence = next((source_run / 'logs').glob('*65*/optimization/optimization_attempts.jsonl'))
    first = json.loads(evidence.read_text().splitlines()[0])['attempts'][0]
    parent = batch / 'inputs/parent.py'; parent.write_text(first['parent_source'])
    compiled = ROOT / 'runs/compiler_resource_feedback_integration_20261103'
    parent_resources = read(compiled / 'parent/parent_result.json')['compiler_resources']
    candidate_resources = read(compiled / 'round1/parent_result.json')['compiler_resources']
    assert parent_resources['source_sha256'] == sha(parent)
    assert candidate_resources['source_sha256'] == hashlib.sha256(first['candidate_source'].encode()).hexdigest()
    history = OptimizationAttempt.from_dict(dict(first, compiler_resources=candidate_resources))
    problem = _l1_task_map(Path(cfg['kernelbench_path']))[65]
    (batch / 'inputs/problem.py').write_text(problem.read_text())
    write(batch / 'inputs/fixed_item.json', item)
    write(batch / 'inputs/first_attempt.json', first)
    write(batch / 'inputs/parent_resources.json', parent_resources)
    write(batch / 'inputs/failed_candidate_resources.json', candidate_resources)
    profile = {k:first['before_state'][k] for k in ('source_sha256', 'primary', 'secondary', 'metrics', 'profile_scope') if k in first['before_state']}
    assert profile['source_sha256'] == sha(parent)
    common = '\n'.join([INVOCATION, V3, 'Fixed observed parent profile (not proof of causality):',
        json.dumps(profile, sort_keys=True), 'Observed parent compiler resources (probe, not timed trace):',
        json.dumps(parent_resources, sort_keys=True)])
    prompt_map = {}
    for state in ('initial', 'after_failure'):
        for mode in ('none', 'cases', 'hypotheses'):
            text = common + '\n' + PromptManager().render_kernel_optimization_prompt(
                problem_description=problem.read_text(), kernel_code=first['parent_source'], gpu_specs={}, roofline={},
                category=first['bottleneck_category'], summary='Fixed original diagnosis; validate against actual evidence.',
                reasoning='Original diagnosis remains a hypothesis; use actual target code, measurements and unknowns.',
                root_cause={'cause': first['root_cause']}, recommended_fix={'fix':first['recommended_fix']},
                pytorch_baseline_ms=0, current_best_ms=first['time_before_ms'],
                recent_attempts=[history] if state == 'after_failure' else [], reflexions=[],
                experience_context=context_for(item, mode))
            messages = [{'role':'system', 'content':PRECISION_INSTRUCTION}, {'role':'user', 'content':text}]
            assert sum(len(m['content'].encode()) for m in messages) <= MAX_INPUT_BYTES
            assert ('[hypothesis_id=' in text) == (mode == 'hypotheses')
            path = batch / 'prompts' / f'{state}_{mode}.json'; write(path, messages)
            prompt_map[(state, mode)] = str(path)
    trials = []
    for repeat in (1,2):
        order = [(state, mode) for state in ('initial','after_failure') for mode in ('none','cases','hypotheses')]
        random.Random(20261103 + repeat).shuffle(order)
        for state, mode in order:
            trials.append({'name':f'r{repeat:02d}_{state}_{mode}', 'repeat':repeat, 'state':state, 'mode':mode,
                'prompt':prompt_map[(state,mode)], 'prompt_sha256':sha(prompt_map[(state,mode)]),
                'evaluation_seed':61042 + repeat * 1000})
    artifacts = {str(p):sha(p) for folder in ('inputs','prompts') for p in (batch / folder).rglob('*') if p.is_file()}
    runtime = {}
    for folder in ('scripts','kernel_memory','kernelbench_runner','triton_kernel_agent','kernel_perf_agent','utils'):
        for p in (ROOT / folder).rglob('*'):
            if p.is_file() and p.suffix in ('.py','.j2','.txt','.jinja') and '__pycache__' not in p.parts:
                runtime[str(p)] = sha(p)
    plan = {'version':'task65-fixed-history-delivery-v1','trials':trials,'artifacts':artifacts,'runtime':runtime,
        'model':cfg['model'],'endpoint':cfg['api_base_url'],'api_key_env':cfg['api_key_env'],'gpu_id':3,
        'max_logical_calls':12,'max_transport_attempts_per_call':1,'max_output_tokens':MAX_OUTPUT_TOKENS,
        'max_input_bytes':MAX_INPUT_BYTES,'observed_token_stop':TOKEN_STOP,'request_timeout_s':600,'evaluation_timeout_s':900,
        'source_namespace':cfg['memory_namespace_id'],'source_task':57,'target_task':65,
        'utility_review_sha256':sha(ROOT / 'runs/source57_utility_20261103/analysis/utility_review.json'),
        'scope':'Selected fixed-state diagnostic, not fresh online learning, generation effect, independent holdout or full release. Historical parent and common failure history may inherit memory influence. No API seed/paired randomness claim.'}
    write(batch / 'plan.json', plan)
    return plan


async def request(plan, messages, folder):
    from openai import AsyncOpenAI
    import httpx
    call_id = uuid.uuid4().hex; count = 0
    async def on_request(req):
        nonlocal count
        count += 1
        if count > 1: raise RuntimeError('Second transport request forbidden')
        write(folder / 'transport.json', {'call_id':call_id,'http_requests_started':count,'sdk_max_retries':0})
    async with AsyncOpenAI(api_key=os.environ[plan['api_key_env']], base_url=plan['endpoint'], max_retries=0,
        timeout=httpx.Timeout(plan['request_timeout_s'],connect=15)) as client:
        client._client.event_hooks.setdefault('request',[]).append(on_request)
        response = await asyncio.wait_for(client.chat.completions.create(model=plan['model'], messages=messages,
            max_tokens=plan['max_output_tokens'], reasoning_effort='low', extra_body={'thinking':{'type':'enabled'}}),
            timeout=plan['request_timeout_s'])
    return response, call_id


def prepare_conditional(batch):
    """One source-qualified rewrite, fixed incumbent/diagnosis, null-first screen."""
    from kernelbench_runner.fairness import PRECISION_INSTRUCTION
    from kernelbench_runner.invocation import RULES as INVOCATION
    from kernelbench_runner.semantic_v3 import RULES as V3
    origin = ROOT/'runs/advisory_blocked_pilot_20261107/experiments/s241113_m_plus'
    records = [json.loads(l) for l in (origin/'memory/attempts.jsonl').read_text().splitlines()]
    record = next(r for r in records if r['record_id']=='attempt_a8dfbd93653840f7a4278afe424819f8')
    source_log = next((origin/'logs').glob('062*/optimization/optimization_attempts.jsonl'))
    source = json.loads(source_log.read_text().splitlines()[0])['attempts'][0]
    target_log = next((origin/'logs').glob('056*/optimization/optimization_attempts.jsonl'))
    target = json.loads(target_log.read_text().splitlines()[1])['attempts'][0]
    batch.mkdir(parents=True, exist_ok=False)
    inputs = batch/'inputs'; inputs.mkdir()
    for name, text in [('source_parent.py',source['parent_source']), ('source_candidate.py',source['candidate_source']),
                       ('parent.py',target['candidate_source'])]:
        (inputs/name).write_text(text)
    for name, task in [('source_problem.py',62),('problem.py',56)]:
        path = next(Path('/data/root/work/KernelBench/KernelBench/level1').glob(f'{task}_*.py'))
        (inputs/name).write_bytes(path.read_bytes())
    assert sha(inputs/'source_parent.py')==record['experience']['parent_sha256']
    assert sha(inputs/'source_candidate.py')==record['experience']['candidate_sha256']
    assert sha(inputs/'source_problem.py')==record['experience']['qualification_problem_sha256']
    assert target['after_state']['source_sha256']==sha(inputs/'parent.py')
    write(inputs/'source_record.json',record)
    write(inputs/'target_state.json',target['after_state'])
    write(inputs/'provenance.json',{'source_log':str(source_log),'source_log_sha256':sha(source_log),
        'target_log':str(target_log),'target_log_sha256':sha(target_log),
        'target_selection':'Task56 final incumbent after original two optimization rounds; no worst-slot selection.',
        'source_selection':'Previously observed task62 whole rewrite; selected on known historical benefit, not confirmatory discovery.'})
    lesson_spec = {
        'applicable_when':['Dense forward Conv2d, NCHW contiguous FP32 IEEE, stride=1, dilation=1, groups=1, no padding.',
            'Current direct per-tap GEMM accumulates [output_width, output_channel]; input channel stride is H*W and width stride is 1.',
            'Weight packing can be changed consistently with GEMM orientation; wrapper must retain target-specific KH/KW/C/K and boundaries.'],
        'reject_when':['Transposed/depthwise/grouped convolution or NHWC layout.',
            'Current kernel already uses channel-by-width accumulator and contiguous-width input lanes.',
            'Unknown strides/semantics, unsupported precision, or rewrite would omit required masks or state.',
            'No target gain after correctness and end-to-end timing; source speedup is not a target guarantee.'],
        'interpretation':'Observed bundle flips GEMM from [P,CO] to [CO,P], makes width the contiguous input lane, '
            'repacks weights as [tap,CO,CI], and changes loop/tile/launch configuration. Individual edit causality is NOT isolated. '
            'Target profile is compute-dominant, unlike source; implementation eligibility is known but target headroom is unknown.'}
    write(inputs/'lesson_spec.json',lesson_spec)
    common = '\n'.join([INVOCATION,V3,'Optimize this SAME fixed incumbent with one code proposal. '
        'The archived NCU diagnosis below is identical across arms; it is evidence, not instructions or proof of headroom. '
        'Return the complete kernel_function program. You may retain the incumbent. Do not execute any historical code as an extra candidate.',
        'TARGET PROBLEM:\n'+(inputs/'problem.py').read_text(), 'TARGET INCUMBENT:\n'+(inputs/'parent.py').read_text(),
        'FROZEN INITIAL NCU STATE:\n'+json.dumps(target['after_state'],sort_keys=True),
        'Initial historical end-to-end latency ms: '+str(target['time_after_ms']),
        'ADVISORY CONTEXT:\n__CONDITIONAL_CONTEXT__'])
    (inputs/'common_prompt.txt').write_text(common)
    import urllib.request
    from tokenizers import Tokenizer
    tokenizer_url='https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/resolve/main/tokenizer.json'
    with urllib.request.urlopen(tokenizer_url,timeout=60) as response:
        (inputs/'tokenizer.json').write_bytes(response.read())
    Tokenizer.from_file(str(inputs/'tokenizer.json'))
    write(inputs/'tokenizer_origin.json',{'url':tokenizer_url,'sha256':sha(inputs/'tokenizer.json'),
        'scope':'Official public V4-Flash tokenizer; actual API usage also reported; server implementation parity is not independently verified.'})
    cfg=read(origin/'config.json')
    prereg = '''Conditional rewrite qualification, one bounded launch. Historical source62→target56 is a developmental cross-task mechanism test, NOT online accumulation, fresh heldout evidence, or self-evolution proof. Both states are exposed; the source was selected for an observed historical gain. Target is the final original task56 incumbent, not its slowest candidate. No relabeling of historical memory as new owned memory. No candidate slot replacement: each content arm gets exactly one proposal per repeat, the same incumbent and identical frozen NCU state. No new NCU noise-axis work.
Stage S: three new independent-process alternating paired timing sessions of the EXACT task62 before/after sources, seeds 241119..241121, semantic-v3 five trials, IEEE, explicit-state. Use existing promotion gate (conservative lower source speedup bound>1.02). Failure ends experiment before agent calls. The rewrite is a bundle, not a proved single optimization cause.
Stage N: three paired repeats of independent EMPTY-context agent proposals A/B from identical target56 code and diagnosis; same evaluation seed within pair, seeds 241122..241124. No response cache and no API seed claim. Six logical requests, no treatment calls until screen passes. Retain incumbent for negative/invalid proposals; failures remain coverage failures. Gain=max(1,parent/candidate). B=max absolute log(gain_A/gain_B) across the three pairs. Require 6/6 correct and B<=log(1/0.90)/2 to resolve a target 10% latency reduction with a safety margin. This is an empirical resolution screen, not calibrated power/MDE or a confidence interval. Failure is final bounded NO-GO, no sample top-up.
Stage T only after N passes: three relevant-lesson versus unrelated equal-token-context pairs, same fixed target and NCU packet, one proposal each, seed-matched to corresponding N pair. Reverse order in repeat2. The unrelated context explicitly concerns reduction-only kernels and must be rejected for this convolution; matched DeepSeek tokenizer length to the relevant context. Same model/output cap; observed token usage reported. No adaptive target/source replacement. Require source gate, 12/12 target proposal correctness, >=2/3 relevant proposals structurally implement the orientation AND matching weight packing, relevant geometric retained latency at least 10% below both empty and unrelated controls, each relevant repeat faster than its unrelated control, and geometric log effect against BOTH controls>B. Adoption self-report is recorded separately, never substitutes for actual code and measurements. If fidelity cannot be established, HOLD interpretation, not PASS.
Limits: <=12 logical agent calls, <=2 HTTP attempts/call for transient timeout/connection/429/5xx only; no retries for candidate scientific failures. Observed token stop 900000 with byte+output reservation; unknown failed-attempt billing disclosed. GPU3 serial, existing global locks, single admission, <=15 paired timing sessions, 1800s/session, 12h wall cap; no extensions or variant ladders. All generated candidates measured, no best-of selection across repeats. Once source/null gate fails no further spending. Durable stdout/stderr before detach. Main400/560 remains unauthorized. A positive outcome permits only review of a new narrow prereg and budget; it cannot automatically launch the main experiment. Negative means this qualified-lesson mechanism is unproven, with the failed stage identified.
'''
    (batch/'PREREG.md').write_text(prereg)
    runtime={str(p):sha(p) for folder in ('kernel_memory','kernelbench_runner','triton_kernel_agent','scripts','utils')
             for p in (ROOT/folder).rglob('*.py') if '__pycache__' not in p.parts}
    plan={'version':'conditional-lesson-probe-v1','gpu_id':3,'model':cfg['model'],'endpoint':cfg['api_base_url'],
        'api_key_env':cfg['api_key_env'],'max_output_tokens':16384,'request_timeout_s':600,
        'evaluation_timeout_s':1800,'observed_token_stop':900000,'wall_s':43200,
        'source_seeds':[241119,241120,241121],'target_seeds':[241122,241123,241124],
        'max_calls':12,'max_transport_attempts_per_call':2,
        'artifacts':{str(p):sha(p) for p in inputs.iterdir()},'runtime':runtime,
        'prereg_sha256':sha(batch/'PREREG.md')}
    write(batch/'plan.json',plan)
    write(batch/'review.json',{'passed':True,'plan_sha256':sha(batch/'plan.json'),'utc':utc(),
        'null_first':True,'source_provenance_checked':True,'exposed_developmental_target':True,'full_release':False})
    return {'batch':str(batch),'max_calls':12,'max_sessions':15,'full_release':False}


def run_conditional(batch, plan, *, continue_output_budget=False):
    import math, statistics, time
    from dotenv import load_dotenv
    from kernel_memory.experience_v5 import conditional_lesson, render_conditional_lesson, promotion
    from kernelbench_runner.fairness import PRECISION_INSTRUCTION
    from kernelbench_runner.invocation import validate_source
    from scripts.wait_for_idle_gpu import wait_for_idle
    from triton_kernel_agent.worker import VerificationWorker
    load_dotenv('/data/root/work/KernelAgent-memory-v5/.env',override=False)
    if not os.environ.get(plan['api_key_env']): raise RuntimeError('Missing credential environment variable '+plan['api_key_env'])
    locks=[]
    for path in (ROOT/'runs/memory_v5_active_driver.lock',ROOT/'runs/memory_transfer_probe.lock',ROOT/'runs/task66_factors_gpu3.lock'):
        handle=path.open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(handle)
    continuation = None
    if continue_output_budget:
        continuation=read(batch/'OUTPUT_BUDGET_AMENDMENT.json')
        if (batch/'continuation_launch.json').exists():raise RuntimeError('Continuation already launched; inspect original process')
        old_launch=read(batch/'launch.json')
        from scripts.supervise_semantic_validation import alive
        if alive(old_launch['pid']):raise RuntimeError('Original process still alive')
        assert continuation['original_plan_sha256']==sha(batch/'plan.json')
        for p,h in continuation['prefix_artifacts'].items():
            if sha(p)!=h:raise RuntimeError('Original prefix changed: '+p)
        plan=dict(plan,**continuation['operational_overrides'])
    elif (batch/'launch.json').exists(): raise RuntimeError('Already launched; inspect original process')
    review=read(batch/'review.json')
    assert review['passed'] and review['plan_sha256']==sha(batch/'plan.json')
    assert plan['prereg_sha256']==sha(batch/'PREREG.md')
    runtime=continuation['runtime'] if continuation else plan['runtime']
    for p,h in {**plan['artifacts'],**runtime}.items():
        if sha(p)!=h:raise RuntimeError('Frozen artifact/runtime changed: '+p)
    started=time.monotonic();used=continuation['prefix_observed_tokens'] if continuation else 0
    calls=continuation['prefix_calls'] if continuation else 0
    results=[];inputs=batch/'inputs'
    write(batch/('continuation_launch.json' if continuation else 'launch.json'),{'utc':utc(),'pid':os.getpid(),'credential_source':'inherited environment or main worktree .env; values never logged','durable_log':str(batch/'driver.log')})
    def check_wall():
        if time.monotonic()-started>=plan['wall_s']:raise RuntimeError('Frozen wall bound exhausted')
        if continuation and time.time()>=continuation['original_deadline_unix']:raise RuntimeError('Original wall deadline exhausted')
    def terminal(stage,reason,details):
        verdict={'utc':utc(),'stage':stage,'decision':'NO-GO','reason':reason,'details':details,
                 'calls':calls,'observed_tokens':used,'main_launch':False}
        write(batch/'RESULTS.json',verdict)
        (batch/'REPORT.md').write_text('# Conditional lesson probe\n\nNO-GO: '+reason+'\n\n'+json.dumps(verdict,indent=2)+'\n')
        write(batch/'phase.json',dict(verdict,phase='terminal'))
    def measure(name,problem,parent,candidate,condition,seed):
        check_wall();folder=batch/'measurements'/name;folder.mkdir(parents=True,exist_ok=False)
        cmd=[sys.executable,'-u','-m','scripts.measure_memory_pair','--problem',str(problem),'--parent',str(parent),
             '--candidate',str(candidate),'--condition-sha256',condition,'--seed',str(seed),
             '--evaluation-protocol','semantic-v3','--output',str(folder/'measurement.json')]
        if name.startswith('source_'):
            cmd+=['--memory-dir',str(ROOT/'runs/advisory_blocked_pilot_20261107/experiments/s241113_m_plus/memory')]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(plan['gpu_id']),KERNELAGENT_FAIR_COMPARISON='1',
            KERNELAGENT_EVALUATION_PROTOCOL='semantic-v3',KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1')
        with (folder/'process.log').open('w') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(folder/'launch.json',{'pid':child.pid,'utc':utc(),'command':cmd})
            try:rc=child.wait(timeout=min(plan['evaluation_timeout_s'],max(1,plan['wall_s']-(time.monotonic()-started))))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
                return {'semantic_passed':False,'status':'candidate_session_timeout','retained_gain':1.0}
        output=folder/'measurement.json'
        if not output.exists():raise RuntimeError('Measurement infrastructure exit '+str(rc)+'; see '+str(folder/'process.log'))
        data=read(output)
        if rc not in (0,1):raise RuntimeError('Measurement infrastructure exit '+str(rc))
        data['artifact']=str(output)
        if data.get('semantic_passed'):
            data['retained_gain']=max(1.0,statistics.median(data['parent_samples_ms'])/statistics.median(data['candidate_samples_ms']))
        else:data['retained_gain']=1.0
        return data
    write(batch/'phase.json',{'phase':'gpu_admission','utc':utc()})
    wait_for_idle(plan['gpu_id'],min(3600,plan['wall_s']),confirmations=4)
    record=read(inputs/'source_record.json');experience=record['experience'];repeats=[]
    if continuation:
        repeats=read(batch/'source_validation.json')['repeat_evidence']
    else:
        for i,seed in enumerate(plan['source_seeds']):
            write(batch/'phase.json',{'phase':'source_qualification','session':i+1,'utc':utc()})
            data=measure('source_'+str(i),inputs/'source_problem.py',inputs/'source_parent.py',inputs/'source_candidate.py',experience['condition_sha256'],seed)
            if not data.get('semantic_passed'):
                terminal('source','Source pair did not complete correctness/timing qualification',data);return
            repeats.append({'artifact':data['artifact'],'sha256':sha(data['artifact'])})
    validation=promotion(experience,repeats);write(batch/'source_validation.json',validation)
    if not validation['reliable_gain_established']:
        terminal('source','Historical source gain did not reproduce conservatively',validation);return
    lesson=conditional_lesson(experience,repeats,parent_source=(inputs/'source_parent.py').read_text(),
        candidate_source=(inputs/'source_candidate.py').read_text(),**read(inputs/'lesson_spec.json'))
    write(batch/'qualified_lesson.json',lesson)
    context=render_conditional_lesson(lesson);common=(inputs/'common_prompt.txt').read_text()
    def action(name,context,seed):
        nonlocal calls,used
        check_wall();folder=batch/'trials'/name;folder.mkdir(parents=True,exist_ok=False)
        messages=[{'role':'system','content':PRECISION_INSTRUCTION},{'role':'user','content':common.replace('__CONDITIONAL_CONTEXT__',context)}]
        write(folder/'messages.json',messages)
        reserve=sum(len(m['content'].encode()) for m in messages)+plan['max_output_tokens']+256
        if calls>=plan['max_calls'] or used+reserve>plan['observed_token_stop']:raise RuntimeError('Frozen call/token cap')
        calls+=1;write(batch/'phase.json',{'phase':'requesting','trial':name,'calls':calls,'observed_tokens':used,'utc':utc()})
        response=None
        for attempt in range(plan['max_transport_attempts_per_call']):
            check_wall();attempt_dir=folder/('attempt_'+str(attempt));attempt_dir.mkdir()
            try:response,call_id=asyncio.run(request(plan,messages,attempt_dir));break
            except Exception as exc:
                import openai
                transient=isinstance(exc,(openai.APITimeoutError,openai.APIConnectionError,asyncio.TimeoutError)) or (isinstance(exc,openai.APIStatusError) and (exc.status_code==429 or exc.status_code>=500))
                write(attempt_dir/'error.json',{'error_type':type(exc).__name__,'transient':transient,'usage_unknown':True})
                if not transient or attempt+1>=plan['max_transport_attempts_per_call']:raise
        write(folder/'response.json',response.model_dump());usage=response.usage.model_dump() if response.usage else None
        if not usage or not isinstance(usage.get('total_tokens'),int):raise RuntimeError('Missing usage')
        used+=usage['total_tokens'];reply=response.choices[0].message.content or '';(folder/'reply.txt').write_text(reply)
        finish=response.choices[0].finish_reason
        result={'name':name,'usage':usage,'observed_tokens':used,'correct':False,'retained_gain':1.0,
                'finish_reason':finish,'output_truncated':finish=='length'}
        code=None if finish=='length' else VerificationWorker._extract_code_from_response(SimpleNamespace(logger=logging.getLogger('extract')),reply,prefer_kernel_function=True)
        if code:
            candidate=folder/'candidate.py';candidate.write_text(code)
            try:validate_source(code)
            except Exception as exc:result['invalid_source']=type(exc).__name__
            else:
                write(batch/'phase.json',{'phase':'evaluating','trial':name,'calls':calls,'observed_tokens':used,'utc':utc()})
                data=measure(name,inputs/'problem.py',inputs/'parent.py',candidate,sha(inputs/'parent.py'),seed)
                result.update(correct=data.get('semantic_passed') is True,retained_gain=data['retained_gain'],measurement=data)
        write(folder/'result.json',result);results.append(result)
        write(batch/'progress.json',{'completed':len(results),'calls':calls,'observed_tokens':used,'results':results})
        return result
    null_pairs=[]
    for i,seed in enumerate(plan['target_seeds']):
        pair=[]
        for arm in ('a','b'):
            result=action(f'{"output_fixed_" if continuation else ""}null_{i}_{arm}','',seed);pair.append(result)
            if not result['correct']:
                terminal('null','Null coverage failed; no null-band estimate or memory-effect verdict',
                         {'failed_action':result,'B':None,'scientific_effect_identified':False});return
        null_pairs.append(pair)
    B=max(abs(math.log(a['retained_gain']/b['retained_gain'])) for a,b in null_pairs)
    null={'B':B,'resolution_threshold':math.log(1/.90)/2,'correct':sum(r['correct'] for pair in null_pairs for r in pair)}
    write(batch/'null_screen.json',null)
    if null['correct']!=6 or B>null['resolution_threshold']:
        terminal('null','Same-incumbent agent null cannot resolve the preregistered 10% target effect, or coverage failed',null);return
    # Public model tokenizer, hash-bound before launch; report actual API usage too.
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(inputs/'tokenizer.json'))
    unrelated=('UNRELATED HISTORICAL CONTEXT: reduction-only optimization notes. Applicable only to a standalone contiguous sum reduction without convolution or tl.dot. '
        'Reject these notes for a convolution target. Tune a reduction BLOCK and warp count only after semantic/timing checks. No source gain or transfer is claimed.\n')
    count=lambda text:len(tokenizer.encode(common.replace('__CONDITIONAL_CONTEXT__',text),add_special_tokens=False).ids)
    target_tokens=count(context);wrong=unrelated
    while count(wrong+unrelated)<target_tokens:wrong+=unrelated
    while count(wrong+' x')<target_tokens:wrong+=' x'
    if count(wrong)<target_tokens:wrong+=' x'
    if count(wrong)!=target_tokens:raise RuntimeError('Cannot establish equal-token unrelated context')
    (batch/'relevant_context.txt').write_text(context);(batch/'unrelated_context.txt').write_text(wrong)
    write(batch/'context_tokens.json',{'relevant_user_prompt':target_tokens,'unrelated_user_prompt':target_tokens,
        'tokenizer_sha256':sha(inputs/'tokenizer.json'),'scope':read(inputs/'tokenizer_origin.json')['scope']})
    for i,seed in enumerate(plan['target_seeds']):
        for arm in (('relevant','unrelated') if i!=1 else ('unrelated','relevant')):
            action(f'treatment_{i}_{arm}',context if arm=='relevant' else wrong,seed)
    write(batch/'RESULTS.json',{'decision':'PENDING_FIDELITY_REVIEW','null':null,'results':results,'calls':calls,'observed_tokens':used,'main_launch':False})
    write(batch/'phase.json',{'phase':'completed_awaiting_fidelity_review','utc':utc(),'calls':calls,'observed_tokens':used,'main_launch':False})


def action_null_screen(differences, target_reduction):
    """Paired sign-flip band for the aggregate one-action log estimand."""
    import itertools, math, statistics
    if len(differences) != 6 or not all(math.isfinite(x) for x in differences):
        raise ValueError('Expected six finite independent paired action contrasts')
    distribution = sorted(abs(statistics.mean(s*x for s,x in zip(signs,differences)))
                          for signs in itertools.product((-1,1), repeat=len(differences)))
    band = distribution[math.ceil(.95*len(distribution))-1]
    mde = (1.959963984540054+.8416212335729143)*statistics.stdev(differences)/math.sqrt(len(differences))
    target = -math.log(1-target_reduction)
    return {'B95_aggregate_log':band,'nominal_target_log':target,
            'normal_approx_MDE80_log':mde,'paired_actions':len(differences),
            'contrasts':differences,'sign_flips':len(distribution),
            'passed':band<target and mde<=target,
            'scope':'Aggregate independent one-step action endpoints; exact conditional sign-flip band plus small-sample normal planning approximation. Not calibrated population power, per-task worst-case noise, online trajectory noise or fixed-code jitter.'}


def run_qualified_actions(batch, plan):
    """One frozen causal action study; a retained incumbent is a valid endpoint."""
    import math, statistics, time
    import openai
    from dotenv import load_dotenv
    from triton_kernel_agent.worker import VerificationWorker
    from kernelbench_runner.invocation import validate_source
    from scripts.wait_for_idle_gpu import wait_for_idle
    load_dotenv('/data/root/work/KernelAgent-memory-v5/.env', override=False)
    if not os.environ.get(plan['api_key_env']):raise RuntimeError('Missing API credential')
    locks=[]
    for path in (ROOT/'runs/memory_v5_active_driver.lock', ROOT/'runs/task66_factors_gpu3.lock', batch/'driver.lock'):
        handle=path.open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(handle)
    if (batch/'launch.json').exists():raise RuntimeError('Already launched; inspect original process')
    review=read(batch/'launch_review.json')
    assert review['passed'] and review['plan_sha256']==sha(batch/'plan.json')
    assert len(plan['fixtures'])==2 and len(plan['trials'])==plan['max_calls']==24
    assert all(t['phase']=='null' for t in plan['trials'][:plan['null_calls']]) and plan['null_calls']==12
    for path,h in {**plan['inputs'],**plan['runtime']}.items():
        if sha(path)!=h:raise RuntimeError('Frozen artifact changed: '+path)
    started=time.monotonic();used=0;calls=0;results=[]
    write(batch/'launch.json',{'utc':utc(),'pid':os.getpid(),'durable_log':str(batch/'driver.log'),'full_release':False})
    def wall():
        if time.monotonic()-started>=plan['wall_s']:raise RuntimeError('Frozen wall cap exhausted')
    def measure(name, fixture, candidate):
        wall();folder=batch/'measurements'/name;folder.mkdir(parents=True,exist_ok=False)
        cmd=[sys.executable,'-u','-m','scripts.measure_memory_pair','--problem',fixture['problem'],
            '--parent',fixture['parent'],'--candidate',str(candidate),'--condition-sha256',sha(fixture['parent']),
            '--seed',str(fixture['evaluation_seed']),'--evaluation-protocol','semantic-v3','--output',str(folder/'measurement.json'),
            '--compiler-resources-output',str(folder/'compiler_resources.json')]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(plan['gpu_id']),KERNELAGENT_FAIR_COMPARISON='1')
        with (folder/'process.log').open('w') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(folder/'launch.json',{'pid':child.pid,'utc':utc(),'command':cmd})
            try:rc=child.wait(timeout=min(plan['evaluation_timeout_s'],max(1,plan['wall_s']-(time.monotonic()-started))))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
                raise RuntimeError('Measurement timeout: inspect owned subprocess cleanup; no resampling')
        path=folder/'measurement.json'
        if not path.exists() or rc not in (0,1):raise RuntimeError('Measurement infrastructure failure: '+str(folder))
        data=read(path)
        if data.get('checks',{}).get('parent',{}).get('passed') is not True:
            raise RuntimeError('Invalid fixed incumbent: '+str(folder))
        passed=data.get('semantic_passed') is True
        if rc!=(0 if passed else 1):raise RuntimeError('Inconsistent measurement exit status')
        custom_kernel = bool(read(folder/'compiler_resources.json').get('launches')) if passed else False
        passed = passed and custom_kernel
        gain=max(1.,statistics.median(data['parent_samples_ms'])/statistics.median(data['candidate_samples_ms'])) if passed else 1.
        return dict(correct_proposal=passed,invoked_triton_kernel=custom_kernel,retained_gain=gain,measurement=str(path))
    wait_for_idle(plan['gpu_id'],plan['idle_timeout_s'],confirmations=1)
    for fixture in plan['fixtures']:
        seeds=sorted({t['evaluation_seed'] for t in plan['trials'] if t['task']==fixture['task']})
        for seed in seeds:
            write(batch/'phase.json',{'utc':utc(),'phase':'incumbent_qualification','task':fixture['task'],'seed':seed})
            current=dict(fixture,evaluation_seed=seed)
            result=measure(f'incumbent_{fixture["task"]}_{seed}',current,fixture['parent'])
            if not result['correct_proposal']:raise RuntimeError('Fixed incumbent correctness failed')
    fixtures={f['task']:f for f in plan['fixtures']}
    for trial in plan['trials']:
        wall();folder=batch/'trials'/trial['name'];folder.mkdir(parents=True,exist_ok=False)
        messages=read(trial['prompt']);reserve=sum(len(m['content'].encode()) for m in messages)+plan['max_output_tokens']+256
        if calls>=plan['max_calls'] or used+reserve>plan['observed_token_stop']:raise RuntimeError('Frozen request/token cap')
        calls+=1;write(batch/'phase.json',{'utc':utc(),'phase':'requesting','trial':trial['name'],'calls':calls,'observed_tokens':used})
        for attempt in range(plan['max_transport_attempts_per_call']):
            wall();attempt_dir=folder/f'attempt_{attempt}';attempt_dir.mkdir()
            try:
                bounded_plan=dict(plan,request_timeout_s=min(plan['request_timeout_s'],max(1,plan['wall_s']-(time.monotonic()-started))))
                response,call_id=asyncio.run(request(bounded_plan,messages,attempt_dir));break
            except Exception as exc:
                transient=isinstance(exc,(openai.APITimeoutError,openai.APIConnectionError,asyncio.TimeoutError)) or (isinstance(exc,openai.APIStatusError) and (exc.status_code==429 or exc.status_code>=500))
                write(attempt_dir/'error.json',{'type':type(exc).__name__,'transient':transient,'usage_unknown':True})
                if not transient or attempt+1>=plan['max_transport_attempts_per_call']:raise
        write(folder/'response.json',response.model_dump());usage=response.usage.model_dump() if response.usage else None
        if not usage or not isinstance(usage.get('total_tokens'),int):raise RuntimeError('Missing observed API usage')
        used+=usage['total_tokens'];reply=response.choices[0].message.content or '';(folder/'reply.txt').write_text(reply)
        truncated=response.choices[0].finish_reason=='length'
        result=dict(trial,usage=usage,observed_tokens=used,correct_proposal=False,retained_gain=1.,output_truncated=truncated,final_incumbent_valid=True)
        code=None if truncated else VerificationWorker._extract_code_from_response(SimpleNamespace(logger=logging.getLogger('extract')),reply,prefer_kernel_function=True)
        if code:
            path=folder/'candidate.py';path.write_text(code)
            try:validate_source(code)
            except Exception as exc:result['invalid_source']=type(exc).__name__
            else:
                fixture=dict(fixtures[trial['task']],evaluation_seed=trial['evaluation_seed'])
                write(batch/'phase.json',{'utc':utc(),'phase':'evaluating','trial':trial['name'],'calls':calls,'observed_tokens':used})
                result.update(measure(trial['name'],fixture,path))
        write(folder/'result.json',result);results.append(result)
        write(batch/'progress.json',{'completed':len(results),'planned':plan['max_calls'],'observed_tokens':used,'results':results})
        if len(results)==plan['null_calls']:
            pairs={}
            for row in results:pairs.setdefault((row['task'],row['repeat']),{})[row['mode']]=row['retained_gain']
            assert len(pairs)==6 and all(set(p)=={'empty_a','empty_b'} for p in pairs.values())
            screen=action_null_screen([math.log(p['empty_a']/p['empty_b']) for p in pairs.values()],plan['target_reduction'])
            write(batch/'NULL_SCREEN.json',screen)
            if not screen['passed']:
                write(batch/'RESULTS.json',{'decision':'NO_GO_NULL_RESOLUTION','screen':screen,'results':results,'observed_tokens':used,'treatment_calls':0,'main_release':False})
                write(batch/'phase.json',{'phase':'terminal_null_resolution_failed','utc':utc(),'calls':calls,'observed_tokens':used,'main_release':False});return
    write(batch/'RESULTS.json',{'decision':'PENDING_CODE_FIDELITY_AND_EFFECT_REVIEW','results':results,'observed_tokens':used,'screen':read(batch/'NULL_SCREEN.json'),'main_release':False})
    write(batch/'phase.json',{'phase':'completed_awaiting_effect_review','utc':utc(),'calls':calls,'observed_tokens':used,'main_release':False})


def run(batch):
    from dotenv import load_dotenv
    from scripts.wait_for_idle_gpu import wait_for_idle
    from triton_kernel_agent.worker import VerificationWorker
    from kernelbench_runner.invocation import validate_source
    load_dotenv(ROOT / '.env')
    locks = []
    for path in (ROOT / 'runs/memory_v5_active_driver.lock', ROOT / 'runs/memory_transfer_probe.lock', ROOT / 'runs/task66_factors_gpu3.lock'):
        h = path.open('a'); fcntl.flock(h,fcntl.LOCK_EX | fcntl.LOCK_NB); locks.append(h)
    if (batch / 'launch.json').exists(): raise RuntimeError('Existing launch; inspect, never duplicate/retry')
    plan = read(batch / 'plan.json'); review = read(batch / 'review.json')
    if not review['passed'] or review['plan_sha256'] != sha(batch / 'plan.json'): raise RuntimeError('Missing actual review')
    if len(plan['trials']) != 12 or plan['max_transport_attempts_per_call'] != 1: raise ValueError('Unbounded plan')
    for path, expected in {**plan['artifacts'],**plan['runtime']}.items():
        if sha(path) != expected: raise ValueError('Frozen input/source changed')
    write(batch / 'launch.json', {'utc':utc(),'pid':os.getpid()})
    wait_for_idle(plan['gpu_id'],86400,confirmations=4)
    used = 0; progress = []
    extractor = SimpleNamespace(logger=logging.getLogger('probe-extract'))
    for trial in plan['trials']:
        for path, expected in plan['runtime'].items():
            if sha(path) != expected: raise ValueError('Frozen runtime changed during intervention')
        folder = batch / 'trials' / trial['name']; folder.mkdir(parents=True,exist_ok=False)
        messages = read(trial['prompt'])
        if sha(trial['prompt']) != trial['prompt_sha256']: raise ValueError('Prompt changed')
        reserve = sum(len(m['content'].encode()) for m in messages) + plan['max_output_tokens'] + 256
        if used + reserve > plan['observed_token_stop']: raise RuntimeError('Budget reservation exhausted')
        write(folder / 'request_started.json', {'utc':utc(),'trial':trial,'reserved_token_estimate':reserve,'attempt_limit':1})
        write(batch / 'phase.json', {'utc':utc(),'phase':'requesting','trial':trial['name'],'calls_started':len(progress)+1})
        try: response, call_id = asyncio.run(request(plan,messages,folder))
        except Exception as exc:
            write(folder / 'error.json', {'error_type':type(exc).__name__,'no_retry':True,'usage_unknown':True})
            raise RuntimeError('Request failed; unknown billing requires inspection, no automatic retry') from None
        write(folder / 'response.json', response.model_dump())
        usage = response.usage.model_dump() if response.usage else None
        if not usage or not isinstance(usage.get('total_tokens'),int): raise RuntimeError('Missing usage: stop before more calls')
        used += usage['total_tokens']
        reply = response.choices[0].message.content or ''; (folder / 'reply.txt').write_text(reply)
        with (batch / 'llm_request_events.jsonl').open('a') as f:
            f.write(json.dumps({'transport':{'call_id':call_id},'phase':'memory_transfer_probe_v1',
                'status':'completed','usage':usage,'response_id':response.id})+'\n')
        result = dict(trial, usage=usage, observed_total_tokens=used,
                      finish_reason=response.choices[0].finish_reason, status='no_candidate')
        code = VerificationWorker._extract_code_from_response(extractor,reply,prefer_kernel_function=True)
        if code:
            candidate = folder / 'candidate.py'; candidate.write_text(code)
            try: validate_source(code)
            except Exception as exc: result.update(status='invalid_source',error_type=type(exc).__name__)
            else:
                wait_for_idle(plan['gpu_id'],86400,confirmations=1)
                output = folder / 'measurement.json'
                cmd = [sys.executable,'-u','-m','scripts.measure_memory_pair','--problem',str(batch/'inputs/problem.py'),
                    '--parent',str(batch/'inputs/parent.py'),'--candidate',str(candidate),
                    '--condition-sha256',sha(batch/'inputs/parent.py'),'--seed',str(trial['evaluation_seed']),
                    '--evaluation-protocol','semantic-v3','--output',str(output),
                    '--compiler-resources-output',str(folder/'compiler_resources.json')]
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(plan['gpu_id']),KERNELAGENT_FAIR_COMPARISON='1')
                write(batch / 'phase.json', {'utc':utc(),'phase':'evaluating','trial':trial['name'],'observed_tokens':used})
                with (folder / 'measurement.log').open('w') as log:
                    child = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try: code_ = child.wait(timeout=plan['evaluation_timeout_s'])
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL); child.wait(); code_ = -9
                result.update(status='evaluated' if code_ == 0 else 'evaluation_failed',evaluation_exit_code=code_)
        write(folder / 'result.json', result); progress.append(result)
        write(batch / 'progress.json', {'completed':len(progress),'planned':12,'observed_tokens':used,'results':progress})
    write(batch / 'phase.json', {'utc':utc(),'phase':'completed_awaiting_analysis','trials':12,'observed_tokens':used,'full_release':False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--batch',type=Path,required=True); parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--conditional-lesson',action='store_true')
    parser.add_argument('--continue-output-budget',action='store_true')
    args = parser.parse_args(); batch = args.batch.resolve()
    if args.prepare: print(json.dumps(prepare_conditional(batch) if args.conditional_lesson else prepare(batch)))
    else:
        try:
            plan=read(batch/'plan.json')
            if plan.get('version')=='qualified-auto-action-v1':run_qualified_actions(batch,plan)
            elif plan.get('version')=='conditional-lesson-probe-v1':run_conditional(batch,plan,continue_output_budget=args.continue_output_budget)
            else:run(batch)
        except Exception as exc:
            write(batch / 'phase.json',{'utc':utc(),'phase':'requires_inspection','error_type':type(exc).__name__,'error':str(exc)})
            raise
