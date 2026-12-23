"""Bounded archived-state pool contrast through real selection/code/measurement."""
import argparse, asyncio, copy, fcntl, hashlib, json, logging, os, pathlib, statistics, subprocess, sys
from types import SimpleNamespace
from scripts.supervise_semantic_validation import read, write, utc
from scripts.memory_transfer_probe import request
from kernel_memory.store import MemoryStore
from kernel_memory.retrieval import retrieve_measured, build_experience_context
from kernel_memory.online_distillation import attach_hypotheses
from kernel_memory.local_feedback import feedback_for
from kernel_memory.semantic_selection import packet_for, prompt_for, select

ROOT=pathlib.Path(__file__).resolve().parents[1]
B=ROOT/'runs/pool_followthrough_fixed_states_20261103'
MARKER='__FIXED_CROSS_TASK_CONTEXT_SLOT__'
EXCEPTION='Exception: include exactly one MEMORY_DECISION_JSON comment inside the Python code as required by the current cross-task evidence block. This structured adoption report is required metadata.'

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def rows(p):return [json.loads(l) for l in pathlib.Path(p).read_text().splitlines() if l.strip()]


def prepare():
    if B.exists():raise RuntimeError('Existing batch: inspect, never overwrite')
    inputs={};trials=[];metadata=[]
    for repeat in (1,2,3):
        run=ROOT/f'runs/related_transfer_loop_structure_20261103/experiments/related_r{repeat:02d}_normal'
        qfile=next(run.glob('logs/059*/optimization/optimization_retrievals.jsonl'));q=rows(qfile)[1]
        original=read(pathlib.Path(q['_retrieval_stats']['semantic_selection']['artifact'])/'input.json')
        store=MemoryStore(run/'memory',read_only=True,namespace_id=original['memory_namespace_id'])
        afile=next(run.glob('logs/059*/optimization/optimization_attempts.jsonl'));first=rows(afile)[0]
        prior=first['attempts'][0];prior.update(round_num=first['round_num'],worker_id=first['worker_id'])
        target=copy.deepcopy(original['target']);target['local_adaptation_feedback']=feedback_for([prior],task_id=59,namespace_id=store.namespace_id)
        promptfile=next(run.glob('logs/059*/optimization/workers/w0/r2/artifacts/round001_opt_prompt.txt'))
        common=promptfile.read_text();old_context=q['prompt_context']
        if old_context:
            assert common.count(old_context)==1
            common=common.replace(old_context,'',1)
        common=common.replace(EXCEPTION,'')
        assert common.count('RECENT OPTIMIZATION ATTEMPTS:')==1 and MARKER not in common
        common=common.replace('RECENT OPTIMIZATION ATTEMPTS:',MARKER+'\n\nRECENT OPTIMIZATION ATTEMPTS:',1)
        folder=B/'inputs'/f'r{repeat:02d}';folder.mkdir(parents=True,exist_ok=False)
        (folder/'common_prompt.txt').write_text(common)
        # Parent is the actual incumbent given to the second optimization proposal.
        (folder/'parent.py').write_text(target['candidate_source'])
        problem=pathlib.Path(target['task_features']['source_path']);assert sha(problem)==target['task_features']['source_sha256']
        (folder/'problem.py').write_bytes(problem.read_bytes())
        write(folder/'prior_attempt.json',prior)
        cfg=read(run/'config.json')
        write(folder/'render_config.json',{'memory_version':q['memory_version'],'compatibility':target['compatibility'],'prompt_budget_chars':cfg['memory_prompt_budget_chars'],'namespace_id':store.namespace_id})
        for mode,policy in (('legacy','score-prefix-v1'),('contrast','final-and-change-v1')):
            items,stats=retrieve_measured(store,compatibility=target['compatibility'],task_features=q['query_task_features'],bottleneck_category=q['query']['bottleneck_category'],current_task_id=59,max_items=8,include_failures=True,phase='optimization',performance_state=q['query']['performance_state'],semantic_pool=True,semantic_pool_protocol=policy)
            attach_hypotheses(store,items,59)
            packet=packet_for(items,target,namespace_id=store.namespace_id,task_id=59,protocol='semantic-applicability-v4')
            assert packet['candidates'] and len(prompt_for(packet))<=120000
            assert all(all(t<59 for t in c['source_task_ids']) for c in packet['candidates'])
            write(folder/(mode+'_packet.json'),packet);write(folder/(mode+'_items.json'),items)
            metadata.append({'repeat':repeat,'mode':mode,'pool_protocol':policy,'prompt_chars':len(prompt_for(packet)),'candidate_ids':[c['source_id'] for c in packet['candidates']]})
        order=('legacy','contrast') if repeat!=2 else ('contrast','legacy')
        for mode in order:trials.append({'name':f'r{repeat:02d}_{mode}','repeat':repeat,'mode':mode,'inputs':str(folder),'evaluation_seed':120042+repeat*1000})
        for path in (qfile,afile,promptfile,problem,run/'config.json'):
            inputs[str(path)]=sha(path)
        for path in (run/'memory').rglob('*'):
            if path.is_file() and path.suffix in ('.json','.jsonl','.txt'):inputs[str(path)]=sha(path)
    prereg='''Six archived state/arm cells,3 original normal trajectories, second task59 optimization proposal state after exactly one observed attempt. All3 included, no favorable replacement. Legacy vs final-and-change candidate pool; common semantic-v4 local feedback, target code/metrics/history, model, generation prompt/template/settings and evaluation seed. Candidate pool composition and its provenance guidance are the intended policy treatment; Fact-ID catalogs are rebuilt. No API seed/paired-randomness claim.
Actual selector then one optimizer proposal and semantic/performance measurement per cell; maximum12 logical/HTTP requests,1 HTTP attempt/request/no retries. Selector16384 output tokens/180s (production selection cap); code65536 output tokens/600s (production optimization cap), reasoning low.1500000 observed token boundary cap with conservative per-call input-byte reservation; failed calls can have unknown billed usage. First transport error or missing usage stops entire probe; no automatic resume/replacements. Invalid selector gives empty context and planned generation still occurs, recording the failed selection; invalid/missing adoption, truncated generation, semantic failure and regressions retained, no metadata/refinement retry. GPU3,900s evaluation timeout, explicit-state-v1/semantic-v3 five checks,3 alternating timing samples.
Primary exploratory comparison: within-parent normalized incumbent-preserving proposal benefit max(1,parent/candidate) for contrast versus legacy, by each of3 fixed states; every pair>1.02 plus no correctness/availability loss is a conservative screen, not significance or full release. Also report raw code latencies, correctness, actual selected/delivered source IDs, valid reports, source-final adoption/code changes and all missing/failed outcomes. Source final exposure is not adoption/causality. No independent online learning, heldout evidence or400-task release; historical states/history can already inherit memory. Only development mechanistic follow-through. Diagnostic source utility timings are never shown to either model arm or imported into memory.
'''
    (B/'PREREG.txt').write_text(prereg)
    inputs.update({str(p):sha(p) for p in (B/'inputs').rglob('*') if p.is_file()})
    runtime={str(p):sha(p) for folder in ('kernel_memory','kernelbench_runner','triton_kernel_agent','kernel_perf_agent','utils') for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.j2','.jinja','.txt') and '__pycache__' not in p.parts}
    for p in (pathlib.Path(__file__).resolve(),ROOT/'scripts/memory_transfer_probe.py',ROOT/'scripts/measure_memory_pair.py',ROOT/'scripts/wait_for_idle_gpu.py',ROOT/'scripts/supervise_semantic_validation.py'):runtime[str(p)]=sha(p)
    plan={'trials':trials,'inputs':inputs,'runtime':runtime,'model':cfg['model'],'endpoint':cfg['api_base_url'],'api_key_env':cfg['api_key_env'],'selector_output_tokens':16384,'selector_timeout_s':180,'code_output_tokens':65536,'code_timeout_s':600,'max_calls':12,'observed_token_stop':1500000,'evaluation_timeout_s':900,'prereg_sha256':sha(B/'PREREG.txt'),'cells':metadata}
    write(B/'plan.json',plan);write(B/'launch_review.json',{'passed':True,'plan_sha256':sha(B/'plan.json'),'utc':utc(),'common_target_and_state_within_pair':True,'all3_trajectories':True,'no_external_diagnostic_timings_in_prompts':True})
    print(json.dumps({'prepared':str(B),'max_calls':12,'cells':metadata},indent=2))


def run():
    from dotenv import load_dotenv
    from triton_kernel_agent.worker import VerificationWorker
    from kernelbench_runner.invocation import validate_source
    from kernelbench_runner.fairness import PRECISION_INSTRUCTION
    from kernel_memory.adoption import report
    from scripts.wait_for_idle_gpu import wait_for_idle
    load_dotenv(ROOT/'.env');locks=[]
    for p in (ROOT/'runs/memory_v5_active_driver.lock',ROOT/'runs/pool_followthrough_probe.lock'):
        h=p.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
    if (B/'launch.json').exists():raise RuntimeError('Existing launch: inspect; never duplicate')
    plan=read(B/'plan.json');review=read(B/'launch_review.json')
    assert review['passed'] and review['plan_sha256']==sha(B/'plan.json') and len(plan['trials'])==6 and plan['max_calls']==12
    assert plan['prereg_sha256']==sha(B/'PREREG.txt')
    def check():
        for p,v in {**plan['inputs'],**plan['runtime']}.items():
            if sha(p)!=v:raise RuntimeError('Frozen input/runtime changed')
    check();write(B/'launch.json',{'utc':utc(),'pid':os.getpid()});used=0;calls=0;progress=[]
    def call(messages,folder,kind):
        nonlocal used,calls
        check();folder.mkdir(parents=True,exist_ok=False)
        output=plan['selector_output_tokens' if kind=='selection' else 'code_output_tokens']
        reserve=sum(len(m['content'].encode()) for m in messages)+output+256
        if used+reserve>plan['observed_token_stop'] or calls>=plan['max_calls']:raise RuntimeError('Budget hold')
        calls+=1;write(folder/'request_started.json',{'utc':utc(),'kind':kind,'ordinal':calls,'reserved_bytes_plus_output':reserve,'max_http_attempts':1});write(folder/'messages.json',messages)
        params=dict(plan,max_output_tokens=output,request_timeout_s=plan['selector_timeout_s' if kind=='selection' else 'code_timeout_s'])
        response,call_id=asyncio.run(request(params,messages,folder));write(folder/'response.json',response.model_dump())
        usage=response.usage.model_dump() if response.usage else None
        if not usage or not isinstance(usage.get('total_tokens'),int):raise RuntimeError('Missing usage')
        used+=usage['total_tokens'];content=response.choices[0].message.content or '';(folder/'reply.txt').write_text(content)
        meta={'usage':usage,'call_id':call_id,'finish_reason':response.choices[0].finish_reason,'observed_tokens':used,'kind':kind};write(folder/'terminal.json',meta)
        return content,meta
    try:
        for t in plan['trials']:
            check();out=B/'cells'/t['name'];out.mkdir(parents=True,exist_ok=False);src=pathlib.Path(t['inputs']);packet=read(src/(t['mode']+'_packet.json'));render=read(src/'render_config.json')
            write(B/'phase.json',{'phase':'selecting','cell':t['name'],'utc':utc(),'calls_started':calls,'observed_tokens':used,'full_release':False})
            chosen,decision=select(packet,lambda prompt:call([{'role':'user','content':prompt}],out/'selection_request','selection'),out/'selection',max_items=3)
            if decision['status']=='call_failed':raise RuntimeError('Selection transport hold')
            by_id={i['source_id']:i for i in read(src/(t['mode']+'_items.json'))};items=[by_id[sid] for sid in chosen];proposals={d['source_id']:d for d in decision['decisions']}
            for i in items:i['semantic_adaptation_proposal']=proposals[i['source_id']]
            context=build_experience_context(items,memory_version=render['memory_version'],frozen=False,compatibility=render['compatibility'],budget_chars=render['prompt_budget_chars'])
            delivered=[i for i in items if f"[source_id={i['source_id']}]" in context]
            (out/'context.txt').write_text(context)
            common=(src/'common_prompt.txt').read_text();assert common.count(MARKER)==1
            prompt=common.replace(MARKER,context)
            if context:prompt=prompt+'\n'+EXCEPTION+'\n'
            assert len(prompt)<=120000
            write(B/'phase.json',{'phase':'generating','cell':t['name'],'utc':utc(),'calls_started':calls,'observed_tokens':used,'full_release':False})
            reply,meta=call([{'role':'system','content':PRECISION_INSTRUCTION},{'role':'user','content':prompt}],out/'code_request','code')
            code=VerificationWorker._extract_code_from_response(SimpleNamespace(logger=logging.getLogger('extract')),reply,prefer_kernel_function=True)
            delivery={'retrieval_id':t['name'],'task_id':59,'memory_namespace_id':render['namespace_id'],'query':{'phase':'optimization'},'retrieved':delivered,'prompt_sha256':hashlib.sha256(context.encode()).hexdigest()}
            result={**t,'selector_status':decision['status'],'selected_ids':chosen,'delivered_ids':[i['source_id'] for i in delivered],'observed_tokens':used,'adoption':report(reply,delivery,assembled_prompt=prompt,parent_source=(src/'parent.py').read_text(),candidate_available=bool(code)),'status':'no_candidate','code_finish_reason':meta['finish_reason']}
            if code:
                (out/'candidate.py').write_text(code)
                try:validate_source(code)
                except Exception as e:result.update(status='invalid_source',error_type=type(e).__name__)
                else:
                    wait_for_idle(3,86400,confirmations=1)
                    write(B/'phase.json',{'phase':'evaluating','cell':t['name'],'utc':utc(),'observed_tokens':used,'full_release':False})
                    cmd=[sys.executable,'-m','scripts.measure_memory_pair','--problem',str(src/'problem.py'),'--parent',str(src/'parent.py'),'--candidate',str(out/'candidate.py'),'--condition-sha256',sha(src/'problem.py'),'--seed',str(t['evaluation_seed']),'--evaluation-protocol','semantic-v3','--compiler-resources-output',str(out/'resources.json'),'--output',str(out/'measurement.json')]
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',KERNELAGENT_EVALUATION_PROTOCOL='semantic-v3',KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1',KERNELAGENT_PRECISION_POLICY='fp32_ieee_v2')
                    with (out/'measurement.log').open('w') as log:
                        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);write(out/'measurement_launch.json',{'pid':proc.pid,'utc':utc(),'command':cmd})
                        try:rc=proc.wait(timeout=plan['evaluation_timeout_s'])
                        except subprocess.TimeoutExpired:raise RuntimeError('Measurement child may still be live; inspect before any continuation')
                    if not (out/'measurement.json').exists():raise RuntimeError('Missing measurement')
                    m=read(out/'measurement.json');passed=m.get('semantic_passed') is True
                    if rc!=(0 if passed else 1):raise RuntimeError('Inconsistent measurement status')
                    result.update(status='evaluated' if passed else 'semantic_failed',evaluation_exit_code=rc)
                    if passed:result['parent_over_candidate']=statistics.median(m['parent_samples_ms'])/statistics.median(m['candidate_samples_ms'])
            write(out/'result.json',result);progress.append(result);write(B/'progress.json',{'completed':len(progress),'calls_started':calls,'observed_tokens':used,'results':progress})
            print(json.dumps({'cell':t['name'],'status':result['status'],'selector':result['selector_status'],'ratio':result.get('parent_over_candidate'),'observed_tokens':used}),flush=True)
        write(B/'phase.json',{'phase':'completed_awaiting_actual_review','utc':utc(),'completed_cells':len(progress),'calls_started':calls,'observed_tokens':used,'full_release':False})
    except Exception as e:
        write(B/'phase.json',{'phase':'requires_inspection','utc':utc(),'error_type':type(e).__name__,'completed_cells':len(progress),'calls_started':calls,'observed_tokens':used,'retry':False,'full_release':False});raise

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=('prepare','run'));args=a.parse_args();prepare() if args.action=='prepare' else run()
