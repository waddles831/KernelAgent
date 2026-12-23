"""Four-call fixed-state source delivery contrast, two related task families."""
import argparse,asyncio,copy,fcntl,hashlib,json,logging,os,statistics,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
from kernel_memory.distillation import digest
from kernel_memory.store import MemoryStore
from kernel_memory.retrieval import retrieve_measured,build_experience_context
from kernel_memory.source_implementation import attach_final_sources
from kernel_memory.source_context import render
from kernel_memory.online_distillation import attach_hypotheses
from kernel_memory.semantic_selection import packet_for,validate
from scripts.memory_transfer_probe import request
from scripts.supervise_semantic_validation import read,write,utc

ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'runs/complete_source_followthrough_20261103'
ORIGIN=ROOT/'runs/source_slot_fresh_online_20261103/experiments/source_slot_online_r01'
MARKER='__FIXED_COMPLETE_SOURCE_CONTEXT_SLOT__'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if B.exists():raise RuntimeError('Existing batch; do not overwrite')
    cfg=read(ORIGIN/'config.json');store=MemoryStore(cfg['memory_dir'],read_only=True,namespace_id=cfg['memory_namespace_id'])
    trials=[];identities={};states=[]
    for task in (16,59):
        candidates=[]
        for q in store.read_retrievals():
            meta=q.get('_retrieval_stats',{}).get('semantic_selection') or {}
            if q['task_id']!=task or q['query']['phase']!='optimization' or not meta:continue
            path=Path(meta['artifact']);packet=read(path/'input.json')
            if len(packet['target']['local_adaptation_feedback']['records'])==1:
                candidates.append((q,path,packet))
        assert len(candidates)==1
        q,path,saved=candidates[0]
        decisions=validate((path/'response.txt').read_text(),saved)
        assert decisions==read(path/'result.json')['decisions']
        target=q['query']
        items,_=retrieve_measured(store,compatibility=q['compatibility'],task_features=q['query_task_features'],
            bottleneck_category=target['bottleneck_category'],current_task_id=task,max_items=8,
            include_failures=cfg['memory_include_failures'],allow_foreign_compat=cfg['memory_allow_foreign_compat'],
            phase='optimization',performance_state=target['performance_state'],retrieval_policy='normal',
            retrieval_seed=cfg['memory_retrieval_seed'],query_nonce=f"optimization:{q['round_num']}:{q['worker_id']}",
            semantic_pool=True,semantic_pool_protocol=cfg['memory_semantic_pool_protocol'])
        attach_hypotheses(store,items,task);items=attach_final_sources(store,items,task)
        assert packet_for(items,saved['target'],namespace_id=store.namespace_id,task_id=task,protocol=saved['version'])==saved
        by_id={i['source_id']:i for i in items};proposals={r['source_id']:r for r in decisions}
        selected=[by_id[sid] for sid in q['_retrieval_stats']['semantic_selection']['selected_ids']]
        for item in selected:item['semantic_adaptation_proposal']=proposals[item['source_id']]
        partial=build_experience_context(copy.deepcopy(selected),memory_version=q['memory_version'],frozen=False,
            compatibility=q['compatibility'],budget_chars=cfg['memory_prompt_budget_chars'])
        assert partial==q['prompt_context']
        complete,delivery=render(selected,cfg['memory_prompt_budget_chars'])
        related=[i for i in selected if i.get('source_task_ids')==[{16:1,59:54}[task]] and i.get('kind')=='task_result']
        assert len(related)==1 and related[0]['source_implementation']['status']=='complete'
        source=related[0]['source_implementation']['source']
        assert source in complete and source not in partial
        prompt=next(ORIGIN.glob(f'logs/{task:03d}*/optimization/workers/w0/r2/artifacts/*opt_prompt.txt'))
        common=prompt.read_text();assert common.count(partial)==1 and MARKER not in common
        common=common.replace(partial,MARKER,1)
        folder=B/'inputs'/str(task);folder.mkdir(parents=True,exist_ok=False)
        (folder/'common_prompt.txt').write_text(common)
        (folder/'parent.py').write_text(saved['target']['candidate_source'])
        problem=Path(saved['target']['task_features']['source_path']);assert sha(problem)==saved['target']['task_features']['source_sha256']
        (folder/'problem.py').write_bytes(problem.read_bytes());write(folder/'selected_items.json',selected)
        write(folder/'selector_input.json',saved);write(folder/'selector_result.json',read(path/'result.json'))
        (folder/'selector_reply.txt').write_text((path/'response.txt').read_text())
        for mode,context in [('partial',partial),('complete',complete)]:
            delivered=[i for i in selected if f"[source_id={i['source_id']}]" in context] if mode=='partial' else [i for i in selected if i['source_id'] in delivery['included_source_ids']]
            (folder/(mode+'_context.txt')).write_text(context)
            write(folder/(mode+'_delivered.json'),delivered)
            if mode=='complete':write(folder/'complete_delivery.json',delivery)
            text=common.replace(MARKER,context)
            assert len(text)<=120000
            from kernelbench_runner.fairness import PRECISION_INSTRUCTION
            write(folder/(mode+'_messages.json'),[{'role':'system','content':PRECISION_INSTRUCTION},{'role':'user','content':text}])
        states.append({'task_id':task,'source_task_id':{16:1,59:54}[task],
            'state':'first ordinary model optimization after one rejected executable source',
            'parent_sha256':sha(folder/'parent.py'),'partial_context_chars':len(partial),'complete_context_chars':len(complete),
            'selected_source_ids':[i['source_id'] for i in selected],'complete_delivery':delivery,
            'original_direct_source_outcome':saved['target']['local_adaptation_feedback']['records'][0]['source_execution']['outcome']})
        for mode in (('partial','complete') if task==16 else ('complete','partial')):
            trials.append({'name':f't{task}_{mode}','task_id':task,'mode':mode,'inputs':str(folder),'evaluation_seed':150042+task})
        for p in [prompt,problem,path/'input.json',path/'response.txt',path/'result.json']:
            identities[str(p)]=sha(p)
    prereg='''Two related family states fixed by task semantics: source1→target16 (A@B versus A.T@B) and source54→target59 (Conv3d). Both are the first ordinary model optimization state after one rejected unchanged own-source candidate in the completed fresh seed140042 trajectory. No replacement based on performance. Preserve known source semantic failure and runtime regression, common parent/history/profile and all invalid/failed outcomes. These are exposed developmental states, not independent model repeats or heldout tasks.
Each state partial versus complete-selected-v1 generator context, same saved validated semantic-v5 reply/selection and same common prompt. Exactly4 new generator logical/HTTP requests;0 new selector calls;1 attempt/request, no transport/metadata/refinement retry. Two modes share16000-character memory cap and120000 total prompt cap. Whole-item/hypothesis omissions are part of the budget-allocation treatment, not a pure addition of code. Reverse mode order across tasks, no API seed or common random numbers claim. No source slot or extra optimizer rounds run in this diagnostic. Existing archived memory read-only; no writes/promotions/import into fresh online memory.
Code output65536 tokens/600s, reasoning low,600000 observed-token boundary cap with input-byte+max-output conservative reservation. Stop whole batch on transport error, missing usage or measurement infrastructure exception; preserve unknown billing and live child state, no automatic resume. GPU3,semantic-v3 five checks,explicit-state-v1,IEEE,900s measurement timeout,3 alternating parent/candidate timings, actual resource artifacts. No repeated timing sessions to seek benefit. Missing/truncated source/adoption/semantic failures remain outcomes, no replacement.
Primary development screen: both task pairs have complete valid candidates/correctness and incumbent-preserving gain ratio complete/partial>1.02 in each family, with no adoption-report availability loss. Also report raw timings,retained-parent results,source IDs/code fidelity,actual plans/config changes,metadata/budget omissions and call costs.2% is an operational screen, not statistical proof. A pass only motivates preregistered independent multi-target online/heldout studies; it cannot release full400 or prove self-evolution. A fail triggers diagnosis, not more draws. Parent code/history may already inherit memory. Independent causal contributions of source content versus budget allocation are not identified by this screen.
'''
    (B/'PREREG.txt').write_text(prereg)
    identities.update({str(p):sha(p) for p in (B/'inputs').rglob('*') if p.is_file()})
    identities[str(ORIGIN/'config.json')]=sha(ORIGIN/'config.json')
    for p in (ORIGIN/'memory').rglob('*'):
        if p.is_file() and p.suffix in ('.json','.jsonl','.txt'):identities[str(p)]=sha(p)
    runtime={str(p):sha(p) for folder in ('scripts','kernel_memory','kernelbench_runner','triton_kernel_agent','kernel_perf_agent','utils') for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.j2','.jinja','.txt') and '__pycache__' not in p.parts}
    write(B/'plan.json',{'version':'complete-source-followthrough-v1','trials':trials,'states':states,'inputs':identities,
        'runtime':runtime,'model':cfg['model'],'endpoint':cfg['api_base_url'],'api_key_env':cfg['api_key_env'],
        'max_calls':4,'max_output_tokens':65536,'request_timeout_s':600,'observed_token_stop':600000,
        'evaluation_timeout_s':900,'gpu_id':3,'prereg_sha256':sha(B/'PREREG.txt')})
    write(B/'launch_review.json',{'passed':True,'plan_sha256':sha(B/'plan.json'),'utc':utc(),
        'two_related_families':True,'same_selector_reply_and_common_prompt':True,'full_release':False})
    print(json.dumps({'prepared':str(B),'max_calls':4,'states':states},indent=2))


def run():
    from dotenv import load_dotenv
    from triton_kernel_agent.worker import VerificationWorker
    from kernelbench_runner.invocation import validate_source
    from kernel_memory.adoption import report
    from scripts.wait_for_idle_gpu import wait_for_idle
    load_dotenv(ROOT/'.env');locks=[]
    for path in (ROOT/'runs/memory_v5_active_driver.lock',B/'driver.lock'):
        h=path.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
    if (B/'launch.json').exists():raise RuntimeError('Existing launch; never duplicate or auto-resume')
    plan=read(B/'plan.json');review=read(B/'launch_review.json')
    assert review['passed'] and review['plan_sha256']==sha(B/'plan.json')
    assert len(plan['trials'])==plan['max_calls']==4 and plan['prereg_sha256']==sha(B/'PREREG.txt')
    def check():
        for p,h in {**plan['inputs'],**plan['runtime']}.items():
            if sha(p)!=h:raise RuntimeError('Frozen input/runtime changed')
    check();write(B/'launch.json',{'driver_pid':os.getpid(),'utc':utc(),'full_release':False})
    used=0;started=0;progress=[]
    try:
        for trial in plan['trials']:
            check();folder=B/'cells'/trial['name'];folder.mkdir(parents=True,exist_ok=False)
            src=Path(trial['inputs']);messages=read(src/(trial['mode']+'_messages.json'))
            reserve=sum(len(m['content'].encode()) for m in messages)+plan['max_output_tokens']+256
            if used+reserve>plan['observed_token_stop'] or started>=plan['max_calls']:raise RuntimeError('Budget hold')
            started+=1;write(folder/'request_started.json',{'utc':utc(),'ordinal':started,'max_attempts':1,'reserved_input_bytes_plus_output':reserve})
            write(B/'phase.json',{'phase':'generating','cell':trial['name'],'calls_started':started,'observed_tokens':used,'full_release':False,'utc':utc()})
            try:response,call_id=asyncio.run(request(plan,messages,folder))
            except Exception as exc:
                write(folder/'transport_error.json',{'error_type':type(exc).__name__,'usage_unknown':True,'retry':False});raise RuntimeError('Transport hold; no automatic recovery') from None
            write(folder/'response.json',response.model_dump());usage=response.usage.model_dump() if response.usage else None
            if not usage or not isinstance(usage.get('total_tokens'),int):raise RuntimeError('Missing usage')
            used+=usage['total_tokens'];reply=response.choices[0].message.content or '';(folder/'reply.txt').write_text(reply)
            write(folder/'terminal.json',{'call_id':call_id,'usage':usage,'finish_reason':response.choices[0].finish_reason,'observed_tokens':used})
            code=VerificationWorker._extract_code_from_response(SimpleNamespace(logger=logging.getLogger('extract')),reply,prefer_kernel_function=True)
            context=(src/(trial['mode']+'_context.txt')).read_text();delivered=read(src/(trial['mode']+'_delivered.json'))
            envelope={'retrieval_id':trial['name'],'task_id':trial['task_id'],'memory_namespace_id':read(ORIGIN/'config.json')['memory_namespace_id'],
                'query':{'phase':'optimization'},'retrieved':delivered,'prompt_sha256':hashlib.sha256(context.encode()).hexdigest()}
            result={**trial,'status':'no_candidate','code_finish_reason':response.choices[0].finish_reason,
                'delivered_ids':[i['source_id'] for i in delivered],'usage':usage,'observed_tokens':used,
                'adoption':report(reply,envelope,assembled_prompt=messages[1]['content'],parent_source=(src/'parent.py').read_text(),candidate_available=bool(code))}
            if code:
                (folder/'candidate.py').write_text(code)
                try:validate_source(code)
                except Exception as exc:result.update(status='invalid_source',error_type=type(exc).__name__)
                else:
                    wait_for_idle(3,86400,confirmations=1)
                    write(B/'phase.json',{'phase':'evaluating','cell':trial['name'],'calls_started':started,'observed_tokens':used,'full_release':False,'utc':utc()})
                    cmd=[sys.executable,'-m','scripts.measure_memory_pair','--problem',str(src/'problem.py'),'--parent',str(src/'parent.py'),
                         '--candidate',str(folder/'candidate.py'),'--condition-sha256',sha(src/'problem.py'),'--seed',str(trial['evaluation_seed']),
                         '--evaluation-protocol','semantic-v3','--compiler-resources-output',str(folder/'resources.json'),'--output',str(folder/'measurement.json')]
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',KERNELAGENT_EVALUATION_PROTOCOL='semantic-v3',KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1',KERNELAGENT_PRECISION_POLICY='fp32_ieee_v2')
                    with (folder/'measurement.log').open('w') as log:
                        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);write(folder/'measurement_launch.json',{'pid':child.pid,'utc':utc(),'command':cmd})
                        try:rc=child.wait(timeout=plan['evaluation_timeout_s'])
                        except subprocess.TimeoutExpired:raise RuntimeError('Measurement may still be live; inspect original child before continuing')
                    measurement=read(folder/'measurement.json');passed=measurement.get('semantic_passed') is True
                    if rc!=(0 if passed else 1):raise RuntimeError('Measurement exit status mismatch')
                    result.update(status='evaluated' if passed else 'semantic_failed',evaluation_exit_code=rc)
                    if passed:result['parent_over_candidate']=statistics.median(measurement['parent_samples_ms'])/statistics.median(measurement['candidate_samples_ms'])
            write(folder/'result.json',result);progress.append(result)
            write(B/'progress.json',{'completed':len(progress),'calls_started':started,'observed_tokens':used,'results':progress})
            print(json.dumps({'cell':trial['name'],'status':result['status'],'ratio':result.get('parent_over_candidate'),'observed_tokens':used}),flush=True)
        write(B/'phase.json',{'phase':'completed_awaiting_actual_review','completed_cells':len(progress),'calls_started':started,'observed_tokens':used,'full_release':False,'utc':utc()})
    except Exception as exc:
        write(B/'phase.json',{'phase':'requires_inspection','error_type':type(exc).__name__,'error':str(exc),'completed_cells':len(progress),'calls_started':started,'observed_tokens':used,'automatic_restart':False,'full_release':False,'utc':utc()});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run'));a=p.parse_args();prepare() if a.action=='prepare' else run()
