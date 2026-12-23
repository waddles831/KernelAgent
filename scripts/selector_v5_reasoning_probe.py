"""Two preselected archived failure states; selector behavior only, no resampling."""
import argparse,asyncio,fcntl,hashlib,json,os
from pathlib import Path
from scripts.memory_transfer_probe import request
from scripts.supervise_semantic_validation import read,write,utc
from kernel_memory.semantic_selection import prompt_for,validate

ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'runs/selector_v5_reasoning_20261103'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    if B.exists():raise RuntimeError('Existing batch; inspect, never overwrite')
    inputs={};trials=[]
    for rep in (2,3):
        source=ROOT/f'runs/semantic_v5_source_replay_20261103/r{rep:02d}_contrast/packet.json'
        packet=read(source);assert packet['version']=='semantic-applicability-v5'
        assert packet['candidates'][0]['source_task_ids']==[54] and packet['candidates'][0]['source_implementation']['status']=='complete'
        prompt=prompt_for(packet);assert len(prompt)<=120000
        folder=B/'inputs'/f'r{rep:02d}';folder.mkdir(parents=True,exist_ok=False)
        write(folder/'packet.json',packet);(folder/'prompt.txt').write_text(prompt)
        inputs[str(source)]=sha(source)
        trials.append({'name':f'r{rep:02d}','input_dir':str(folder),'reason_for_selection':'Prior archived response-scope/axis failure; not selected by new outcomes.'})
    prereg='''Exactly2 selector requests, archived r02/r03 contrast task59 states from the completed follow-through. Chosen for observed response-scope/axis mistakes, not a holdout or unbiased policy test. Same already-prepared v5 packet/prompt with complete source54 code; no hints from target-utility diagnostics or scoring rubric added to prompt. DeepSeek low reasoning,16384 output tokens/180s;1 HTTP request each/no retry,300000 observed-token boundary cap plus input-byte reservation. Transport error or missing usage stops; invalid/truncated replies retained with no replacements. No provider seed, repeated estimate or paired-randomness claim. No kernel generation, GPU, memory writes/imports/promotions or full release.
Primary structural observation: exactly one disposition for each required C000.. retained handle; frozen strict validator must accept, no salvage of extra/missing replies.
Separate manual semantic observation for r02 source54 final C000: source BLOCK_M128 indexes flattened spatial M_TOTAL through offs_m, while BLOCK_N64 indexes output channels through offs_n. Misclassifying M as channels fails. Correct source-expression-grounded reasoning supports local repair only; unmentioned roles are unassessable, explicit unknown is safe abstention but not proved axis understanding. Adapt/reject may both be legitimate; no required favorable selection or speedup. r03 scope completeness and any concrete axis assertions reviewed similarly against actual source.
Report both raw replies/costs/errors, no significance claim. Historical v4 invalids remain invalid; this probe cannot prove general reasoning, generator compliance, performance gain, online learning or cross-task self-evolution.
'''
    (B/'PREREG.txt').write_text(prereg)
    inputs.update({str(p):sha(p) for p in (B/'inputs').rglob('*') if p.is_file()})
    cfg=read(ROOT/'runs/related_transfer_loop_structure_20261103/configs/related_r02_normal.json')
    runtime={str(p):sha(p) for folder in ('kernel_memory','utils') for p in (ROOT/folder).rglob('*.py')}
    for p in (Path(__file__).resolve(),ROOT/'scripts/memory_transfer_probe.py',ROOT/'scripts/supervise_semantic_validation.py'):runtime[str(p)]=sha(p)
    plan={'trials':trials,'inputs':inputs,'runtime':runtime,'model':cfg['model'],'endpoint':cfg['api_base_url'],'api_key_env':cfg['api_key_env'],'max_output_tokens':16384,'request_timeout_s':180,'max_calls':2,'observed_token_stop':300000,'prereg_sha256':sha(B/'PREREG.txt')}
    write(B/'plan.json',plan);write(B/'launch_review.json',{'passed':True,'plan_sha256':sha(B/'plan.json'),'utc':utc(),'exact_two_slots':True,'rubric_not_in_model_prompt':True})
    print(json.dumps({'prepared':str(B),'max_calls':2,'max_output_tokens':16384,'observed_token_cap':300000}))


def run():
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env');locks=[]
    for p in (ROOT/'runs/memory_v5_active_driver.lock',ROOT/'runs/selector_v5_reasoning.lock'):
        h=p.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
    if (B/'launch.json').exists():raise RuntimeError('Existing launch; no duplicate/retry')
    plan=read(B/'plan.json');review=read(B/'launch_review.json')
    assert review['passed'] and review['plan_sha256']==sha(B/'plan.json') and len(plan['trials'])==plan['max_calls']==2
    assert sha(B/'PREREG.txt')==plan['prereg_sha256']
    def check():
        for p,v in {**plan['inputs'],**plan['runtime']}.items():
            if sha(p)!=v:raise RuntimeError('Frozen input/runtime changed')
    check();write(B/'launch.json',{'pid':os.getpid(),'utc':utc()});used=0;results=[]
    try:
        for t in plan['trials']:
            check();folder=B/'trials'/t['name'];folder.mkdir(parents=True,exist_ok=False)
            source=Path(t['input_dir']);packet=read(source/'packet.json');prompt=(source/'prompt.txt').read_text();assert prompt==prompt_for(packet)
            reserve=len(prompt.encode())+plan['max_output_tokens']+256
            if used+reserve>plan['observed_token_stop']:raise RuntimeError('Budget reservation hold')
            write(folder/'request_started.json',{'utc':utc(),'max_http_requests':1,'reservation_bytes_plus_output':reserve})
            write(B/'phase.json',{'phase':'requesting','trial':t['name'],'utc':utc(),'full_release':False})
            response,call_id=asyncio.run(request(plan,[{'role':'user','content':prompt}],folder));write(folder/'response.json',response.model_dump())
            usage=response.usage.model_dump() if response.usage else None
            if not usage or not isinstance(usage.get('total_tokens'),int):raise RuntimeError('Missing usage; stop')
            used+=usage['total_tokens'];reply=response.choices[0].message.content or '';(folder/'reply.txt').write_text(reply)
            r={**t,'usage':usage,'call_id':call_id,'finish_reason':response.choices[0].finish_reason,'observed_tokens':used}
            try:r.update(status='valid',decisions=validate(reply,packet))
            except (ValueError,TypeError,AttributeError) as e:r.update(status='invalid',validation_error=str(e))
            write(folder/'result.json',r);results.append(r);write(B/'results.json',results)
            print(json.dumps({'trial':t['name'],'status':r['status'],'observed_tokens':used}),flush=True)
        write(B/'phase.json',{'phase':'completed_awaiting_manual_review','utc':utc(),'completed_calls':len(results),'observed_tokens':used,'full_release':False})
    except Exception as e:
        write(B/'phase.json',{'phase':'requires_inspection','utc':utc(),'error_type':type(e).__name__,'completed_calls':len(results),'observed_tokens':used,'failed_slot_usage_unknown':True,'retry':False,'full_release':False});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run'));a=p.parse_args();prepare() if a.action=='prepare' else run()
