"""Four fixed-state selector calls; diagnostic only, no kernel/memory promotion."""
import argparse
import asyncio
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path

from scripts.memory_transfer_probe import request
from scripts.supervise_semantic_validation import read, write, utc
from kernel_memory.semantic_selection import packet_for, prompt_for, validate

ROOT=Path(__file__).resolve().parents[1]
BATCH=ROOT/'runs/selector_feedback_fixed_state_20261103'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(max_output_tokens=32768):
    if BATCH.exists():raise RuntimeError('Existing batch: inspect, never overwrite')
    source=ROOT/'runs/related_transfer_loop_structure_20261103/analysis/review/local_feedback_replay/input.json'
    original=read(source); target=copy.deepcopy(original['target'])
    assert len(target['local_adaptation_feedback']['records'])==1
    assert target['local_adaptation_feedback']['records'][0]['after_ms']==646.392822265625
    cfg=read(ROOT/'runs/related_transfer_loop_structure_20261103/configs/related_r02_normal.json')
    packets={}
    for mode in ('off','on'):
        t=copy.deepcopy(target)
        if mode=='off':t.pop('local_adaptation_feedback')
        items=[dict(c,memory_namespace_id=original['memory_namespace_id']) for c in original['candidates']]
        p=packet_for(items,t,namespace_id=original['memory_namespace_id'],task_id=59,protocol='semantic-applicability-v4')
        assert p['candidates']==original['candidates'] and not p['omitted_source_ids']
        assert len(prompt_for(p))<=120000
        packets[mode]=p
    # Sole semantic target difference is feedback; Fact-ID catalogs are rebuilt.
    x=copy.deepcopy(packets['on']['target']);x.pop('local_adaptation_feedback')
    assert x==packets['off']['target']
    trials=[]
    for repeat,order in ((1,('off','on')),(2,('on','off'))):
        for mode in order:trials.append({'name':f'r{repeat:02d}_{mode}','repeat':repeat,'mode':mode})
    for mode,p in packets.items():
        folder=BATCH/'inputs'/mode
        folder.mkdir(parents=True,exist_ok=False)
        write(folder/'packet.json',p);(folder/'prompt.txt').write_text(prompt_for(p))
    prereg='''Fixed archived r02 task59 state after first failed adaptation; not online learning or heldout validation.
Question: does actual target failure feedback change source54 adaptation suggestions?
Two request repetitions, counterbalanced order off/on then on/off; no provider seed or paired-randomness claim.
Both arms semantic-v4 identical guidance/pool/target, only feedback block and derived Fact-ID catalog differ.
Four calls maximum,32768 output tokens each,180s each,one HTTP request/no retry;600000 observed token boundary cap with byte-based reservation. This is the single user-authorized cap repair of the archived probe; archived state/order are unchanged, all old truncated replies remain preserved. Stop entire probe on transport failure or missing usage; retain invalid/truncated replies and do not replace them.
No kernel generation, GPU evaluation, memory writes/imports/promotions or full release. Cannot establish performance gain.
Manual primary review for source sum_b10bf7119459413c: reject/unknown is valid; if adapt, does plan concretely differ from failed static-range/large-tile/untransposed implementation and address measured failure? Evaluate actual returned plans, not valid fact citations alone. Compare with feedback-off, retain all4 cells; report counts only, no significance claim or automatic pass.
All common targets/source histories are archived and endogenous; no fresh independent transfer proof.
'''
    (BATCH/'PREREG.txt').write_text(prereg)
    artifacts={str(p):sha(p) for p in (BATCH/'inputs').rglob('*') if p.is_file()}
    artifacts[str(source)]=sha(source)
    runtime={str(p):sha(p) for folder in ('kernel_memory','utils') for p in (ROOT/folder).rglob('*.py')}
    for p in (Path(__file__),ROOT/'scripts/memory_transfer_probe.py',ROOT/'scripts/supervise_semantic_validation.py'):runtime[str(p.resolve())]=sha(p)
    plan={'version':'selector-feedback-fixed-state-v1','trials':trials,'artifacts':artifacts,'runtime':runtime,'model':cfg['model'],'endpoint':cfg['api_base_url'],'api_key_env':cfg['api_key_env'],'max_output_tokens':max_output_tokens,'request_timeout_s':180,'max_calls':4,'observed_token_stop':600000,'prereg_sha256':sha(BATCH/'PREREG.txt'),'scope':'single authorized cap repair; archived state/order; diagnostic only; no full release'}
    write(BATCH/'plan.json',plan)
    write(BATCH/'review.json',{'passed':True,'plan_sha256':sha(BATCH/'plan.json'),'exact_four_slots':len(trials)==4,'same_common_inputs':True,'no_pool_omissions':True,'utc':utc()})
    print(json.dumps({'prepared':str(BATCH),'prompts':{k:len(prompt_for(v)) for k,v in packets.items()},'max_calls':4}))


def run():
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    locks=[]
    for p in (ROOT/'runs/memory_v5_active_driver.lock',ROOT/'runs/selector_feedback_probe.lock'):
        h=p.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
    if (BATCH/'launch.json').exists():raise RuntimeError('Existing launch: no duplicate/retry')
    plan=read(BATCH/'plan.json');review=read(BATCH/'review.json')
    assert review['passed'] and review['plan_sha256']==sha(BATCH/'plan.json')
    assert len(plan['trials'])==4 and plan['max_calls']==4
    assert plan['prereg_sha256']==sha(BATCH/'PREREG.txt')
    for p,v in {**plan['artifacts'],**plan['runtime']}.items():
        if sha(p)!=v:raise RuntimeError('Frozen input/runtime mismatch')
    write(BATCH/'launch.json',{'pid':os.getpid(),'utc':utc()})
    used=0;results=[]
    try:
        for t in plan['trials']:
            folder=BATCH/'trials'/t['name'];folder.mkdir(parents=True,exist_ok=False)
            p=read(BATCH/'inputs'/t['mode']/'packet.json');prompt=(BATCH/'inputs'/t['mode']/'prompt.txt').read_text()
            assert prompt==prompt_for(p)
            for path,v in {**plan['artifacts'],**plan['runtime']}.items():
                if sha(path)!=v:raise RuntimeError('Runtime changed during probe')
            reserve=len(prompt.encode())+plan['max_output_tokens']+256
            if used+reserve>plan['observed_token_stop']:raise RuntimeError('Budget reservation exhausted')
            write(folder/'request_started.json',{'utc':utc(),'trial':t,'reservation_bytes_plus_max_output':reserve,'attempt_limit':1})
            write(BATCH/'phase.json',{'phase':'requesting','trial':t['name'],'utc':utc(),'full_release':False})
            response,call_id=asyncio.run(request(plan,[{'role':'user','content':prompt}],folder))
            write(folder/'response.json',response.model_dump())
            usage=response.usage.model_dump() if response.usage else None
            if not usage or not isinstance(usage.get('total_tokens'),int):raise RuntimeError('Missing usage; no more calls')
            used+=usage['total_tokens'];reply=response.choices[0].message.content or ''
            (folder/'reply.txt').write_text(reply)
            r={**t,'usage':usage,'call_id':call_id,'finish_reason':response.choices[0].finish_reason,'observed_tokens_cumulative':used}
            try:r.update(status='valid',decisions=validate(reply,p))
            except (ValueError,TypeError,AttributeError) as e:r.update(status='invalid',error_type=type(e).__name__)
            write(folder/'result.json',r);results.append(r)
            write(BATCH/'results.json',results)
            print(json.dumps({'trial':t['name'],'status':r['status'],'observed_tokens':used}),flush=True)
        write(BATCH/'phase.json',{'phase':'completed_awaiting_manual_review','utc':utc(),'completed_calls':len(results),'observed_tokens':used,'full_release':False})
    except Exception as e:
        write(BATCH/'phase.json',{'phase':'requires_inspection','utc':utc(),'error_type':type(e).__name__,'completed_calls':len(results),'observed_tokens':used,'usage_of_failed_slot_unknown':True,'retry':False,'full_release':False})
        raise RuntimeError('Probe stopped; inspect preserved artifacts, no automatic retry') from None

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'))
    parser.add_argument('--batch',type=Path);a=parser.parse_args()
    if a.batch:BATCH=a.batch.resolve()
    prepare() if a.action=='prepare' else run()
