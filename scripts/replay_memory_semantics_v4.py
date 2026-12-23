"""Replay archived v3/v4 records in a fresh review sandbox, never formal seed."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from kernel_memory.quality import consolidate
from kernel_memory.semantics import enrich_attempt
from kernel_memory.state import build_state
from kernel_memory.integration import MemoryBridge
from kernel_memory.store import MemoryStore


def normalized(state,source):
    if not state:return None
    if state.get('version')=='bottleneck-state-v2':return copy.deepcopy(state)
    raw={state['metric_provenance'][k]:v for k,v in state['metrics'].items()}
    return build_state(state['primary'],state.get('diagnoses',[]),{state['kernel_names'][0]:raw},source,normalize=True)


def replay(batch,output,arm="r01_o_plus_m_plus"):
    if output.exists():raise ValueError('Choose a fresh output directory')
    output.mkdir(parents=True)
    source=batch/'memory'/arm;tasks=[json.loads(l) for l in (source/'task_results.jsonl').read_text().splitlines()];attempts=[json.loads(l) for l in (source/'attempts.jsonl').read_text().splitlines()];queries=[json.loads(l) for l in (source/'retrieval_log.jsonl').read_text().splitlines()];store=MemoryStore(output/'sandbox');contexts=[];converted=[]
    for task in tasks:
        tid=task['task_id'];features=copy.deepcopy(task['task_features']);features['memory_protocol']='quality-v4'
        for index,q in enumerate(r for r in queries if r['task_id']==tid):
            state=q['query'].get('performance_state');query_state=normalized(state,'archival_query_source_not_a_fresh_execution') if state else None
            bridge=MemoryBridge({'mode':'continual','protocol':'quality-v4','store_dir':str(store.directory),'task_id':tid,
                'task_features':features,'compatibility':task['compatibility'],'phase':q['query']['phase'],'prompt_budget_chars':6000})
            text=bridge.build_context(bottleneck_category=query_state['primary'] if query_state else 'unknown',performance_state=query_state)
            record=bridge.retrieval_records[-1];seen=set()
            for item in record['retrieved']:
                assert not seen.intersection(item['evidence_ids']);seen.update(item['evidence_ids'])
            # This audits injection content; raw proposals remain in the sandbox.
            assert 'tf32' not in text.lower() and '3xtf32' not in text.lower()
            assert 'Fused single-pass Triton' not in text
            path=output/f'task{tid}_{q["query"]["phase"]}_{index}.txt';path.write_text(text)
            contexts.append({'task_id':tid,'phase':q['query']['phase'],'original_hits':len(q['retrieved']),'new_hits':len(record['retrieved']),'context':str(path),'record':record})
        rawfile=next((batch/'experiments'/arm/'logs').glob(f'{tid:03d}*/optimization/optimization_attempts.jsonl'))
        raw=[json.loads(l) for l in rawfile.read_text().splitlines()];new=[]
        for original in attempts:
            if original['task_id']!=tid:continue
            r=copy.deepcopy(original);r['memory_protocol']='quality-v4';r['task_features']=features
            if r['phase']=='optimization':
                payload=next(x for x in raw if x['round_num']==r['round_num']);a=next(x for x in payload['attempts'] if x['round_num']==r['provenance']['worker_local_round_num'])
                r['before_state']=normalized(r['before_state'],a['parent_source']);r['after_state']=normalized(r.get('after_state'),a['candidate_source'])
                if r.get('proposed_action') is not None:r['action']=copy.deepcopy(r['proposed_action'])
                enrich_attempt(r,a['parent_source'],a['candidate_source']);converted.append(r)
            new.append(r)
        t=copy.deepcopy(task)
        code_path=Path((t.get('artifacts') or {}).get('kernel_function',''))
        if code_path.is_file() and t.get('code_evidence'):
            from kernel_memory.semantics import focused_code
            t['code_evidence'].update(excerpt=focused_code(code_path.read_text()),excerpt_format='ranked_normalized_statements_v2')
        t['memory_protocol']='quality-v4';t['task_features']=features;store.append_task_results([t]);store.append_attempts(new);consolidate(store)
    report={'scope':'Read-only archived source replay into disposable revised-v4 sandbox; no new LLM execution and no memory benefit claim.', 'source_batch':str(batch),'source_arm':arm,'source_protocols':sorted({r.get('memory_protocol','unknown') for r in tasks}),
      'source_file_sha256':{name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in ('task_results.jsonl','attempts.jsonl','retrieval_log.jsonl')},
      'tasks':len(tasks),'optimization_attempts':len(converted),'summaries':len(store.read_summaries()),
      'unsafe_proposals_preserved_but_not_injected':sum(not a['proposal_eligibility']['eligible'] for a in converted),
      'small_deltas_marked_uncertain':sum(a['effect_evidence']['status']=='uncertain_small_delta' for a in converted),
      'reliable_gain_claims':sum(a['effect_evidence']['reliable_gain_established'] for a in converted),
      'primary_conflicts_preserved':sum(a['before_state']['primary_conflict'] for a in converted),
      'task2_optimizer_queries_with_hits':sum(r['task_id']==2 and r['phase']=='optimization' and r['new_hits']>0 for r in contexts),
      'issues':[],'queries':contexts}
    assert report['task2_optimizer_queries_with_hits']==3
    (output/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='queries'}));return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--v3-batch',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--arm',default='r01_o_plus_m_plus');a=p.parse_args();replay(a.v3_batch,a.output,a.arm)
if __name__=='__main__':main()
