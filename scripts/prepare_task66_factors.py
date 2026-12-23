"""Preregister fixed-code interventions; no model calls or memory imports."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(batch, source_study):
    batch, source_study = Path(batch).resolve(), Path(source_study).resolve()
    if batch.exists():raise FileExistsError(batch)
    source = json.loads((source_study/'manifest.json').read_text())
    pair = next(row for row in source['pairs'] if row['task_id']==66 and row['selection']=='largest_gain')
    parent, candidate = Path(pair['parent']).read_text(), Path(pair['candidate']).read_text()
    assert digest(pair['parent'])==pair['parent_sha256'] and digest(pair['candidate'])==pair['candidate_sha256']
    edits = {
        'loop_dynamic': ('for k_start in tl.static_range(0, K, BLOCK_K):','for k_start in range(0, K, BLOCK_K):'),
        'tile_n64': ('    BLOCK_N = 128','    BLOCK_N = 64'),
        'tile_k32': ('    BLOCK_K = 64','    BLOCK_K = 32'),
        'warps4': ('num_warps=8','num_warps=4'),
        'stages3': ('num_stages=2','num_stages=3'),
        'index_factored': ('DiHiWi = Di * Hi * Wi','DiHiWi = Di * HiWi'),
    }
    def variant(names):
        code = parent
        for name in names:
            before, after = edits[name]
            if code.count(before)!=1:raise ValueError('Ambiguous source intervention: '+name)
            code = code.replace(before,after)
        ast.parse(code)
        return code
    combined = variant(list(edits))
    if ast.dump(ast.parse(combined)) != ast.dump(ast.parse(candidate)):
        raise ValueError('Full candidate includes unaccounted executable changes')
    cases = [(name,[name],variant([name])) for name in edits]
    cases += [('tiles_n64_k32',['tile_n64','tile_k32'],variant(['tile_n64','tile_k32'])),
              ('full_candidate',list(edits),candidate)]
    batch.mkdir(parents=True);(batch/'sources').mkdir()
    parent_path=batch/'sources/parent.py';parent_path.write_text(parent)
    entries=[]
    for name, factors, code in cases:
        path=batch/'sources'/(name+'.py');path.write_text(code)
        entries.append({'name':name,'factors':factors,'candidate':str(path),'candidate_sha256':digest(path)})
    schedule=[]
    for block,seed in enumerate((31042,32042,33042),1):
        order=list(range(len(entries)));random.Random(20261102+block).shuffle(order)
        schedule.extend({'block':block,'seed':seed,'variant':entries[index]['name']} for index in order)
    root=Path(__file__).resolve().parents[1]
    names=['scripts/measure_memory_pair.py','scripts/run_frozen_factor_pairs.py',
           'kernelbench_runner/project_test.py','kernelbench_runner/semantic_v3.py',
           'kernelbench_runner/evaluate_one.py','kernelbench_runner/adapter.py',
           'kernelbench_runner/invocation.py','kernelbench_runner/fairness.py',
           'kernelbench_runner/benchmark_memory.py']
    manifest={'version':'task66-fixed-factor-interventions-v1','task_id':66,'gpu_id':3,
        'source_pair':pair,'problem':pair['problem'],'problem_sha256':digest(pair['problem']),
        'parent':str(parent_path),'parent_sha256':digest(parent_path),
        'condition_sha256':pair['condition_sha256'],'variants':entries,'schedule':schedule,
        'planned_sessions':len(schedule),'runtime_sources':{name:digest(root/name) for name in names},
        'protocol':'semantic-v3 five correctness trials per implementation; fresh process per pair/session; alternating three within-session timing samples; IEEE FP32 explicit-state-v1 preallocated benchmark cache',
        'selection':'Task66 is the previously disclosed largest transfer gain case. Six single-factor interventions, N/K tile pair, and exact archived full candidate; all specified before these measurements.',
        'limits':'Local implementation-factor effects and interactions only. Not a full factorial, population estimate, memory effect or new holdout. Timing alone cannot prove a physical register/occupancy mechanism.',
        'memory_policy':'No model calls, no memory-dir argument, no experience writes/promotions/imports; derivatives are diagnostic code, not new online agent experiences.',
        'stopping':'Retain all correctness/time/performance failures, no retries or favorable replacement. One planned session failure does not erase other outcomes.'}
    (batch/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--source-study',type=Path,required=True);args=parser.parse_args()
    result=prepare(args.batch,args.source_study)
    print(json.dumps({'variants':len(result['variants']),'sessions':result['planned_sessions']}))
