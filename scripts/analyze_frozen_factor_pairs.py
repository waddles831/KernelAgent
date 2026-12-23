"""Audit every planned intervention session and report block-matched effects."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_ratios(values):
    logs=[math.log(value) for value in values]
    if not logs:return {'geomean':None,'log_t_interval_95':None}
    mean=statistics.mean(logs)
    interval=None
    if len(logs)==3:
        margin=4.303*statistics.stdev(logs)/math.sqrt(3)
        interval=[math.exp(mean-margin),math.exp(mean+margin)]
    return {'geomean':math.exp(mean),'log_t_interval_95':interval}


def analyze(batch):
    batch=Path(batch);manifest=json.loads((batch/'manifest.json').read_text())
    progress=json.loads((batch/'progress.json').read_text())
    expected={(row['block'],row['variant']) for row in manifest['schedule']}
    observed={(row['block'],row['variant']) for row in progress['results']}
    if len(observed)!=len(progress['results']) or not observed.issubset(expected):
        raise ValueError('Unexpected or duplicate intervention sessions')
    for path,expected_sha in [(manifest['parent'],manifest['parent_sha256']),
                              (manifest['problem'],manifest['problem_sha256'])]:
        if sha(path)!=expected_sha:raise ValueError('Frozen source changed')
    sessions=set();entries=[];ratios={};hashes={};failures=[]
    statuses={(row['block'],row['variant']):row for row in progress['results']}
    for variant in manifest['variants']:
        if sha(variant['candidate'])!=variant['candidate_sha256']:raise ValueError('Variant changed')
        values=[]
        for planned in (row for row in manifest['schedule'] if row['variant']==variant['name']):
            key=(planned['block'],planned['variant']);status=statuses.get(key)
            if status is None:
                failures.append(dict(planned,status='missing'));continue
            path=Path(status['output'])
            if status['exit_code']!=0:
                failures.append(dict(planned,status='execution_or_correctness_failed',exit_code=status['exit_code']));continue
            payload=json.loads(path.read_text());hashes[str(path)]=sha(path)
            required={'parent_sha256':manifest['parent_sha256'],
                      'candidate_sha256':variant['candidate_sha256'],
                      'condition_sha256':manifest['condition_sha256'],'seed':planned['seed'],
                      'semantic_passed':True,'evaluation_protocol':'semantic-v3',
                      'verification_implementation_sha256':IMPLEMENTATION_SHA256,
                      'precision':'fp32_ieee_v2','paired_alternating':True,'memory_namespace_id':None}
            if any(payload.get(k)!=v for k,v in required.items()):raise ValueError('Invalid session identity/protocol')
            if payload['session_id'] in sessions:raise ValueError('Duplicate session ID')
            sessions.add(payload['session_id'])
            for check in payload['checks'].values():
                if not check['passed'] or sha(check['log'])!=check['sha256']:raise ValueError('Correctness log changed')
                if 'PASS: semantic-v3' not in Path(check['log']).read_text():raise ValueError('Missing semantic evidence')
                hashes[check['log']]=check['sha256']
            before,after=payload['parent_samples_ms'],payload['candidate_samples_ms']
            if len(before)!=3 or len(after)!=3 or any(not math.isfinite(x) or x<=0 for x in before+after):
                raise ValueError('Invalid paired samples')
            ratio=statistics.median(before)/statistics.median(after)
            values.append({'block':planned['block'],'seed':planned['seed'],'ratio':ratio,
                           'parent_median_ms':statistics.median(before),'candidate_median_ms':statistics.median(after)})
            ratios[key]=ratio
        entries.append({'variant':variant['name'],'factors':variant['factors'],'planned':3,
                        'valid':len(values),'sessions':values,**summarize_ratios([row['ratio'] for row in values])})
    interactions=[]
    singles=['loop_dynamic','tile_n64','tile_k32','warps4','stages3','index_factored']
    for block in (1,2,3):
        if all((block,name) in ratios for name in singles+['tiles_n64_k32','full_candidate']):
            interactions.append({'block':block,
                'tile_joint_over_single_product':ratios[(block,'tiles_n64_k32')]/(ratios[(block,'tile_n64')]*ratios[(block,'tile_k32')]),
                'full_over_all_single_product':ratios[(block,'full_candidate')]/math.prod(ratios[(block,name)] for name in singles)})
    return {'complete':observed==expected,'planned_sessions':len(expected),'audited_valid_sessions':len(sessions),
            'failures':failures,'variants':entries,'block_interactions':interactions,'input_sha256':hashes,
            'scope':manifest['limits'],'memory_scope':manifest['memory_policy']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--batch',type=Path,required=True)
    args=parser.parse_args();report=analyze(args.batch);out=args.batch/'analysis';out.mkdir(exist_ok=True)
    (out/'factor_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# Task66 controlled code interventions','',report['scope'],'',
           '| Intervention | Valid processes | Process ratios | Geometric mean |',
           '|---|---:|---|---:|']
    for row in report['variants']:
        ratios=', '.join(f"{s['ratio']:.4f}" for s in row['sessions'])
        mean=f"{row['geomean']:.4f}" if row['geomean'] is not None else 'unavailable'
        lines.append(f"| {row['variant']} | {row['valid']}/3 | {ratios} | {mean} |")
    lines+=['','Ratio = parent latency / variant latency. Three independent processes per variant; three within-process samples are not nine independent repeats.',
            '',f"Audited {report['audited_valid_sessions']}/{report['planned_sessions']} sessions; retained failed/missing outcomes: {len(report['failures'])}.",
            '',report['memory_scope']]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'complete':report['complete'],'audited_valid':report['audited_valid_sessions'],'failures':len(report['failures'])}))


if __name__=='__main__':main()
