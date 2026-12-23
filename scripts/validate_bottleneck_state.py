"""Offline state-matcher audit on saved real NCU profiles; never seeds memory."""
import argparse
import json
from pathlib import Path
from collections import Counter
from kernel_memory.state import build_state,similarity
from kernel_perf_agent.kernel_opt.roofline.ncu_roofline import RooflineAnalyzer


def audit(root,output):
    rows=[];roofline=RooflineAnalyzer()
    for p in sorted(root.rglob('*ncu_metrics.json')):
        d=json.loads(p.read_text());raw=d.get('metrics') or {};source=Path(d.get('metadata',{}).get('kernel_file',''))
        if not source.is_file():continue
        flat=next(iter(raw.values()),{})
        primary=roofline.analyze(flat).bottleneck
        state=build_state(primary,[],raw,source.read_text(),primary_source='saved_profile_roofline')
        task=next((int(part.split('_')[0]) for part in p.parts if part[:3].isdigit() and '_' in part),None)
        rows.append({'task_id':task,'profile':str(p),'source':str(source),'state':state})
    matches=[]
    for i,left in enumerate(rows):
        for right in rows[i+1:]:
            if left['task_id']==right['task_id']:continue
            match=similarity(left['state'],right['state'])
            if match:matches.append({'source_task':left['task_id'],'target_task':right['task_id'],'source_profile':left['profile'],'target_profile':right['profile'],'match':match})
    report={'profiles':rows,'statuses':dict(Counter(r['state']['status'] for r in rows)),
            'cross_task_profile_matches':sorted(matches,key=lambda m:m['match']['score'],reverse=True)[:30],
            'scope':'Saved NCU numeric-state audit only. Associated source files are fingerprinted now, not freshly executed. No agent or formal memory is seeded.'}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n');return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--profile-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.profile_root,a.output);print(json.dumps({'profiles':len(r['profiles']),'statuses':r['statuses'],'cross_task_matches_shown':len(r['cross_task_profile_matches'])}));assert r['profiles']
if __name__=='__main__':main()
