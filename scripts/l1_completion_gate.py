"""Read-only completion gate for preserved M-minus arms before new M-plus."""
import json
from pathlib import Path
from scripts.monitor_l1_run import audit


def m_minus_completion(locator):
    """Ordinary outcomes count; fallback passes without optimization do not."""
    locator=Path(locator)
    if not locator.exists():return False,['missing_active_M_minus_locator']
    batch=Path(json.loads(locator.read_text())['batch'])
    plan=json.loads((batch/'plan.json').read_text());issues=[]
    arms=[arm for arm in plan['runs'] if arm['memory_mode']=='off']
    if {bool(a['optimize']) for a in arms}!={False,True}:issues.append('missing_M_minus_condition')
    for arm in arms:
        name=arm['name'];cfg=json.loads(Path(arm['config']).read_text())
        hp=batch/(name+'_health.json');rp=Path(cfg['output_root'])/name/'task_results.jsonl'
        if not hp.exists() or not rp.exists():issues.append(name+':not_finished');continue
        health=json.loads(hp.read_text())
        if health.get('runner_exit_code')!=0 or health.get('issue'):issues.append(name+':unhealthy_or_running')
        rows=[json.loads(l) for l in rp.read_text().splitlines() if l.strip()]
        if [r['task_id'] for r in rows]!=list(range(1,101)):issues.append(name+':incomplete_ordered_coverage')
        problem=audit(rows,cfg)
        if problem:issues.append(name+':'+problem)
        if arm['optimize']:
            for row in rows:
                if row.get('agent_success') and row.get('metadata',{}).get('optimization',{}).get('total_rounds')!=3:
                    issues.append(f'{name}:incomplete_rounds:{row["task_id"]}')
    return not issues,issues
