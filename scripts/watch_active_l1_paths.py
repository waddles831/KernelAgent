"""Read-only experiment observer: maintain stable links to current recovery outputs."""
import fcntl
import json
import os
from pathlib import Path
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(Path(p).read_text())
def link(path,target):
    path,target=Path(path),Path(target)
    if path.exists() and not path.is_symlink():raise ValueError(f'Refusing to replace non-link {path}')
    tmp=path.with_name(path.name+'.tmp')
    if tmp.is_symlink():tmp.unlink()
    tmp.symlink_to(target.resolve(),target_is_directory=True)
    tmp.replace(path)


def update(root=ROOT):
    state=read(root/'runs/active_semantic_m_plus_full.json');batch=Path(state['batch'])
    anchor=Path(state.get('source_batch') or state['batch'])
    plan=read(state.get('plan_path',batch/'plan.json'));arms={r['name']:r for r in plan['runs']+plan.get('completed_external_runs',[])+state.get('completed_external_runs',[])}
    report={'updated_utc':datetime.now(timezone.utc).isoformat(),'active_batch':str(batch),'arms':{}}
    for name,arm in arms.items():
        controller=Path(state.get('controller_dirs',{}).get(name,batch/'arm_recoveries'/name))
        status=controller/'status.json';effective=status.parent/'effective_config.json';cfgpath=arm['config'];health={}
        if status.exists():
            observed=read(status);cfgpath=observed['config'];health=observed.get('health',{})
        if effective.exists():cfgpath=read(effective)['config']
        cfg=read(cfgpath);run=Path(cfg['output_root'])/cfg['experiment_name']
        if not health:
            hp=Path(cfgpath).parent.parent/(name+'_health.json')
            if hp.exists():health=read(hp)
        short=name[4:] if name.startswith('r01_') else ('o_plus_m_plus' if arm['optimize'] else 'o_minus_m_plus')
        link(anchor/('current_'+short),run)
        link(anchor/('current_'+short+'_memory'),cfg['memory_dir'])
        report['arms'][name]={'config':str(cfgpath),'run':str(run),'memory':cfg['memory_dir'],
                'phase':observed.get('phase') if status.exists() else ('completed' if health.get('runner_exit_code')==0 else 'unknown'),
                'completed':health.get('completed'),'total':health.get('total'),
                'issue':health.get('issue'),'runner_exit_code':health.get('runner_exit_code'),
                'stable_result_link':str(anchor/('current_'+short))}
    target=anchor/'current_results.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(target)
    if state.get('execution')=='flat-arm-controller-v1':
        hold_path=anchor/'campaign_hold.json'
        held=hold_path.exists() and read(hold_path).get('automatic_restart_allowed') is False
        done=all(a['runner_exit_code']==0 and a['completed']==a['total'] for a in report['arms'].values())
        blocked=any(a.get('phase')=='requires_inspection' for a in report['arms'].values())
        phase={'utc':report['updated_utc'],'phase':'held_for_failure_audit' if held else 'full_M_plus_finished' if done else 'requires_inspection' if blocked else 'full_M_plus_running','current_results':str(target),'arms':report['arms']}
        tmp=anchor/'phase.json.tmp';tmp.write_text(json.dumps(phase,indent=2)+'\n');tmp.replace(anchor/'phase.json')
    return report


def main():
    lock=(ROOT/'runs/active_l1_paths.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (ROOT/'runs/active_l1_paths.pid').write_text(str(os.getpid())+'\n')
    while True:
        try:print(json.dumps(update()),flush=True)
        except Exception as exc:print(f'Observer error: {type(exc).__name__}: {exc}',flush=True)
        time.sleep(60)


if __name__=='__main__':main()
