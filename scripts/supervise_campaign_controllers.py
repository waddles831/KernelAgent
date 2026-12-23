"""Restart dead infrastructure controllers; preserve live monitors and ordinary failures."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from scripts.supervise_semantic_validation import read,write,alive,utc


def restart_needed(status,pid):
    if status.get('phase') in ('completed','requires_inspection','held'):return False
    return not pid or not alive(pid)


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign-root',type=Path,required=True);a=p.parse_args()
    directory=a.campaign_root/'controllers';directory.mkdir(parents=True,exist_ok=True);lock=(directory/'guardian.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (directory/'guardian.pid').write_text(str(os.getpid())+'\n')
    while True:
        hold=a.campaign_root/'campaign_hold.json'
        if hold.exists() and read(hold).get('automatic_restart_allowed') is False:
            time.sleep(60);continue
        for launch in directory.glob('*/launch.json'):
            state_dir=launch.parent;status=read(state_dir/'status.json') if (state_dir/'status.json').exists() else {}
            pidfile=state_dir/'controller.pid';pid=int(pidfile.read_text()) if pidfile.exists() else None
            if not restart_needed(status,pid):continue
            info=read(launch);config=status.get('config',info['config'])
            with (state_dir/'guardian_restarts.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,'-u','-m','scripts.run_resilient_l1_arm','--config',config,'--state-dir',str(state_dir),'--campaign-root',str(a.campaign_root)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(state_dir/'last_guardian_restart.json',{'utc':utc(),'previous_pid':pid,'new_pid':proc.pid,'config':config,'note':'Controller discovers/adopts any existing monitor; no duplicate candidate generation.'})
        time.sleep(60)


if __name__=='__main__':main()
