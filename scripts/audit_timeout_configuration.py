"""Verify config -> environment -> a fresh consumer process, without API/GPU work."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from kernelbench_runner.config import RunnerConfig
from utils.timeout_contract import effective,environment,ENV_KEYS

ROOT=Path(__file__).resolve().parents[1]


def audit(path):
    config=RunnerConfig.from_json(Path(path));config.validate();expected=effective(config)
    env=os.environ.copy()
    for key in ENV_KEYS:env.pop(key,None)
    env.update(environment(config));env.update(KERNELAGENT_MEMORY_PROTOCOL=config.memory_protocol,
        KERNELAGENT_LLM_POLICY=config.llm_policy,KERNELAGENT_LLM_TIMEOUT_S=str(config.llm_timeout_s),
        KERNELAGENT_TEST_TIMEOUT_S=str(config.agent_test_timeout_s),KERNELAGENT_REQUEST_RETRY_POLICY=expected['llm_retry_policy'])
    child=subprocess.run([sys.executable,'-c','import json;from utils.timeout_contract import runtime;print(json.dumps(runtime()))'],cwd=ROOT,env=env,capture_output=True,text=True,check=True,timeout=30)
    actual=json.loads(child.stdout)
    keys=['optimization_worker_s','optimization_benchmark_s','optimization_profile_s','optimization_lock_wait_s','llm_per_attempt_s','llm_retry_policy']
    mismatches={k:{'expected':expected[k],'actual':actual.get(k)} for k in keys if expected[k]!=actual.get(k)}
    if expected['protocol']=='explicit-v1' and actual.get('optimization_total_s')!=expected['optimization_total_s']:mismatches['optimization_total_s']={'expected':expected['optimization_total_s'],'actual':actual.get('optimization_total_s')}
    return {'passed':not mismatches,'config':str(Path(path).resolve()),'expected':expected,'actual_child':actual,'mismatches':mismatches,'scope':'Fresh consumer integration check; component execution sites separately tested. No API/GPU calls.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.config);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'passed':r['passed'],'mismatches':r['mismatches']}));return 0 if r['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
