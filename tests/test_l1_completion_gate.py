import json
from pathlib import Path
from scripts.l1_completion_gate import m_minus_completion


def test_requires_full_optimization_but_keeps_ordinary_incorrect(tmp_path):
    arms=[]
    for opt in (False,True):
        name=f'arm_{opt}';cp=tmp_path/f'{name}.json';cfg={'output_root':str(tmp_path/'experiments'),'task_ids':list(range(1,101)),'memory_mode':'off','optimize':opt}
        cp.write_text(json.dumps(cfg));arms.append({'name':name,'config':str(cp),'optimize':opt,'memory_mode':'off'})
        rp=tmp_path/'experiments'/name/'task_results.jsonl';rp.parent.mkdir(parents=True)
        rows=[{'task_id':i,'agent_success':True,'evaluation_status':'incorrect','metadata':{'optimization':{'success':True,'optimized':True,'total_rounds':3}}} for i in range(1,101)]
        rp.write_text(''.join(json.dumps(r)+'\n' for r in rows));(tmp_path/(name+'_health.json')).write_text(json.dumps({'runner_exit_code':0,'issue':None}))
    (tmp_path/'plan.json').write_text(json.dumps({'runs':arms}));loc=tmp_path/'active.json';loc.write_text(json.dumps({'batch':str(tmp_path)}))
    assert m_minus_completion(loc)==(True,[])
    rp=tmp_path/'experiments/arm_True/task_results.jsonl';rows=[json.loads(l) for l in rp.read_text().splitlines()];rows[71]['metadata']['optimization']['total_rounds']=1
    rp.write_text(''.join(json.dumps(r)+'\n' for r in rows));assert not m_minus_completion(loc)[0]
    rows[71]['metadata']['optimization'].update(success=False,optimized=False,error='API timeout')
    rp.write_text(''.join(json.dumps(r)+'\n' for r in rows));assert any('Optimizer failed on task 72' in x for x in m_minus_completion(loc)[1])
