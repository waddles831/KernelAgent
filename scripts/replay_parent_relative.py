"""Read-only historical replay and prospective packet construction; zero inference.

Old replies are never upgraded to the new contract. Writes only a new output tree.
Run as python -m scripts.replay_parent_relative OUTPUT_DIRECTORY.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path
from kernel_memory.parent_relative import parent_for, VERSION
from kernel_memory.semantic_selection import packet_for,prompt_for,validate
from scripts.run_related_transfer_study import audit_on

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/source_slot_fresh_online_20261103/experiments/source_slot_online_r01'

def main(output):
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    bindings={};rows=[]
    for path in sorted((RUN/'semantic_queries').glob('*/*/input.json')):
        original=json.loads(path.read_text());folder=path.parent
        for name in ('input.json','prompt.txt','response.txt','result.json'):
            p=folder/name;bindings[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        text=(folder/'response.txt').read_text();saved=json.loads((folder/'result.json').read_text())
        assert prompt_for(original)==(folder/'prompt.txt').read_text()
        assert validate(text,original)==saved['decisions']
        target=copy.deepcopy(original['target'])
        target['parent_relative_evidence']=parent_for(target.get('candidate_source',''),original['memory_namespace_id'],target['task_id'])
        items=[dict(copy.deepcopy(c),memory_namespace_id=original['memory_namespace_id']) for c in original['candidates']]
        new=packet_for(items,target,namespace_id=original['memory_namespace_id'],task_id=target['task_id'],protocol=original['version'])
        prompt=prompt_for(new)
        assert len(prompt)<=120000 or not new['candidates']
        try:validate(text,new)
        except ValueError:legacy_reply='incompatible_new_contract_as_expected'
        else:raise AssertionError('Legacy reply unexpectedly satisfies new contract')
        dest=output/str(len(rows));dest.mkdir()
        (dest/'input.json').write_text(json.dumps(new,indent=2)+'\n');(dest/'prompt.txt').write_text(prompt)
        rows.append(dict(original=str(path),task_id=target['task_id'],phase=target['phase'],
                         parent_status=target['parent_relative_evidence']['status'],prompt_chars=len(prompt),
                         retained_candidates=len(new['candidates']),omitted_source_ids=new['omitted_source_ids'],
                         packet_status=new['packet_status'],legacy_reply=legacy_reply))
    config=json.loads((ROOT/'runs/source_slot_fresh_online_20261103/configs/source_slot_online_r01.json').read_text())
    audit=audit_on(config)
    assert audit['passed'] and audit['canonical_selection_rechecked']
    for name,digest in bindings.items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    result=dict(protocol=VERSION,model_calls=0,gpu_calls=0,historical_packets_unchanged=len(rows),
                historical_audit=audit,packets=rows,input_sha256=bindings,
                implementation_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__),ROOT/'kernel_memory/parent_relative.py',ROOT/'kernel_memory/semantic_selection.py']},
                scope='Prospective packet and legacy regression checks only; no new model decisions, novelty or benefit evidence. Legacy replies not regraded; negative results preserved.')
    (output/'review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('model_calls','gpu_calls','historical_packets_unchanged')}))

if __name__=='__main__':main(sys.argv[1])
