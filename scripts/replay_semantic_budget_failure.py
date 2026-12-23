"""Offline frozen-input replay of full-prompt budgeting; no API/store writes.

The corrected builder here is a proposal, not an installed runtime change.
It permits diagnosis while an old frozen campaign finishes healthy arms.
"""
import argparse
import copy
import json
from pathlib import Path

from kernel_memory.experience_v5 import conditions
from kernel_memory.retrieval import retrieve_measured
from kernel_memory.semantic_selection import packet_for, prompt_for, target_for
from kernel_memory.store import MemoryStore


def bounded_proposal(packet, limit=120000):
    proposal = copy.deepcopy(packet)
    while proposal['candidates'] and len(prompt_for(proposal)) > limit:
        proposal['candidates'].pop()
        proposal['omitted_by_input_budget'] = proposal['pool_candidate_count'] - len(proposal['candidates'])
    if len(prompt_for(proposal)) > limit:
        return proposal, 'target_alone_over_budget'
    return proposal, 'bounded' if proposal['candidates'] else 'no_candidate_fits'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    store = MemoryStore(run/'memory', read_only=True)
    attempts = store.read_attempts()
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for attempt in attempts:
        decision = attempt.get('memory_decision') or {}
        error = (decision.get('exposure') or {}).get('retrieval_error') or ''
        if error != 'ValueError: semantic input exceeds explicit character budget':
            continue
        task, number = attempt['task_id'], attempt['round_num']
        artifact = next((run/'logs').glob(f'{task:03d}_*/optimization/optimization_attempts.jsonl'))
        raw = [json.loads(line) for line in artifact.read_text().splitlines() if line.strip()]
        payload = next(row for row in raw if row['round_num'] == number and row['worker_id'] == attempt['worker_id'])
        local = attempt['provenance']['worker_local_round_num']
        execution = next(row for row in payload['attempts'] if row['round_num'] == local)
        parent = execution['parent_source']
        features = copy.deepcopy(attempt['task_features'])
        features['experience_conditions'] = conditions(features, attempt['before_state'], parent)
        items, stats = retrieve_measured(store, compatibility=attempt['compatibility'],
            task_features=features, bottleneck_category=attempt['before_state'].get('primary','unknown'),
            current_task_id=task, max_items=8, phase='optimization',
            performance_state=attempt['before_state'], semantic_pool=True)
        target = target_for(features, task_id=task, phase='optimization', candidate_source=parent,
                            metrics=attempt['before_state'].get('metrics',{}))
        target['compatibility'] = attempt['compatibility']
        packet = packet_for(items,target,namespace_id=store.namespace_id,task_id=task,
                            protocol='semantic-applicability-v2')
        fixed, status = bounded_proposal(packet)
        folder = args.output/f'{task:03d}_round{number:03d}'
        folder.mkdir()
        (folder/'old_packet_reconstruction.json').write_text(json.dumps(packet,indent=2))
        (folder/'bounded_proposal.json').write_text(json.dumps(fixed,indent=2))
        summaries.append({'task_id':task,'round_num':number,'original_error':error,
            'reconstructed_full_prompt_chars':len(prompt_for(packet)),
            'old_candidates':len(packet['candidates']),'bounded_candidates':len(fixed['candidates']),
            'bounded_full_prompt_chars':len(prompt_for(fixed)),'proposal_status':status,
            'scope':'Reconstructed from exact saved parent/state and final own-store past-task view; no model call or runtime history mutation. Not a replacement experiment outcome.'})
    (args.output/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
