"""Seed a fresh repair batch from a reviewed immutable completed prefix."""
import json
from pathlib import Path
import shutil


def seed_prefix(source, destination, selected_ids, *, required_protocols=None):
    if not source:
        return set()
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError('Repair prefix must be a separate directory')
    if required_protocols is not None:
        provenance=source/'prefix_protocols.json'
        if provenance.exists():identity=json.loads(provenance.read_text())
        elif (source/'config.json').exists():
            from utils.protocol_contract import prefix_identity
            identity=prefix_identity(json.loads((source/'config.json').read_text()))
        else:raise ValueError('Missing prefix protocol identity; explicit revalidation required')
        if identity!=required_protocols:
            raise ValueError('Prefix protocol mismatch; old results cannot be relabelled')
    data = (source/'task_results.jsonl').read_bytes()
    records = [json.loads(line) for line in data.splitlines() if line.strip()]
    ids = [r['task_id'] for r in records]
    if not ids or ids != selected_ids[:len(ids)]:
        raise ValueError('Repair prefix must exactly match the initial selected task order')
    paths = []
    for task in ids:
        matches = list((source/'kernels').glob(f'{task:03d}_*'))
        if len(matches) != 1:
            raise ValueError(f'Missing or ambiguous prefix artifacts for task {task}')
        artifact = json.loads((matches[0]/'task_result.json').read_text())
        if artifact != records[len(paths)]:
            raise ValueError(f'Prefix aggregate/artifact disagreement for task {task}')
        paths.append(matches[0])
    for name in ('kernels','logs'):
        (destination/name).mkdir(exist_ok=True)
    for path in paths:
        # Reused evidence is read-only by convention; inherited tasks are skipped.
        (destination/'kernels'/path.name).symlink_to(path, target_is_directory=True)
        log = source/'logs'/path.name
        if log.exists():
            (destination/'logs'/path.name).symlink_to(log, target_is_directory=True)
    (destination/'task_results.jsonl').write_bytes(data)
    for name in ('llm_request_events.jsonl','llm_response_cache_events.jsonl'):
        if (source/name).exists():
            shutil.copyfile(source/name,destination/name)
    (destination/'repair_prefix_provenance.json').write_text(json.dumps({
        'source':str(source),'inherited_task_ids':ids,
        'note':'Prefix records are reused without generation, evaluation or memory ingestion.'},indent=2)+'\n')
    return set(ids)
