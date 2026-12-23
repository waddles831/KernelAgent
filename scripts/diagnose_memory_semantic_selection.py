"""Offline real-model applicability probe; never writes the historical store."""
import argparse
import json
from pathlib import Path

from kernel_memory.online_distillation import provider_call
from kernel_memory.retrieval import retrieve_measured
from kernel_memory.semantic_selection import packet_for, select, target_for
from kernel_memory.store import MemoryStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory', type=Path, required=True)
    parser.add_argument('--target-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default='deepseek-flash')
    parser.add_argument('--task-id', type=int, required=True)
    args = parser.parse_args()
    source, output = args.memory.resolve(), args.output.resolve()
    if source.parent == output or source.parent in output.parents:
        raise ValueError('diagnostic output must be outside the historical run')
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
    config = json.loads(args.target_config.read_text())
    task_id = args.task_id
    features = config['task_features']
    if int(Path(features['source_path']).name.split('_', 1)[0]) != task_id:
        raise ValueError('target task does not match frozen task features')
    store = MemoryStore(source, read_only=True)
    earlier = [r for r in store.read_task_results() if r['task_id'] < task_id]
    compatibilities = {json.dumps(r['compatibility'], sort_keys=True) for r in earlier}
    if len(compatibilities) != 1:
        raise ValueError('expected one known prior environment compatibility')
    compatibility = json.loads(next(iter(compatibilities)))
    from kernel_memory.experience_v5 import conditions
    features['experience_conditions'] = conditions(features, None, '')
    items, stats = retrieve_measured(store, compatibility=compatibility,
                                    task_features=features, bottleneck_category='unknown',
                                    current_task_id=task_id, max_items=8, semantic_pool=True,
                                    phase='generation')
    if not items:
        raise ValueError('no candidate pool: retain and diagnose, do not resample')
    target = target_for(features, task_id=task_id, phase='generation')
    target['compatibility'] = compatibility
    packet = packet_for(items, target,
                        namespace_id=store.namespace_id, task_id=task_id)
    chosen, result = select(packet, provider_call(
        model=args.model, api_key_env='DEEPSEEK_API_KEY', base_url='https://api.deepseek.com',
        events_path=output.parent / (output.name + '_events.jsonl'), phase='memory_selection_facts_v2'), output)
    (output / 'pool_stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps({'status': result['status'], 'candidates': len(items),
                      'selected': chosen, 'output': str(output)}))


if __name__ == '__main__':
    main()
