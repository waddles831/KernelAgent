"""Read-only content inventory; never approves a review or launches a run."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def snapshot(batch, stage):
    plan = json.loads((batch / 'plan.json').read_text())
    result = {'stage': stage, 'scope': 'Partial inventory, not content approval or causal evidence', 'runs': []}
    for entry in plan['runs']:
        if entry['stage'] != stage:
            continue
        config_path = Path(entry['config'])
        effective = batch / 'controllers' / entry['name'] / 'effective_config.json'
        if effective.exists():
            config_path = Path(json.loads(effective.read_text())['config'])
        config = json.loads(config_path.read_text())
        run = Path(config['output_root']) / config['experiment_name']
        store = run / 'memory'
        tasks = rows(run / 'task_results.jsonl')
        queries = rows(store / 'retrieval_log.jsonl')
        decisions = rows(store / 'task_results.jsonl')
        files = [config_path, run / 'task_results.jsonl', store / 'retrieval_log.jsonl', store / 'task_results.jsonl', store / 'attempts.jsonl']
        inventory = []
        for task in tasks:
            kernel = Path(task['artifacts']['kernel_function'])
            files.append(kernel)
            decision = next((r.get('memory_decision', {}) for r in decisions if r.get('task_id') == task['task_id']), {})
            qs = [q for q in queries if q['task_id'] == task['task_id']]
            inventory.append({'task_id': task['task_id'], 'evaluation_status': task.get('evaluation_status'),
                'speedup': task.get('speedup'), 'kernel': str(kernel),
                'decision_status': decision.get('status'), 'decision': decision.get('decision'),
                'decision_errors': decision.get('errors'), 'raw_model_report': decision.get('raw_model_report'),
                'retrievals': [{'retrieval_id': q['retrieval_id'], 'prompt_sha256': q['prompt_sha256'],
                    'prompt_context': q.get('prompt_context'),
                    'sources': [{'source_id': s['source_id'], 'source_task': (s.get('experience') or {}).get('task_id'),
                        'applicability': s.get('applicability')} for s in q['retrieved']]} for q in qs]})
        result['runs'].append({'name': entry['name'], 'policy': entry['policy'], 'repeat': entry['repeat'],
            'completed': len(tasks), 'planned': len(config['task_ids']),
            'complete': [r['task_id'] for r in tasks] == config['task_ids'],
            'decision_counts': dict(Counter(t['decision_status'] for t in inventory)), 'tasks': inventory,
            'input_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--stage', choices=['generation', 'fixed_optimization', 'transfer'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = snapshot(args.batch, args.stage)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps([{'name': r['name'], 'completed': r['completed'], 'planned': r['planned'],
        'decision_counts': r['decision_counts']} for r in report['runs']], indent=2))


if __name__ == '__main__':
    main()
