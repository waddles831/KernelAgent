"""Offline real-model content probe; never writes to the source memory store."""
import argparse
import dataclasses
import json
import os
from pathlib import Path

from kernel_memory.online_distillation import backend
from kernel_memory.ownership import owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--before-task', type=int, required=True)
    parser.add_argument('--max-records', type=int, default=6)
    parser.add_argument('--model', default='deepseek-flash')
    parser.add_argument('--protocol', choices=('mechanism-hypothesis-v3', 'mechanism-facts-v1'), default='mechanism-facts-v1')
    parser.add_argument('--phase', choices=('analysis', 'memory_distillation', 'memory_distillation_facts_v1'))
    args = parser.parse_args()
    source = args.memory.resolve()
    output = args.output.resolve()
    if source == output or source in output.parents:
        raise ValueError('diagnostics must be outside the historical store')
    if args.max_records < 1:
        raise ValueError('max-records must be positive')
    identity = owner(source)
    rows = [json.loads(line) for line in (source / 'attempts.jsonl').read_text().splitlines() if line.strip()]
    # Stable prefix selection, independent of correctness and speed; no winner picking.
    rows = [r for r in rows if r.get('phase') == 'optimization' and r['task_id'] < args.before_task]
    engine = backend(args.protocol)
    packet = engine.evidence_packet(rows[:args.max_records], namespace_id=identity['namespace_id'],
                             before_task_id=args.before_task)
    os.environ['KERNELAGENT_LLM_EVENTS'] = str(output.parent / (output.name + '_llm_events.jsonl'))
    os.environ['KERNELAGENT_LLM_POLICY'] = 'phase-v2'
    os.environ['KERNELAGENT_MEMORY_PROTOCOL'] = 'quality-v5'
    if not os.environ.get('DEEPSEEK_API_KEY'):
        # Match the runner's existing credential-loading path; never serialize keys.
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[1] / '.env')
    if not os.environ.get('DEEPSEEK_API_KEY'):
        raise ValueError('DEEPSEEK_API_KEY required for this direct-API diagnostic')
    os.environ['OPENAI_API_KEY'] = os.environ['DEEPSEEK_API_KEY']
    os.environ['OPENAI_BASE_URL'] = 'https://api.deepseek.com'
    from utils.providers.openai_provider import OpenAIProvider
    provider = OpenAIProvider()
    phase = args.phase or ('memory_distillation_facts_v1' if args.protocol == 'mechanism-facts-v1' else 'memory_distillation')

    def call(prompt):
        response = provider.get_response(args.model, [{'role': 'user', 'content': prompt}],
                                         phase=phase, max_tokens=24576)
        metadata = dataclasses.asdict(response)
        metadata.pop('content', None)
        return response.content or '', metadata

    result = engine.distill(packet, call, output)
    print(json.dumps({'status': result['status'], 'hypotheses': len(result['hypotheses']),
                      'output': str(output)}))


if __name__ == '__main__':
    main()
