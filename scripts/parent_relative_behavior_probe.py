"""Four fixed prospective slots; preparation does not launch inference."""
import argparse
import ast
import contextlib
import difflib
import importlib.metadata
import platform
import asyncio
import copy
import fcntl
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from kernel_memory.adoption import report
from kernel_memory.distillation import digest
from kernel_memory.experience_v5 import diversify
from kernel_memory.local_feedback import feedback_for
from kernel_memory.online_distillation import attach_hypotheses
from kernel_memory.parent_relative import VERSION, parent_for
from kernel_memory.retrieval import retrieve_measured
from kernel_memory.semantic_selection import packet_for, prompt_for, validate
from kernel_memory.source_context import render
from kernel_memory.source_implementation import attach_final_sources
from kernel_memory.store import MemoryStore
from scripts.memory_transfer_probe import request
from scripts.supervise_semantic_validation import read, write, utc

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'runs/parent_relative_behavior_20261104'
PREREG = ROOT / 'docs/PARENT_RELATIVE_BEHAVIOR_PREREG_20261104.md'
MARKER = '__PARENT_RELATIVE_CURRENT_CONTEXT__'
GLOBAL_LOCK = ROOT / 'runs/memory_v5_active_driver.lock'
EXHAUSTED = (
    'selector_feedback_fixed_state_20261103', 'pool_followthrough_fixed_states_20261103',
    'selector_v5_reasoning_20261103', 'complete_source_followthrough_20261103',
    'source54_case_utility_20261103', 'source54_final_target59_opportunity_20261103',
    'executable_source_slot_smoke_20261103', 'executable_source_slot_smoke_import_fix_20261103',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def environment():
    return dict(python=sys.version, prefix=sys.prefix,
                packages={name:importlib.metadata.version(name) for name in ('torch','triton','openai','httpx')},
                platform=platform.platform())


def exhaustion_census():
    bindings, programs = {}, []
    for name in EXHAUSTED:
        root = ROOT / 'runs' / name
        if not root.is_dir():
            raise ValueError('Missing required exhaustion corpus: ' + name)
        # Include all measured utility programs conservatively, not just parents.
        for path in sorted(root.rglob('*.py')):
            if '__pycache__' in path.parts:
                continue
            if path.name == 'parent.py' or ('sources' in path.relative_to(root).parts and path.name != 'problem.py'):
                bindings[str(path)] = sha(path)
                programs.append(dict(path=str(path), sha256=sha(path), kind='archived_program'))
        for path in sorted((root / 'inputs').rglob('*.json')):
            value = read(path)
            if isinstance(value, dict) and isinstance(value.get('target'), dict):
                source = value['target'].get('candidate_source')
                if source:
                    bindings[str(path)] = sha(path)
                    programs.append(dict(path=str(path), sha256=text_sha(source), kind='selector_parent'))
    if not programs:
        raise ValueError('Empty exhaustion census')
    return dict(corpus=list(EXHAUSTED), programs=programs, input_sha256=bindings)


def select_items(packet, decisions):
    by_id = {c['source_id']: c for c in packet['candidates']}
    eligible = [dict(by_id[r['source_id']], experience=by_id[r['source_id']].get('experience') or {
        'task_id': r['source_id'], 'role': 'implementation_case', 'transformation': {'kind': 'unknown'}})
        for r in decisions if r['decision'] == 'adapt']
    return [i['source_id'] for i in diversify(eligible, 3)]


def generator_input(folder, reply, selector_finish='stop'):
    """Invalid replies are outcomes; no salvage, fallback source or retry."""
    packet = read(folder / 'selector_packet.json')
    try:
        decisions = validate(reply, packet)
        status, error = 'decisions_proposed', None
    except (ValueError, TypeError, AttributeError) as exc:
        decisions, status, error = [], 'invalid_response', str(exc)
    chosen = select_items(packet, decisions)
    by_id = {i['source_id']: i for i in read(folder / 'items.json')}
    proposals = {r['source_id']: r for r in decisions}
    items = [copy.deepcopy(by_id[sid]) for sid in chosen]
    for item in items:
        item['semantic_adaptation_proposal'] = proposals[item['source_id']]
    context, delivery = render(items, 16000)
    delivered = [i for i in items if i['source_id'] in delivery['included_source_ids']]
    common = (folder / 'common_prompt.txt').read_text()
    if common.count(MARKER) != 1:
        raise ValueError('Ambiguous generator insertion')
    from kernelbench_runner.fairness import PRECISION_INSTRUCTION
    messages = [{'role': 'system', 'content': PRECISION_INSTRUCTION},
                {'role': 'user', 'content': common.replace(MARKER, context)}]
    if sum(len(m['content']) for m in messages) > 120000:
        raise ValueError('Generator prompt exceeds frozen cap')
    selection = dict(status=status, validation_error=error, decisions=decisions,
                     selected_ids=chosen, selector_finish_reason=selector_finish,
                     input_sha256=digest(packet), reply_sha256=text_sha(reply))
    return messages, delivered, context, delivery, selection


def prepare():
    if BATCH.exists():
        raise RuntimeError('Batch exists; inspect, never overwrite or resample')
    census = exhaustion_census()
    exhausted = {p['sha256'] for p in census['programs']}
    BATCH.mkdir(parents=True)
    write(BATCH / 'exhaustion_census.json', census)
    bindings = dict(census['input_sha256'])
    states, slots, parents, reservations = [], [], set(), []
    for index in (1, 2):
        origin = ROOT / f'runs/related_transfer_loop_structure_20261103/experiments/related_r{index:02d}_normal'
        cfg = read(origin / 'config.json')
        store = MemoryStore(cfg['memory_dir'], read_only=True, namespace_id=cfg['memory_namespace_id'])
        queries = [q for q in store.read_retrievals() if q['task_id'] == 54 and
                   q['query']['phase'] == 'optimization' and q['round_num'] == 1 and q['worker_id'] == 0]
        if len(queries) != 1:
            raise ValueError('Fixed state missing or ambiguous; no substitute')
        q = queries[0]
        path = Path(q['_retrieval_stats']['semantic_selection']['artifact'])
        original = read(path / 'input.json')
        source = original['target']['candidate_source']
        parent_sha = text_sha(source)
        if parent_sha in exhausted or parent_sha in parents:
            raise ValueError('Fixed state exhausted or duplicate; no substitute')
        parents.add(parent_sha)
        target_query = q['query']
        items, _ = retrieve_measured(store, compatibility=q['compatibility'], task_features=q['query_task_features'],
            bottleneck_category=target_query['bottleneck_category'], current_task_id=54, max_items=8,
            include_failures=cfg['memory_include_failures'], allow_foreign_compat=cfg['memory_allow_foreign_compat'],
            phase='optimization', performance_state=target_query['performance_state'], retrieval_policy='normal',
            retrieval_seed=cfg['memory_retrieval_seed'], query_nonce='optimization:1:0', semantic_pool=True,
            semantic_pool_protocol=cfg.get('memory_semantic_pool_protocol', 'score-prefix-v1'))
        attach_hypotheses(store, items, 54)
        reconstructed = packet_for(items, original['target'], namespace_id=store.namespace_id,
                                   task_id=54, protocol=original['version'])
        if reconstructed != original or prompt_for(original) != (path / 'prompt.txt').read_text():
            raise ValueError('Original selector packet does not reconstruct exactly')
        if validate((path / 'response.txt').read_text(), original) != read(path / 'result.json')['decisions']:
            raise ValueError('Original decision changed')
        items = attach_final_sources(store, items, 54)
        target = copy.deepcopy(original['target'])
        target['local_adaptation_feedback'] = feedback_for([], task_id=54, namespace_id=store.namespace_id)
        target['parent_relative_evidence'] = parent_for(source, store.namespace_id, 54)
        packet = packet_for(items, target, namespace_id=store.namespace_id, task_id=54,
                            protocol='semantic-applicability-v5')
        prompt = prompt_for(packet)
        if len(prompt) > 120000 or not packet['candidates']:
            raise ValueError('Fixed selector cannot fit; no replacement')
        archived_prompt = next(origin.glob('logs/054*/optimization/workers/w0/r1/artifacts/*opt_prompt.txt'))
        attempts_file = next(origin.glob('logs/054*/optimization/optimization_attempts.jsonl'))
        attempts = [json.loads(line) for line in attempts_file.read_text().splitlines() if line.strip()]
        first = [row for row in attempts if row['round_num'] == 1 and row['worker_id'] == 0]
        if len(first) != 1 or first[0]['attempts'][0]['parent_source'] != source:
            raise ValueError('Selector parent differs from real optimizer parent')
        old_context = q['prompt_context']
        common = archived_prompt.read_text()
        if not old_context or common.count(old_context) != 1 or MARKER in common:
            raise ValueError('Old generator context ambiguous')
        common = common.replace(old_context, MARKER)
        folder = BATCH / 'inputs' / f'r{index:02d}'
        folder.mkdir(parents=True)
        write(folder / 'selector_packet.json', packet)
        (folder / 'selector_prompt.txt').write_text(prompt)
        (folder / 'common_prompt.txt').write_text(common)
        (folder / 'parent.py').write_text(source)
        write(folder / 'items.json', items)
        write(folder / 'original_query.json', q)
        write(folder / 'original_selector_packet.json', original)
        problem = Path(target['task_features']['source_path'])
        if sha(problem) != target['task_features']['source_sha256']:
            raise ValueError('Problem hash mismatch')
        (folder / 'problem.py').write_bytes(problem.read_bytes())
        from kernelbench_runner.fairness import PRECISION_INSTRUCTION
        base = common.replace(MARKER, '')
        max_gen_chars = len(base) + len(PRECISION_INSTRUCTION) + 16000
        max_gen_bytes = len(base.encode()) + len(PRECISION_INSTRUCTION.encode()) + 4 * 16000
        if max_gen_chars > 120000:
            raise ValueError('Fixed generator cannot fit worst-case context')
        selector_reserve = len(prompt.encode()) + 32768 + 256
        generator_reserve = max_gen_bytes + 65536 + 256
        reservations.extend([selector_reserve, generator_reserve])
        state = dict(name=f'r{index:02d}', origin=str(origin), task_id=54, global_round=1, worker_id=0,
            namespace_id=store.namespace_id, inputs=str(folder), parent_sha256=parent_sha,
            selector_prompt_chars=len(prompt), selector_input_bytes=len(prompt.encode()),
            selector_retained_ids=[c['source_id'] for c in packet['candidates']],
            selector_omitted_ids=packet['omitted_source_ids'],
            qualified_complete_sources=[i['source_id'] for i in items if (i.get('source_implementation') or {}).get('status') == 'complete'],
            generator_base_chars=len(base) + len(PRECISION_INSTRUCTION), generator_max_chars=max_gen_chars,
            generator_max_bytes=max_gen_bytes, selector_reservation=selector_reserve,
            generator_reservation=generator_reserve, evaluation_seed=159096 + index * 1000)
        states.append(state)
        for stage in ('selector', 'generator'):
            slots.append(dict(ordinal=len(slots)+1, state=state['name'], stage=stage,
                              max_output_tokens=32768 if stage == 'selector' else 65536,
                              request_timeout_s=300 if stage == 'selector' else 600))
        for p in [origin / 'config.json', origin / 'memory/retrieval_log.jsonl', attempts_file, archived_prompt,
                  problem, *path.glob('*.json'), path / 'response.txt', path / 'prompt.txt']:
            bindings[str(p)] = sha(p)
        for p in (origin / 'memory').rglob('*'):
            if p.is_file() and p.suffix in ('.json', '.jsonl', '.txt'):
                bindings[str(p)] = sha(p)
        records = {r['record_id']: r for r in store.read_task_results()}
        for item in items:
            if (item.get('source_implementation') or {}).get('status') == 'complete':
                artifact = Path(records[item['source_id']]['artifacts']['kernel_function']).resolve()
                bindings[str(artifact)] = sha(artifact)
    if sum(reservations) > 600000:
        raise ValueError('Worst-case four-slot reservation exceeds cap; no budget increase or state replacement')
    (BATCH / 'PREREG.md').write_bytes(PREREG.read_bytes())
    bindings[str(PREREG)] = sha(PREREG)
    for p in (BATCH / 'inputs').rglob('*'):
        if p.is_file():
            bindings[str(p)] = sha(p)
    bindings[str(BATCH / 'exhaustion_census.json')] = sha(BATCH / 'exhaustion_census.json')
    runtime = {}
    for directory in ('scripts', 'kernel_memory', 'kernelbench_runner', 'triton_kernel_agent', 'kernel_perf_agent', 'utils'):
        for p in (ROOT / directory).rglob('*'):
            if p.is_file() and p.suffix in ('.py', '.txt', '.j2', '.jinja') and '__pycache__' not in p.parts:
                runtime[str(p)] = sha(p)
                frozen = BATCH / 'frozen_source' / p.relative_to(ROOT)
                frozen.parent.mkdir(parents=True, exist_ok=True)
                frozen.write_bytes(p.read_bytes())
    plan = dict(version='parent-relative-behavior-v1', proposal_evidence_protocol=VERSION,
        states=states, slots=slots, inputs=bindings, runtime=runtime, model=cfg['model'],
        endpoint=cfg['api_base_url'], api_key_env=cfg['api_key_env'], max_calls=4,
        observed_token_stop=600000, worst_case_token_reservation=sum(reservations),
        batch_timeout_s=3900, evaluation_timeout_s=900, gpu_id=3,
        prior_shared_hold=cfg.get('transport_error_hold_file'), prereg_sha256=sha(BATCH / 'PREREG.md'),
        python=sys.executable, environment=environment(), full_release=False)
    write(BATCH / 'plan.json', plan)
    review = review_frozen(BATCH)
    write(BATCH / 'launch_review.json', review)
    print(json.dumps(dict(prepared=str(BATCH), review=review, states=states), indent=2))


def review_frozen(batch):
    plan = read(batch / 'plan.json')
    if plan.get('environment') is not None and plan['environment'] != environment():
        raise ValueError('Frozen Python/package environment changed')
    if (plan['prereg_sha256'] != sha(batch / 'PREREG.md') or plan['max_calls'] != 4
            or len(plan['slots']) != 4):
        raise ValueError('Preregistration or slots mismatch')
    if len(plan['states']) != 2 or [s['stage'] for s in plan['slots']] != ['selector', 'generator'] * 2:
        raise ValueError('Fixed schedule changed')
    if plan['worst_case_token_reservation'] > plan['observed_token_stop']:
        raise ValueError('Reservation does not fit')
    for path, expected in {**plan['inputs'], **plan['runtime']}.items():
        if sha(path) != expected:
            raise ValueError('Frozen input/runtime changed: ' + path)
    for path, expected in plan['runtime'].items():
        if sha(batch / 'frozen_source' / Path(path).relative_to(ROOT)) != expected:
            raise ValueError('Frozen runtime snapshot changed')
    for state in plan['states']:
        folder = Path(state['inputs'])
        packet = read(folder / 'selector_packet.json')
        if prompt_for(packet) != (folder / 'selector_prompt.txt').read_text():
            raise ValueError('Selector prompt changed')
        if text_sha(packet['target']['candidate_source']) != state['parent_sha256'] or sha(folder / 'parent.py') != state['parent_sha256']:
            raise ValueError('Actual parent binding changed')
    return dict(passed=True, plan_sha256=sha(batch / 'plan.json'), utc=utc(), max_requests=4,
        worst_case_reservation=plan['worst_case_token_reservation'], full_release=False,
        execution_justified_for_narrow_behavior_question=True,
        performance_effect_identified=False, launched=False,
        remaining_preflight='Exact hashes, no prior launch/holds, exclusive lock, credentials and idle GPU at measurement time',
        scope='Mechanical readiness only. Two exposed same-task states, no comparator or benefit/independent claim.')


def check_deadline(deadline, reserve_s):
    if time.monotonic() + reserve_s > deadline:
        raise RuntimeError('Batch deadline reservation hold')


def check_usage(usage):
    if (not isinstance(usage, dict) or type(usage.get('total_tokens')) is not int
            or usage['total_tokens'] <= 0):
        raise RuntimeError('Missing or invalid usage; billing unknown')
    return usage['total_tokens']


def run():
    from dotenv import load_dotenv
    from kernelbench_runner.invocation import validate_source
    from scripts.wait_for_idle_gpu import sample, next_streak
    from triton_kernel_agent.worker import VerificationWorker
    if sys.prefix != '/data/root/venvs/kernelagent':
        raise RuntimeError('Use qualified Python environment')
    load_dotenv(ROOT / '.env')
    with contextlib.ExitStack() as locks:
        for path in (GLOBAL_LOCK, BATCH / 'driver.lock'):
            handle = locks.enter_context(path.open('a'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (BATCH / 'launch.json').exists():
            raise RuntimeError('Existing launch; no duplicate or automatic resume')
        plan = read(BATCH / 'plan.json')
        saved_review = read(BATCH / 'launch_review.json')
        review = review_frozen(BATCH)
        if not saved_review['passed'] or saved_review['plan_sha256'] != review['plan_sha256']:
            raise ValueError('Launch review not bound to plan')
        for path in [BATCH / 'campaign_hold.json', Path(plan['prior_shared_hold']) if plan['prior_shared_hold'] else BATCH / 'unused_hold']:
            if path.exists():
                raise RuntimeError('Shared hold present; do not clear automatically')
        if not os.environ.get(plan['api_key_env']):
            raise RuntimeError('Required credentials unavailable')
        deadline = time.monotonic() + plan['batch_timeout_s']
        write(BATCH / 'launch.json', dict(pid=os.getpid(), utc=utc(), plan_sha256=sha(BATCH / 'plan.json')))
        started, used, completed = 0, 0, []
        async def call(slot, messages, folder):
            nonlocal started, used
            review_frozen(BATCH)
            if (BATCH / 'campaign_hold.json').exists() or (plan['prior_shared_hold'] and Path(plan['prior_shared_hold']).exists()):
                raise RuntimeError('Shared hold present')
            check_deadline(deadline, slot['request_timeout_s'])
            reservation = sum(len(m['content'].encode()) for m in messages) + slot['max_output_tokens'] + 256
            if started >= plan['max_calls'] or used + reservation > plan['observed_token_stop']:
                raise RuntimeError('Request/token reservation hold')
            started += 1
            write(folder / 'request_started.json', dict(ordinal=started, utc=utc(), slot=slot,
                  reserved_input_bytes_plus_output=reservation, max_attempts=1))
            write(folder / 'messages.json', messages)
            write(BATCH / 'phase.json', dict(phase='requesting', slot=slot, calls_started=started, observed_tokens=used, utc=utc()))
            try:
                response, call_id = await request({**plan, **slot}, messages, folder)
            except Exception as exc:
                write(folder / 'transport_error.json', dict(error_type=type(exc).__name__, usage_unknown=True, retry=False))
                raise RuntimeError('Transport hold; no replacement') from None
            write(folder / 'response.json', response.model_dump())
            usage = response.usage.model_dump() if response.usage else None
            # Preserve reply and terminal metadata even when usage is absent.
            reply = response.choices[0].message.content or ''
            (folder / 'reply.txt').write_text(reply)
            write(folder / 'terminal.json', dict(call_id=call_id, usage=usage, finish_reason=response.choices[0].finish_reason))
            used += check_usage(usage)
            if used > plan['observed_token_stop']:
                raise RuntimeError('Observed token cap exceeded; stop')
            return reply, response.choices[0].finish_reason
        try:
            for index, state in enumerate(plan['states']):
                src = Path(state['inputs'])
                cell = BATCH / 'cells' / state['name']
                sel, gen = cell / 'selector', cell / 'generator'
                sel.mkdir(parents=True, exist_ok=False)
                gen.mkdir(exist_ok=False)
                selector_slot, generator_slot = plan['slots'][2*index:2*index+2]
                reply, finish = asyncio.run(call(selector_slot, [{'role': 'user', 'content': (src / 'selector_prompt.txt').read_text()}], sel))
                messages, items, context, delivery, selection = generator_input(src, reply, finish)
                write(sel / 'selection.json', selection)
                write(cell / 'delivered_items.json', items)
                write(cell / 'delivery.json', delivery)
                (cell / 'context.txt').write_text(context)
                reply, finish = asyncio.run(call(generator_slot, messages, gen))
                code = VerificationWorker._extract_code_from_response(SimpleNamespace(logger=logging.getLogger('extract')), reply, prefer_kernel_function=True)
                if code and len(code) < 100:
                    code = None
                envelope = dict(retrieval_id=state['name'], task_id=54, memory_namespace_id=state['namespace_id'],
                    query={'phase': 'optimization'}, round_num=1, worker_id=0, retrieved=items, prompt_sha256=text_sha(context))
                adoption = report(reply, envelope, assembled_prompt=messages[1]['content'],
                                  parent_source=(src / 'parent.py').read_text(), candidate_available=bool(code))
                result = dict(state=state['name'], status='no_candidate', selector=selection, generator_finish_reason=finish,
                              adoption=adoption, delivery=delivery)
                write(gen / 'adoption.json', adoption)
                if code:
                    (gen / 'candidate.py').write_text(code)
                    try:
                        validate_source(code)
                    except Exception as exc:
                        result.update(status='invalid_source', source_error_type=type(exc).__name__)
                    else:
                        check_deadline(deadline, plan['evaluation_timeout_s'] + 30)
                        state_gpu = sample(plan['gpu_id'])
                        write(gen / 'gpu_preflight.json', dict(memory_mib=state_gpu.memory_mib, utilization=state_gpu.utilization, compute_pids=state_gpu.compute_pids))
                        if next_streak(0, state_gpu, 512) != 1:
                            raise RuntimeError('GPU not idle; no polling or substitute')
                        command = [sys.executable, '-m', 'scripts.measure_memory_pair', '--problem', str(src / 'problem.py'),
                            '--parent', str(src / 'parent.py'), '--candidate', str(gen / 'candidate.py'),
                            '--condition-sha256', sha(src / 'problem.py'), '--seed', str(state['evaluation_seed']),
                            '--evaluation-protocol', 'semantic-v3', '--compiler-resources-output', str(gen / 'resources.json'),
                            '--output', str(gen / 'measurement.json')]
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(plan['gpu_id']), KERNELAGENT_EVALUATION_PROTOCOL='semantic-v3',
                                   KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1', KERNELAGENT_PRECISION_POLICY='fp32_ieee_v2')
                        with (gen / 'measurement.log').open('w') as log:
                            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                            write(gen / 'measurement_launch.json', dict(pid=child.pid, command=command, utc=utc()))
                            try:
                                rc = child.wait(timeout=plan['evaluation_timeout_s'])
                            except subprocess.TimeoutExpired:
                                raise RuntimeError('Measurement child may remain live; inspect original PID; no restart') from None
                        measurement = read(gen / 'measurement.json')
                        passed = measurement.get('semantic_passed') is True
                        if rc != (0 if passed else 1):
                            raise RuntimeError('Measurement infrastructure exit mismatch')
                        result.update(status='evaluated' if passed else 'semantic_failed', measurement=measurement)
                write(cell / 'result.json', result)
                completed.append(result)
                write(BATCH / 'progress.json', dict(results=completed, calls_started=started, observed_tokens=used))
                print(json.dumps(dict(state=state['name'], status=result['status'], calls_started=started, observed_tokens=used)), flush=True)
            review_frozen(BATCH)
            write(BATCH / 'phase.json', dict(phase='completed_awaiting_manual_novelty_fidelity_review',
                  calls_started=started, observed_tokens=used, completed_states=len(completed), full_release=False, utc=utc()))
        except Exception as exc:
            hold = dict(phase='requires_inspection', error_type=type(exc).__name__, reason=str(exc),
                        calls_started=started, observed_tokens=used, completed_states=len(completed), automatic_restart=False,
                        incomplete_slot_usage_may_be_unknown=True, full_release=False, utc=utc())
            write(BATCH / 'campaign_hold.json', hold)
            write(BATCH / 'phase.json', hold)
            raise


def code_anchors(source):
    try:
        tree=ast.parse(source)
    except SyntaxError:
        return {'status':'invalid_python','facts':[]}
    kinds=(ast.Assign,ast.AnnAssign,ast.Call,ast.For,ast.While,ast.If,ast.FunctionDef)
    facts=[dict(kind=type(n).__name__,line=n.lineno,end_line=n.end_lineno,expression=ast.unparse(n))
           for n in ast.walk(tree) if isinstance(n,kinds)]
    return {'status':'parsed','facts':sorted(facts,key=lambda f:(f['line'],f['kind']))}


def audit_results(batch):
    """Independent recomputation; semantic novelty/fidelity stay pending manual review."""
    review_frozen(batch)
    plan=read(batch/'plan.json');phase=read(batch/'phase.json')
    issues=[];states=[];calls=0;used=0;bindings={}
    for state in plan['states']:
        cell=batch/'cells'/state['name'];src=Path(state['inputs'])
        observed={}
        for stage in ('selector','generator'):
            folder=cell/stage
            if not (folder/'request_started.json').exists():
                observed[stage]='not_started';continue
            calls+=1
            if not (folder/'terminal.json').exists():
                observed[stage]='incomplete_or_transport_error';continue
            terminal=read(folder/'terminal.json');response=read(folder/'response.json')
            transport=read(folder/'transport.json')
            if (transport.get('http_requests_started')!=1 or transport.get('sdk_max_retries')!=0
                    or transport.get('call_id')!=terminal.get('call_id')):
                issues.append(state['name']+':'+stage+':transport_identity')
            raw=response['choices'][0]
            reply=(folder/'reply.txt').read_text()
            if reply!=(raw['message']['content'] or '') or raw['finish_reason']!=terminal['finish_reason'] or response.get('usage')!=terminal['usage']:
                issues.append(state['name']+':'+stage+':raw_response_mismatch')
            try:used+=check_usage(terminal['usage'])
            except RuntimeError:observed[stage]='unknown_usage'
            else:observed[stage]='terminal'
        if (cell/'result.json').exists():
            result=read(cell/'result.json')
            selector_reply=(cell/'selector/reply.txt').read_text()
            selector_finish=read(cell/'selector/terminal.json')['finish_reason']
            messages,items,context,delivery,selection=generator_input(src,selector_reply,selector_finish)
            if (read(cell/'generator/messages.json')!=messages or read(cell/'delivered_items.json')!=items
                    or read(cell/'delivery.json')!=delivery or (cell/'context.txt').read_text()!=context
                    or read(cell/'selector/selection.json')!=selection or result['selector']!=selection):
                issues.append(state['name']+':selection_or_delivery_changed')
            from triton_kernel_agent.worker import VerificationWorker
            reply=(cell/'generator/reply.txt').read_text()
            code=VerificationWorker._extract_code_from_response(SimpleNamespace(logger=logging.getLogger('extract-audit')),reply,prefer_kernel_function=True)
            if code and len(code)<100:code=None
            if code and (cell/'generator/candidate.py').read_text()!=code:
                issues.append(state['name']+':extracted_code_changed')
            if not code and (cell/'generator/candidate.py').exists():
                issues.append(state['name']+':unexpected_candidate_file')
            envelope=dict(retrieval_id=state['name'],task_id=54,memory_namespace_id=state['namespace_id'],query={'phase':'optimization'},round_num=1,worker_id=0,retrieved=items,prompt_sha256=text_sha(context))
            parent=(src/'parent.py').read_text()
            adoption=report(reply,envelope,assembled_prompt=messages[1]['content'],parent_source=parent,candidate_available=bool(code))
            if adoption!=result['adoption'] or adoption!=read(cell/'generator/adoption.json'):
                issues.append(state['name']+':adoption_changed')
            if (cell/'generator/measurement.json').exists():
                measurement=read(cell/'generator/measurement.json')
                if measurement!=result.get('measurement'):
                    issues.append(state['name']+':measurement_changed')
                for check in measurement.get('checks',{}).values():
                    if sha(check['log'])!=check['sha256']:
                        issues.append(state['name']+':semantic_log_changed')
                if measurement.get('semantic_passed') is True:
                    from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256
                    if (measurement.get('evaluation_protocol') != 'semantic-v3'
                            or measurement.get('verification_implementation_sha256') != IMPLEMENTATION_SHA256
                            or measurement.get('precision') != 'fp32_ieee_v2'
                            or measurement.get('paired_alternating') is not True
                            or any(not isinstance(measurement.get(key),list) or len(measurement[key]) != 3
                                   or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in measurement[key])
                                   for key in ('parent_samples_ms','candidate_samples_ms'))):
                        issues.append(state['name']+':measurement_contract_or_samples')
                    resources=read(cell/'generator/resources.json')
                    if resources.get('source_sha256') != text_sha(code):
                        issues.append(state['name']+':resource_source_binding')
                    if (measurement['parent_sha256']!=text_sha(parent) or measurement['candidate_sha256']!=text_sha(code)
                            or measurement['condition_sha256']!=sha(src/'problem.py') or measurement['seed']!=state['evaluation_seed']):
                        issues.append(state['name']+':measurement_source_binding')
            decisions=selection['decisions']
            observed.update(status=result['status'],adoption_status=adoption['status'],
                novelty_review=[dict(source_id=r['source_id'],decision=r['decision'],evidence=r['parent_relative_evidence'],
                    semantic_novelty='pending_manual' if r['decision']=='adapt' else 'not_adapt') for r in decisions],
                fidelity_review=[dict(source_id=i['source_id'],status='pending_manual') for i in items],
                parent_ast=code_anchors(parent),candidate_ast=code_anchors(code) if code else None,
                actual_diff=''.join(difflib.unified_diff(parent.splitlines(keepends=True),(code or '').splitlines(keepends=True),fromfile='frozen_parent',tofile='actual_candidate')),
                selector_candidate_ids=[i['source_id'] for i in read(src/'selector_packet.json')['candidates']],
                selected_ids=selection['selected_ids'],delivered_ids=delivery['included_source_ids'],omissions=delivery['omitted'])
        states.append(dict(state=state['name'],**observed))
        for path in cell.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                bindings[str(path)]=sha(path)
    if calls>4 or calls!=phase['calls_started'] or used>plan['observed_token_stop']:
        issues.append('call_or_usage_accounting')
    if not any(s.get('selector')=='unknown_usage' or s.get('generator')=='unknown_usage' for s in states) and used!=phase['observed_tokens']:
        issues.append('observed_usage_changed')
    output=batch/'analysis'
    output.mkdir(exist_ok=False)
    result=dict(mechanical_checks_passed=not issues,issues=issues,states=states,calls_started=calls,
        observed_known_tokens=used,complete=phase['phase']=='completed_awaiting_manual_novelty_fidelity_review',
        manual_novelty_fidelity_gate='pending_not_claimed',full_release=False,input_sha256=bindings,
        plan_sha256=sha(batch/'plan.json'),scope='Mechanical raw-output audit only; all semantic novelty and code-plan fidelity judgments remain manual. Negative and incomplete outcomes retained.')
    write(output/'mechanical_review.json',result)
    print(json.dumps({k:result[k] for k in ('mechanical_checks_passed','issues','calls_started','complete','manual_novelty_fidelity_gate')}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'review', 'run', 'audit'))
    action = parser.parse_args().action
    if action == 'prepare':
        prepare()
    elif action == 'review':
        print(json.dumps(review_frozen(BATCH), indent=2))
    elif action == 'audit':
        audit_results(BATCH)
    else:
        run()
