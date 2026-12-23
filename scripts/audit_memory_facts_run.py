"""Audit new semantic proposals without relabeling them verified applicability."""
import hashlib
import json
from pathlib import Path

from kernel_memory.distillation import digest
from kernel_memory.online_distillation import read_prior
from kernel_memory.semantic_selection import BOUNDED_PROTOCOLS, prompt_for, validate
from kernel_memory.store import MemoryStore
from scripts.audit_memory_v5 import audit as legacy_audit
from scripts.audit_memory_v5 import query_view, run_queries


def audit(config):
    run = Path(config['output_root']) / config['experiment_name']
    actual = json.loads((run / 'config.json').read_text())
    tokenizer = None
    plan_path = run.parent.parent/'plan.json'
    if plan_path.exists():
        token_spec = json.loads(plan_path.read_text()).get('context_tokenizer')
        if token_spec:
            token_path = Path(token_spec['path'])
            if hashlib.sha256(token_path.read_bytes()).hexdigest() != token_spec['sha256']:
                raise ValueError('Frozen context tokenizer changed')
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(token_path))
    store = MemoryStore(actual['memory_dir'], read_only=True, namespace_id=actual['memory_namespace_id'])
    legacy = legacy_audit(config)
    issues = [issue for issue in legacy['issues'] if issue != 'inapplicable_normal_retrieval']
    hypotheses = read_prior(store, 101)  # Revalidates stored facts, sources and raw outputs.
    semantic = actual.get('memory_semantic_selection_protocol', 'off') != 'off'
    delivery = actual.get('memory_hypothesis_delivery', True)
    semantic_records = {}
    semantic_root = run/'semantic_queries'
    if actual.get('memory_folds') and 'memory_hypothesis_control' not in actual and not semantic_root.exists():
        semantic_root = run/'memory_snapshots'/'semantic_queries'
    for path in sorted(semantic_root.rglob('result.json')):
        result = json.loads(path.read_text())
        packet = json.loads((path.parent / 'input.json').read_text())
        if packet.get('proposal_evidence_protocol', 'off') != actual.get('memory_proposal_evidence_protocol', 'off'):
            issues.append('proposal_evidence_protocol_mismatch')
        if result['status'] == 'not_called_input_budget':
            if (packet['version'] not in BOUNDED_PROTOCOLS or packet['candidates']
                    or result.get('actual_api_calls') != 0 or result.get('decisions') != []
                    or result.get('input_sha256') != digest(packet)
                    or prompt_for(packet) != (path.parent/'prompt.txt').read_text()
                    or packet['memory_namespace_id'] != store.namespace_id):
                issues.append('invalid_no_call_budget_outcome')
            semantic_records[str(path.parent.resolve())] = (result, [])
            continue
        text = (path.parent / 'response.txt').read_text()
        if packet['memory_namespace_id'] != store.namespace_id:
            issues.append('foreign_semantic_namespace')
        if packet['target']['task_id'] not in config['task_ids']:
            issues.append('foreign_semantic_target')
        prior = None
        if actual.get('memory_folds'):
            try:
                # Semantic artifacts are bound to the query snapshot via the
                # same selection artifact identity, not the final canonical store.
                matching = [q for q in run_queries(run, store, actual)
                    if (q.get('_retrieval_stats', {}).get('semantic_selection') or {}).get('artifact') == str(path.parent)]
                if not matching:raise ValueError('Semantic query lacks snapshot-bound delivery')
                _, prior = query_view(actual, run, matching[0], store)
                if 'prior_task_ids' in packet and packet['prior_task_ids'] != sorted(prior):
                    raise ValueError('Semantic prior task membership mismatch')
            except (ValueError, KeyError, OSError) as exc:
                issues.append('invalid_semantic_snapshot:' + str(exc))
                prior = frozenset()
        if any(any(t == packet['target']['task_id'] or (t not in prior if prior is not None else t >= packet['target']['task_id']) for t in item['source_task_ids']) for item in packet['candidates']):
            issues.append('same_or_future_semantic_source')
        if not delivery and any(item.get('distilled_hypotheses') for item in packet['candidates']):
            issues.append('hidden_hypotheses_leaked_to_selector')
        if result['input_sha256'] != digest(packet) or prompt_for(packet) != (path.parent / 'prompt.txt').read_text():
            issues.append('semantic_input_changed')
        if result.get('response_sha256') != hashlib.sha256(text.encode()).hexdigest():
            issues.append('semantic_reply_changed')
        try:
            decisions = validate(text, packet)
            status = 'decisions_proposed'
        except (ValueError, TypeError, AttributeError):
            decisions, status = [], 'invalid_response'
        if result['status'] != status or result['decisions'] != decisions:
            issues.append('semantic_result_changed')
        semantic_records[str(path.parent.resolve())] = (result, decisions)
    nonempty = 0
    exposure_count = 0
    source_context_queries = 0
    context_sizes = []
    for query in run_queries(run, store, actual):
        prior = None
        if actual.get('memory_folds'):
            try:_, prior = query_view(actual, run, query, store)
            except (ValueError, KeyError, OSError) as exc:
                issues.append('invalid_delivery_snapshot:' + str(exc));continue
        if actual.get('memory_source_context_protocol', 'off') != 'off':
            from scripts.audit_source_contexts import check_query
            try:
                check_query(query,store,run,semantic_records,actual['memory_prompt_budget_chars'],actual['memory_max_items'])
                source_context_queries += 1
            except (ValueError, KeyError, TypeError, OSError) as exc:
                issues.append('source_context_audit_failed:' + str(exc))
        context = query.get('prompt_context', '')
        size = {'retrieval_id': query['retrieval_id'], 'task_id': query['task_id'],
                'phase': query['query']['phase'], 'chars': len(context), 'bytes': len(context.encode()),
                'delivered_hypotheses': sum(len(item.get('distilled_hypotheses') or []) for item in query['retrieved'])}
        if tokenizer is not None:
            size['tokens'] = len(tokenizer.encode(context, add_special_tokens=False).ids)
        context_sizes.append(size)
        if query['retrieved']:
            nonempty += 1
        if not delivery and ('[hypothesis_id=' in context or any(item.get('distilled_hypotheses') for item in query['retrieved'])):
            issues.append('hidden_hypotheses_delivered')
        for item in query['retrieved']:
            exposure_count += len(item.get('distilled_hypotheses') or [])
            for hypothesis in item.get('distilled_hypotheses') or []:
                if hypothesis['source_task_id'] == query['task_id'] or (hypothesis['source_task_id'] not in prior if prior is not None else hypothesis['source_task_id'] >= query['task_id']):
                    issues.append('future_hypothesis_delivered')
                if f"[hypothesis_id={hypothesis['hypothesis_id']}]" not in context:
                    issues.append('hypothesis_not_in_prompt')
            if config['memory_retrieval_policy'] == 'normal':
                if semantic:
                    meta = query['_retrieval_stats'].get('semantic_selection') or {}
                    artifact = Path(meta.get('artifact', ''))
                    if semantic_root.resolve() not in artifact.resolve().parents:
                        issues.append('external_semantic_proposal')
                        continue
                    record = semantic_records.get(str(artifact.resolve()))
                    if not record or record[0]['input_sha256'] != meta.get('input_sha256'):
                        issues.append('missing_semantic_proposal')
                        continue
                    proposal = next((row for row in record[1] if row['source_id'] == item['source_id']), None)
                    if not proposal or proposal['decision'] != 'adapt' or proposal != item.get('semantic_adaptation_proposal'):
                        issues.append('unapproved_semantic_delivery')
                elif not item.get('applicability', {}).get('eligible'):
                    issues.append('inapplicable_rule_delivery')
    result = {'passed': not issues, 'issues': sorted(set(issues)), 'legacy_checks': legacy,
            'valid_consolidation_tasks': len(hypotheses),
            'stored_hypotheses': sum(len(row['hypotheses']) for row in hypotheses),
            'unique_semantic_queries': len(semantic_records), 'nonempty_exposures': nonempty,
            'hypothesis_exposures': exposure_count,
            'context_sizes': context_sizes,
            'context_size_scope': 'Per retrieval block, including held-out queries. Public pinned tokenizer counts are not independently verified server counts or billed usage. Reuse across candidate requests is not multiplied here; actual per-request API usage remains the cumulative cost ledger.',
            'scope': 'Protocol/provenance conformance only. Valid model applicability proposals and adoption reports are not proof of correct reasoning, implementation or causal gain.'}
    if actual.get('memory_source_context_protocol', 'off') != 'off':
        result['source_context_queries_replayed'] = source_context_queries
    return result
