"""Credential-free protocol identity; names are separate experiment axes."""
import hashlib
import json

PREFIX_KEYS=('memory_protocol','evaluation_protocol','invocation_protocol','llm_policy',
             'memory_namespace_id',
             'memory_retrieval_policy','memory_retrieval_seed','memory_prompt_budget_chars','memory_max_items',
             'memory_mode','optimize','num_correct_trials','correctness_allow_tf32',
             'benchmark_cache_policy','candidate_count','search_budget','model',
             'optimization_rounds','beam_width','benchmark_warmup_ms','benchmark_rep_ms')


def prefix_identity(config):
    value = {key:config.get(key) if isinstance(config,dict) else getattr(config,key) for key in PREFIX_KEYS}
    # Historical records have no marker and cannot provide a memory-on prefix
    # for the optimization-only runtime. New public configs save it here.
    if value['memory_mode'] in ('continual', 'frozen'):
        scope = ((config.get('effective_protocols') or {}).get('cross_task_memory_scope')
                 if isinstance(config, dict) else 'optimization-only')
        if scope is not None:
            value['cross_task_memory_scope'] = scope
    # Omit defaults to preserve frozen historical prefix identities.
    for key, default in (('generation_selection_protocol', 'legacy'), ('memory_initial_source_protocol', 'off'), ('memory_generation_anchor_protocol', 'off')):
        selected = config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)
        if selected != default:
            value[key] = selected
    retry = config.get('llm_retry_policy', 'auto') if isinstance(config, dict) else getattr(config, 'llm_retry_policy', 'auto')
    if retry == 'single-attempt-v1':
        value['llm_retry_policy'] = retry
    control = config.get('generation_control_sha256') if isinstance(config, dict) else getattr(config, 'generation_control_sha256', None)
    if control:
        value['generation_control_policy_sha256'] = control
    pair = config.get('generation_pair_id') if isinstance(config, dict) else getattr(config, 'generation_pair_id', None)
    if pair:
        from pathlib import Path
        root = config.get('generation_pair_cache_dir') if isinstance(config, dict) else config.generation_pair_cache_dir
        value.update(generation_pair_cache_protocol='replicate-task-slot-request-pair-v1',
                     generation_pair_id=pair, generation_pair_cache_root=str(Path(root).resolve()))
    opt_pair = config.get('optimization_pair_protocol', 'off') if isinstance(config, dict) else getattr(config, 'optimization_pair_protocol', 'off')
    if opt_pair != 'off':
        value['optimization_pair_protocol'] = opt_pair
    feedback = (config.get('common_start_feedback_protocol', 'off') if isinstance(config, dict)
                else getattr(config, 'common_start_feedback_protocol', 'off'))
    if feedback != 'off':
        value['common_start_feedback_protocol'] = feedback
    compiler = config.get('compiler_cache_protocol', 'legacy') if isinstance(config, dict) else getattr(config, 'compiler_cache_protocol', 'legacy')
    if compiler != 'legacy':
        value['compiler_cache_protocol'] = compiler
    if value['optimize']:
        from triton_kernel_agent.opt_worker_component.orchestrator.source_feedback import PROTOCOL
        value['optimization_feedback_protocol'] = PROTOCOL
    if value['memory_protocol'] == 'quality-v5' and value['memory_mode'] != 'off':
        from kernel_memory.code_structure import VERSION
        value['memory_code_structure_protocol'] = VERSION
    hold = config.get('transport_error_hold_file') if isinstance(config,dict) else getattr(config,'transport_error_hold_file',None)
    if hold:
        value['llm_transport_error_policy'] = 'first-server-error-hold-v1'
    distillation = config.get('memory_distillation_protocol', 'off') if isinstance(config, dict) else getattr(config, 'memory_distillation_protocol', 'off')
    # Preserve historical identity for off; new treatment cannot reuse old prefixes.
    if distillation != 'off':
        value['memory_distillation_protocol'] = distillation
    executable_rules = config.get('memory_verified_rules', False) if isinstance(config, dict) else getattr(config, 'memory_verified_rules', False)
    if executable_rules:
        from kernel_memory.verified_rules import PROTOCOL
        value['memory_verified_rules'] = PROTOCOL
    adoption = (config.get('memory_verified_adoption_protocol') if isinstance(config, dict)
                else getattr(config, 'memory_verified_adoption_protocol', None))
    if adoption is not None:
        value['memory_verified_adoption_protocol'] = adoption
    baseline = config.get('memory_verified_baseline') if isinstance(config, dict) else getattr(config, 'memory_verified_baseline', None)
    if isinstance(baseline, list):
        value['memory_verified_baseline_sha256s'] = [snapshot['sha256'] for snapshot in baseline]
    elif baseline:
        value['memory_verified_baseline_sha256'] = baseline['sha256']
    selection = config.get('memory_semantic_selection_protocol', 'off') if isinstance(config, dict) else getattr(config, 'memory_semantic_selection_protocol', 'off')
    if selection != 'off':
        value['memory_semantic_selection_protocol'] = selection
    proposal_evidence = config.get('memory_proposal_evidence_protocol', 'off') if isinstance(config, dict) else getattr(config, 'memory_proposal_evidence_protocol', 'off')
    if proposal_evidence != 'off':
        value['memory_proposal_evidence_protocol'] = proposal_evidence
    source_context = config.get('memory_source_context_protocol', 'off') if isinstance(config, dict) else getattr(config, 'memory_source_context_protocol', 'off')
    if source_context != 'off':
        value['memory_source_context_protocol'] = source_context
    executable = config.get('memory_source_candidate_protocol', 'off') if isinstance(config, dict) else getattr(config, 'memory_source_candidate_protocol', 'off')
    if executable != 'off':
        value['memory_source_candidate_protocol'] = executable
    pool = config.get('memory_semantic_pool_protocol', 'score-prefix-v1') if isinstance(config, dict) else getattr(config, 'memory_semantic_pool_protocol', 'score-prefix-v1')
    if pool != 'score-prefix-v1':
        value['memory_semantic_pool_protocol'] = pool
    delivery = config.get('memory_hypothesis_delivery', True) if isinstance(config, dict) else getattr(config, 'memory_hypothesis_delivery', True)
    if delivery is not True:
        value['memory_hypothesis_delivery'] = delivery
    hypothesis_control = config.get('memory_hypothesis_control', 'linked') if isinstance(config, dict) else getattr(config, 'memory_hypothesis_control', 'linked')
    if hypothesis_control != 'linked':
        value['memory_hypothesis_control'] = hypothesis_control
    return value


def effective(config):
    from utils.timeout_contract import effective as timeouts
    value=prefix_identity(config)
    if config.evaluation_protocol=='semantic-v3':
        from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256
    elif config.evaluation_protocol=='semantic-v2':
        from kernelbench_runner.semantic_contract import IMPLEMENTATION_SHA256
    else:IMPLEMENTATION_SHA256=None
    value.update(semantic_implementation_sha256=IMPLEMENTATION_SHA256,
                 memory_isolation='private-run-namespace-v1' if config.memory_mode!='off' else 'off',
                 memory_adoption_report_schema=2 if config.memory_protocol=='quality-v5' else None,
                 precision='fp32_ieee_v2' if config.fair_comparison else 'legacy',
                 effective_timeouts=timeouts(config))
    value['bundle_sha256']=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    return value
