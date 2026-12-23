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
    distillation = config.get('memory_distillation_protocol', 'off') if isinstance(config, dict) else getattr(config, 'memory_distillation_protocol', 'off')
    # Preserve historical identity for off; new treatment cannot reuse old prefixes.
    if distillation != 'off':
        value['memory_distillation_protocol'] = distillation
    selection = config.get('memory_semantic_selection_protocol', 'off') if isinstance(config, dict) else getattr(config, 'memory_semantic_selection_protocol', 'off')
    if selection != 'off':
        value['memory_semantic_selection_protocol'] = selection
    delivery = config.get('memory_hypothesis_delivery', True) if isinstance(config, dict) else getattr(config, 'memory_hypothesis_delivery', True)
    if delivery is not True:
        value['memory_hypothesis_delivery'] = delivery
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
