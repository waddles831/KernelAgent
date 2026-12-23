"""Offline prompt assembly probes. Never seed an experimental memory store."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from scripts.audit_v5_source_views import audit
from kernel_memory.integration import MemoryBridge
from kernel_memory.ownership import initialize_run_memory
from kernelbench_runner.config import RunnerConfig
from triton_kernel_agent.prompt_manager import PromptManager


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--diagnostic-manifest',type=Path,required=True)
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False)
    result=audit(a.diagnostic_manifest,out/'historical_diagnostic_only')
    pm=PromptManager();samples=[]
    def save(name,context,query):
        ids=[x['source_id'] for x in query['retrieved']]
        assert len(context)<=6000
        assert all('[source_id='+s+']' in context for s in ids)
        if not ids:assert not context
        if ids:assert 'You may reject all' in context and 'not universal strategies' in context
        for phase in ['generation','optimization']:
            if phase=='generation':
                text=pm.render_kernel_generation_prompt(problem_description='Offline assembly probe',test_code='def test_kernel(): pass',retrieval_context=context or None)
            else:
                text=pm.render_kernel_optimization_prompt(problem_description='Offline assembly probe',kernel_code='def kernel_function(x): return x',gpu_specs={},roofline={},category='unknown',summary='No synthetic profiling claim',reasoning='Assembly probe only',root_cause={},recommended_fix={},current_best_ms=1.0,error_feedback='LOCAL_FEEDBACK_SENTINEL',experience_context=context or None)
                assert 'LOCAL_FEEDBACK_SENTINEL' in text
            assert all('[source_id='+s+']' in text for s in ids)
            if not ids:assert 'MEMORY_DECISION_JSON' not in text
            path=out/(name+'_'+phase+'.txt');path.write_text(text)
            samples.append({'path':str(path),'phase':phase,'chars':len(text),'sha256':hashlib.sha256(text.encode()).hexdigest(),'source_ids':ids})
    for path in sorted((out/'historical_diagnostic_only').glob('r*_task*.json')):
        q=json.loads(path.read_text());save(path.stem,q['prompt_context'],q)
    # Real runtime binding with a fresh empty store; never imports diagnostics.
    for policy in ['normal','disabled','random']:
        root=out/('private_empty_'+policy);root.mkdir()
        cfg=RunnerConfig(experiment_name='probe',memory_mode='continual',memory_protocol='quality-v5')
        allocation=initialize_run_memory(cfg,root)
        old={k:os.environ.get(k) for k in ['KERNELAGENT_RUN_DIR','KERNELAGENT_MEMORY_NAMESPACE_ID']}
        try:
            os.environ.update(KERNELAGENT_RUN_DIR=str(root.resolve()),KERNELAGENT_MEMORY_NAMESPACE_ID=cfg.memory_namespace_id)
            bridge=MemoryBridge({'mode':'continual','protocol':'quality-v5','run_id':'probe','task_id':1,'store_dir':cfg.memory_dir,'namespace_id':cfg.memory_namespace_id,'retrieval_policy':policy,'prompt_budget_chars':6000})
            context=bridge.build_context(bottleneck_category='unknown')
            save('private_empty_'+policy,context,bridge.retrieval_records[-1])
            (root/'allocation.json').write_text(json.dumps(allocation,indent=2))
        finally:
            for k,v in old.items():
                if v is None:os.environ.pop(k,None)
                else:os.environ[k]=v
    report={'automated_passed':result['passed'],'issues':result['issues'],'samples':samples,'scope':'Offline full-template assembly probes; historical diagnostic contexts are NOT runtime seeds. Optimization assembly reuses diagnostic contexts and is not a new profiling/retrieval experiment. Fresh runtime probes are empty. No model requests or performance claims.','content_review_passed':None}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'automated_passed':report['automated_passed'],'prompt_files':len(samples)}))


if __name__=='__main__':main()
