"""CPU-only memory quality audit; archival replay never seeds formal runs."""
import argparse
import json
from pathlib import Path
from kernel_memory.features import extract_task_features
from kernel_memory.runtime import probe
from kernel_memory.quality import enrich_features


def audit_factories(dataset, output):
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted(dataset.glob('*.py'),key=lambda p:int(p.name.split('_')[0])):
        try:
            runtime=probe(path)
            features=enrich_features(extract_task_features(path),path.read_text(),runtime)
            rows.append({'task_id':int(path.name.split('_')[0]),'task_features':features})
        except Exception as e:
            rows.append({'task_id':int(path.name.split('_')[0]),'error':f'{type(e).__name__}: {e}'})
    result={'tasks':rows,'missing_labels':[r['task_id'] for r in rows if not r.get('task_features',{}).get('op_hints')],
            'factory_errors':[r for r in rows if r.get('error')],
            'scope':'Trusted task factory metadata under FakeTensorMode; no forward execution, GPU timing, or API calls.'}
    (output/'task_factory_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def replay_archive(pilot, output, features_by_id):
    from kernelbench_runner.runner import _ingest_task_memory
    from kernel_memory.store import MemoryConfig,MemoryStore
    from kernel_memory.integration import MemoryBridge
    source=pilot/'experiments/r01_o_plus_m_plus'
    source_results=[json.loads(l) for l in (source/'task_results.jsonl').read_text().splitlines()]
    # A new sandbox store, never the old or future formal memory directory.
    store_path=output/'archive_sandbox'
    if store_path.exists():raise ValueError('Archive sandbox already exists; choose a new output directory')
    store=MemoryStore(store_path);config=MemoryConfig(mode='continual',protocol='quality-v2',store_dir=str(store_path),record_generation_traces=True,prompt_budget_chars=6000)
    rows=[]
    for result in source_results:
        tid=result['task_id'];features=features_by_id[tid];directory=output/f'task_{tid}';directory.mkdir()
        original=json.loads(Path(result['artifacts']['memory_config']).read_text())
        original.update(protocol='quality-v2',task_features=features,store_dir=str(store_path),snapshot_dir=None,prompt_budget_chars=6000)
        mc=directory/'memory_config.json';mc.write_text(json.dumps(original));result['artifacts']['memory_config']=str(mc)
        compatibility=result['metadata']['optimization'].get('memory',{}).get('compatibility')
        if not compatibility:
            from kernel_memory.features import compatibility_from_environment
            bench=result['metadata']['benchmark']['metadata'];compatibility=compatibility_from_environment(gpu_name=bench['gpu'],torch_version=bench['torch_version'],triton_version=bench['triton_version'])
        bridge=MemoryBridge({**original,'run_id':'archive_validation','task_id':tid,'task_features':features,'compatibility':compatibility})
        context=bridge.build_context(bottleneck_category='unknown')
        for retrieval in bridge.retrieval_records:
            refs={r['record_id']:r for r in store.read_task_results()+store.read_attempts()}
            for item in retrieval['retrieved']:
                for ref in item['evidence_ids']:
                    assert ref in refs and refs[ref]['task_id']<tid
                assert f"[source_id={item['source_id']}]" in context
        (directory/'context.txt').write_text(context)
        info=_ingest_task_memory(memory_config=config,run_id='archive_validation',task_id=tid,task_name=result['task_name'],task_path=Path(features['source_path']),result_dict=result,agent_metadata=result['metadata']['kernelagent'],optimization_metadata=result['metadata']['optimization'],compatibility=compatibility,write_store=store)
        rows.append({'task_id':tid,'context_chars':len(context),'memory':info,'after_memory_version':store.memory_version()})
    attempts=store.read_attempts();opt=[a for a in attempts if a['phase']=='optimization']
    audit={'tasks':rows,'optimization_attempts':len(opt),'measured_optimization_attempts':sum(a['measurement']['available'] for a in opt),
           'verified_programs_with_code':sum(bool(r.get('code_evidence')) for r in store.read_task_results()),
           'summaries':len(store.read_summaries()),'contexts_with_code':sum('actual code excerpt' in (output/f'task_{r["task_id"]}/context.txt').read_text() for r in rows),
           'issues':[],'scope':'Archive evidence replay into a disposable empty sandbox, not a new agent experiment and not proof of memory performance benefit. Historical optimizer attempts lack per-attempt exact code export; new export is covered separately.'}
    (output/'archive_replay_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',required=True,type=Path);parser.add_argument('--output',required=True,type=Path);parser.add_argument('--archive-pilot',type=Path);a=parser.parse_args()
    report=audit_factories(a.dataset,a.output)
    assert len(report['tasks'])==100 and not report['missing_labels'] and not report['factory_errors']
    if a.archive_pilot:
        audit=replay_archive(a.archive_pilot,a.output,{r['task_id']:r['task_features'] for r in report['tasks']})
        print(json.dumps({k:v for k,v in audit.items() if k!='tasks'}))
    print('All 100 task factories have operator hints and observed input descriptors.')

if __name__=='__main__':main()
