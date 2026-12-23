import json
from pathlib import Path
import pytest
from kernelbench_runner.config import RunnerConfig
from kernel_memory.ownership import initialize_run_memory,owner
from kernel_memory.store import MemoryStore
from kernel_memory.integration import MemoryBridge


def setup_run(root,name='arm',**kwargs):
    root.mkdir(parents=True)
    config=RunnerConfig(experiment_name=name,memory_mode='continual',memory_protocol='quality-v5',**kwargs)
    allocation=initialize_run_memory(config,root)
    return config,MemoryStore(config.memory_dir,namespace_id=config.memory_namespace_id),allocation


def test_same_legacy_path_and_copied_uuid_never_share_history(tmp_path):
    external=tmp_path/'global_memory';external.mkdir();(external/'attempts.jsonl').write_text('foreign external data')
    a,sa,_=setup_run(tmp_path/'first'/'arm',memory_dir=str(external))
    sa.append_task_results([{'run_id':'arm','task_id':1,'kind':'task_result'}])
    b,sb,allocation=setup_run(tmp_path/'second'/'arm',memory_dir=str(external),memory_namespace_id=a.memory_namespace_id)
    assert a.memory_namespace_id!=b.memory_namespace_id
    assert Path(a.memory_dir)!=Path(b.memory_dir)
    assert sb.read_task_results()==[] and sb.read_attempts()==[]
    assert len(sa.read_task_results())==1 and allocation['initially_empty']
    assert (external/'attempts.jsonl').read_text()=='foreign external data'
    assert Path(b.memory_dir)==tmp_path/'second'/'arm'/'memory'


def test_runtime_rejects_copied_payload_before_reading_another_run(tmp_path,monkeypatch):
    a,sa,_=setup_run(tmp_path/'first')
    b,sb,_=setup_run(tmp_path/'second')
    monkeypatch.setenv('KERNELAGENT_RUN_DIR',str(tmp_path/'second'));monkeypatch.setenv('KERNELAGENT_MEMORY_NAMESPACE_ID',b.memory_namespace_id)
    with pytest.raises(ValueError,match='runtime namespace'):
        MemoryBridge({'mode':'continual','protocol':'quality-v5','store_dir':a.memory_dir,'namespace_id':a.memory_namespace_id,'run_id':'arm'})
    bridge=MemoryBridge({'mode':'continual','protocol':'quality-v5','store_dir':b.memory_dir,'namespace_id':b.memory_namespace_id,'run_id':'arm','task_id':1})
    assert bridge.build_context(bottleneck_category='unknown')==''
    assert bridge.retrieval_records[-1]['memory_namespace_id']==b.memory_namespace_id


def test_run_rejects_snapshot_inputs_and_foreign_record_injection(tmp_path):
    with pytest.raises(ValueError,match='initially empty'):
        RunnerConfig(memory_mode='frozen',memory_snapshot_dir='/other').validate()
    config,store,_=setup_run(tmp_path/'run')
    with pytest.raises(ValueError):store.append_attempts([{'run_id':'other','task_id':1}])
    with pytest.raises(ValueError):store.append_attempts([{'run_id':'arm','task_id':1,'memory_namespace_id':'another-namespace'}])
    assert store.read_attempts()==[]
    (Path(config.memory_dir)/'attempts.jsonl').write_text(json.dumps({'task_id':1,'memory_namespace_id':'other'})+'\n')
    with pytest.raises(ValueError,match='Foreign'):store.read_attempts()


def test_only_prepared_same_lineage_prefix_can_enter_recovery(tmp_path):
    from scripts.supervise_semantic_validation import prefix_memory
    first,store,_=setup_run(tmp_path/'original')
    store.append_task_results([{'run_id':'arm','task_id':i,'kind':'task_result'} for i in (1,2)])
    store.append_attempts([{'run_id':'arm','task_id':i,'kind':'attempt','phase':'generation','experience':{'experience_id':f'e{i}'}} for i in (1,2)])
    store.append_verifications([{'experience_id':f'e{i}'} for i in (1,2)])
    prefix=tmp_path/'checkpoint';prefix.mkdir();(prefix/'task_results.jsonl').write_text('{"task_id":1}\n')
    destination=tmp_path/'recovery';destination.mkdir()
    prefix_memory(first.memory_dir,prefix/'memory',[1],namespace_id=first.memory_namespace_id,recovery_target=destination)
    cfg=RunnerConfig(experiment_name='arm',memory_mode='continual',memory_protocol='quality-v5',memory_namespace_id=first.memory_namespace_id,resume_prefix_dir=str(prefix))
    allocation=initialize_run_memory(cfg,destination)
    recovered=MemoryStore(cfg.memory_dir,namespace_id=cfg.memory_namespace_id)
    assert [x['task_id'] for x in recovered.read_task_results()]==[1]
    assert [r['task_id'] for r in recovered.read_attempts()]==[1] and len(store.read_task_results())==2
    assert [r['experience_id'] for r in recovered.read_verifications()]==['e1']
    assert cfg.memory_namespace_id==first.memory_namespace_id and allocation['allocation']=='same_lineage_recovery'
    wrong=tmp_path/'copied-recovery';wrong.mkdir()
    with pytest.raises(ValueError,match='not prepared'):
        initialize_run_memory(RunnerConfig(experiment_name='arm',memory_mode='continual',memory_namespace_id=first.memory_namespace_id,resume_prefix_dir=str(prefix)),wrong)
    assert not (wrong/'memory').exists()
    from kernel_memory.source_implementation import lineage_roots
    assert lineage_roots(recovered) == [destination.resolve(), prefix.resolve(), Path(first.memory_dir).resolve().parent]
    checkpoint_owner = prefix/'memory'/'memory_owner.json'
    manifest = json.loads(checkpoint_owner.read_text())
    manifest['authorized_recovery_run_dir'] = str(wrong)
    checkpoint_owner.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Unauthorized'):
        lineage_roots(recovered)


def test_owned_store_cannot_be_rehomed_or_symlink_foreign_files(tmp_path):
    config,store,_=setup_run(tmp_path/'run')
    external=tmp_path/'external.jsonl';external.write_text('{"memory_namespace_id":"other"}\n')
    (Path(config.memory_dir)/'attempts.jsonl').symlink_to(external)
    with pytest.raises(ValueError,match='symlink'):store.read_attempts()
    with pytest.raises(ValueError,match='symlink'):store.append_attempts([{'run_id':'arm','task_id':1}])


def test_disabled_selector_does_not_read_memory_records():
    from kernel_memory.retrieval import retrieve_measured
    class Forbidden:
        def __getattr__(self,name):raise AssertionError('disabled read: '+name)
    items,stats=retrieve_measured(Forbidden(),compatibility={},task_features={},bottleneck_category='unknown',current_task_id=1,retrieval_policy='disabled')
    assert items==[] and stats['disabled_no_store_read']


def test_recovery_controller_uses_effective_owned_path_not_stale_config(tmp_path):
    from scripts.supervise_semantic_validation import prepare_recovery
    from kernelbench_runner.resume_prefix import seed_prefix
    from utils.protocol_contract import prefix_identity
    original=tmp_path/'arm';cfg,store,_=setup_run(original)
    cfg.output_root=str(tmp_path)
    cfg.task_ids=[1,2,3]
    store.append_task_results([{'run_id':'arm','task_id':i,'kind':'task_result'} for i in (1,2)])
    score={'task_id':1,'agent_success':True,'metadata':{'optimization':{'success':True,'optimized':True,'total_rounds':3}}}
    task=original/'kernels/001_task';task.mkdir(parents=True);(task/'task_result.json').write_text(json.dumps(score))
    failed=original/'kernels/002_task/kernel_function.py';failed.parent.mkdir();failed.write_text('saved original candidate')
    (original/'config.json').write_text(json.dumps(cfg.public_dict()))
    foreign=tmp_path/'foreign';foreign.mkdir();(foreign/'attempts.jsonl').write_text('must not be read')
    from dataclasses import asdict
    requested=asdict(cfg);requested.update(memory_dir=str(foreign),memory_namespace_id=None)
    controller=tmp_path/'controller.json';controller.write_text(json.dumps(requested));campaign=tmp_path/'campaign';campaign.mkdir()
    timeout={'prefix':[score],'run':original,'kernel':failed,'task_id':2,'health':{},'failed_result':{'task_id':2},'failures':[]}
    path=prepare_recovery(campaign,controller,timeout,1);recovered=RunnerConfig.from_json(path)
    assert recovered.memory_namespace_id==cfg.memory_namespace_id
    target=recovered.resolved_output_root()/recovered.experiment_name;target.mkdir(parents=True)
    initialize_run_memory(recovered,target)
    assert seed_prefix(recovered.resume_prefix_dir,target,[1,2,3],required_protocols=prefix_identity(recovered))=={1}
    assert [r['task_id'] for r in MemoryStore(recovered.memory_dir).read_task_results()]==[1]
    assert (foreign/'attempts.jsonl').read_text()=='must not be read'


def test_unbound_memory_has_no_repository_global_fallback():
    from kernel_memory.store import MemoryConfig
    assert RunnerConfig().memory_dir is None
    with pytest.raises(ValueError,match='bound'):MemoryConfig(mode='continual').retrieval_dir()
