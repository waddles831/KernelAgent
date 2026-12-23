"""Allocate private empty run stores; recovery is an explicit same-lineage fork."""
import json
from pathlib import Path
import uuid

OWNER_FILE='memory_owner.json'


def owner(directory,expected_namespace=None):
    directory=Path(directory).resolve();path=directory/OWNER_FILE
    if not path.is_file() or path.is_symlink():raise ValueError('Missing regular run-memory ownership manifest')
    value=json.loads(path.read_text())
    if value.get('store_dir')!=str(directory):raise ValueError('Memory store alias/copy is not an owned run directory')
    if expected_namespace is not None and value.get('namespace_id')!=expected_namespace:raise ValueError('Memory namespace mismatch')
    return value


def create_owner(directory,namespace_id,experiment_name,*,origin_run_dir=None,inherited_from=None,recovery_target=None):
    directory=Path(directory).resolve()
    value={'namespace_id':namespace_id,'origin_experiment_name':experiment_name,
           'origin_run_dir':str(origin_run_dir or directory.parent),'store_dir':str(directory),
           'authorized_recovery_run_dir':str(Path(recovery_target).resolve()) if recovery_target else None,
           'inherited_from':str(inherited_from) if inherited_from else None,'initially_empty':inherited_from is None}
    with (directory/OWNER_FILE).open('x') as f:f.write(json.dumps(value,indent=2)+'\n')
    return value


def initialize_run_memory(config,run_dir):
    """External memory_dir is never a retrieval input to a new experiment."""
    from kernel_memory.store import MemoryStore
    from kernel_memory.quality import consolidate
    run_dir=Path(run_dir).resolve();target=run_dir/'memory';requested=config.memory_dir
    if config.memory_mode=='frozen' or config.memory_snapshot_dir:raise ValueError('Run memory starts empty; shared/frozen snapshots are not runtime inputs')
    source=None;previous=None
    if config.resume_prefix_dir:
        source=Path(config.resume_prefix_dir).resolve()/'memory'
        if not config.memory_namespace_id:raise ValueError('Recovery requires its recorded memory namespace')
        previous=owner(source,config.memory_namespace_id)
        if previous['origin_experiment_name']!=config.experiment_name:raise ValueError('Recovery belongs to a different experimental arm')
        if previous.get('authorized_recovery_run_dir')!=str(run_dir):raise ValueError('This checkpoint was not prepared for this recovery destination')
        namespace=config.memory_namespace_id
    else:
        # A copied config, even one containing an old UUID/path, starts a NEW
        # independent namespace unless it is an explicit reviewed recovery.
        namespace=uuid.uuid4().hex
        if config.infrastructure_revalidation_manifest:
            # A fresh empty replacement store preserves lineage, never old
            # timing-dependent summaries. The original store stays untouched.
            from kernelbench_runner.resume_prefix import effective_campaign_config, _sha
            manifest_path = Path(config.infrastructure_revalidation_manifest).resolve()
            manifest = json.loads(manifest_path.read_text())
            item = manifest['runs'][config.experiment_name]
            plan = json.loads((manifest_path.parent/'plan.json').read_text())
            entry = next(e for e in plan['runs'] if e['name'] == config.experiment_name)
            effective_campaign_config(manifest_path.parent, entry)
            if run_dir != Path(item['run_dir']).resolve():
                raise ValueError('Revalidation memory destination mismatch')
            original_store = Path(item['original_run_dir'])/'memory'
            if _sha(original_store/OWNER_FILE) != item['original_memory_owner_sha256']:
                raise ValueError('Original memory owner changed')
            original_owner = owner(original_store, item['namespace_id'])
            if original_owner['origin_experiment_name'] != config.experiment_name:
                raise ValueError('Revalidation memory belongs to another arm')
            namespace = item['namespace_id']
    target.mkdir(exist_ok=False,mode=0o700)
    value=create_owner(target,namespace,config.experiment_name,
                       origin_run_dir=previous['origin_run_dir'] if previous else run_dir,inherited_from=source)
    config.memory_namespace_id=namespace;config.memory_dir=str(target);config.memory_snapshot_dir=None
    if source is not None:
        prefix=[json.loads(l) for l in (Path(config.resume_prefix_dir)/'task_results.jsonl').read_text().splitlines() if l.strip()]
        allowed={r['task_id'] for r in prefix};old=MemoryStore(source,read_only=True,namespace_id=namespace);new=MemoryStore(target,namespace_id=namespace)
        for records,append in [(old.read_task_results(),new.append_task_results),(old.read_attempts(),new.append_attempts),(old.read_retrievals(),new.append_retrievals)]:
            if any(r.get('task_id') not in allowed for r in records):raise ValueError('Recovery memory contains uncommitted/future tasks')
            append(records)
        consolidate(new)
        retained={r.get('experience',{}).get('experience_id') for r in new.read_attempts()}
        new.append_verifications([v for v in old.read_verifications() if v.get('experience_id') in retained])
        from kernel_memory.online_distillation import copy_prefix
        copy_prefix(old, new, allowed)
    return dict(value,requested_legacy_memory_dir=requested,allocation='same_lineage_recovery' if source else 'new_private_empty_store')
