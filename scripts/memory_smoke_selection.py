"""Pin archived control candidates for the fixed diagnostic smoke, no generation."""
import hashlib
import json
from pathlib import Path
import shutil


def prepare_smoke_candidates(baseline,diagnostic,output):
    baseline,diagnostic,output=map(Path,(baseline,diagnostic,output))
    selection=json.loads((diagnostic/'plan.json').read_text())['task_ids']
    if len(selection)!=16 or selection!=sorted(set(selection)):
        raise ValueError('Diagnostic smoke requires the original 16 ascending tasks')
    plan=json.loads((baseline/'plan.json').read_text())
    arm=next(r for r in plan['runs'] if not r['optimize'] and r['memory_mode']=='off')
    cfg=json.loads(Path(arm['config']).read_text())
    # This canonical archived control prefix contains the original candidates,
    # not optimizer winners or a collection selected by measured performance.
    source=Path(cfg['resume_prefix_dir'])/'kernels'
    paths=[]
    for tid in selection:
        matches=list(source.glob(f'{tid:03d}_*/kernel_function.py'))
        if len(matches)!=1:raise ValueError(f'Expected one fixed candidate for task {tid}; no regeneration permitted')
        paths.append((tid,matches[0]))
    output.mkdir(parents=True,exist_ok=False);rows=[]
    for tid,path in paths:
        target=output/path.parent.name/'kernel_function.py';target.parent.mkdir();shutil.copy2(path,target)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
        rows.append({'task_id':tid,'source':str(path),'pinned':str(target),'sha256':digest})
    manifest=json.loads((baseline/'task_type_manifest.json').read_text())['tasks']
    selected_groups=sorted({r['operator_group'] for r in manifest if r['task_id'] in selection})
    return {'task_ids':selection,'selection_source':str(diagnostic/'plan.json'),
            'selection_source_sha256':hashlib.sha256((diagnostic/'plan.json').read_bytes()).hexdigest(),
            'candidate_source':str(source),'candidates':rows,'operator_groups':selected_groups,
            'uncovered_operator_groups':sorted({r['operator_group'] for r in manifest}-set(selected_groups)),
            'generated_new_candidates':False,'formal_memory_seed':False}
