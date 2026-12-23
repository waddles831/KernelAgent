import hashlib
import json
import pytest
from scripts.memory_smoke_selection import prepare_smoke_candidates

IDS=[1,5,40,42,47,49,63,64,82,83,88,89,95,97,98,99]


def archive(tmp_path):
    base=tmp_path/'base';base.mkdir();diag=tmp_path/'diagnostic';diag.mkdir()
    (diag/'plan.json').write_text(json.dumps({'task_ids':IDS}))
    cfg=base/'control.json';cfg.write_text(json.dumps({'resume_prefix_dir':str(base/'prefix')}))
    (base/'plan.json').write_text(json.dumps({'runs':[{'optimize':False,'memory_mode':'off','config':str(cfg)}]}))
    (base/'task_type_manifest.json').write_text(json.dumps({'tasks':[{'task_id':i,'operator_group':'selected' if i in IDS else 'uncovered'} for i in range(1,101)]}))
    for tid in IDS:
        p=base/'prefix/kernels'/f'{tid:03d}_task/kernel_function.py';p.parent.mkdir(parents=True);p.write_text(f'def kernel_function(x): return x+{tid}')
    return base,diag


def test_pins_all_original_candidates_in_fixed_diagnostic_order(tmp_path):
    base,diag=archive(tmp_path);report=prepare_smoke_candidates(base,diag,tmp_path/'pinned')
    assert report['task_ids']==IDS and not report['generated_new_candidates']
    assert report['uncovered_operator_groups']==['uncovered']
    for row in report['candidates']:
        from pathlib import Path
        assert row['sha256']==hashlib.sha256(Path(row['pinned']).read_bytes()).hexdigest()
        assert Path(row['pinned']).read_bytes()==Path(row['source']).read_bytes()


def test_missing_candidate_aborts_instead_of_regenerating_or_partially_pinning(tmp_path):
    base,diag=archive(tmp_path);(base/'prefix/kernels/099_task/kernel_function.py').unlink()
    with pytest.raises(ValueError,match='no regeneration'):prepare_smoke_candidates(base,diag,tmp_path/'pinned')
    assert not (tmp_path/'pinned').exists()
