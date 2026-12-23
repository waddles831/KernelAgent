import json

import pytest

from kernelbench_runner.resume_prefix import seed_prefix


def make_prefix(tmp_path, ids):
    root=tmp_path/'prefix'
    rows=[{'task_id':t,'evaluation_status':'passed'} for t in ids]
    for row in rows:
        path=root/'kernels'/f"{row['task_id']:03d}_task"
        path.mkdir(parents=True)
        (path/'task_result.json').write_text(json.dumps(row))
    (root/'task_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return root


def test_prefix_preserves_evidence_and_returns_only_completed_ids(tmp_path):
    source=make_prefix(tmp_path,[1,2]);dest=tmp_path/'new';dest.mkdir()
    before=(source/'task_results.jsonl').read_bytes()
    assert seed_prefix(source,dest,[1,2,3])=={1,2}
    assert (dest/'task_results.jsonl').read_bytes()==before
    assert (dest/'kernels/001_task').is_symlink()
    assert not (dest/'kernels/003_task').exists()
    assert (source/'task_results.jsonl').read_bytes()==before


def test_prefix_rejects_nonprefix_and_conflicting_artifact(tmp_path):
    source=make_prefix(tmp_path,[1,2]);dest=tmp_path/'new';dest.mkdir()
    with pytest.raises(ValueError,match='initial selected'):
        seed_prefix(source,dest,[2,1,3])
    (source/'kernels/002_task/task_result.json').write_text(json.dumps({'task_id':2,'evaluation_status':'oom'}))
    with pytest.raises(ValueError,match='disagreement'):
        seed_prefix(source,dest,[1,2,3])
    assert not (dest/'task_results.jsonl').exists()


def test_missing_prefix_is_a_noop(tmp_path):
    assert seed_prefix(None,tmp_path,[1,2])==set()


def test_versioned_prefix_cannot_relabel_old_protocol(tmp_path):
    source=make_prefix(tmp_path,[1]);dest=tmp_path/'new';dest.mkdir()
    identity={'evaluation_protocol':'semantic-v3','memory_protocol':'quality-v5'}
    with pytest.raises(ValueError,match='Missing prefix protocol'):
        seed_prefix(source,dest,[1],required_protocols=identity)
    (source/'prefix_protocols.json').write_text(json.dumps(dict(identity,evaluation_protocol='semantic-v2')))
    with pytest.raises(ValueError,match='protocol mismatch'):
        seed_prefix(source,dest,[1],required_protocols=identity)
    assert not (dest/'task_results.jsonl').exists()
    (source/'prefix_protocols.json').write_text(json.dumps(identity))
    assert seed_prefix(source,dest,[1],required_protocols=identity)=={1}
