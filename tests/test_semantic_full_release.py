import hashlib
import json

import pytest
from scripts.experiment_hold import assert_launch_allowed
from scripts.launch_semantic_full_after_review import approved, content_manifest


def write(p,r):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(r))


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def test_reviewed_batch_release_keeps_legacy_and_other_batches_held(tmp_path):
    root=tmp_path/'root';batch=tmp_path/'new_full'
    write(root/'runs/experiment_hold_eval_v2.json',{'automatic_restart_allowed':False})
    audit=tmp_path/'audit.json';write(audit,{'passed':True})
    review=tmp_path/'review.json';write(review,{'passed':True,'audit_sha256':sha(audit)})
    write(root/'runs/semantic_v2_launch_release.json',{'passed':True,'batch':str(batch),
          'review':str(review),'review_sha256':sha(review),'audit':str(audit),'audit_sha256':sha(audit)})
    assert_launch_allowed(root,batch)
    with pytest.raises(RuntimeError):assert_launch_allowed(root)
    with pytest.raises(RuntimeError):assert_launch_allowed(root,tmp_path/'legacy')
    write(audit,{'passed':True,'changed':True})
    with pytest.raises(RuntimeError):assert_launch_allowed(root,batch)


def test_actual_content_fingerprint_and_findings_required(tmp_path):
    cp=tmp_path/'config.json';run=tmp_path/'experiments/smoke';run.mkdir(parents=True)
    prompt=run/'opt_prompt.txt';prompt.write_text('actual prompt')
    write(cp,{'output_root':str(run.parent),'experiment_name':'smoke','memory_dir':str(tmp_path/'memory')})
    _,digest=content_manifest(cp);audit=tmp_path/'audit.json';write(audit,{'passed':True})
    review={'passed':True,'audit_sha256':sha(audit),'content_sha256':digest,'findings':['reviewed actual content']}
    assert approved(review,audit,digest)
    assert not approved({**review,'findings':[]},audit,digest)
    prompt.write_text('changed prompt');_,changed=content_manifest(cp)
    assert not approved(review,audit,changed)
    assert not approved({**review,'passed':False},audit,digest)
