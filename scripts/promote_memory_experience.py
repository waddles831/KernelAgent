"""Audit repeat artifacts and append a condition-specific verification record."""
import argparse
import json
from pathlib import Path
from kernel_memory.experience_v5 import promotion


def main():
    p=argparse.ArgumentParser();p.add_argument('--store',type=Path,required=True);p.add_argument('--experience-id',required=True);p.add_argument('--repeat-manifest',type=Path,required=True);a=p.parse_args()
    from kernel_memory.store import MemoryStore
    store=MemoryStore(a.store);records=store.read_attempts()
    experience=next(r['experience'] for r in records if (r.get('experience') or {}).get('experience_id')==a.experience_id)
    repeats=json.loads(a.repeat_manifest.read_text());audit=promotion(experience,repeats)
    store.append_verifications([{'experience_id':a.experience_id,'repeat_evidence':repeats,'audit':audit}])
    print(json.dumps(audit));return 0 if audit['reliable_gain_established'] else 1


if __name__=='__main__':raise SystemExit(main())
