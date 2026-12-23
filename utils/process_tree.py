"""Signal only snapshotted owned descendants, including new-session GPU children."""
import os
from pathlib import Path


def _stat(pid):
    try:
        fields=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        return int(fields[1]),fields[19]
    except (OSError,ValueError,IndexError):return None


def snapshot_descendants(parent):
    table={int(p.name):_stat(int(p.name)) for p in Path('/proc').iterdir() if p.name.isdigit()}
    owned={parent};changed=True
    while changed:
        more={pid for pid,value in table.items() if value and value[0] in owned}
        changed=bool(more-owned);owned|=more
    return {pid:table[pid][1] for pid in owned if pid!=parent and table.get(pid)}


def signal_snapshot(snapshot,sig):
    for pid,started in snapshot.items():
        current=_stat(pid)
        # A PID recycled during cleanup must never target an unrelated process.
        if current is None or current[1]!=started:continue
        try:os.kill(pid,sig)
        except ProcessLookupError:pass
