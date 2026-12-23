"""Single recorded GPU admission observation for future frozen studies.

No waiting, polling, retry, GPU substitution or process control. This is separate
from old frozen runners: it cannot repair or resume their missing observations.
"""
from dataclasses import asdict
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time
from scripts.wait_for_idle_gpu import sample

VERSION = 'recorded-single-gpu-preflight-v1'


class PreflightHold(RuntimeError):
    def __init__(self, certificate):
        self.certificate = certificate
        super().__init__('GPU preflight hold; inspect recorded observation, no automatic retry')


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def reasons(state, max_memory_mib):
    if not isinstance(state, dict) or set(state) != {'memory_mib','utilization','compute_pids'}:
        raise ValueError('Malformed GPU state')
    if (type(state['memory_mib']) is not int or state['memory_mib'] < 0
            or type(state['utilization']) is not int or not 0 <= state['utilization'] <= 100
            or not isinstance(state['compute_pids'], list)
            or any(type(p) is not int or p <= 0 for p in state['compute_pids'])):
        raise ValueError('Invalid GPU observation values')
    return ([key for key, present in (
        ('memory_above_limit', state['memory_mib'] > max_memory_mib),
        ('nonzero_utilization', state['utilization'] != 0),
        ('compute_processes_present', bool(state['compute_pids']))) if present])


def verify(certificate, *, gpu_id, max_memory_mib=512):
    if certificate.get('protocol') != VERSION:
        raise ValueError('Foreign GPU certificate protocol')
    path = Path(certificate['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != certificate['sha256']:
        raise ValueError('Changed GPU observation')
    value = json.loads(path.read_text())
    if (value.get('protocol') != VERSION or value.get('gpu_id') != gpu_id
            or value.get('max_memory_mib') != max_memory_mib):
        raise ValueError('Foreign GPU observation policy')
    if value.get('status') in ('idle','busy'):
        expected = reasons(value['state'], max_memory_mib)
        if value.get('reasons') != expected or (value['status']=='idle') != (not expected):
            raise ValueError('Observation verdict differs from state')
    elif value.get('status') not in ('query_failed','invalid_state'):
        raise ValueError('Incomplete GPU observation')
    return value


def admit_once(gpu_id, output, *, max_memory_mib=512, read=None):
    if type(gpu_id) is not int or gpu_id < 0 or type(max_memory_mib) is not int or max_memory_mib < 0:
        raise ValueError('Invalid GPU admission policy')
    path = Path(output).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reserve first: an existing snapshot cannot earn another hardware query.
    with path.open('x') as handle:
        started = time.monotonic()
        value = dict(protocol=VERSION,gpu_id=gpu_id,max_memory_mib=max_memory_mib,
            started_utc=utc(),status='query_pending',state=None,reasons=[],
            scope='One sample uses two sequential nvidia-smi queries, not an atomic snapshot. PIDs do not establish ownership or latency causality.')
        handle.write(json.dumps(value,indent=2,allow_nan=False)+'\n');handle.flush()
        raw = None
        try:
            raw = (sample if read is None else read)(gpu_id)
            state = asdict(raw)
            # The v1 admission certificate predates GPU identity reporting.
            # Keep its state schema independent of the sampler's UUID field.
            state.pop('uuid', None)
            state['compute_pids'] = list(state['compute_pids'])
            value['state'] = state
            value['reasons'] = reasons(state,max_memory_mib)
            value['status'] = 'busy' if value['reasons'] else 'idle'
        except (subprocess.SubprocessError,OSError) as exc:
            value.update(status='query_failed',error_type=type(exc).__name__)
        except (TypeError,ValueError,KeyError) as exc:
            value.update(status='invalid_state',state=None,error_type=type(exc).__name__,unparsed_state_repr=repr(raw))
        value.update(finished_utc=utc(),elapsed_s=time.monotonic()-started)
        handle.seek(0);handle.truncate();handle.write(json.dumps(value,indent=2,allow_nan=False)+'\n');handle.flush()
    certificate = dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),protocol=VERSION)
    checked = verify(certificate,gpu_id=gpu_id,max_memory_mib=max_memory_mib)
    if checked['status'] != 'idle':
        raise PreflightHold(certificate)
    return certificate
