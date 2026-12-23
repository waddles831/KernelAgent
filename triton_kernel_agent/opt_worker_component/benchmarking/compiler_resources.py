"""Capture actual probe launches, outside benchmark timing; no extra execution."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from pathlib import Path
import re

VERSION = 'invoked-compiler-resources-v1'


@lru_cache(maxsize=1)
def unit_provenance():
    import triton
    path = Path(triton.__file__).parent / 'backends/nvidia/driver.c'
    data = path.read_bytes() if path.exists() else b''
    confirmed = bool(re.search(rb'cuFuncGetAttribute\(&n_spills,\s*CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,\s*fun\)\);\s*n_spills\s*/=\s*4;', data))
    return {'triton_version': triton.__version__, 'driver_source_sha256': hashlib.sha256(data).hexdigest() if data else None,
            'cuda_local_words_confirmed': confirmed}


@contextmanager
def capture_launches(source, *, jit_class=None, provenance=None, limit=32):
    if jit_class is None:
        from triton.runtime.jit import JITFunction
        jit_class = JITFunction
    provenance = unit_provenance() if provenance is None else provenance
    report = {'version': VERSION, 'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
              'status': 'no_triton_launches', 'launches': [], 'metadata_errors': [],
              'capture_truncated': False, 'units_provenance': provenance,
              'local_memory_unit': 'bytes_per_thread_static_footprint_not_dynamic_traffic',
              'scope': 'Execution probe only, not the timed trace. Autotune may invoke multiple configurations. Local footprint is not dynamic spill traffic, occupancy or proof of latency causality.'}
    original = jit_class.run
    seen = {}
    retained = []  # Prevent compiled-object id reuse during this probe.

    def observed(self, *args, **kwargs):
        compiled = original(self, *args, **kwargs)
        if kwargs.get('warmup', False):
            return compiled
        try:
            key = (self.__name__, id(compiled))
            if key in seen:
                seen[key]['probe_invocations'] += 1
                return compiled
            if len(report['launches']) >= limit:
                report['capture_truncated'] = True
                return compiled
            metadata = compiled.metadata
            backend = getattr(getattr(metadata, 'target', None), 'backend', None)
            raw = getattr(compiled, 'n_spills', None)
            words = raw if backend == 'cuda' and provenance['cuda_local_words_confirmed'] else None
            row = {'kernel': self.__name__, 'compiled_hash': getattr(compiled, 'hash', None),
                   'backend': backend, 'registers_per_thread': getattr(compiled, 'n_regs', None),
                   'raw_n_spills': raw, 'local_memory_words_per_thread': words,
                   'local_memory_bytes_per_thread': words * 4 if isinstance(words, int) else None,
                   'shared_bytes': getattr(metadata, 'shared', None),
                   'num_warps': getattr(metadata, 'num_warps', None),
                   'num_stages': getattr(metadata, 'num_stages', None), 'probe_invocations': 1}
            report['launches'].append(row); seen[key] = row
            retained.append(compiled)
        except Exception as exc:
            report['metadata_errors'].append(type(exc).__name__ + ': ' + str(exc)[:200])
        return compiled

    jit_class.run = observed
    try:
        yield report
    finally:
        jit_class.run = original
        report['status'] = 'partial' if report['metadata_errors'] or report['capture_truncated'] else (
            'observed' if report['launches'] else 'no_triton_launches')


def format_resources(report, source, *, expected_sha256=None):
    if not report:
        return 'Candidate compiler resources unavailable.'
    expected = hashlib.sha256(source.encode()).hexdigest() if source is not None else expected_sha256
    if not expected or report.get('source_sha256') != expected:
        return 'Candidate compiler resources unavailable: source hash mismatch.'
    lines = [f"Candidate compilation: {report['status']} (probe, not timed trace)."]
    for row in report.get('launches', [])[:8]:
        lines.append(f"{row['kernel']}: regs/thread={row.get('registers_per_thread')}, local bytes/thread={row.get('local_memory_bytes_per_thread')}, shared bytes={row.get('shared_bytes')}.")
    if len(report.get('launches', [])) > 8 or report.get('capture_truncated'):
        lines.append('Partial table; consult complete archived capture and truncation status.')
    lines.append('Unknown values stay unknown. Local footprint is not dynamic traffic. Fewer allocated registers do not prove lower resource pressure. Parent resources are not inferred.')
    return '\n'.join(lines)
