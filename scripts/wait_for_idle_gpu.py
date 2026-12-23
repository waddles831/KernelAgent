"""Require consecutive quiet samples before launching GPU benchmark work."""
import argparse
from dataclasses import dataclass
import subprocess
import time


@dataclass(frozen=True)
class GPUState:
    memory_mib: int
    utilization: int
    compute_pids: tuple[int, ...]
    uuid: str | None = None


def sample(gpu):
    def query(fields):
        result = subprocess.run(
            ['nvidia-smi', '-i', str(gpu), *fields, '--format=csv,noheader,nounits'],
            check=True, capture_output=True, text=True, timeout=15)
        return result.stdout.strip()
    raw = query(['--query-gpu=uuid,memory.used,utilization.gpu'])
    uuid, memory, utilization = (part.strip() for part in raw.split(','))
    processes = query(['--query-compute-apps=pid'])
    return GPUState(int(memory), int(utilization), tuple(int(pid.strip()) for pid in processes.splitlines() if pid.strip()), uuid)


def next_streak(streak, state, max_memory_mib):
    quiet = (state is not None and state.memory_mib <= max_memory_mib
             and state.utilization == 0 and not state.compute_pids)
    return streak + 1 if quiet else 0


def wait_for_idle(gpu, timeout_s, confirmations=4, max_memory_mib=512,
                  read=sample, clock=time.monotonic, sleep=time.sleep, on_sample=None):
    deadline = clock() + timeout_s
    streak = 0
    while True:
        try:
            state = read(gpu)
            detail = f'memory={state.memory_mib}MiB util={state.utilization}% compute_pids={list(state.compute_pids)}'
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            state = None
            detail = f'query failed: {type(exc).__name__}'
        streak = next_streak(streak, state, max_memory_mib)
        if on_sample is not None:
            on_sample(state,streak,confirmations)
        print(f'[GPU {gpu}] {detail}; quiet samples={streak}/{confirmations}', flush=True)
        if streak >= confirmations:
            return
        remaining = deadline - clock()
        if remaining < 60:
            raise TimeoutError(f'GPU {gpu} did not sustain idle samples within {timeout_s}s')
        sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', required=True, type=int)
    parser.add_argument('--timeout-s', required=True, type=int)
    parser.add_argument('--confirmations', type=int, default=4)
    parser.add_argument('--max-memory-mib', type=int, default=512)
    args = parser.parse_args()
    if args.timeout_s <= 0 or args.confirmations <= 0 or args.max_memory_mib < 0:
        parser.error('timeout and confirmations must be positive; memory must be nonnegative')
    try:
        wait_for_idle(args.gpu, args.timeout_s, args.confirmations, args.max_memory_mib)
    except TimeoutError as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
