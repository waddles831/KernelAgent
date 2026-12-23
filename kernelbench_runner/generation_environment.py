"""Read GPU/toolchain compatibility in a short process, not the generator host."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .generation_control import action, write


def isolated_environment(args, config):
    folder = args.metadata_output.parent / 'generation_environment'
    folder.mkdir(exist_ok=False)
    output = folder / 'environment.json'
    command = [sys.executable, '-m', 'kernelbench_runner.generation_environment',
               '--model', args.model, '--output', str(output)]
    with action('environment_probe', output, config=config):
        with (folder / 'process.log').open('x') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            write(folder / 'process.json', {'pid': process.pid, 'command': command, 'status': 'running'})
            try:
                code = process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                write(folder / 'process.json', {'pid': process.pid, 'command': command, 'status': 'observation_timeout_child_may_be_live'})
                raise RuntimeError(f'Environment probe timeout; inspect original PID {process.pid}')
            write(folder / 'process.json', {'pid': process.pid, 'command': command, 'status': 'terminal', 'exit_code': code})
            if code != 0 or not output.exists():
                raise RuntimeError('Environment probe failed')
        value = json.loads(output.read_text())
        if any(not value.get(key) for key in ('gpu_name', 'torch_version', 'triton_version', 'compatibility_key')):
            raise ValueError('Environment compatibility probe incomplete')
        return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    from kernel_memory.integration import detect_environment
    value = detect_environment(model=args.model)
    with args.output.open('x') as handle:
        json.dump(value, handle, indent=2)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
