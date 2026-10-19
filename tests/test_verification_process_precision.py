"""Fresh interpreters must pin reference precision before executing tests."""
import subprocess

from triton_kernel_agent.worker_util import test_subprocess_command as command


def test_fresh_test_interpreter_pins_fp32(monkeypatch, tmp_path):
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    # Check flags in an actual fresh interpreter, without requiring CUDA.
    (tmp_path / 'local_helper.py').write_text('VALUE = 17\n')
    test = tmp_path / 'test.py'
    test.write_text('''import torch, triton
from local_helper import VALUE
assert VALUE == 17
assert not torch.backends.cudnn.allow_tf32
assert not torch.backends.cuda.matmul.allow_tf32
assert torch.get_float32_matmul_precision() == 'highest'
assert triton.knobs.language.fp32_default == 'ieee'
assert __name__ == '__main__'
''')
    result = subprocess.run(command(test), cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_legacy_command_retains_script_execution(monkeypatch, tmp_path):
    monkeypatch.delenv('KERNELAGENT_FAIR_COMPARISON', raising=False)
    test = tmp_path / 'test.py'
    assert command(test)[1:] == [str(test)]
