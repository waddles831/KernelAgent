from triton_kernel_agent.worker import VerificationWorker, without_unused_reference_harness

HARNESS = '''
import torch
import torch.nn as nn
class Model(nn.Module):
    def forward(self, x): return torch.relu(x)
def get_inputs(): return []
def get_init_inputs(): return []
def test_kernel(): return Model()(*get_inputs())
if __name__ == '__main__':
    test_kernel()
'''

def scan(source, monkeypatch):
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    return VerificationWorker.__new__(VerificationWorker)._detect_pytorch_compute(source)

def test_unused_reference_is_not_candidate_compute(monkeypatch):
    source = HARNESS + '\ndef kernel_function(x): return x\n'
    assert scan(source, monkeypatch) is None
    assert 'class Model' in source
    assert 'class Model' not in without_unused_reference_harness(source)

def test_reference_called_by_candidate_stays_prohibited(monkeypatch):
    for body in ('return Model()(x)', 'return helper(x)', 'return torch.relu(x)'):
        source = HARNESS + '\ndef helper(x): return Model()(x)\ndef kernel_function(x): ' + body
        assert scan(source, monkeypatch)

def test_top_level_compute_remains_prohibited(monkeypatch):
    assert scan(HARNESS + '\ny = torch.relu(torch.ones(1))\ndef kernel_function(x): return x', monkeypatch)

def test_legacy_scan_unchanged(monkeypatch):
    monkeypatch.delenv('KERNELAGENT_FAIR_COMPARISON', raising=False)
    assert VerificationWorker.__new__(VerificationWorker)._detect_pytorch_compute(
        HARNESS + '\ndef kernel_function(x): return x')

def test_import_time_harness_side_effects_remain_prohibited(monkeypatch):
    for reference in (
        'class Model(nn.Module):\n    y = torch.relu(torch.ones(1))\n',
        'def test_kernel(x=torch.relu(torch.ones(1))): pass\n',
        '@torch.relu(torch.ones(1))\ndef test_kernel(): pass\n',
    ):
        assert scan('import torch\nimport torch.nn as nn\n' + reference + '\ndef kernel_function(x): return x', monkeypatch)

def test_run_tests_harness_does_not_keep_reference_alive(monkeypatch):
    source = HARNESS.replace('test_kernel', 'run_tests') + '\ndef kernel_function(x): return x\n'
    assert scan(source, monkeypatch) is None
    assert scan(source.replace('return x', 'return helper(x)') + '\ndef helper(x): return run_tests()', monkeypatch)

def test_main_guard_else_is_not_discarded(monkeypatch):
    source = 'import torch\ndef kernel_function(x): return x\nif __name__ == "__main__":\n    pass\nelse:\n    torch.relu(torch.ones(1))\n'
    assert scan(source, monkeypatch)


def test_unused_alias_and_arbitrary_test_name(monkeypatch):
    source = HARNESS.replace('test_kernel', 'custom_self_check')
    source += '\ntest_kernel = custom_self_check\nother_alias = test_kernel\ndef kernel_function(x): return x\n'
    assert scan(source, monkeypatch) is None
    for target in ('test_kernel', 'other_alias', 'custom_self_check'):
        assert scan(source.replace('return x', 'return ' + target + '()'), monkeypatch)


def test_import_time_annotations_and_class_bases_stay_checked(monkeypatch):
    for definition in (
        'def arbitrary(x: torch.relu(torch.ones(1))): pass',
        'class Arbitrary(torch.relu(torch.ones(1))): pass',
    ):
        assert scan('import torch\n' + definition + '\ndef kernel_function(x): return x', monkeypatch)
