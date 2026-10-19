"""Regression for analysis snippets preceding a complete kernel response."""
from unittest.mock import Mock

import pytest

from triton_kernel_agent.worker import VerificationWorker


@pytest.mark.parametrize('multiple_tests', [False, True])
def test_refinement_selects_complete_kernel_after_analysis(multiple_tests):
    worker = VerificationWorker.__new__(VerificationWorker)
    worker.provider = object()
    worker.logger = Mock()
    worker.openai_model = 'deepseek-flash'
    worker.history = []
    worker.prompt_manager = Mock()
    worker.no_cusolver = False
    worker._has_multiple_tests = multiple_tests
    code = 'def kernel_function(x):\n    return x\n'
    worker._call_llm = Mock(return_value=(
        'Analysis:\n```python\nm_i = m_new\n```\n'
        'Complete implementation:\n```python\n' + code + '```\n'))
    result = worker._refine_kernel('old', {'stderr': 'incorrect'}, 'problem', 'test')
    assert result == code.strip()
    assert worker._validate_kernel_candidate(result) is None
    assert worker._call_llm.call_count == 1


def test_test_code_extraction_keeps_first_block():
    worker = VerificationWorker.__new__(VerificationWorker)
    response = '```python\ndef test_kernel(): pass\n```\n```python\ndef kernel_function(x): return x\n```'
    assert worker._extract_code_from_response(response) == 'def test_kernel(): pass'
