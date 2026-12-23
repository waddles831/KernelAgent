from triton_kernel_agent.opt_worker_component.orchestrator.source_feedback import source_feedback
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationAttempt
from kernelbench_runner.config import RunnerConfig
from utils.protocol_contract import prefix_identity


def test_feedback_distinguishes_suggestion_from_actual_regressing_edit():
    attempt = OptimizationAttempt(round_num=1, parent_source='BLOCK = 64', candidate_source='BLOCK = 128',
        recommended_fix='Reduce BLOCK', passed_verification=True,
        time_before_ms=10, time_after_ms=20, improvement_pct=-100)
    text = attempt.format_for_prompt()
    assert '**Suggested fix (not proof of actual change)**: Reduce BLOCK' in text
    assert '-BLOCK = 64' in text and '+BLOCK = 128' in text
    assert '10.0000ms → 20.0000ms' in text


def test_comments_are_omitted_and_unavailable_is_explicit():
    assert 'No change' in source_feedback('x=1 # old', '# new\nx = 1')
    assert 'unavailable' in source_feedback('x=1', None)
    assert 'raw source' in source_feedback('x=', 'x=2')


def test_large_changes_have_bounded_excerpt_and_truncation_notice():
    text = source_feedback('x=0', '\n'.join(f'x{i}={i}' for i in range(1000)), max_chars=120)
    assert 'Partial diff' in text
    assert len(text) < 600
    assert 'Candidate SHA256' in text


def test_feedback_protocol_changes_optimization_prefix_identity_only():
    config = RunnerConfig(experiment_name='source_feedback', task_ids=[1])
    config.optimize = False
    assert 'optimization_feedback_protocol' not in prefix_identity(config)
    config.optimize = True
    assert prefix_identity(config)['optimization_feedback_protocol'] == 'source-diff-resources-v2'


def test_real_optimization_template_renders_code_feedback_and_uncertainty():
    from triton_kernel_agent.prompt_manager import PromptManager
    attempt = OptimizationAttempt(round_num=1, parent_source='BLOCK = 64',
        candidate_source='BLOCK = 128', recommended_fix='Reduce BLOCK',
        passed_verification=True, time_before_ms=10, time_after_ms=20)
    prompt = PromptManager().render_kernel_optimization_prompt(
        problem_description='matrix multiplication', kernel_code='BLOCK = 64',
        gpu_specs={}, roofline={}, category='memory', summary='test', reasoning='test',
        root_cause={'cause': 'occupancy'}, recommended_fix={'fix': 'Reduce BLOCK'},
        pytorch_baseline_ms=20, current_best_ms=10, recent_attempts=[attempt])
    assert '+BLOCK = 128' in prompt
    assert 'Root Cause Hypothesis' in prompt
    assert 'not proof of actual change' in prompt
    assert 'judge success by target runtime' in prompt
