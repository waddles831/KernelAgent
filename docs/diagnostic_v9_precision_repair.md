# V9 diagnostic: generated-test subprocess precision

The v9 batch `l1_2x2_pilot_v9_20261019T114342Z_1048324` was stopped while
O−/M− processed task 64. Seven tasks had completed; the other three arms had
not started. All partial results and failure records remain preserved.

Task 64 used the Fuser subgraph route, whose internal verification generated a
test script. The verification parent enforced FP32/IEEE, but launched the script
in a fresh Python interpreter without reapplying runtime precision settings.
Consequently, the reference cuDNN transposed convolution could use TF32 while
the candidate used FP32/IEEE. Multiple correct candidates were repeatedly
rejected with almost identical maximum absolute differences around 0.040924.

The saved identical candidate and test were replayed on GPU 3, at original
shapes, with no new API calls. Original script execution failed with maximum
absolute difference 0.040924072265625. Executing that same script after applying
`enforce_runtime()` inside the child interpreter passed. Evidence is under the
v9 batch's `precision_subprocess_audit/`, including both outputs and the saved
candidate. This establishes a test-reference precision defect rather than
just a hypothesis about candidate numerical accuracy.

V10 applies runtime precision settings inside each fresh test interpreter before
executing the script. The multiprocessing verification path also reapplies the
policy. Script-local imports and `__main__` behavior are retained; legacy mode
keeps ordinary script execution. Fifty relevant regression tests passed,
including checks of the actual fresh interpreter's cuDNN, CUDA matmul, and Triton
precision settings. The saved candidate also passed through the actual fixed command on GPU 3
after four consecutive quiet samples, with zero new API calls; see
`fixed_command_report.json`.

The protocol is `replay-ordered-fp32-ieee-v10`. Four arms restart with fresh
memory stores and caches; no v8/v9 partial data is mixed into the new comparison.
The 16 tasks, original shapes, one repetition, three optimization rounds, phase
budgets, and continual memory remain unchanged. GPU 3 runs the four arms
sequentially while GPU 0–2 remain occupied by external processes.

One separate v9 refinement response exhausted its 32768-token budget entirely
on reasoning and returned empty content with finish reason `length`. That
failure is preserved in `runtime_findings.jsonl`; no quality-based resampling or
mid-batch budget increase was applied. It remains a calibration observation,
distinct from the demonstrated test-reference precision bug.
