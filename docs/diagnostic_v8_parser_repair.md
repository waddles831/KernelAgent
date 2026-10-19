# V8 diagnostic: code block selection repair

The v8 batch `l1_2x2_pilot_v8_20261019T085104Z_850584` was stopped on
2026-10-19 after attention task 97 exposed a response parser error. The O+/M+
arm had completed 14 of 16 tasks, while three arms were waiting for external GPU
processes. These partial results are preserved, not a completed 2x2 comparison.

The third optimization candidate failed verification and requested refinement.
The refinement response contained an explanatory Python snippet first and a
complete implementation, including `kernel_function`, in its second code block.
With one test file, refinement selected the first block and incorrectly reported
`missing required top-level kernel_function definition`. The initial optimization
reply was a different response and was not the source of that parser rejection.

V9 explicitly prefers the block containing the kernel entry point for generation,
optimization, and refinement, independently of the number of test files. Test-code
extraction keeps its existing behavior. This changes candidate selection, so all
four diagnostic arms must restart with fresh stores and caches under protocol
`replay-ordered-fp32-ieee-v9`. Phase budgets, original shapes, three optimization
rounds, one repetition, correctness checks, and continual memory remain unchanged.

Validation: 53 relevant CPU regression tests passed, including a response with an
analysis snippet before the complete kernel under both single-test and multi-test
conditions. The saved actual refinement response and its offline/GPU replay are
under the v8 batch's `attention_round3_refinement_response.txt` and
`parser_fix_verification/`; replay makes no new API calls. The actual refinement
passed the project's original-shape GPU correctness test on GPU 3 after four
consecutive quiet samples. Complete diagnostic validation still requires the new
four-arm run. With GPU 0–2 occupied by external processes, use
`PILOT_SERIAL_GPU=3 bash scripts/run_l1_2x2_pilot.sh` to run the same four arms
sequentially on the available card; the plan records serial execution and GPU 3.

V8 partial performance also includes correct but slower-than-reference tasks:
task 63 achieved 0.643x and task 97 0.483x versus torch.compile. Their optimization
stages completed, retaining verified incumbents. These are performance outcomes,
separate from the parser defect; they do not justify resampling until a better
candidate appears. Final conclusions require the complete fresh four-arm run.
