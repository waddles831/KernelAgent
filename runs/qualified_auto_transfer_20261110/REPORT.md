# Final: NO_GO_NULL_RESOLUTION

The frozen 5% conditional-action null screen failed. No learned-memory or equal-context treatment calls were executed. This is insufficient resolution to test the target effect, not evidence that memory improves performance or that its effect is zero.

- Completed independent empty-context calls: 12; observed tokens: 339,715.
- Correct proposals: 9; rejected proposals retaining the valid incumbent: 3.
- Six incumbent self-checks passed; all 12 final incumbents valid.
- Conditional aggregate null band (log): 0.058685345460572094.
- Approximate 80%-power MDE (log): 0.06002848848756692.
- Frozen 5% target (log): 0.05129329438755058.
- Terminal time: 2026-11-10T04:28:15.324998+00:00.

Original RESULTS.json, NULL_SCREEN.json, prompts and measurements remain unchanged. No additional calls, GPU migration, treatment continuation or main experiment launched. A contemplated 10% supplement was not launched; its uncommitted continuation code was removed rather than changing the question after a failed screen. Fixed-source qualification remains source-only evidence, not online self-evolution or target-transfer evidence.

The later same-model A30 authorization permits pre-outcome operational GPU substitution; this run already has outcomes and is terminal, so that authorization is not used to rerun it.

## Retrospective diagnosis (zero additional GPU/API)

All 12 proposals have distinct exact-code hashes. Three rejected task47 proposals failed PTXAS because `.cg` and `evict_first` were combined, not because of API or validation timeouts. Correct task47 candidates ranged from roughly11.05 to15.84ms against an approximately11.89ms incumbent; task48 correct candidates ranged from roughly10.47 to14.15ms against an approximately12.18ms incumbent. These are different generated implementations, not repeated timing of one implementation.

Descriptively zeroing the entire contrast in any pair containing a compile failure lowers B95(log) from0.0586853 to0.0463417. This is NOT an estimate of repaired performance, a new passing screen, or permission to exclude failures. The largest contrast(task48 repeat1, log magnitude0.138491) contains two correct proposals. Fixing the compile-pattern instruction alone therefore does not establish sufficient null resolution. See RETROSPECTIVE_DIAGNOSIS.json for every raw measurement binding.

Existing shared generation guidelines and optimization template now explicitly warn against the observed sm_80 PTXAS-invalid combination. Both Jinja templates parse and the shared guideline renders. No candidate was rewritten, no historical prompt was changed, no new GPU/API work launched; prevention effectiveness remains unmeasured.

## Noise reduction and prospective design requirements (not a launch)

User asked to improve the design rather than repeatedly fail noise screens. DESIGN_CALIBRATION.json binds the original results and separates within-code measurement range (about0.003%–0.67% across three samples) from across-proposal search variation. These ranges are descriptive, not confidence bounds on hardware drift. Twelve distinct generated codes and valid-candidate latency differences of tens of percent show why pure timing fixes cannot remove search uncertainty.

The observed six-contrast SD is0.0524843 log units. Under independent normal paired differences and two-sided alpha0.05, a5% effect nominally needs9pairs for80% power or12 for90%. An upper-sigma sensitivity using chi-square5df gives36/49pairs. These are planning approximations for ONE pooled contrast, not power guarantees, target-specific power, generalization, or a budget authorization. Two exposed tasks do not estimate the population of operator families. No sample size is chosen by looking at learned-treatment effects because no such outcomes exist here.

A materially improved future design must therefore:

1. Fix source snapshot, incumbent code, task inputs and NCU diagnosis within each block. Interleave independently generated learned, equal-token irrelevant-context and empty actions in a prospectively randomized/balanced schedule; use one GPU and equal call/token/candidate budgets. Do not claim equal API seeds guarantee identical sampling. Do not resume this failed study with more draws.
2. Estimate within-block differences in log retained-incumbent gain, with task/source stratification and a predeclared primary content contrast against equal-token context. Compile failures, wrong answers and regressions retain the incumbent and stay in the denominator. Do not exclude high-variance tasks after outcomes.
3. Bound and classify infrastructure failures separately from scientific outcomes. The current early compiler diagnostic uses the ordinary refinement path and original budget; it neither silently rewrites code nor grants replacement draws. Preserve the exact final compiler cause through optimization history and memory consolidation.
4. Freeze the sample count, effect of interest, variance sensitivity, multiplicity, interval method and stopping rule BEFORE a new launch. Report estimated effect and uncertainty; an under-resolved interval is inconclusive. Do not demand every per-task effect exceed the largest observed null gap, or reinterpret a failed screen as a passing treatment result. Independent null controls diagnose residual uncertainty, not evidence to discard inconvenient measurements.
5. If affordable sample count cannot distinguish the target effect, do not run that design. A larger effect target is a new prospective scientific question, not a rescue of this study. Any conditional fixed-state result must subsequently survive blocked-prequential source accumulation and held-out content interventions before an online self-evolution/main-experiment claim.

Implemented now: literal incompatible NVIDIA cache-policy preflight before the GPU subprocess; it returns ordinary compilation feedback for existing budgeted refinement, retaining the failed proposal. Unknown/dynamic options or shadowed language imports defer to the compiler; non-CUDA workers bypass this check. Archived12candidate CPU replay flags exactly the3PTXAS rejects and none of9correct proposals. Compiler-root summaries now survive the short memory error_summary field and explicit PTXAS failures classify as compile_error rather than generic verification_failed.41targeted existing tests pass. This does not establish a narrower post-fix agent null; no GPU/API sample added.
