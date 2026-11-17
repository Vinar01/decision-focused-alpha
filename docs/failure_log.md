# Failure and deviation ledger

Keep all run artifacts; never replace a failed experiment with a successful-looking summary.

1. Initial GitHub network access inside sandbox failed DNS resolution. Explicit public downloads succeeded with network permission.
2. First manual reproduction download command referenced a nonexistent log directory and did not start the generator. The checked-in `scripts/reproduce.py --download` then executed successfully.
3. First editable install attempted isolated build dependency download in the restricted sandbox. Installation with `--no-build-isolation --no-deps` succeeded using already installed build tooling. Core pins were aligned to upstream; full lock file retained.
4. Initial three upstream numerical runs failed on OpenMP shared memory access before calculation. Outside-sandbox runs with identical scientific settings completed. Both outcome sets are retained.
5. Initial tests: 6 passed, 3 failed because disabling beta neutrality left an unused CVXPY parameter in the layer parameter list. Fixed by explicitly matching the problem's active parameter IDs. Next run: all 9 passed. SCS `Solved/Inaccurate` warnings remain in logs; passing feasibility/gradient checks do not make the warning disappear.
6. Paper/public-code settings differ; the first reproduction followed public defaults with seed 0. A follow-on run covered all five seeds listed in upstream `aggregate.py`, without changing the data or scientific settings. It remains a redownload and a reproduction of public defaults, not the paper appendix architecture or original snapshot. The five-seed numerical table still does not match the paper. Density tests and every source trace contradict exact-k holdings for the soft path.

Further execution failures, if any, are recorded automatically in each run's `run.json` and corresponding logs. Negative economic results are findings, not software failures.

7. Initial extension `limited_equity_v1` used SCS for differentiable solves. It emitted `Solved/Inaccurate` warnings and took several minutes per candidate. A synthetic 36-asset benchmark demonstrated much faster Clarabel forward/backward solves with finite gradients and close agreement with direct optimization. The partial validation run was stopped before any test evaluation; all candidates produced so far and its exact config (`configs/study_scs_attempt.json`) remain. The entire grid restarts as `limited_equity_v2` with Clarabel, using unchanged features, splits, objectives, seeds, epochs and selection rules. The solver change was based on numerical behavior, not test performance. Analytic/finite-difference and training tests were rerun on the new path.

8. The expanded solver-agreement test initially expected weight agreement within 2e-6 and observed a 3.83e-6 difference between different canonicalizations of the same problem. The bound is now explicitly 5e-6 (0.05bp of capital), accompanied by an objective-value agreement check below 1e-8. All twelve grouped tests passed; the prior failure remains in `artifacts/tests_final.log`. No model or economic setting was changed for this test adjustment.

9. Post-test output inspection found the quantile baseline used return forecasts whose training-fitted amplitude was zero. Stable sorting of tied zeros created arbitrary identifier-order positions. Corrected to rank raw equal-ensemble feature scores and to abstain for constant scores; added a test. Retained `evaluation/` unchanged and reran as `evaluation_corrected/`. Every non-quantile net Sharpe, including both primary comparisons, is identical. Quantile results were repaired after the initial test evaluation and are not presented as a newly untouched discovery.

10. Reported turnover/trade counts explicitly include terminal liquidation; its cost was already included in net P&L. This accounting-reporting clarification was made before the first extension evaluation and did not change model selection.
