# Failure and deviation ledger

Keep all run artifacts; never replace a failed experiment with a successful-looking summary.

1. Initial GitHub network access inside sandbox failed DNS resolution. Explicit public downloads succeeded with network permission.
2. First manual reproduction download command referenced a nonexistent log directory and did not start the generator. The checked-in `scripts/reproduce.py --download` then executed successfully.
3. First editable install attempted isolated build dependency download in the restricted sandbox. Installation with `--no-build-isolation --no-deps` succeeded using already installed build tooling. Core pins were aligned to upstream; full lock file retained.
4. Initial three upstream numerical runs failed on OpenMP shared memory access before calculation. Outside-sandbox runs with identical scientific settings completed. Both outcome sets are retained.
5. Initial tests: 6 passed, 3 failed because disabling beta neutrality left an unused CVXPY parameter in the layer parameter list. Fixed by explicitly matching the problem's active parameter IDs. Next run: all 9 passed. SCS `Solved/Inaccurate` warnings remain in logs; passing feasibility/gradient checks do not make the warning disappear.
6. Paper/public-code settings differ; first reproduction follows public defaults. It is not an exact reproduction of the paper's architecture, data, seeds or result table. Density tests and real traces contradict exact-k holdings for the soft path.

Further execution failures, if any, are recorded automatically in each run's `run.json` and corresponding logs. Negative economic results are findings, not software failures.

7. Initial extension `limited_equity_v1` used SCS for differentiable solves. It emitted `Solved/Inaccurate` warnings and took several minutes per candidate. A synthetic 36-asset benchmark demonstrated much faster Clarabel forward/backward solves with finite gradients and close agreement with direct optimization. The partial validation run was stopped before any test evaluation; all candidates produced so far and its exact config (`configs/study_scs_attempt.json`) remain. The entire grid restarts as `limited_equity_v2` with Clarabel, using unchanged features, splits, objectives, seeds, epochs and selection rules. The solver change was based on numerical behavior, not test performance. Analytic/finite-difference and training tests were rerun on the new path.
