# 12-minute research presentation

1. **Question (1 minute).** Can portfolio-aware training improve cost-adjusted neutral portfolios? State the hypothesis and counterhypothesis before any chart. Position this as an independent research extension of an ICML 2026 paper.
2. **What the paper actually optimizes (1 minute).** Explain mixed negative-return/MSE training and the two conic solves. Separate optimization objective from sample Sharpe evaluation.
3. **Audit and reproduction (1.5 minutes).** Show source-faithful daily results, full-sample scaling, Cholesky orientation, and 47 actual holdings versus k=5 mask budget. Preserve attribution and distinguish a code execution from a replicated finding.
4. **Data and timing (1 minute).** Draw signal close -> next close execution -> five-session exit. Disclose current survivor selection and missing delistings before performance. Show manifest/checksum.
5. **Alpha combination (1 minute).** Show six families, one formula per family, training correlation heatmap, and training-only IC diagnostics. Explain why these are candidate signals.
6. **Neutral optimizer (1.5 minutes).** Present the convex risk/turnover program and constraints. Explain implicit gradients and the finite-difference test. Clarify dollar versus beta neutrality and at-most-k inference.
7. **Fair test design (1 minute).** Show common MLP capacity/blocks/seeds, validation alpha choice, frozen prediction hashes and chronological folds. Admit DFL's additional objective-selection budget.
8. **Results and uncertainty (2 minutes).** Use cumulative wealth, selected baseline table and paired bootstrap intervals from the stored report. Include the weaker fold and controls. Distinguish seed SD from time-series uncertainty.
9. **Where it fails (1 minute).** Cost sensitivity, family removal, exposure/turnover, solver warnings, survivor bias and small training budget. Do not interpret favorable ablations as deployable choices.
10. **Next falsification (1 minute).** Replicate on licensed point-in-time returns including delistings, enforce historical sectors/borrow availability, expand periods and preregister a prospective holdout. End with the strongest defensible finding from the evidence ledger, including inconclusive outcomes.

Backup material: optimizer derivation; exact source lines; upstream-versus-extension attribution table; complete validation grid; all seed outcomes; failed-run log; drawdown and yearly tables; detailed cash/financing convention.
