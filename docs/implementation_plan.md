# Implementation plan and decision log

This is a research extension of an ICML 2026 paper, not an ICML publication by the project owner. No performance conclusion is assumed.

## Ordered milestones

1. Read all 18 paper pages, audit all reference modules and license; pin upstream revision. Record discrepancies before writing the extension.
2. Attempt the upstream EuroStoxx50 downloader and all three learning modes with OSCAR. Keep every command, error, snapshot hash and output. Prefer full default iterations, one seed and one cardinality first. Paper and public defaults differ: do not silently conflate them.
3. Snapshot accessible real prices; build a deliberately limited-data, survivor-selected equity prototype if point-in-time histories cannot be obtained. Freeze universe and dates before looking at portfolio performance.
4. Implement causal feature registry, event labels, chronological splits, shrinkage risk model, conventional predictors and differentiable neutral optimizer; test financial logic and gradients.
5. Freeze experimental plan. Select on validation only; save predictions before test evaluation; run chronological folds, seeds, controls, costs and prespecified ablations. Keep every result.
6. Produce report, tables, plots, interview notes and a resume evidence ledger. Check each acceptance criterion explicitly.

## Resources

Local arm64 macOS laptop: 16 GiB RAM and 10 logical CPUs (queried). Python 3.12 available. CPU is the default; no CUDA requirement. Public source download required sandbox network escalation and succeeded. Upstream pins are used for the scientific core; the full environment is frozen after setup.

## Technical uncertainties / resolution rules

- Author data snapshot is absent. A redownload is a computational reproduction attempt, never an exact data reproduction.
- Source data normalizes the whole sample, soft gates do not enforce holdings cardinality, and the Cholesky orientation differs from the covariance identity. Preserve upstream; implement and test corrections independently.
- Public stock data lack complete delistings, historical constituents, borrow availability and exchange execution records. Disclose limitations; do not manufacture a point-in-time universe.
- Open Source Asset Pricing provides signals and portfolios; underlying CRSP stock return access is not automatically free. Investigate before claiming access.
- Differentiable conic solvers may fail or have inaccurate gradients near active-set changes. Fail visibly; save failed run metadata; use small finite-difference checks away from kinks.
- Training costs: sequential portfolio optimization is the bottleneck. Use common, documented CPU budgets for PFL and DFL, and do not interpret limited-budget results as a definitive test of DFL.
- All extension test results are exploratory retrospective evidence; no prospective trading or capacity validation.
