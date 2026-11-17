# Executed milestone ledger

| Stage | Implemented and executed | Verification / evidence | Limitation / next step |
|---|---|---|---|
| Source audit | Full paper/reference inspection; pinned MIT checkout; mathematical and generator audit | `paper_analysis.md`, upstream behavior tests, original PDF/source locally retained | Original snapshot absent; published claims not automatically endorsed |
| Reproduction | EuroStoxx50 download; Historic/PFL/DFL OSCAR at public default 300 updates, first seed 0 then all five paper-listed seeds | 47 assets, 412 test dates per seed; exact logs, commands, checkpoints and 15-row run ledger | Single market/cardinality; published values/exact-k holdings not replicated |
| Data/features | 36 stocks + SPY snapshot; 30 feature registry; causal labels/risk; feature parquet | Checksums, prefix/hand-example/missing-price tests; 603 rebalance samples | Survivor-selected data; no delisting/permanent-ID/historical-sector feed |
| Optimizer/training | Dollar-neutral constrained DPP layer and PFL/DFL pipeline | Analytic solution, finite differences, feasible hard support, finite model gradients and checkpoint tests | At-most-k inference only; truncated state gradients; solver sensitivity |
| Models/selection | 50 validation candidates across two folds; seeds 16/37/47; alpha/Ridge/XGBoost grids; controls and feature removals | Checkpoints, training histories, validation traces and sealed predictions | Small CPU budget and extra alpha-selection budget for DFL |
| Test evaluation | 54 strategy/seed/ablation records; five cost scenarios; yearly diagnostics; paired bootstrap | Primary differences .630456 and .555775; both intervals include zero, both DFL ensembles negative net | Quantile repair documented after first evaluation; all other net Sharpes unchanged |
| Engineering | 12 grouped tests plus synthetic end-to-end pipeline | `artifacts/tests_release.log`, `synthetic_smoke/result.json`, `numerical_audit.json` | Prior failed tests/attempts preserved; optional sector behavior only synthetic |
| Delivery | Generated report/ten figures/tables, README, exact 50/100/200-word summaries, 36 interview questions | Artifact hashes and visual QA of all final report pages | Not a completed institutional or production research program; see acceptance ledger |

No feature is marked implemented merely because it was planned. Synthetic evidence verifies software behavior only; all market-performance tables come from real downloaded observations. Subsequent work must use new run names and retain these test periods as already inspected.
