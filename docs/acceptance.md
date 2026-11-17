# Acceptance ledger

The core limited-data research pipeline is executed. **The entire production-quality scope in the original request is not complete.** Remaining data and robustness work is listed below rather than silently waived.

| Acceptance criterion | Status and evidence |
|---|---|
| Accurate paper analysis | Done: full paper/source audit, mathematical caveats, license and derivations in `paper_analysis.md` |
| At least one faithful attempt | Done: unchanged public EuroStoxx50 Historic/PFL/DFL+OSCAR, 300 updates, seed 0 and the five seeds listed by the authors; numerical/exact-k findings not replicated |
| Diverse alpha library | Done: 30 candidate features in six families, registry and versioned parquet |
| Conventional baselines | Done: equal/IC signals, Ridge, XGBoost, PFL and quantile; zero-calibrated baselines disclosed |
| Differentiable DFL tested | Done: CVXPYlayers/Clarabel, finite differences, parameter gradients, checkpoint tests and synthetic end-to-end run |
| Neutral long-short extension | Done for dollar/gross/name/volatility/ADV/beta constraints; optional sector interface synthetic only; at-most-k hard inference |
| Temporal separation | Done: causal prefix tests, label purging, expanding training and sealed validation choices |
| Costs and timing | Done as documented research approximation, not realistic exchange/borrow execution validation |
| Multiple real-data OOS experiments | Done: two test periods, three neural seeds, 54 strategy/seed/ablation records; all primary net results negative/inconclusive |
| Tests pass | Done: twelve grouped tests plus synthetic integration; initial failures and numerical tolerances retained |
| Reproducibility | Done locally: raw/processed/checkpoint/config/environment hashes; exact local data snapshots. Vendor redownload is not byte-identical and redistribution rights are not asserted |
| Research report and figures | Done: generated PDF/Markdown, tables and ten figures, visually reviewed |
| GitHub-readable README | Done with setup, verification, replay and source attribution |
| Resume evidence | Done: exact summaries, traceable metric ledger, earned bullets, 36 interview Q&As |
| Licensing/originality separation | Done: separate MIT upstream checkout/notice, pinned revision, independent extension modules |

Unfinished requirements: point-in-time constituent/delisting/identifier infrastructure with suitable data; institutional execution and borrow realism; independent universe/rebalance/risk-constraint robustness; additional paper markets/cardinalities/optimizers; more extensive convergence and fair tuning-budget experiments; prospective holdout. No published ICML authorship, profitable alpha discovery or complete production readiness is claimed.

Experiment mapping: E1/E2 compare PFL/DFL portfolio and prediction metrics; E3/E4 compare signals and ML baselines (single calibrated signal abstains); E5 reprices costs; E6 reports years within two folds; E7 tests hard support and feature count, but not universe size; E8 tests beta/turnover changes, but not all constraints; E9 uses three seeds and a small alpha grid, not broad hyperparameter robustness; E10 retrains after strongest-signal/momentum removal. Zero/random/shuffled-label controls executed.
