# Decision-Focused Alpha Learning and Market-Neutral Portfolio Optimization: Full Project Record

This document explains what was actually built and run, what the experiments produced, what failed, and what can responsibly be claimed. It is a research record for interview preparation and future work. It is **not** a claim that the project owner authored the ICML paper, reproduced its published numbers, discovered profitable alpha, or built a production trading system.

The project is an **independent research extension** of [Jeon et al., “Decision-focused Sparse Tangent Portfolio Optimization,” ICML 2026](https://proceedings.mlr.press/v306/jeon26a.html). The [authors’ MIT-licensed implementation](https://github.com/feuerwerksh/Diffble-card-SR) was pinned at revision 8bc1e802b834bf82fe144e98cdd9e2227607c3e7. The upstream license is preserved in [third_party/UPSTREAM_LICENSE](../third_party/UPSTREAM_LICENSE). All new market-neutral methods live separately in [src/dfalpha](../src/dfalpha).

## 1. Research question and outcome

The central question was whether training return models through their downstream portfolio decisions could improve **out-of-sample, after-cost performance** compared with training the same model for prediction error and optimizing only afterward. The comparison focused on weak, noisy, correlated price and volume signals rather than a pairs-trading system.

The implemented study did run on real historical prices. On the documented, survivor-selected 36-stock panel, decision-focused learning (DFL) had higher **point-estimated** annualized net Sharpe than the matched prediction-focused MLP (PFL) in both held-out periods. The differences were +0.630 and +0.556 Sharpe units. Both 95% paired block-bootstrap intervals included zero, and the DFL seed-ensemble net Sharpes themselves were negative (−0.195 and −0.847). A Ridge baseline had better mean per-seed net Sharpe than DFL in both folds. Thus the economic-superiority hypothesis is **unverified**. These are retrospective findings under a limited simulator, not a deployable alpha claim. The exact primary results are in [primary_comparisons.csv](../reports/tables/primary_comparisons.csv) and [ensemble_sharpe.csv](../reports/tables/ensemble_sharpe.csv).

A separate five-seed run of the authors’ public OSCAR pipelines completed on a redownloaded EuroStoxx50 panel. Its numerical Sharpes were far below the paper’s table, and nominal k=5 soft portfolios held all 47 available names. That is a source-reproduction and implementation-audit result, **not** a market-neutral extension result.

## 2. What belongs to the paper and what was added here

| Component | Provenance | Actual project action |
|---|---|---|
| Sparse tangency formulation, original OSCAR layer, historical/PFL/DFL source pipelines | Jeon et al. and their MIT-licensed repository | Read and mathematically audited; executed the unchanged code on one redownloaded market. |
| CVXPYlayers, diffcp, PyTorch, Ridge, XGBoost, Clarabel, SCS | Existing open-source tools | Used as dependencies; no claim of inventing these algorithms. |
| Causal 30-feature library, panel and eligibility logic, neutral optimizer, training loss, delayed backtester, tests and reports | Independent implementation in this repository | Implemented, tested and evaluated on a separate 36-stock US panel. |
| Two-fold after-cost DFL/PFL comparison, baselines, controls, ablations and uncertainty estimates | New experiments | Executed and retained, including negative and inconclusive outcomes. |
| Point-in-time institutional equity and borrow system | Not available here | Remains unfinished; no substitute synthetic performance is presented as market evidence. |

The mathematical and source-level audit is in [paper_analysis.md](paper_analysis.md). The original code is kept in a separately ignored local checkout; the pin and license are documented. New code does not silently modify the supposed source-faithful reproduction.

## 3. Original paper: method and audit findings

The paper studies the tangency ratio $\mu^\top w/\sqrt{w^\top\Sigma w}$ with weights summing to one and at most $k$ nonzero asset positions. Choosing an asset support is combinatorial. Its smooth OSCAR route uses a conic layer and a sigmoid top-k gate so model outputs can receive gradients from a downstream decision. The actual source training loss mixes **negative next-period raw portfolio return** with MSE of normalized return labels. It is not a direct gradient of final test-set Sharpe.

Source inspection found several differences that affect interpretation:

1. The public loader fits a StandardScaler on the entire available sample **before** slicing train and test. This leaks test-distribution information into preprocessing.
2. With covariance written $\Sigma=LL^\top$, the code places the lower Cholesky factor in $\|Ly\|$; that represents $y^\top L^\top Ly$, not the stated $y^\top\Sigma y$. The independent extension uses the transposed factor.
3. The sigmoid gate constrains its **sum of fractional gate values** to $k$, not the number of nonzero final holdings. The soft path masks predicted means, then re-solves over the full universe, allowing nonselected assets to carry risk-hedging weights.
4. Paper appendix and public-code defaults differ in MLP size and batch size; the source also imposes a conic scale lower bound that differs from the displayed paper equation.
5. The public data generator selects current/index-download-date members and filters for complete histories. It does not provide historical membership, delisted assets, a permanent identifier master, or a frozen author price snapshot. Its historical-return path can implicitly forward-fill missing prices under the pinned pandas behavior.

These findings are specific to the inspected revision and pathways. They do not prove that every possible implementation of the paper is defective. The full derivation, exact source references, other method caveats, and generator audit are in [paper_analysis.md](paper_analysis.md).

## 4. Executed source reproduction

The unchanged upstream generator produced 2,559 dates by 47 EuroStoxx50 stocks for the requested 2016–2025 period. Historic, PFL and DFL were run with OSCAR, 100-day windows, nominal k=10% (five stocks), and the public defaults. PFL/DFL used 300 optimizer updates, batch 32, a 256/128 tanh MLP and DFL alpha 0.5. The first run used CLI seed 0. A follow-on experiment used every seed listed by the authors’ aggregation script: 16, 37, 47, 214 and 1947. Each listed-seed test trace covered 412 dates from 2024-05-22 to 2025-12-30; no transaction costs were charged by the source.

| Upstream method | Paper Euro k=5 daily Sharpe | Our five-seed mean daily Sharpe | Seed SD | Mean active holdings | Mean gross exposure |
|---|---:|---:|---:|---:|---:|
| Historical estimates + OSCAR | 0.156 | 0.099914 | 0.000000 | 47 | 6.946821 |
| PFL + OSCAR | 0.809 | 0.047256 | 0.023016 | 47 | 6.698047 |
| DFL + OSCAR | 0.955 | 0.059832 | 0.034416 | 47 | 6.982183 |

These are **unannualized daily** ratios using the source convention; they must not be compared numerically with the annualized weekly extension ratios below. The historical estimator is deterministic and upstream labels it seed 0 even when a listed seed is requested, so its zero seed SD reflects repeated identical output. DFL exceeded PFL in three of the five paired listed seeds, but its mean was below Historic. All soft traces had mean gate mass near five, all 47 positions nonzero at the recorded $10^{-8}$ threshold, and net exposure near **+1**, not zero. The published performance, exact-k holdings and market-neutrality property were not reproduced. The original paper’s data snapshot is unavailable, so the source of the numerical gap cannot be attributed quantitatively.

The [reproduction protocol](reproduction_protocol.md), [result narrative](reproduction_results.md), [five-seed aggregate](../reports/tables/reproduction.csv) and [15 method/seed rows](../reports/tables/reproduction_runs.csv) retain commands, checksums, dates, runtime and exposure evidence. Full local logs, traces and checkpoints are under the reproduction artifacts. Initial restricted-sandbox OpenMP shared-memory failures were retained and then rerun with the same scientific settings.

## 5. Independent data and provenance

The new extension uses 36 prespecified US stocks across several broad industries, plus SPY as a **market and risk proxy**, not a portfolio member. Yahoo Finance data were downloaded from 2013-01-02 through 2025-12-31: 3,270 observations per symbol. Per-symbol raw OHLC, adjusted close, volume, dividends and splits, a consolidated panel, and SHA-256 manifests are preserved locally. Returns use adjusted-close ratios without forward-fill. Raw price times unadjusted volume is used only as a dollar-volume capacity proxy. Features, eligibility and risk estimates use information through the signal-day close. See [data_provenance.md](data_provenance.md) and the copied [raw manifest](../reports/provenance/us_raw_manifest.json).

The universe was chosen in 2026 from surviving, liquid names. That creates **survivorship and selection bias even if later eligibility is calculated causally**. The panel lacks delistings, historical constituents, permanent IDs, historical sector classifications and historical borrow availability. Provider adjustment factors may be revised after the fact. Raw vendor snapshots and large processed/checkpoint files remain in this workspace but are excluded from Git; manifests and derived result evidence are committed. Exact numerical replay requires those preserved local snapshots. A fresh vendor download is not guaranteed byte-identical, and vendor redistribution rights are not asserted.

Open Source Asset Pricing documentation was checked as an alternative. Its public signal data did not supply the unrestricted, point-in-time stock return/price feed required for this experiment; reconstructing stock-level returns requires licensed CRSP/WRDS access. No OpenAP data or GPL code was incorporated.

## 6. Thirty candidate alpha features

The feature library contains **candidate hypotheses**, not 30 proven profitable factors. Raw feature availability and weaknesses are documented individually in the [feature registry](feature_registry.md). After each observed close, eligible assets are ranked cross-sectionally into a bounded signal scale; unavailable raw values remain explicit in storage and become a neutral input only at the model interface. IC signs and signal-amplitude calibration are fit on training observations only.

| Family | Count | Implemented feature IDs | Economic question |
|---|---:|---|---|
| Momentum | 6 | mom_21, mom_63, mom_126, mom_252, mom_skip, mom_risk | Does a past price trend persist, including after recent-return exclusion or volatility scaling? |
| Reversal | 4 | rev_1, rev_5, rev_scaled, level_deviation | Do short moves or price dislocations mean-revert? |
| Volatility | 6 | vol_21, vol_63, downside_vol, vol_change, skew_63, tail_max | Do volatility level, change, downside risk or tail shape forecast returns? |
| Liquidity/volume | 6 | rel_volume, volume_surprise, amihud, dollar_volume, signed_volume, price_volume_corr | Do volume shocks, trading activity and price-volume interaction convey information? |
| Market/idiosyncratic risk | 5 | beta_63, market_corr, residual_mom, residual_rev, idio_vol | Is a move explained by market exposure or stock-specific behavior? |
| Trend shape | 3 | high_distance, drawdown_63, trend_consistency | Does the path to a price level matter beyond endpoint momentum? |

Training-only feature correlation, IC/Rank IC, quantile-spread, coverage and turnover diagnostics were saved. Several related features are correlated; no feature was removed after inspecting test-period IC. Descriptive quantile spreads are frictionless diagnostics and are not interchangeable with the constrained after-cost portfolio tests.

## 7. Information timing and walk-forward split

There is a 252-session warmup. Signals are computed **after close $t$**. A target-weight order is modeled at the **next observed close $t+1$**, then held for five sessions until close $t+6$. Adjacent rebalance returns do not overlap. Labels crossing a train/validation/test boundary are purged; models and signal calibration do not use future test labels. Missing prices for held securities cause an explicit failure rather than a fabricated mark.

| Fold | Training history | Validation | Held-out test | Test rebalance observations |
|---|---|---|---|---:|
| f2020 | Through 2018-12-31 | 2019 | Entry 2020-01-03 to exit 2022-12-23 | 150 |
| f2023 | Through 2021-12-31 | 2022 | Entry 2023-01-10 to exit 2025-12-30 | 149 |

The later fold legitimately uses older history that includes dates belonging to the earlier fold’s test period. It is an expanding walk-forward design, **not two statistically independent datasets**. Model weights stay fixed within each test fold while causal features and risk estimates update. The observed SPY dates supply the session calendar; no independent exchange-calendar or auction-fill reconciliation is claimed. The [frozen protocol](experimental_protocol.md), [study configuration](../configs/study.json) and saved split records specify the exact boundaries.

## 8. Independent portfolio and learning implementation

The independent convex program minimizes a scaled combination of negative predicted return, covariance risk and change from previous weights:

$$
\min_w \frac{-\hat\mu^\top w + 5\|Aw\|_2^2 + 0.001\|w-p\|_1}{0.02}
       +10^{-6}\|w\|_2^2 ,
\qquad A^\top A = 5\widehat\Sigma .
$$

Its target constraints are $\mathbf{1}^\top w=0$ (dollar neutrality), $\|w\|_1\le1$ (gross exposure), stock weight and liquidity caps, estimated annual volatility at most 12%, and absolute historical SPY beta exposure at most 0.1. An eligible name’s cap is the minimum of 5% of capital and 1% of historical average daily dollar volume divided by assumed $1m capital. The risk model uses the previous 60 daily observations, 10% diagonal shrinkage and a five-session covariance approximation. The objective includes a **turnover penalty, not a hard turnover constraint**. Zero weights are feasible. The optional sector-bound interface was tested only synthetically; empirical sector-neutrality is not claimed.

The PyTorch MLP has 30 inputs and 32/16 tanh hidden units. PFL and DFL share capacity, initialization seeds and sampled training-date blocks. PFL minimizes scaled MSE. DFL uses $(1-\alpha)$ times scaled MSE plus $\alpha$ times a one-period realized portfolio utility surrogate that includes risk and turnover terms. It differentiates through a DPP-compliant CVXPYlayers/Clarabel solve. It **does not directly optimize sample Sharpe**. The 12 training iterations each use one contiguous, seeded block of 32 dates; this is 384 sampled updates per candidate, not 12 exhaustive passes over all training observations. Portfolio state gradients are truncated between dates.

The main experiment uses dense portfolios. An optional hard-support inference procedure picks up to 10 or 20 names from the dense solution, zeros all other name caps and re-solves the same convex program. It guarantees **at most k** holdings under the numerical threshold, not exact-k differentiable selection. This distinction was central to the source audit. See [methodology.md](methodology.md), [optimization.py](../src/dfalpha/optimization.py) and [models.py](../src/dfalpha/models.py).

## 9. Baselines, selection and backtest accounting

The comparison includes equal signed features, training-IC-weighted features, Ridge, XGBoost, a capacity-matched MSE MLP (PFL), DFL, a raw-score long/short quantile comparator, zero and random controls, shuffled-label training, and prespecified feature/constraint ablations. Ridge regularization and XGBoost depth came from small validation grids. DFL alpha candidates were 0, 0.5, 0.9 and 1; positive alpha was selected by **mean validation net Sharpe across three seeds** (16, 37, 47). Alpha 0 is PFL. DFL received an extra objective-selection budget relative to fixed-alpha PFL; this is disclosed rather than treated as a perfectly symmetric search. The selected DFL alpha was 0.9 in f2020 and 0.5 in f2023. Fifty completed validation candidates and their outcomes remain in the [validation ledger](../artifacts/limited_equity_v2/validation_candidates.csv).

The backtester starts each fold flat, targets weights on pretrade net asset value, carries drifting positions between rebalances, and charges entry and terminal liquidation. Default one-way trading cost is **10 bp per dollar traded**, including a combined commission/spread/slippage approximation. Short borrow is 100 bp/year and long-financing spread is 50 bp/year, prorated by calendar days. Trading turnover is the sum of absolute dollar-weight changes with **no division by two**. The return convention is a zero-base-rate excess-collateral approximation. Recorded traces include signal, entry/exit, information cutoff, predictions, holdings, exposures, trade counts, gross/net P&L and each cost component. An adjusted-close return is only a proxy for executable close-auction fills; impact, locate/recall, intraday margin and changing borrow rates are absent. See [backtesting.py](../src/dfalpha/backtesting.py) and [methodology.md](methodology.md).

The **primary estimand** is DFL minus PFL annualized net Sharpe of equal-weight averages of separately costed seed accounts, computed within each fold. This is not the mean of three seed Sharpes and does not imply cross-seed trades were netted. Paired circular block bootstrap uses eight weekly observations per block and 1,000 resamples; both ordinary 95% and two-comparison Bonferroni 97.5% intervals are stored. It conditions on the selected fitted models and does not correct survivor selection or all model-search uncertainty.

## 10. Primary held-out results

| Held-out execution dates | PFL seed-ensemble net Sharpe | DFL seed-ensemble net Sharpe | DFL − PFL | Paired 95% block-bootstrap interval | Bonferroni 97.5% interval |
|---|---:|---:|---:|---:|---:|
| 2020-01-03 to 2022-12-23 | −0.825540 | −0.195084 | +0.630456 | [−1.355850, 2.590116] | [−1.651377, 2.829851] |
| 2023-01-10 to 2025-12-30 | −1.402867 | −0.847091 | +0.555775 | [−1.026841, 2.161585] | [−1.328809, 2.362692] |

These are **annualized ratios after the stated 10 bp trading, borrow and financing charges**. The positive differences are measured point estimates, not percentages, not absolute positive Sharpe, and not statistically established improvements. Both DFL portfolios lost money on the net risk-adjusted criterion. The first fold has 150 five-session events; the second has 149. Because the intervals include zero, a resume must not say the approach “significantly outperformed” PFL. The [primary table](../reports/tables/primary_comparisons.csv), [seed-ensemble table](../reports/tables/ensemble_sharpe.csv), [wealth paths](../reports/figures/cumulative.png) and [full after-cost metrics](../reports/tables/metrics.csv) give the underlying evidence.

For context, the next table is the **mean of per-run Sharpes**, not the seed-ensemble Sharpe above. Neural methods average three seeds; the selected Ridge, XGBoost, IC-weighted and quantile comparators have one saved run per fold. These summaries should not be subtracted to replace the prespecified paired primary comparison.

| Method | f2020 mean per-run net Sharpe | f2023 mean per-run net Sharpe | Interpretation |
|---|---:|---:|---|
| DFL MLP | −0.161 | −0.556 | Three selected-alpha neural seeds per fold. |
| PFL MLP | −0.711 | −0.887 | Same capacity and training blocks, alpha 0. |
| Ridge | +0.143 | −0.426 | Higher mean net Sharpe than DFL in both folds. |
| XGBoost | −0.407 | −0.559 | Active conventional nonlinear comparator. |
| Training-IC signal ensemble | −0.108 | −0.538 | Training-only signal weights. |
| Raw-score quantile | −0.208 | −0.652 | Active simple comparator after documented mechanical repair. |

Prediction quality did not supply a reliable substitute for economic performance. Mean per-run DFL Rank IC was approximately +0.011 in f2020 and +0.007 in f2023; PFL was approximately −0.033 and −0.011. These are noisy descriptive values, not statistically established predictive discoveries. Several MSE values are similar despite divergent portfolio outcomes. The [prediction-quality figure](../reports/figures/prediction_quality.png), [Rank IC series](../reports/figures/rank_ic.png), [correlation matrix](../reports/figures/alpha_correlation.png) and [metrics file](../reports/tables/metrics.csv) retain the full diagnostics.

The equal-signal and strongest-single-signal calibrated baselines selected zero nonnegative amplitude from training data and therefore abstained. Their return series are zero and Sharpe is **undefined**, not zero. The zero control also has undefined Sharpe. Random and shuffled-label controls were executed; their occasionally favorable gross outcomes do not establish a signal because trading costs, realized variance and small samples matter. Every strategy/seed/ablation row, including controls, remains in [metrics.csv](../reports/tables/metrics.csv).

## 11. Trading-cost and regime sensitivity

The cost sensitivity reprices **the same trades** at different one-way trading rates. It does not retrain models or solve a new optimal policy for each rate; borrow and financing charges continue even at 0 bp trading. Values below are **mean per-seed net Sharpe** for neural methods and the selected single run for Ridge/XGBoost, not the seed-ensemble primary Sharpe.

| Fold | Method | 0 bp | 5 bp | 10 bp | 25 bp | 50 bp |
|---|---|---:|---:|---:|---:|---:|
| f2020 | DFL | +0.165 | +0.002 | −0.161 | −0.651 | −1.468 |
| f2020 | PFL | −0.506 | −0.608 | −0.711 | −1.017 | −1.519 |
| f2020 | Ridge | +0.323 | +0.233 | +0.143 | −0.126 | −0.574 |
| f2020 | XGBoost | −0.226 | −0.316 | −0.407 | −0.677 | −1.123 |
| f2023 | DFL | −0.272 | −0.414 | −0.556 | −0.981 | −1.682 |
| f2023 | PFL | −0.561 | −0.723 | −0.887 | −1.371 | −2.163 |
| f2023 | Ridge | −0.356 | −0.391 | −0.426 | −0.531 | −0.706 |
| f2023 | XGBoost | −0.210 | −0.385 | −0.559 | −1.083 | −1.947 |

The steep deterioration as trading cost rises shows that **turnover is economically material**. At the configured 10 bp, mean per-run DFL annual cost drag was approximately 2.91 percentage points in f2020 and 2.42 points in f2023; mean turnover was approximately 0.428 and 0.331 of capital per rebalance, respectively. Those numbers are simulator outputs, not measured broker execution. The complete [cost table](../reports/tables/cost_sensitivity.csv), [cost figure](../reports/figures/cost_sensitivity.png) and [exposure/turnover figure](../reports/figures/exposures_turnover.png) show the full paths.

Calendar-year slices show changing relative results, not a stable year-by-year DFL advantage. The next values are **mean per-seed annualized net Sharpe within each calendar year**; one-year samples are especially noisy and were not used to choose the headline model.

| Calendar year | DFL | PFL | Ridge |
|---|---:|---:|---:|
| 2020 | +0.418 | −1.496 | +0.021 |
| 2021 | −0.516 | −0.238 | +0.465 |
| 2022 | −0.562 | −0.007 | +0.032 |
| 2023 | −0.553 | −0.678 | −0.524 |
| 2024 | −0.140 | −1.585 | −1.250 |
| 2025 | −0.942 | −0.428 | +0.491 |

These slices reinforce that method ranking changes with regime and year. They should not be cherry-picked as independent confirmations. Full records are in [yearly.csv](../reports/tables/yearly.csv), the [annual chart](../reports/figures/yearly.png) and [drawdowns](../reports/figures/drawdown.png).

## 12. Ablations and controls: what changed and what did not

Feature removal was prespecified and required retraining for **seed 16 only**. The strongest feature was selected using training IC, not a test-based search. Hard support, beta-off and turnover-penalty-off variants changed inference only. The table below reports **seed-16 net Sharpe**. It must not be compared directly with three-seed means or treated as a newly untouched discovery; ablation uncertainty was not separately estimated.

| Seed-16 method/variant | f2020 net Sharpe | f2023 net Sharpe | What it tests |
|---|---:|---:|---|
| DFL base | +0.461 | −0.472 | Validation-selected alpha, same frozen test. |
| DFL remove strongest training-IC feature | −0.361 | −0.204 | Retrained without that one feature. |
| DFL remove all momentum features | −1.277 | −0.869 | Retrained without momentum family. |
| DFL hard support at most 10 | +0.505 | −0.402 | Inference re-optimization with support cap. |
| DFL hard support at most 20 | +0.591 | −0.270 | Inference re-optimization with support cap. |
| DFL beta band removed | +0.519 | −0.560 | Inference constraint change. |
| DFL turnover penalty removed | +0.404 | −0.611 | Inference objective change. |
| PFL base | −0.886 | −0.434 | Matched MSE model, seed 16. |
| PFL remove strongest training-IC feature | −0.758 | −1.159 | Retrained without that one feature. |
| PFL remove all momentum features | −0.459 | −0.766 | Retrained without momentum family. |
| PFL hard support at most 10 | −1.437 | −0.249 | Inference re-optimization with support cap. |
| PFL hard support at most 20 | −0.920 | −0.276 | Inference re-optimization with support cap. |
| PFL beta band removed | −0.957 | −0.434 | Inference constraint change. |
| PFL turnover penalty removed | −1.328 | −2.004 | Inference objective change. |

The hard-10 variant can hold at most 10 names, but the 5% per-name cap then also limits possible gross exposure to roughly 50%. Its performance difference is therefore **not a clean cardinality-only causal effect**. Removing turnover penalties materially increased measured turnover in both folds; it did not consistently improve net Sharpe. Removing features or beta constraints produced mixed, fold-dependent outcomes. The [ablation figure](../reports/figures/ablations.png) and [all 54 saved evaluation rows](../reports/tables/metrics.csv) contain the exact output.

## 13. Engineering verification and reproducibility

The final release suite has **12 passing grouped tests**, covering causal feature prefixes, labels and purged splits, missing-data failures, hand-computed features, adjusted-return convention, analytic convex solutions, neutrality/risk/cap/sector/beta feasibility, at-most-k re-optimization, finite and nonzero gradients, finite-difference agreement, cost and position drift, deterministic PFL/DFL training, checkpoint reload, solver agreement and audited upstream behavior. A synthetic end-to-end smoke test passed. A separate **synthetic engineering** gradient audit found a maximum absolute finite-difference discrepancy of $2.019\times10^{-8}$. This measures local implementation agreement on a controlled test, **not** financial prediction skill. Test evidence is in [tests_release.log](../artifacts/tests_release.log), [test_core.py](../tests/test_core.py), [synthetic smoke result](../artifacts/synthetic_smoke/result.json) and [numerical audit](../artifacts/numerical_audit.json).

The initial SCS differentiable solver emitted inaccurate-solve warnings and made validation slow. A controlled **synthetic 36-asset** benchmark measured approximately 0.356 seconds for SCS and 0.007 seconds for Clarabel on one forward/backward problem, with finite gradients and close direct-solver weights. This is a local benchmark, not a universal solver speed claim. The partial SCS validation attempt was stopped **before any test evaluation** and retained as limited_equity_v1. The same scientific grid was rerun with Clarabel as limited_equity_v2. The different partial validation outcomes are a genuine numerical-sensitivity limitation. See [solver comparison](../artifacts/solver_comparison.json) and the [failure ledger](failure_log.md).

The run stores exact study configuration, raw and processed snapshot hashes, source and package versions, model checkpoints, selected hyperparameters, validation attempts, predictions hashed before test evaluation, per-event traces and report hashes. Complete local snapshots make the executed study inspectable. Because raw vendor data and larger binary models are excluded from Git, a Git clone by itself does **not** reproduce the exact historical numbers without the preserved local artifacts. Fresh downloads can revise. The checked-in [README](../README.md) gives setup and replay commands; [reports/manifest.json](../reports/manifest.json) ties the PDF, figures and primary tables to source hashes.

## 14. Corrections and failed attempts retained

Important failures were not overwritten or disguised as successful first attempts:

1. Restricted network/DNS and installation attempts failed; working downloads and editable installation were executed with appropriate local permission and pinned dependencies.
2. Initial upstream runs failed because OpenMP could not access shared memory inside the restricted sandbox. The identical scientific commands succeeded outside that restriction; both logs remain.
3. Early optimizer tests found that a disabled beta constraint left an unused CVXPY parameter in the layer. The parameter list was corrected, and tests passed.
4. A solver-agreement test initially used a too-tight weight tolerance across two canonicalizations. It was adjusted to 5e-6 along with an objective-value check; the earlier failure remains saved.
5. After the first extension test evaluation, inspection found the quantile baseline sorting tied **zero-calibrated** forecasts by stable identifier order. It was mechanically repaired to rank raw equal-feature scores and abstain on constant scores. Both [original evaluation](../artifacts/limited_equity_v2/evaluation/metrics.csv) and [corrected evaluation](../artifacts/limited_equity_v2/evaluation_corrected/metrics.csv) remain. Every **non-quantile** net Sharpe, including the primary DFL/PFL comparison, is identical. The corrected quantile result is explicitly a post-test repair, **not** a new untouched holdout.

The complete chronology, including source/publication setting differences, is in [failure_log.md](failure_log.md) and [milestones.md](milestones.md). Preserving an error log is part of the scientific record, not evidence that an unexecuted claim succeeded.

## 15. Produced files and how to navigate them

| Need | Primary location | What it contains |
|---|---|---|
| Fast project entry point | [README.md](../README.md) | Question, findings, setup, replay and project map. |
| Full interview-style report | [research_report.pdf](../reports/research_report.pdf), [Markdown](../reports/research_report.md) | Ten-page report, ten figures, tables, references and limitations. |
| Exact source audit | [paper_analysis.md](paper_analysis.md) | Derivations, implementation discrepancies, generator and license audit. |
| Source reproduction | [reproduction_results.md](reproduction_results.md), [per-run CSV](../reports/tables/reproduction_runs.csv) | Five-seed paper comparison and actual sparsity/exposures. |
| Independent method | [methodology.md](methodology.md), [frozen protocol](experimental_protocol.md), [study config](../configs/study.json) | Timing, objective, constraints, training, selection and costs. |
| Features and data | [feature registry](feature_registry.md), [data provenance](data_provenance.md) | Thirty hypotheses, exact inputs, snapshot and bias details. |
| Every economic result | [all metrics](../reports/tables/metrics.csv), [primary uncertainty](../reports/tables/primary_comparisons.csv), [costs](../reports/tables/cost_sensitivity.csv), [years](../reports/tables/yearly.csv) | All 54 strategy/seed/ablation records and supporting slices. |
| Honesty and future work | [failure log](failure_log.md), [limitations](limitations.md), [acceptance ledger](acceptance.md) | Failures, unexecuted work and scope boundaries. |
| Job and interview use | [resume evidence](resume_evidence.md), [36 interview questions](interview_notes.md), [presentation outline](presentation_outline.md) | Supported wording and implementation-specific answers. |

The figures are generated from stored real-data result files, not synthetic performance. The report’s ten pages were rendered and visually reviewed; [visual QA](../reports/visual_qa.json) records its checksum and review outcome. Synthetic data appear only in clearly labeled engineering checks.

## 16. What remains unfinished and what should happen next

The core **limited-data research pipeline** is implemented and executed, but the original production-quality ambition is not fully met. The largest gap is data: there is no licensed point-in-time universe with delisting returns, permanent identifiers, historical sector membership, borrow availability and effective availability timestamps. A realistic execution study would need auction/order-book fills, impact, locate and financing histories, corporate-action reconciliation and an independently validated exchange calendar. The small CPU training budget and solver sensitivity need broader convergence checks. DFL’s extra alpha-selection budget should be compared with equal-budget alternatives. Further predeclared tests should use new independent markets/universes, more paper methods/cardinalities, rebalance horizons and risk models; the already inspected 2020–2025 intervals cannot become untouched tests again.

The precise claim supported today is: **a tested, differentiable dollar-neutral research implementation was built; its point-estimated DFL-minus-PFL after-cost Sharpe difference was positive in two folds, but the uncertainty intervals include zero and absolute DFL net Sharpe was negative.** The source audit separately demonstrated that the inspected upstream soft k-mass gate did not deliver k realized holdings on the downloaded Euro panel. It would be misleading to call this an ICML publication by the project owner, an exact numerical paper replication, a significant Sharpe improvement, or a production trading strategy.

For a resume, the strongest defensible phrasing emphasizes the **30-feature library, DPP/CVXPYlayers optimization, causal walk-forward engineering, three-seed after-cost comparisons, rigorous failure reporting, and five-seed upstream audit**. If quoting +0.630/+0.556 Sharpe differences, call them **point estimates** and state that the intervals crossed zero. Exact claim-to-artifact links and alternative bullets are in [resume_evidence.md](resume_evidence.md).
