Decision-Focused Alpha Learning and Market-Neutral Portfolio Optimization

Research extension of an ICML 2026 paper

Reproducible empirical study | fixed survivor-selected US equities | computational EuroStoxx50 reproduction

## Abstract

We investigate whether portfolio-aware training improves a conventional return-prediction network under identical dollar-neutral, risk, beta and turnover controls. The independent implementation uses thirty price/volume/risk features, training-only calibration, delayed execution, three neural seeds, two chronological test periods and explicit trading, borrow and financing costs. The original public OSCAR pipelines are executed separately and audited for leakage, risk-factor orientation and actual holdings cardinality.

f2020: DFL minus PFL seed-ensemble net Sharpe = 0.630; paired 95% block-bootstrap interval [-1.356, 2.590].

f2023: DFL minus PFL seed-ensemble net Sharpe = 0.556; paired 95% block-bootstrap interval [-1.027, 2.162].

DFL seed-ensemble net Sharpe is -0.195 and -0.847, respectively. Both are negative; both improvement intervals include zero. This study does not establish a profitable strategy or a statistically supported DFL advantage.

These are conditional retrospective results, not evidence of deployable alpha. The stock universe is selected from surviving liquid names and lacks historical constituents and delistings. Read the full result tables, failed attempts and acceptance ledger before making a resume or investment claim.

## Motivation and literature

MSE treats each asset prediction error as interchangeable, while a constrained optimizer emphasizes errors in feasible, risk-adjusted directions. Decision-focused learning may improve those decisions but can overfit noisy realized utility. Jeon et al. (ICML 2026) combine return prediction, differentiable conic optimization and smooth selection. CVXPYlayers supplies implicit conic differentiation; conventional mean-variance optimization supplies the economic risk framework. This project tests the learning objective, rather than assuming a DFL advantage.

## Original research and reproduction

The paper's training objective is a mixture of negative next-period return and MSE, not a sample-Sharpe derivative. The public data loader standardizes before splitting; the soft layer masks means without restricting holdings; and its lower-Cholesky risk constraint differs from the stated covariance. Our unchanged EuroStoxx50 OSCAR runs used 47 stocks, k=5, 300 updates and 412 test dates for each of the five seeds listed in the authors' aggregation script. Mean daily Sharpe (seed SD) was HIST 0.099914 (0.000000), PFL 0.047256 (0.023016), DFL 0.059832 (0.034416). The paper's corresponding five-seed means were HIST 0.156, PFL 0.809, DFL 0.955. All soft portfolios held 47 positions on average at the recorded threshold; gross exposure was well above one and net exposure approximately one. The published numerical result, exact-k holdings and market neutrality were not reproduced. Detailed mathematics and source discrepancies appear in docs/paper_analysis.md.

## Hypothesis and independent contribution

The central hypothesis is that portfolio-aware alpha combination improves net out-of-sample portfolio performance relative to a capacity-matched MLP trained with MSE. Independent contributions are the source audit, causal feature library, risk- and turnover-aware neutral conic layer, delayed event-accounting pipeline, sealed validation selection, and controlled real-data experiments. Upstream implementation and results are attributed separately; this is not an ICML publication by the project owner.

## Data provenance

The extension uses 36 prespecified liquid US stocks and SPY, 2013-01-02 to 2025-12-31, downloaded from Yahoo with raw prices, adjusted close, volume and corporate actions. Immutable snapshots and processed datasets have SHA-256 manifests. Selection in 2026 is survivor biased; historical membership, delistings, borrow availability and effective dated sector labels are absent. Open Source Asset Pricing documentation was inspected; underlying CRSP stock return reconstruction requires data access not available here. No synthetic returns appear in empirical result charts.

## Mathematical methodology

The optimizer minimizes [-mu'w + 5||Aw||^2 + .001||w-p||_1]/.02 + 1e-6||w||^2, subject to sum(w)=0, gross<=1, per-stock weight<=5% and liquidity capacity, annualized forecast volatility<=12%, and absolute estimated SPY beta<=.1. A is the transposed Cholesky factor of five-session shrunk covariance. Zero is feasible. Optional hard support selection is followed by constrained re-optimization and guarantees at most k holdings, not exact cardinality or differentiability of discrete selection.

## Feature engineering and baselines

Thirty features cover momentum, reversal, volatility, liquidity, risk and trend shape. Each registry entry specifies formula, direction, inputs, lookback, availability and weaknesses. Cross-sectional ranks use only contemporaneous eligible assets. Baselines include equal/IC-weighted ensembles, Ridge, XGBoost, PFL MLP, single-signal and quantile strategies, plus random, zero and shuffled-label controls. Alpha values 0, .5, .9 and 1 share seeds, model capacity and training blocks. All validation candidates are retained. DFL receives an extra objective-selection grid; this budget difference is disclosed.

## Experimental setup and execution

Signals formed after close execute at the following close and hold five sessions. Models train on twelve seeded contiguous blocks of 32 dates, with state reset at block starts. Decisions are ordered chronologically; no random train/test split occurs. Validation years are 2019 and 2022, with test years 2020-2022 and 2023-2025. Test predictions are saved and hashed before evaluation. Costs are 10bp per dollar traded, 100bp annual short borrow and 50bp long financing spread. Entry and terminal trading, drift and pretrade capital normalization are recorded. This remains a close-price proxy without order-book fills.

## Results and uncertainty

f2020: DFL minus PFL seed-ensemble net Sharpe = 0.630; paired 95% block-bootstrap interval [-1.356, 2.590].

f2023: DFL minus PFL seed-ensemble net Sharpe = 0.556; paired 95% block-bootstrap interval [-1.027, 2.162].

Output inspection found that a quantile baseline sorted tied zero-calibrated forecasts. It was mechanically corrected to rank raw ensemble scores, with original results retained. Every non-quantile net Sharpe, including the primary comparisons, is identical. The correction occurred after initial test evaluation; it is not a new untouched test.

Undefined Sharpe indicates a zero/constant return path; a one-run baseline has no seed standard deviation. Mean seed Sharpe in this table differs from the Sharpe of the seed-ensemble primary comparison.

| Fold   | Method       | Mean net SR   | Seed SD   | Rank IC   |
|:-------|:-------------|:--------------|:----------|:----------|
| f2020  | dfl          | -0.161        | 0.608     | 0.011     |
| f2020  | equal_signal | undefined     | undefined | undefined |
| f2020  | ic_signal    | -0.108        | undefined | -0.001    |
| f2020  | pfl          | -0.711        | 0.264     | -0.033    |
| f2020  | ridge        | 0.143         | undefined | 0.008     |
| f2020  | xgboost      | -0.407        | undefined | -0.002    |
| f2023  | dfl          | -0.556        | 0.392     | 0.007     |
| f2023  | equal_signal | undefined     | undefined | undefined |
| f2023  | ic_signal    | -0.538        | undefined | -0.003    |
| f2023  | pfl          | -0.887        | 0.414     | -0.011    |
| f2023  | ridge        | -0.426        | undefined | -0.020    |
| f2023  | xgboost      | -0.559        | undefined | 0.009     |

## Statistical significance and robustness

Primary comparisons use the equal-weight average of separately costed seed accounts. Paired circular block bootstrap uses eight weekly observations per block and 1,000 resamples. Both 95% and Bonferroni 97.5% intervals are saved. These intervals condition on fitted selected models and do not correct survivor selection or all researcher degrees of freedom. Annual/regime slices are descriptive. Feature removal, hard support, beta-off and turnover-off ablations are prespecified; constraint ablations change inference, while feature ablations retrain.

## Limitations

No claim of production readiness or institutional realism is made. Data are survivor-selected and retrospectively adjusted; borrow availability, realistic impact, corporate-action reconciliation, sector histories and permanent identifiers are missing. Training is a small CPU budget with truncated state gradients. Weekly risk aggregation assumes stationary covariance and ignores serial correlation. Conic solver accuracy warnings are retained. Cost sensitivity reprices fixed trades rather than relearning an optimal policy. Broader universes, daily rebalancing, additional paper markets and a licensed point-in-time replication remain unfinished.

## Conclusion

The code, stored decisions and uncertainty estimates support a narrow empirical comparison on the documented panel. Positive, negative and inconclusive outcomes must all be reported. The mathematical audit demonstrates why a successful code run is distinct from confirming a paper's numerical, sparsity or market-neutrality claims. The next decisive research step is replication on point-in-time data with delisting and execution information, not promoting the best observed variant.

## References

Jeon, Choi, Bae, Lee and Kim (2026), Decision-focused Sparse Tangent Portfolio Optimization, PMLR 306, https://proceedings.mlr.press/v306/jeon26a.html. Official MIT code: github.com/feuerwerksh/Diffble-card-SR, revision 8bc1e802. Agrawal et al. (2019), Differentiable Convex Optimization Layers; official CVXPYlayers documentation. Chen and Zimmermann (2022), Open Source Cross-Sectional Asset Pricing; official data/code documentation. All local methodology, attribution and data manifests are linked from README.md.

## Cumulative net returns

Each fold starts flat. Neural curves average separately costed seed accounts. Final liquidation is included.

![Cumulative net returns](figures/cumulative.png)

## Drawdown comparison

Drawdowns include initial unit equity in the running peak. Lower values mean greater peak-to-trough losses.

![Drawdown comparison](figures/drawdown.png)

## Annual performance

Calendar-year slices are descriptive and never used to select the headline strategy. Bars average per-seed annualized ratios.

![Annual performance](figures/yearly.png)

## Rank IC time series

Thirteen-rebalance rolling mean for prespecified seed 16. This seed was not selected after observing test performance.

![Rank IC time series](figures/rank_ic.png)

## Training alpha correlation matrix

Only first-fold training observations enter this matrix. Feature-family correlations are visible; no test-based feature pruning uses this chart.

![Training alpha correlation matrix](figures/alpha_correlation.png)

## Prediction accuracy comparison

Points average seeds where available. All selected methods are retained; lower prediction error need not imply higher portfolio utility.

![Prediction accuracy comparison](figures/prediction_quality.png)

## Net Sharpe comparison

Bars are mean seed Sharpe and whiskers are seed standard deviation, not confidence intervals. These differ from the primary seed-ensemble Sharpe.

![Net Sharpe comparison](figures/portfolio_performance.png)

## Transaction-cost sensitivity

Zero trading cost still includes borrowing and financing. Repricing holds baseline trades fixed; it is not a relearned cost-optimal strategy.

![Transaction-cost sensitivity](figures/cost_sensitivity.png)

## Model and constraint ablations

Feature removals retrain each model. Other ablations change inference only. With 5% name caps, k=10 also limits gross exposure to 50%, confounding a pure cardinality interpretation.

![Model and constraint ablations](figures/ablations.png)

## Exposure and turnover

Backward-looking eight-rebalance means of target exposures and turnover. Constraints apply to pretrade capital; positions drift between rebalances.

![Exposure and turnover](figures/exposures_turnover.png)
