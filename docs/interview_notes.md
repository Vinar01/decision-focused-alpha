# Research interview questions and defensible answers

Use this alongside `experimental_results.md`, the complete metric CSVs and `resume_evidence.md`. Numeric conclusions belong to those executed evidence records; do not substitute the paper's numbers for ours.

### 1. What question did you actually test?
Whether a shared, capacity-matched MLP trained through a neutral risk/turnover optimizer improves cost-adjusted out-of-sample portfolio performance over the same MLP trained with MSE. The empirical domain is a fixed survivor-selected US panel, not the entire tradable equity market. The protocol freezes two chronological folds, three seeds, costs and validation selection before test backtesting.

### 2. Why could DFL outperform MSE?
With unconstrained quadratic utility, optimal weights approximately involve the inverse risk matrix applied to forecasts. Error in a high-risk or constrained direction can have little decision impact, while a small error in an unconstrained low-risk direction can dominate allocation. DFL changes parameters using the local optimizer Jacobian. Our layer includes neutrality, caps, beta and turnover, so only feasible decision changes transmit useful gradients. This is a motivation, not proof of empirical superiority.

### 3. When should it fail to outperform?
When prediction is already statistically efficient, the optimizer is insensitive to reasonable errors, or labels are too noisy for useful utility gradients. Binding constraints can create nearly flat regions, and transaction costs can erase weak alpha. Our small training blocks and fixed panel also limit generalization; the full outcome tables and shuffled/zero controls must be read before celebrating DFL.

### 4. Is the paper directly training test Sharpe?
No. `third_party/.../losses.py` combines negative raw next-period return with normalized MSE. The oracle part of regret is omitted because it is constant in model parameters. Sample Sharpe is computed later for evaluation. Our loss also uses one-period utility with explicit risk and turnover, not a sample-Sharpe gradient.

### 5. What is the strongest reproduction finding?
The unchanged soft OSCAR code ran but held 47 assets on average when k=5, and did not match the paper's reported daily Sharpe values. `reports/tables/reproduction.csv` contains the three pipelines and actual support/leverage statistics. This supports a specific implementation audit, not a blanket claim that all OSCAR methods fail.

### 6. How do gradients pass through an argmin?
CVXPY canonicalizes the DPP problem into conic data. diffcp differentiates the local conic solution relation, producing a vector-Jacobian product back to expected returns. PyTorch chains that through the MLP. `optimization.py` and `models.py` implement the actual training path; tests verify finite, nonzero parameter gradients, prediction changes and central finite differences on a controlled problem.

### 7. What does DPP guarantee?
It restricts parameter dependence so canonical conic data can be differentiated and reused. It does not certify investment merit or globally smooth solutions. Our constructor asserts DPP and explicitly selects only active parameters when optional constraints are disabled. That check caught an initial bug, documented in the failure ledger.

### 8. Why use a covariance factor?
For S=LL', the variance is ||L'w||². Parameterizing A=L' makes `sum_squares(A@w)` compatible with the layer. Passing lower L without transposing generally measures a different covariance L'L. An identity test checks the exact relationship; this was also a substantive upstream discrepancy.

### 9. Is the portfolio program convex?
For fixed nonnegative coefficients, the negative linear return, quadratic risk, L1 turnover and ridge are convex. Neutrality is affine; gross, position, beta and risk bounds define convex sets. The positive ridge yields strict convexity in w. This does not make feature/model training convex.

### 10. Why add covariance shrinkage?
Sample covariance is noisy and can be ill conditioned. We shrink 10% toward scaled identity and add diagonal jitter, using only the last 60 sessions. This improves conditioning and reduces extreme weights but adds bias. h*S aggregation assumes serially uncorrelated stationary daily returns, an explicit limitation.

### 11. How is market neutrality defined?
Targets satisfy sum(w)=0. The primary program also bounds estimated SPY beta within .1; it does not set beta exactly zero. Gross exposure and per-name caps are enforced. Realized beta is separately measured in the metric table. Dollar-neutral is not equivalent to sector-neutral, beta-neutral or factor-neutral.

### 12. Do you achieve exact cardinality?
No. The primary extension is dense. Optional inference takes separate positive/negative support budgets and re-optimizes with zero caps elsewhere, giving at most k active names. The discrete selection is not differentiable. Feasibility and support are tested after conversion; a zero portfolio is allowed.

### 13. What does smooth top-k actually enforce?
The upstream gate uses sigmoid scores with a shared shift so its mass sums to k. Its derivative is a diagonal matrix minus a rank-one adjustment. Finite sigmoid values are positive; a sum-to-k mass budget is not exactly k nonzeros. Masking means also does not prevent nonselected assets from acting as risk hedges. The audit test checks this distinction directly.

### 14. Why is whitening-space sparsity insufficient?
Multiplication by a dense Cholesky factor mixes asset coordinates. Keeping k transformed coordinates need not retain k stocks after mapping back. The paper's geometric projection argument applies to transformed supports; treating it as a global original-support optimum requires additional justification. Our code calls hard support selection a heuristic.

### 15. Where is the main data bias?
The US stocks were selected among currently surviving liquid names. Historical eligibility uses past information, but it cannot undo the original survivor-selected universe. Yahoo revisions, missing delistings, corporate-action reconstruction and absent borrow histories add limitations. No institutional-realism claim is made.

### 16. What did you learn from Open Source Asset Pricing?
Public signals and portfolio return series are not automatically the stock-level price/return/volume data needed here. Official code documents WRDS/CRSP inputs for stock returns. We inspected the documentation but did not obtain licensed raw return histories or reuse OpenAP code. The data-provenance document links the exact sources.

### 17. How do you prevent time leakage?
Features/risk end at signal close; labels begin at the following close. Splits purge observations whose exits exceed partition boundaries. Cross-sectional normalization is contemporaneous; IC weights, slopes, model fits and strongest-signal ablations use training only. Prefix-mutation tests ensure later prices do not change earlier features or covariances.

### 18. Why can the final label be used in training?
It is a supervised target after its realization, not an input to the decision at that date. The loss can evaluate the realized return of training positions. During evaluation, predictions are generated from the saved model and features, sealed before test metrics. The optimizer receives no current label.

### 19. What is the execution convention?
Signals are available after close t, target-weight orders execute at close t+1, and positions exit after five more sessions. Prices are adjusted close proxies, not reconstructed auction fills. Pretrade NAV sizes positions; charges reduce NAV. The one-session latency removes same-close execution, but the close auction/target-weight assumption remains idealized.

### 20. How do you calculate turnover?
Sum of absolute changes from drifted pretrade holdings, without halving. That convention charges both long and short changes consistently per traded notional. Actual future execution drift enters accounting only; signal-time drift supplies the optimizer's approximate previous-position input. Final liquidation has a separate fee and is included in reported turnover/trade counts.

### 21. What happens to short P&L?
A negative weight times a negative return produces positive gross P&L. Borrow is separately charged on short notional. Adjusted returns approximate dividend obligations but not tax/recall/locate mechanics. A hand-verified two-asset test checks sign and drift logic.

### 22. Why doesn't risk-free financing vanish completely?
Symmetric base-rate financing/collateral terms cancel initially under dollar neutrality in the chosen excess-return convention. Borrow fees and financing spreads do not cancel, and drift can change net exposure. The backtest uses zero base rate plus explicit spread/borrow charges rather than silently treating all financing as free.

### 23. How realistic are transaction costs?
They are transparent linear scenarios, not a calibrated impact model. The primary combines commission/spread/slippage at 10bp per unit traded and adds borrow and financing. ADV caps are rough capacity controls at $1m reference capital. Sensitivity reprices stored trades; it does not retrain for every cost or fully recompute a different NAV-dependent policy.

### 24. How are ML baselines kept fair?
PFL and DFL share features, architecture, initialization, chronological training blocks, downstream feasible set, risk and execution. Ridge and XGBoost receive documented small validation grids. DFL has an extra alpha-selection budget, explicitly disclosed. All candidates are retained, including weak/no-trade equal-signal outcomes and the interrupted solver attempt.

### 25. Why can prediction MSE and portfolio returns disagree?
Neutrality removes common forecast shifts, constraints suppress some errors, and turnover changes which forecasts are actionable. Lower MSE can improve economically irrelevant components. The report compares both MSE/Rank IC and resulting portfolios; any empirical claim must be checked against those tables rather than assumed from this argument.

### 26. What is alpha's interpretation in the mixed loss?
It weights normalized terms: MSE/.02² and decision utility/.02. This avoids the upstream mixture of raw return and standardized MSE units, but alpha is still not a gradient contribution percentage. Gradients depend on the model, active set and risk matrix. Selection is across .5,.9,1 on validation; alpha=0 is PFL.

### 27. Is training fully differentiable through time?
No. Each 32-date contiguous training block starts flat, and previous positions are detached between steps. Gradients flow through the current solve, not the complete portfolio history. This truncation lowers compute and improves tractability, but may underweight long-run turnover consequences. The report calls it a one-step utility approximation.

### 28. What did the solver issue teach you?
SCS emitted accuracy warnings and was slow. Clarabel is supported by the installed diffcp version and passed analytic, gradient and solver-agreement tests, so the full grid restarted before any test evaluation. Partial validation outcomes differed materially, showing numerical training sensitivity. Both attempts remain; solver choice was not selected on final test Sharpe.

### 29. How do you handle uncertainty?
The primary comparison is a paired moving-block bootstrap of DFL-minus-PFL seed-ensemble Sharpe using common resampled dates. Eight-week blocks preserve some dependence. Seed SD describes initialization sensitivity, not return-sampling uncertainty. We also provide 97.5% intervals for two primary comparisons, but do not claim complete multiple-testing correction.

### 30. Are the two folds independent?
No. The second expanding training set includes earlier historical evaluation periods, as information would become available later. Test intervals are nonoverlapping but regimes and common stocks remain dependent. Fold-specific intervals and results are reported separately; two folds are not two independent universes.

### 31. How do you detect overfitting to one alpha?
Training-only diagnostics choose the strongest absolute Rank IC signal for a removal experiment. A separate experiment removes the entire momentum family. Both PFL and the selected DFL objective are retrained at the prespecified seed. The resulting test ablations are descriptive and cannot be used to replace the headline model after seeing results.

### 32. What do the controls establish?
Zero predictions test abstention and no-cost accounting. Random forecasts provide a naive feasible optimizer control. Shuffled training labels permute stock outcomes within each training date, preserving the market cross-section while destroying asset mapping; no cross-partition labels are used. These diagnose implementation and chance sensitivity but are not a complete randomization inference study.

### 33. What is alpha decay, and did you measure it?
It is the weakening of a signal's conditional predictive information as the trade is delayed or held longer. This study fixes one-session latency and five-session holdings; it does not estimate a full decay curve. A daily/horizon sensitivity experiment remains outstanding. Do not infer decay robustness from one horizon.

### 34. What would you change with better data?
Use permanent IDs, effective-dated constituents/classifications, delisting recovery returns, point-in-time adjustment availability, historical borrow and volume/auction records. Preserve the same model-selection protocol and run on an untouched licensed panel. The Panel interface can accept those prices, but their validation and ingestion rules must be implemented, not assumed.

### 35. What is genuinely your contribution?
An independent source/mathematical audit, new causal signal and neutral optimizer code, financial tests, sealed experiments and a transparent evidence ledger. We do not claim invention of decision-focused learning, CVXPYlayers, mean-variance optimization or OSCAR. Upstream MIT code is preserved separately. This is a research extension of an ICML paper, not our own ICML publication.

### 36. What claims should a resume avoid?
Avoid institutional-grade alpha, live trading, publication authorship, exact-k differentiable neutrality, statistical significance unsupported by stored intervals, or large performance improvements chosen from a favorable variant. Use only the implemented/tested components and the qualified empirical findings in the evidence ledger. Negative or inconclusive comparisons are defensible research outcomes.
