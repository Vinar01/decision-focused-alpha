# Independent extension methodology

## Information sets and labels

`data.py` creates features after observed close t. Orders specify target weights for the next session's close; the label is adjusted C[t+1+h]/C[t+1]-1, h=5. This assumes a target-weight closing order can be sized at execution using pretrade NAV. It is an idealized close auction proxy, not a verified fill. Raw prices are used only for dollar-volume capacity; return ratios consistently use adjusted prices. No backwards or forwards price imputation is performed. Missing held-asset marks abort. Vendor revisions and adjustment availability are not point-in-time audited.

The SPY date index supplies observed US sessions; there is no separately validated exchange holiday schedule. Eligibility uses 60 observed historical closes and 20-session historical dollar volume above $10m, never future history. Fixed selection of survivors is disclosed separately. Changing eligibility is supported by zero position caps; unresolved delisting marks are deliberately not invented. No sector labels or fundamentals are included in empirical runs.

## Features, prediction and risk

Thirty candidate features in six families are in the machine-readable registry (`features.py`). They are hypotheses, not established profitable alphas. Normalization is a same-date eligible cross-sectional rank in [-1,1]; missing raw observations remain missing in storage and become neutral zero for prediction. There is no fitted full-sample scaler. Equal directions are prespecified; IC signs and calibration slopes use training observations only. Ridge and XGBoost learn asset-level returns with a shared feature mapping. The shared MLP has 30 inputs, 32/16 tanh hidden layers, one bounded output scaled to +/-2% per holding horizon. PFL and DFL share architecture, seeds and blocks.

Daily covariance uses the previous 60 observations through the signal close, 10% shrinkage toward trace(S)/N times identity, and 1e-8 diagonal jitter. Holding-period covariance is h*S, an IID time-aggregation approximation. A=chol(h*S)' satisfies ||Aw||²=w'(h*S)w. SPY beta uses the same past window. Risk estimation is exogenous to network parameters.

## Portfolio program

Minimize [-mu'w + lambda_r ||Aw||² + lambda_t ||w-p||_1]/s + 1e-6||w||²,

subject to 1'w=0, ||w||_1<=1, |w_i|<=cap_i, ||Aw||<=.12*sqrt(h/252), and |beta'w|<=.1. Here s=.02, lambda_r=5, lambda_t=.001; cap_i=min(.05,.01*ADV_i/$1m) for eligible stocks, zero otherwise. A turnover penalty is not a hard turnover cap. Gross is a limit, not a target: the optimizer can abstain. CVXPY checks DPP. The risk norm uses a factor parameter rather than a parameterized quadratic form. The tiny ridge makes the objective strictly convex. Zero is feasible even if optional exposure constraints eliminate all opportunities.

Optional sector bounds accept an externally supplied historical exposure matrix; only synthetic tests exercise this interface. Empirical runs constrain beta but dollar neutrality is not synonymous with beta neutrality; the .1 band permits beta and realized beta can drift. Measure both. No capacity claim follows from the simple ADV cap.

`NeutralOptimizer.differentiable` uses CVXPYlayers/diffcp/Clarabel with 1e-9 tolerances and max_iter=300. Inference solves the identical convex program with direct Clarabel and 1e-9 tolerances. The initial stopped SCS attempt used eps=1e-7 and max_iters=20000 and emitted `Solved/Inaccurate`; its artifacts remain. Tests compare small analytic solutions and central finite differences. Feasibility checks reject material violations; gradients are required finite. The problem is only almost-everywhere differentiable; kinks/active-set changes can invalidate finite differences. The partial SCS versus Clarabel validation outcomes differ materially, so optimizer-sensitivity remains a limitation, not a claim that solver choice is economically irrelevant.

## Training loss

L=(1-alpha)*mean((mu-r)^2)/s² + alpha*(-r'w + lambda_r||Aw||² + lambda_t||w-p||_1)/s.

This differs intentionally from upstream: scaled mixed one-period utility, explicit risk/turnover, raw-unit labels and dollar neutrality. It does not optimize full-sample Sharpe. alpha changes the balance of normalized components, not a guaranteed percentage of gradient influence. Use realized future returns only as supervised loss targets. Each contiguous training block starts flat; previous learned positions are detached between dates, so this is a truncated-state approximation, not backpropagation through the complete trading path. The loss turnover is a proxy at the signal mark, not the exact future execution cost. PFL trains the same network with alpha=0.

## Sparsity

The primary method is dense with bounded gross exposure; L1 turnover is not an exact-cardinality constraint. Optional hard inference selects up to floor(k/2) positive and remaining negative positions from the initial solution, sets other caps to zero, then re-solves the original program. This is at-most-k and nondifferentiable through selection. All constraints are rechecked; fewer positions or a zero portfolio are allowed. It is never called exact-k differentiable long-short selection.

## Accounting conventions

Every target weight denotes notional divided by **pretrade** NAV. Costs are deducted from that NAV, so after-cost normalized exposures can be slightly larger; limits apply to target/pretrade capital. Dollar turnover=sum |w_new-w_old_drifted|, with no division by two. Entry trading cost is turnover times a combined commission/spread/slippage rate. Default 10bp per unit notional, with 0/5/10/25/50bp sensitivity. Borrow is 100bp/year on entry short notional, financing spread 50bp/year on entry long notional, prorated actual calendar days/365. This uses constant entry notional during each holding period and does not model daily borrowing/locate changes.

Gross holding return=w'r. Net return=gross-trading-borrow-financing-final liquidation. Holding drift at next execution is w_i(1+r_i)/(1+net_return); zero/ineligible prices are never used to mark nonzero positions. Signal-time turnover input uses the previous positions marked only through that signal close, and prior entry trading cost; accruals are omitted from that decision-state approximation. Actual execution turnover uses the fully drifted account with all prior costs. Starting portfolios are flat for each fold and final positions are liquidated with an explicit terminal fee. Log every signal, information cutoff, entry/exit, prediction, target/executed weight, cap, prior holdings, P&L and costs.

We report strategy returns in a zero-base-rate/excess-collateral convention; symmetric base-rate cash and financing terms cancel initially for a dollar-neutral book. Financing spread and borrow do not cancel. Intraperiod drift, cash interest differences, dividend withholding and short tax/locate rules are not modeled. Adjusted short returns approximate dividend liability but do not reconstruct actual cash events. This is a research backtest, not an execution simulator.

## Statistical inference

Annualization uses 252/h observations per year; geometric annual return, sample volatility and annualized mean/vol Sharpe. Drawdown includes initial wealth 1. Downside deviation uses all observations with a zero target. Rank IC and R² are computed on eligible realized labels, with R² benchmarked to the training grand mean. Paired circular block bootstrap preserves local time dependence; it conditions on selected fitted models. It does not repair dataset selection bias or fully account for searching objectives and features. Two primary folds get both 95% and Bonferroni-adjusted 97.5% intervals. Seed dispersion is not a market-return confidence interval. Full training, validation, and test tables are retained.
