# Paper and source audit

Primary sources: [Jeon et al., ICML 2026](https://proceedings.mlr.press/v306/jeon26a.html), all 18 PDF pages including appendices; [official implementation](https://github.com/feuerwerksh/Diffble-card-SR), revision `8bc1e802b834bf82fe144e98cdd9e2227607c3e7`. MIT copyright 2026 Seunghoon Choi is preserved in the upstream checkout. This analysis includes independent mathematical criticism, not only a description of the authors' claims.

## Problem and geometry

For excess expected returns mu and positive definite covariance S, the paper studies maximizing mu'w / sqrt(w'Sw), subject to 1'w=1 and at most k nonzeros. Shorts are permitted. This is neither long-only nor dollar-neutral. Choosing supports is combinatorial; even after solving a continuous problem per support, there are binomial(n,k) possible supports.

Independent derivation: write S=LL', z=L'w and a=L^{-1}mu. Then SR=a'z/||z||=||a|| cos(theta), and the unconstrained positive tangency ray is S^{-1}mu. Rescaling by a *positive* scalar preserves SR. Normalizing this ray to sum one requires 1'S^{-1}mu>0. A zero or negative sum cannot simply be divided away without changing feasibility or the sign of the ratio. Thus removal of the budget needs qualifications absent from a blanket appeal to scale invariance.

A fixed support K has tangency ray S_KK^{-1}mu_K (under the same sign qualifications). Whitening mixes assets: sparsity of L'w is generally not sparsity of w. The paper's Appendix A.2 proves a coordinate projection result in transformed space. That does not establish globally optimal original-asset support selection; the OSCAR asset-support pipeline must be treated as a heuristic.

## Convex layer and implementation discrepancy

Homogenization y=t*w yields maximize mu'y subject to 1'y=t, ||L'y||<=1, t>=0. Recover w=y/t only when t>0. The covariance factor is computed outside the layer, so the norm contains a parameter-affine expression. This is DPP-compatible and CVXPYlayers can implicitly differentiate the conic solution map. DPP alone does not guarantee a unique solution, smoothness everywhere, numerical accuracy or generalization.

The PDF Eq. 5 prints ||Ly|| although it defines S=LL'. `src/oscar.py:QCQPlayer` also passes the lower Cholesky L to `norm(L @ y)`; this measures y'L'Ly instead of y'Sy. In addition, code requires t>=1 whereas the displayed equation requires t>=0. This is a substantive restriction, not just the tiny recovery offset. The independent extension uses A=L' and asserts ||Aw||²=w'Sw.

## Smooth selection and actual sparsity

Source `selector.py` uses p_i=sigmoid(beta*(x_i+s)), x=|L'w|, and bisection on s such that sum p=k. Let v_i=beta*p_i*(1-p_i). Implicit differentiation gives ds/dx_j=-v_j/sum(v) and J=diag(v)-vv'/sum(v). Consequently J*1=0: a common score shift changes no gates. The backward vector product is g*v-v*sum(g*v)/sum(v).

This enforces fractional mass k, not k nonzeros: finite sigmoid outputs are strictly positive mathematically. `DiffbleOSCAR.run` masks **predicted means**, then solves again in the full universe with no support constraint. Even zero means can receive nonzero hedging weights under correlated risk. Therefore the public soft implementation cannot be described as exact-k holdings. The separate `baseline.OSCAR` hard path restricts to a chosen support and scatters back, giving at most k active assets; it is not differentiable through the discrete choice.

## Actual loss and gradient path

Verified in `losses.py`, `problem.py`, and `train.py`: L=alpha*(-r_raw'w(mu_hat))+(1-alpha)*mean((mu_hat-r_normalized)^2). The oracle term in regret is omitted because it is independent of model parameters. This is a one-period return surrogate with risk shaping inside the optimizer, **not** a derivative of realized sample Sharpe. Raw return decision loss and standardized MSE have different scales, so alpha is not a literal equal influence fraction.

The chain is theta -> MLP means -> first conic solve -> recovered weights -> Cholesky scores -> implicit sigmoid gate -> masked means -> second conic solve -> recovered weights -> realized-return loss. Covariance is exogenous to the network. Solver failures return NaN losses; training uses a NaN-safe mean. This can silently reduce the effective batch; logs must be retained.

## Experiment audit

The publication describes four 2016-2025 equity markets, a chronological 80/20 split, 100-day windows, rolling shrunk covariance, and five seeds. It reports stronger comparative results in larger markets, while a PFL SDP baseline leads in some smaller-market settings; these are external findings, not our results. Costs and leverage controls are absent. Appendix risk results qualify the Sharpe comparisons.

Code defaults: MLP 256/128 tanh, dropout .1; 300 optimizer updates, one randomly sampled batch of 32 per update; Adam lr .001 and weight decay .0001; alpha .5; top-k sharpness 5 and 32 bisection steps; covariance shrinkage .10 and jitter at least 1e-4. Appendix B instead specifies 512/256 and batch 64; Algorithm 1 depicts all minibatches per epoch. These are genuine source/paper mismatches. `aggregate.py` lists seeds 16,37,47,214,1947; CLI defaults to seed 0.

`data.build_splits` fits StandardScaler on the **entire** sample, then slices 80/20, then makes windows separately. This is test-distribution leakage and also drops the first 100 test observations. Covariance is computed from normalized returns, while realized P&L uses raw returns and predicted means are not inverted to raw units. `utils.summarize_returns` reports an unannualized daily ratio; preserve that convention rather than silently comparing it to annualized extension Sharpe. Initial wealth is omitted from the upstream drawdown peak, missing an initial loss. `evaluate.py` optionally interpolates realized returns for SDP stride>1; that is not an executable holding strategy and is excluded here.

## Baselines and architectural map

`data_generator.py` downloads; `data.py` windows/scales/risk; `model.py` builds MLP; `problem.py` routes decisions; `oscar.py` and `selector.py` build differentiable layers; `losses.py` / `train.py` optimize; `evaluate.py` walks time; `artifacts.py` persists; `aggregate.py` groups seeds. Historic uses each window's mean by default (the table caption describes full training estimates). PFL uses MSE with the same network; DFL uses the mixed loss. Downstream alternatives are OSCAR, SDP relaxation, and mSSRM-PGA. The used PGA code takes the k largest signed updated entries, whereas Appendix B.3 describes magnitude thresholding; the unused revised function clips to positives. Do not claim these are identical.

## Data generator audit

EURO/FTSE fetch download-date Wikipedia constituents; Nikkei uses a hardcoded list; KOSPI requires a separately supplied current KRX list. No historical constituent table or security identifier master is present. Complete-history column filtering excludes newer listings and many failed/delisted assets; the paper's stable-membership claim is not verified by this generator. FTSE retries names with a .L suffix. Yahoo adjusted prices are revised and not archived in the original repo; implicit adjustment defaults are version sensitive. `pct_change()` in pinned pandas defaults to forward-fill, potentially hiding missing prices as zero returns before complete-history filtering. Missingness, splits/dividends, suspensions and delisting returns have no explicit audit. Index calendars are inferred from the vendor's date union; asynchronous closes and currencies are not modeled. No volume/liquidity screen exists. Raw return CSVs and the original snapshot are not distributed.

## Extension required

Replace net-one normalization with explicit sum(w)=0, gross and position caps, ex-ante volatility, turnover, optional historically known sector and beta exposures. Use raw-unit predictions and risk, causal rolling features, training-only fitting, embargoed chronological labels, delayed execution, financing/borrow/cost accounting and drifted positions. A soft selection experiment must report realized density. Hard inference selection must re-optimize with support constraints, then recheck every exposure. A correct neural gradient and an honest data limitation are prerequisites to any empirical claim.
