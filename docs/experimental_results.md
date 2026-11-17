# Experimental results


All results below come from the sealed configurations and snapshots; no performance is synthetic.


f2020: DFL minus PFL seed-ensemble net Sharpe = 0.630; paired 95% block-bootstrap interval [-1.356, 2.590].

f2023: DFL minus PFL seed-ensemble net Sharpe = 0.556; paired 95% block-bootstrap interval [-1.027, 2.162].

DFL seed-ensemble net Sharpe is -0.195 and -0.847, respectively. Both are negative; both improvement intervals include zero. This study does not establish a profitable strategy or a statistically supported DFL advantage.


See reports/tables/metrics.csv for every strategy/seed, primary_comparisons.csv for paired uncertainty, and artifacts/limited_equity_v2/validation_candidates.csv for all tuning attempts.


Final tables use artifacts/limited_equity_v2/evaluation_corrected/. A tied-score quantile bug was mechanically repaired after initial test evaluation; original outputs remain and all non-quantile net Sharpes are identical. This is not a new untouched test.

The equal-signal and strongest-single-signal calibrated baselines abstained because their training-fitted nonnegative amplitude was zero. Undefined Sharpe is retained as missing. The raw-score quantile comparator remains active. Ridge outperformed mean DFL net Sharpe in both folds.

Resume claims must qualify survivor selection, costs, test dates and uncertainty. No institutionally realistic alpha conclusion is supported.