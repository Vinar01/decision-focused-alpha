# Decision-Focused Alpha Learning

A Python research project comparing prediction-focused and decision-focused learning for constrained, market-neutral portfolio construction. It independently extends and audits the methodology of Jeon et al. (ICML 2026); this project is not itself an ICML publication.

## Implementation

- Thirty candidate features across momentum, reversal, volatility, liquidity, risk, and trend.
- Ridge, XGBoost, and matched prediction-/decision-focused neural baselines.
- Differentiable convex optimization with dollar, gross, name, volatility, beta, and capacity constraints.
- Chronological selection, delayed execution, trading/borrow/financing costs, and paired uncertainty estimates.
- Solver, gradient, causality, accounting, and synthetic integration checks.

![Executed net wealth paths](reports/figures/cumulative.png)

## Results and status

The limited-data pipeline is executed: 36 stocks, two held-out periods, three neural seeds, and 54 strategy/seed/ablation records. DFL net Sharpe was **−0.195** and **−0.847** across the two periods. Its estimated advantage over PFL was inconclusive: both paired confidence intervals include zero.

**Incomplete:** point-in-time constituents and delistings, broader universe/constraint robustness, additional paper configurations, and prospective validation. The survivor-selected data and modeled execution do not support a production-readiness claim.

## Run

Python 3.12; CPU execution is supported.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
pip install -e . --no-deps --no-build-isolation
make test
make smoke
```

Raw vendor data, checkpoints, and the upstream checkout are excluded. The [detailed guide](docs/project-guide.md) explains data acquisition, upstream restoration, and experiment replay; the upstream audit test requires that pinned checkout.

## Evidence and design

[Publication checks](docs/publication-checks.md)


[Research report](reports/research_report.md) · [Methods](docs/methodology.md) · [Primary comparisons](reports/tables/primary_comparisons.csv) · [Verified claims](docs/resume_evidence.md) · [Acceptance and remaining work](docs/acceptance.md)

[Paper analysis](docs/paper_analysis.md) documents the source audit and independent changes. The [project MIT license](LICENSE) does not replace upstream notices or grant rights to vendor data.
