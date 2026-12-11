# Decision-Focused Alpha Learning

A Python research framework comparing prediction-focused and decision-focused learning for constrained, market-neutral portfolio construction. It independently extends and audits Jeon et al.'s portfolio optimization methodology.

## Features

- Alpha features spanning momentum, reversal, volatility, liquidity, risk, and trend.
- Ridge, XGBoost, and matched prediction-focused and decision-focused neural baselines.
- Differentiable convex optimization with dollar, gross, name, volatility, beta, and capacity constraints.
- Chronological model selection, delayed execution, and trading, borrow, and financing costs.
- Gradient, solver, causality, accounting, and synthetic integration checks.

## How it fits together

The feature pipeline produces causal inputs for conventional predictors and matched neural models. In the prediction-focused path, model fitting and portfolio construction are separate. In the decision-focused path, training passes through a differentiable optimization layer so the model can account for the downstream allocation objective.

Both paths share chronological selection rules and an explicit costed backtest. Optimization constraints, pretrade position drift, and execution conventions are modeled as separate components. The source audit distinguishes the upstream methodology from the independent feature library, neutral-portfolio extension, and accounting changes in this repository.

| Location | Responsibility |
|---|---|
| `src/dfalpha` | Features, models, optimization, and backtesting |
| `configs` | Study settings and portfolio constraints |
| `scripts` | Data acquisition, reproduction, and audit helpers |
| `tests` | Gradients, feasibility, chronology, and accounting |
| `docs` | Methodology, source attribution, and remaining work |

## Stack

Python, PyTorch, CVXPY, CVXPYlayers, NumPy, pandas, scikit-learn, XGBoost, and pytest.

## Run

Requires Python 3.12. CPU execution is supported.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
pip install -e . --no-deps --no-build-isolation
make test
make smoke
```

Raw vendor data, checkpoints, and the upstream checkout are excluded. The project guide covers data acquisition, restoring the pinned upstream source, and experiment replay.

## Documentation

[Methods](docs/methodology.md) · [Project guide](docs/project-guide.md) · [Technical report](reports/research_report.md) · [Source audit](docs/paper_analysis.md) · [Development status](docs/acceptance.md)

The [project MIT license](LICENSE) does not replace upstream notices or grant rights to vendor data. This independent project is not itself an ICML publication.
