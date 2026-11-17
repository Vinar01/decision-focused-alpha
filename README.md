# Decision-Focused Alpha Learning and Market-Neutral Portfolio Optimization

**An executed, limited-data research extension of an ICML 2026 paper. Not an ICML publication by this project's owner, and not a production trading strategy.**

Can training through portfolio decisions improve the net performance of a financial alpha ensemble? This repository implements and tests that hypothesis with causal features, conventional ML comparators, a differentiable neutral optimizer, explicit costs and chronological validation.

The result is **inconclusive and economically negative**. DFL's point-estimated advantage over PFL is positive, but both confidence intervals include zero and both DFL seed ensembles have negative net Sharpe. The data are survivor-selected; there is no institutional-realism or profitable-alpha claim.

## Read the evidence first

- [Full project explanation and outcome record](docs/project_full_explanation.md)
- [Research report (PDF)](reports/research_report.pdf) and [Markdown report](reports/research_report.md)
- [Primary comparisons](reports/tables/primary_comparisons.csv), [all 54 strategy/seed/ablation records](reports/tables/metrics.csv), [50 validation candidates](artifacts/limited_equity_v2/validation_candidates.csv)
- [Paper and mathematical audit](docs/paper_analysis.md), [source-faithful reproduction results](docs/reproduction_results.md)
- [Methodology](docs/methodology.md), [data provenance](docs/data_provenance.md), [limitations](docs/limitations.md), [acceptance and unfinished work](docs/acceptance.md)
- [Resume evidence ledger](docs/resume_evidence.md), [36 interview questions](docs/interview_notes.md), [12-minute presentation outline](docs/presentation_outline.md)

| Held-out executions | PFL net Sharpe | DFL net Sharpe | Difference | Paired 95% block-bootstrap CI |
|---|---:|---:|---:|---:|
| 2020-01-03–2022-12-23 | -0.826 | -0.195 | +0.630 | [-1.356, 2.590] |
| 2023-01-10–2025-12-30 | -1.403 | -0.847 | +0.556 | [-1.027, 2.162] |

Annualized ratios of the equal-weight average of separately costed seed accounts, **not** the average of seed Sharpes. Three seeds, one fixed 36-stock universe, five-session holdings, 10bp one-way trading, 100bp annual short borrow and 50bp long financing spread. Bootstrap: paired circular blocks of eight observations, 1,000 resamples. Both 95% and two-comparison Bonferroni 97.5% intervals are saved. Neither corrects survivor selection or all model-search uncertainty. Ridge has better mean net Sharpe than DFL in both folds.

![Net wealth paths from stored real-data experiments](reports/figures/cumulative.png)

## Scientific contribution and attribution

The starting point is [Jeon et al., Decision-focused Sparse Tangent Portfolio Optimization, ICML 2026](https://proceedings.mlr.press/v306/jeon26a.html) and its [official MIT code](https://github.com/feuerwerksh/Diffble-card-SR). The unchanged public pipeline is pinned to `8bc1e802b834bf82fe144e98cdd9e2227607c3e7` and kept under `third_party/`. Its license is preserved separately.

The audit identifies full-sample standardization, a Cholesky orientation discrepancy, and a soft k-mass mask that does not constrain actual holdings. On a redownloaded EuroStoxx50 panel, Historic, PFL and DFL completed with public defaults and all five seeds listed by the authors; all averaged 47 holdings for nominal k=5. Their five-seed mean **daily** Sharpe values were .099914, .047256 and .059832. [Per-seed evidence](reports/tables/reproduction_runs.csv) is retained. This is a successful **code execution**, not confirmation of published numerical performance or exact cardinality.

Independent code in `src/dfalpha/` adds:

- Thirty [candidate features](docs/feature_registry.md) across momentum, reversal, volatility, liquidity, risk and trend shape; registry, coverage, IC/Rank IC, quantile spreads and redundancy analysis.
- Training-only equal/IC calibration, Ridge, XGBoost, matched PFL/DFL MLPs, zero/random/shuffled-label controls and feature-removal experiments.
- A DPP-compliant convex layer with dollar neutrality, gross/name/volatility limits, historical beta bands and simple ADV capacity; optional sector interface and at-most-k inference re-optimization.
- Delayed execution, drifted pretrade positions, financing/borrow/trading charges and terminal liquidation, with decision/holding traces.
- Sealed validation selection, immutable snapshot checksums, environment/source fingerprints, checkpoints, paired bootstrap intervals, figures and honest failed-attempt logs.

The primary extension is dense. Hard support selection is nondifferentiable and only guarantees **at most k**, not exact-k differentiable selection. The loss is scaled one-period risk/turnover utility plus MSE, not test Sharpe optimization.

## What is available locally

Raw per-symbol Yahoo OHLC/actions, consolidated parquet, processed feature parquet/NPZ, model checkpoints and full holdings parquet are present in this workspace. Large/vendor artifacts are excluded from Git; the lightweight evidence and hashes are committed. A fresh vendor download can change, so exact numerical replay requires the preserved local snapshots. Do not infer permission to redistribute vendor data from the code's MIT license.

The extension snapshot has 36 stocks plus SPY, 3,270 observations per symbol from 2013-01-02 through 2025-12-31. Signals start after a 252-session warmup. No fundamentals, delistings, historical index membership or historical sector labels are invented. The observed SPY dates serve as the session calendar; no separate early-close reconciliation is claimed.

## Setup and verification

Tested on Python 3.12, arm64 macOS, 16 GiB RAM, 10 logical CPUs; CPU only. The core scientific pins match upstream. The complete installed dependency lock is supplied; no GPU is required.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install -e . --no-deps --no-build-isolation
make test
make smoke
```

Twelve grouped tests exercise causal prefixes, labels and purged splits, missing marks, hand-computed features, corporate-action return conventions, analytic portfolio solutions, neutral/risk/sector/cap feasibility, hard support, nonzero finite gradients, finite differences, P&L/cost/drift, deterministic training, checkpoint reload, solver agreement and audited upstream behavior. `make smoke` is a synthetic end-to-end engineering test, explicitly separate from empirical results. Restore upstream below to run its audit test rather than skip it.

Some restricted macOS sandboxes prevent OpenMP shared-memory access. The initial failures are retained; tests and experiments ran successfully with local process permission. Ordinary local Python execution outside that restriction needs no scientific-code change.

## Original paper reproduction

```sh
git clone https://github.com/feuerwerksh/Diffble-card-SR.git third_party/Diffble-card-SR
git -C third_party/Diffble-card-SR checkout 8bc1e802b834bf82fe144e98cdd9e2227607c3e7
.venv/bin/python scripts/reproduce.py --download
.venv/bin/python scripts/reproduce.py --attempt fresh
```

The runner verifies the pinned upstream revision and refuses to overwrite an existing attempt. It stores commands, hashes, stdout/stderr, exit status and runtime. `--epochs` and `--seed` are explicit; default is 300 updates, seed 0, k=10%, OSCAR. After the seed-zero run, five listed paper seeds were executed with the same panel and settings and summarized by `scripts/summarize_reproduction.py`. [Protocol](docs/reproduction_protocol.md) documents code/paper setting differences and the redownload caveat. SDP/PGA and other markets remain unexecuted.

## Extension workflow

On a fresh worktree with no run of this name:

```sh
make download
make prepare
make train
.venv/bin/python -m dfalpha.cli evaluate --evaluation-dir evaluation_corrected
.venv/bin/python -m dfalpha.cli report --evaluation-dir evaluation_corrected
.venv/bin/python scripts/audit_numerics.py
.venv/bin/python scripts/build_evidence.py
```

The saved run is `limited_equity_v2`. Training refuses to overwrite completed or failed attempts. To rerun experiments in this already populated workspace, copy `configs/study.json` to a new config and change **only its `name`** to a new identifier; then pass `--config configs/replay.json` to prepare/train/evaluate/report. Preserve the raw dataset name to reuse its verified snapshot. The supplied evidence builder intentionally refers to the official study, not an arbitrary replay. `make evaluate` and `make report` use the corrected evaluation directory by default.

Model selection is done before test backtesting. The 50 validation candidates include alpha 0/.5/.9/1 across three seeds, small Ridge/XGBoost grids, controls and feature removals. DFL chooses alpha using mean validation Sharpe; the later fold expands historical training. There is no test-based model replacement.

## Honest execution history

`artifacts/limited_equity_v1/` is the stopped SCS validation attempt, with its config retained. Slow/inaccurate solves motivated a synthetic benchmark and a full Clarabel rerun before test evaluation; no test result drove that solver choice. Partial validation outcomes differed substantially, a remaining numerical sensitivity.

`artifacts/limited_equity_v2/evaluation/` is the first test evaluation. Output inspection found a quantile baseline sorting tied, zero-calibrated predictions. `evaluation_corrected/` uses raw equal-ensemble ranking scores and abstains on constant scores. The original is preserved; every other net-Sharpe result, including the primary comparisons, is identical. This is a **post-test mechanical correction**, not a new untouched evaluation. See [failure ledger](docs/failure_log.md).

## Repository map

```text
configs/                frozen study and retained SCS attempt
src/dfalpha/
  data.py               verified panels, causal samples and splits
  features.py           registry and feature computations
  models.py             ensembles, Ridge/XGBoost, PFL/DFL training
  optimization.py       differentiable conic program, hard support, drift
  backtesting.py        event accounting and holdings traces
  evaluation.py         performance, IC and paired bootstrap
  experiments.py        preparation, selection seals and evaluation
  reporting.py          artifact-driven figures, tables and PDF
scripts/                download, upstream runner, smoke and evidence
tests/                  substantive financial/numerical checks
docs/                   analysis, protocols, limitations and interview evidence
reports/                research report, figures, tables and hashes
artifacts/              all successful, stopped and failed outcomes
third_party/            attribution and pinned reference checkout
```

The complete production-quality scope remains unfinished. Highest-priority next steps are point-in-time data with delistings and identifiers, realistic borrow/execution validation, independent universes, horizon/rebalance sensitivity and broader predeclared robustness. Do not tune on these results and reuse these periods as untouched tests.
