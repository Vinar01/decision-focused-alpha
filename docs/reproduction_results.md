# Reproduction outcome

**The unmodified public OSCAR pipelines executed across all five seeds in the authors' aggregation script. Published numerical performance and exact-k holdings were not reproduced.**

The upstream revision is `8bc1e802b834bf82fe144e98cdd9e2227607c3e7`; its scientific dependencies were pinned under CPU Python 3.12. The original generator downloaded 2,559 dates by 47 EuroStoxx50 stocks for 2016–2025. An immutable return snapshot and checksum are under `data/raw/euro50_upstream_v1`. This is a redownload, not the authors' unavailable price/constituent snapshot.

All runs set k=round(.10×47)=5 and used rolling 100-day windows. PFL/DFL used 300 optimizer updates, batch 32, a 256/128 tanh MLP, dropout .1 and learning rate .001; DFL alpha=.5. These are public-code defaults, which differ from Appendix B's architecture and batch size. Each test trace covers 412 dates, 2024-05-22 to 2025-12-30. The source does not charge transaction costs. The initially attempted seed 0 remains in the evidence archive; the table below uses only the paper's listed seeds 16, 37, 47, 214 and 1947.

| Method | Paper daily Sharpe, Euro k=5 | Our five-seed mean daily Sharpe | Seed SD | Mean source MDD | Mean active positions | Mean gross |
|---|---:|---:|---:|---:|---:|---:|
| Historic + OSCAR | .156 | .099914 | .000000 | .314639 | 47 | 6.946821 |
| PFL + OSCAR | .809 | .047256 | .023016 | .349573 | 47 | 6.698047 |
| DFL + OSCAR | .955 | .059832 | .034416 | .337345 | 47 | 6.982183 |

The source reports **unannualized daily Sharpe**. Do not mix it with annualized extension metrics. The source MDD omits initial wealth from its peak; the table preserves that convention. Historic labels every deterministic output `seed0` even when the CLI is invoked with a listed seed, so its seed SD of zero is repeated identical output, not independent estimator uncertainty. DFL beat PFL in three of five paired listed seeds, but its five-seed mean was below Historic. No significance test or net-of-cost claim follows from these five dependent tests.

The smooth gate mass averages approximately five, but every saved portfolio held all 47 stocks at the source's `1e-8` threshold. Mean net exposure is approximately **+1**, with gross exposure between 6.7 and 7.0. This directly confirms the source audit's distinction between k-mass and actual sparse support. The reproduced source portfolios are not market neutral. The paper table and our five-seed means use nominally corresponding methods and cardinality, but differ markedly; this does not prove which data or implementation discrepancy caused the gap.

Evidence: `reports/tables/reproduction.csv` aggregates the five listed seeds; `reports/tables/reproduction_runs.csv` links each of 15 method/seed results to its summary and records run time, test dates, panel checksum, support and exposures. Full traces, model checkpoints, stdout/stderr, exact commands, exit status and environment are under `artifacts/reproduction/e300_s*_paper_seed/` and companion JSON/log files. The initial seed-zero result is under `artifacts/reproduction/e300_s0_shared_memory/`. The aggregation is executable with `.venv/bin/python scripts/summarize_reproduction.py`; rerun a source seed with `.venv/bin/python scripts/reproduce.py --seed 16 --attempt fresh_name` after restoring the pinned checkout and raw snapshot. The runner refuses duplicate attempt names and now verifies the upstream Git revision before execution.

Initial attempts inside the restricted sandbox failed before calculation because OpenMP could not open shared memory. Failed logs and exit statuses remain. The unrestricted local runs succeeded without changes to scientific settings. The generator emitted its expected `pct_change` forward-fill deprecation warning; all solver/numerical warnings remain in the raw logs.

Numerical agreement is limited by the absent author snapshot, public-code/paper setting differences, full-sample standardization, risk-factor orientation and parameter-unit issues, and the soft implementation's lack of support constraints. These are documented explanations and risks, **not** a quantitative attribution of the gap. Other markets, SDP and PGA experiments were not run. Reproduction success is limited to executing the unchanged public OSCAR pipelines on a documented redownload.
