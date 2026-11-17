# Reproduction outcome

**Computational reproduction executed; published performance and exact-k holdings were not reproduced.**

Unchanged upstream revision `8bc1e802b834bf82fe144e98cdd9e2227607c3e7`; pinned scientific dependencies; CPU Python 3.12. Download used the original generator. Output: 2,559 dates by 47 stocks. A separate immutable return snapshot and checksum are under `data/raw/euro50_upstream_v1`. This is a redownload, not the authors' snapshot.

All three methods used k=round(.10*47)=5, seed 0, rolling 100-day windows; PFL/DFL ran 300 updates, batch 32, 256/128 tanh MLP, dropout .1, lr .001. DFL alpha=.5. These preserve public defaults, which differ from Appendix B's architecture/batch size. Test trace covers 2024-05-22 through 2025-12-30 (412 dates). No transaction costs were charged upstream.

| Method | Paper table, Euro k=5 | Our daily Sharpe | Our MDD | Mean active positions | Mean gross exposure |
|---|---:|---:|---:|---:|---:|
| Historic + OSCAR | .156 | .099914 | .314639 | 47 | 6.946821 |
| PFL + OSCAR | .809 | .036573 | .350665 | 47 | 6.645865 |
| DFL + OSCAR | .955 | .049782 | .359563 | 47 | 6.866863 |

Paper numbers are external five-seed means; ours are a single seed. The source reports unannualized daily Sharpe. Do not mix these with annualized extension figures. The source MDD computation omits initial wealth from its peak; numbers above deliberately preserve its convention. Net exposure is approximately one in all runs, so these are not market-neutral portfolios.

The mean realized holding count is 47 despite k=5. This directly confirms the audit's distinction between mask mass and actual sparsity. DFL improved over PFL in this one run but underperformed Historic; there is no uncertainty estimate or credible cost-adjusted inference from this experiment. Matching dimensions does not prove matching data.

Evidence: `reports/tables/reproduction.csv`; `artifacts/reproduction/e300_s0_shared_memory/*/summary_metrics.csv`, full test traces, checkpoints, metadata; `artifacts/reproduction/*_shared_memory.json` store exact commands, environment and timing. Command: `.venv/bin/python scripts/reproduce.py --attempt shared_memory` (use a fresh attempt name to rerun). Source results took approximately 5.7s Historic, 14.3s PFL and 88.7s DFL; exact timings are in the JSON logs.

Initial executions inside the sandbox failed before calculation because OpenMP could not open shared memory. All three failed logs and exit statuses remain in `artifacts/reproduction`; rerunning outside that restriction succeeded without modifying the scientific settings. The generator emitted its expected `pct_change` forward-fill deprecation warning. Solver/numerical warnings are retained in full logs.

Reasons numerical agreement is not established: redownloaded prices/constituents, absent original snapshot, code/paper architecture differences, single seed, full-sample standardization, risk-factor orientation and parameter-unit inconsistencies, and the soft implementation's lack of support constraints. These are documented explanations/risks, not a quantitative attribution of the gap. Additional markets, five-seed reproduction, SDP and PGA experiments were not run. Upstream implementations remain available. Reproduction success is limited to executing the public OSCAR pipelines.
