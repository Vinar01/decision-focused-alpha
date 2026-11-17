# Reproduction protocol (frozen before execution)

Upstream is pinned to `8bc1e802b834bf82fe144e98cdd9e2227607c3e7` and is not patched. Use the authors' pinned scientific dependencies under Python 3.12. Source: https://github.com/feuerwerksh/Diffble-card-SR . Preserve its MIT notice; download files remain local and separately checksummed.

First attempt: run `src/data_generator.py --data euro50 --start 2016-01-01 --end 2025-12-31` from upstream root. Store stdout/stderr and exit status. If blocked, record the actual exception and implement an explicit snapshot adapter; do not relabel the adapter as the unchanged generator.

Target computational reproduction: Historic, PFL and DFL using OSCAR, EuroStoxx50, seed 0, k=10% of downloaded universe. All three use upstream code and preprocessing, including audited flaws. Run 300 updates with public defaults 256/128, batch 32, alpha .5, rolling 100-day windows and full test dates. This reproduces public defaults, not the conflicting appendix architecture. Additional seeds/cardinalities are follow-on work. Never tune against the paper table or pick intervals to match it.

**Follow-on amendment, after the seed-zero result:** Run the five seeds explicitly listed by upstream `aggregate.py`—16, 37, 47, 214 and 1947—with the same frozen data, code, method settings and test interval. Report all five and their seed mean/SD, independently of whether they move toward the published table. Preserve the initial seed-zero result separately; do not add it to the paper-seed mean.

A successful run means the public pipeline executed on a documented redownload. It does not mean the paper's numerical results or exact-k claim replicated. Report source daily Sharpe separately from annualized extension metrics, holdings density, net/gross exposure, data differences, runtime and warnings. Store an explicit outcome if data or solver prevents completion. Do not fix leakage inside the supposedly faithful run.
