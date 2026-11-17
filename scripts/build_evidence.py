"""Build a claim ledger from executed empirical and numerical artifacts."""
import json
from pathlib import Path
import pandas as pd
from dfalpha.utils import ROOT,sha256,save_json
from dfalpha.features import registry

cfg=json.loads((ROOT/"configs/study.json").read_text());base=ROOT/"artifacts"/cfg["name"]
ev=base/"evaluation_corrected"
m=pd.read_csv(ev/"metrics.csv");p=pd.read_csv(ev/"primary_comparisons.csv")
ens=pd.read_csv(ROOT/"reports/tables/ensemble_sharpe.csv")
numerical=json.loads((ROOT/"artifacts/numerical_audit.json").read_text())

a="Built a reproducible research extension of an ICML 2026 portfolio learning paper, auditing its implementation and testing decision-focused alpha combination. Implemented thirty features, differentiable market-neutral optimization, conventional ML baselines, and cost-aware backtests. Real-data comparisons across two periods and three seeds found no statistically established net-performance advantage under documented dataset limitations."
b="The project preserves upstream attribution and distinguishes code reproduction from independent methodology. Its execution model delays trading until the following close, records drifted holdings, and includes trading, borrowing, and financing charges. Sealed configurations, immutable snapshots, gradient checks, failed-run logs, and uncertainty estimates make each implemented claim traceable to inspectable evidence."
c="The source audit identified full-sample normalization, a covariance-factor orientation discrepancy, and a soft selection mask that did not enforce the advertised holdings count. The unchanged EuroStoxx50 pipelines executed successfully, but their numerical findings were not replicated. These distinctions prevent a reproduction label from concealing methodological errors or missing data provenance."
d="The extension uses historical price, volume, and risk information with explicit dollar neutrality, gross exposure, position, volatility, and beta constraints. Paired block-bootstrap intervals include zero, while tested DFL portfolios lose money after costs. Survivor selection, absent delistings, approximate execution, limited training budgets, and solver sensitivity remain essential qualifications for interpretation."
summaries={50:a,100:a+" "+b,200:a+" "+b+" "+c+" "+d}
for n,text in summaries.items():assert len(text.split())==n,(n,len(text.split()))
lines=["# Resume evidence ledger","Use the title **Decision-Focused Alpha Learning and Market-Neutral Portfolio Optimization — Research extension of an ICML 2026 paper**. This project is not an ICML publication by its owner.","## A. Project summaries"]
for n,text in summaries.items():lines.extend([f"### {n} words",text])
lines.extend(["## B. Technical contributions",
"**Reused/reproduced:** unchanged MIT-licensed authors' checkout for historical/PFL/DFL OSCAR execution; CVXPYlayers, diffcp, PyTorch, Ridge and XGBoost are existing tools. **Independent:** source audit, thirty-feature registry, causal panel interface, constrained neutral program, loss/scaling choice, drift/cost engine, tests, sealed model selection, experiments and reports. These are implemented extensions, not claims of algorithmic invention.",
"## C. Verified results", "Every empirical comparison below uses the fixed survivor-selected 36-stock panel, the exact saved `configs/study.json`, and `scripts/download_data.py` / `dfalpha.cli prepare, train, evaluate`. Ten bp one-way trading plus 100bp annual borrow and 50bp financing spread are included. Selected DFL alpha is chosen on validation, not test. Differences compare equal-weight, separately costed seed accounts."])
ledger=[]
for _,r in p.iterrows():
    row=m[(m.fold==r.fold)&(m.method=="dfl")].iloc[0]
    dfl=ens[(ens.fold==r.fold)&(ens.method=="dfl")].net_sharpe.iloc[0]
    pfl=ens[(ens.fold==r.fold)&(ens.method=="pfl")].net_sharpe.iloc[0]
    record=dict(claim=f"{r.fold} DFL minus PFL net Sharpe",metric="annualized seed-ensemble net Sharpe",dfl=float(dfl),baseline=float(pfl),difference=float(r.difference),
         ci95_low=float(r.ci95_low),ci95_high=float(r.ci95_high),test_start=row.test_first_entry,test_end=row.test_last_exit,
         costs="10bp trading,100bp annual borrow,50bp annual financing",config="configs/study.json",command="python -m dfalpha.cli evaluate --evaluation-dir evaluation_corrected",
         source=f"artifacts/{cfg['name']}/evaluation_corrected/primary_comparisons.csv",source_sha256=sha256(ev/"primary_comparisons.csv"),
         code="src/dfalpha/models.py; optimization.py; backtesting.py; evaluation.py; experiments.py")
    ledger.append(record)
    lines.append(f"- **{r.fold}**, {row.test_first_entry}–{row.test_last_exit}: DFL **{dfl:.6f}**, PFL **{pfl:.6f}**, difference **{r.difference:.6f}**, paired 95% block-bootstrap CI **[{r.ci95_low:.6f}, {r.ci95_high:.6f}]**. Both strategies lose money on this net Sharpe criterion; the difference is not statistically established. [Primary table](../reports/tables/primary_comparisons.csv), [wealth](../reports/figures/cumulative.png), [costs](../reports/figures/cost_sensitivity.png).")
lines.extend([
f"- **Engineering:** {len(registry())} unique feature definitions ([registry](feature_registry.md)); twelve grouped tests passed in `artifacts/tests_release.log`; synthetic finite-difference maximum absolute error **{numerical['max_gradient_error']:.3e}** in `artifacts/numerical_audit.json`, generated by `scripts/audit_numerics.py`. This number is an engineering check, not market performance.",
f"- **Coverage:** {len(m)} evaluated strategy/seed/ablation records in [all metrics](../reports/tables/metrics.csv); {len(pd.read_csv(base/'validation_candidates.csv'))} completed validation candidates in [validation ledger](../artifacts/{cfg['name']}/validation_candidates.csv). This is not a count of independent statistical discoveries.",
"- **Reproduction audit:** EuroStoxx50 k=5 soft OSCAR held all 47 names in every saved trace. Across the five paper-listed seeds, mean daily Sharpe (seed SD) was .099914 (.000000) Historic, .047256 (.023016) PFL and .059832 (.034416) DFL, without trading costs. [Per-seed rows](../reports/tables/reproduction_runs.csv), [aggregate and paper comparison](../reports/tables/reproduction.csv), settings and dates are in [reproduction results](reproduction_results.md). The deterministic Historic output is duplicated by upstream for every requested seed. No publication-replication success is claimed.",
"- **Frozen evidence:** snapshot checksum in `data/raw/us_liquid_fixed_v1/manifest.json`; processed checksum and source hashes in `data/processed/limited_equity_v2/manifest.json`; selection hash and source/environment versions in `artifacts/limited_equity_v2/run.json`. Original evaluation and the mechanically corrected quantile evaluation both remain. The primary comparison is identical.",
"## D. Strongest supported finding",
"The implementation demonstrates a valid differentiable neutral training pathway, but the economic superiority hypothesis is **unverified**. DFL has higher point-estimated net Sharpe than PFL in both periods, yet both confidence intervals include zero and both DFL seed ensembles have negative net Sharpe. Ridge has better mean net Sharpe than DFL in both folds. The source audit also establishes that a soft k-mass gate is not an exact-k holdings constraint. These negative and corrective findings are stronger than a selective improvement claim.",
"## E. Resume bullets",
"### Two concise screening bullets",
"- Built a Python/PyTorch research extension of an ICML 2026 paper, combining 30 candidate signals through tested differentiable dollar-neutral portfolio optimization.",
"- Executed three-seed MLP comparisons across two out-of-sample periods with Ridge/XGBoost baselines, transaction costs and block-bootstrap uncertainty; found no statistically established DFL advantage.",
"### Strategy Research alternative",
"- Developed and validated a market-neutral research backtester with delayed execution, drift-aware turnover, risk/beta limits and financing costs; documented negative net performance and data-selection limitations.",
"### Alpha Research alternative",
"- Implemented 30 price, volume and risk signals with causal normalization, training-only IC weighting, redundancy diagnostics and feature-family ablations for cross-sectional alpha combination.",
"### Technical ML alternative",
"- Implemented and gradient-checked PyTorch/CVXPYlayers decision-focused learning through a DPP-compliant neutral portfolio program, benchmarking matched MSE networks across three seeds.",
"Do not replace these with claims of ICML authorship, live profitability, exact-k differentiable long-short selection, institutional-grade data, or statistically significant Sharpe improvement. Supporting limitations are part of the evidence, not optional footnotes.",
"## F. Defensibility",
"[Thirty-six research questions with implementation-specific answers](interview_notes.md). The [acceptance ledger](acceptance.md) explicitly lists unfinished scope. Resume text uses past tense only for implemented and executed work."
])
(ROOT/"docs/resume_evidence.md").write_text("\n\n".join(lines)+"\n")
pd.DataFrame(ledger).to_csv(ROOT/"reports/tables/evidence_ledger.csv",index=False)
save_json(ROOT/"artifacts/evidence_manifest.json",{"config_sha256":sha256(ROOT/"configs/study.json"),"word_counts":{str(n):len(t.split()) for n,t in summaries.items()},"claims":ledger})
defs=["# Feature registry", "Versioned definitions from `src/dfalpha/features.py`. These are candidate financial hypotheses, not assumed profitable alphas. All features are computed after the signal-day close and traded no earlier than the next session. Raw missingness stays explicit; model missing inputs become neutral zero after contemporaneous eligible ranking. No fundamentals or historical sector labels are invented."]
for f in registry():
    defs.extend([f"## {f['id']} ({f['family']})",f"Formula: `{f['formula']}`. Lookback: {f['lookback']} sessions. Input: {f['inputs']}. Direction multiplier: {f['direction']}.",f"Hypothesis: {f['hypothesis']}. Weakness: {f['weakness']}.",f"Availability: {f['available']}. Missing policy: {f['missing']}. Normalization: {f['normalization']}."])
(ROOT/"docs/feature_registry.md").write_text("\n\n".join(defs)+"\n")
print("Evidence ledger generated; exact summary counts verified")
