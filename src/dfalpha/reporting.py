"""Regenerate tables, ten research figures and a PDF exclusively from saved results."""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dfalpha.evaluation import corr
from dfalpha.utils import ROOT,save_json,sha256

COLORS={"pfl":"#33759D","dfl":"#B74640","ridge":"#3E8062","xgboost":"#8964A7","ic_signal":"#A18446","equal_signal":"#777777"}

def report(cfg: dict, revision: str = "evaluation_corrected") -> Path:
    root=ROOT/"artifacts"/cfg["name"];ev=root/revision
    m=pd.read_csv(ev/"metrics.csv");primary=pd.read_csv(ev/"primary_comparisons.csv")
    costs=pd.read_csv(ev/"cost_sensitivity.csv");yearly=pd.read_csv(ev/"yearly.csv")
    selection=json.loads((root/"selection.json").read_text())
    figures=ROOT/"reports/figures";tables=ROOT/"reports/tables"
    figures.mkdir(exist_ok=True,parents=True);tables.mkdir(exist_ok=True,parents=True)
    for name in ("metrics.csv","primary_comparisons.csv","cost_sensitivity.csv","yearly.csv"):
        shutil.copy2(ev/name,tables/name)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.18,"figure.dpi":130,"savefig.dpi":180})
    folds=[f["id"] for f in cfg["folds"]]
    def finish(fig,name,title):
        fig.suptitle(title+"\nReal equities | fixed survivor-selected universe | 10bp trading + borrow/financing",fontsize=12)
        fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(figures/(name+".png"),bbox_inches="tight");plt.close(fig)
    for kind in ("cumulative","drawdown"):
        fig,axs=plt.subplots(1,len(folds),figsize=(12,4),squeeze=False)
        for ax,fold in zip(axs[0],folds):
            e=pd.read_csv(ev/f"{fold}_ensembles.csv",parse_dates=["date"])
            for method in COLORS:
                w=np.cumprod(1+e[method].to_numpy())
                y=w-1 if kind=="cumulative" else w/np.maximum.accumulate(np.r_[1,w])[1:]-1
                ax.plot(e.date,100*y,label=method,color=COLORS[method],lw=1.5)
            ax.set_title(fold);ax.set_ylabel("Net cumulative return (%)" if kind=="cumulative" else "Drawdown (%)");ax.tick_params(axis="x",rotation=25)
        axs[0,0].legend(fontsize=8,ncol=2)
        finish(fig,kind,"Net wealth paths" if kind=="cumulative" else "Drawdowns, including initial wealth")
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,fold in zip(axs,folds):
        y=yearly[(yearly.fold==fold)&yearly.method.isin(["pfl","dfl","ridge"])].groupby(["year","method"]).net_sharpe.mean().unstack()
        y.plot.bar(ax=ax,color=[COLORS[c] for c in y.columns]);ax.set_ylabel("Annualized net Sharpe");ax.set_title(fold);ax.axhline(0,color="black",lw=.5)
    finish(fig,"yearly","Year-specific performance (descriptive slices)")
    correlation=pd.read_csv(root/folds[0]/"training_feature_correlation.csv",index_col=0)
    fig,ax=plt.subplots(figsize=(10,8));im=ax.imshow(correlation,vmin=-1,vmax=1,cmap="RdBu_r");ax.grid(False)
    ax.set_xticks(range(len(correlation)),correlation.columns,rotation=90,fontsize=7);ax.set_yticks(range(len(correlation)),correlation.index,fontsize=7)
    fig.colorbar(im,ax=ax,shrink=.7,label="Training feature correlation");finish(fig,"alpha_correlation","Signal redundancy: first-fold training only")
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,fold in zip(axs,folds):
        for method in ("pfl","dfl"):
            key=selection["folds"][fold]["models"][method][0]
            h=pd.read_parquet(ev/f"{fold}_{key}_holdings.parquet")
            pairs=[(date,corr(g.prediction.to_numpy(),g.realized_return.to_numpy(),True)) for date,g in h[h.eligible].groupby("signal_time")]
            v=pd.Series(dict(pairs)).sort_index().rolling(13,min_periods=4).mean()
            ax.plot(v.index,v.values,label=method,color=COLORS[method])
        ax.set_title(fold+" | seed "+str(cfg["seeds"][0]));ax.set_ylabel("13-rebalance mean Rank IC");ax.axhline(0,color="black",lw=.5);ax.legend();ax.tick_params(axis="x",rotation=25)
    finish(fig,"rank_ic","Prediction ranking stability")
    main=m[m.method.isin(COLORS)]
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,fold in zip(axs,folds):
        for method,g in main[main.fold==fold].groupby("method"):
            ax.scatter(g.mse.mean()*1e4,g.rank_ic.mean(),label=method,color=COLORS[method],s=65)
        ax.set_xlabel("Weekly return MSE (x 10,000)");ax.set_ylabel("Mean Rank IC");ax.set_title(fold);ax.legend(fontsize=8)
    finish(fig,"prediction_quality","Prediction quality, retained selected methods")
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,fold in zip(axs,folds):
        g=main[main.fold==fold].groupby("method").net_sharpe.agg(["mean","std"])
        ax.bar(g.index,g["mean"],yerr=g["std"].fillna(0),color=[COLORS[k] for k in g.index],capsize=3)
        ax.tick_params(axis="x",rotation=35);ax.set_ylabel("Annualized net Sharpe");ax.set_title(fold);ax.axhline(0,color="black",lw=.5)
    finish(fig,"portfolio_performance","Portfolio performance; error bars are seed SD, not confidence intervals")
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,fold in zip(axs,folds):
        for method in ("pfl","dfl","ridge","xgboost"):
            g=costs[(costs.fold==fold)&(costs.method==method)].groupby("bps").net_sharpe.mean()
            ax.plot(g.index,g.values,"o-",label=method,color=COLORS[method])
        ax.set_xlabel("One-way trading cost (bp / notional)");ax.set_ylabel("Annualized net Sharpe");ax.set_title(fold);ax.legend(fontsize=8);ax.axhline(0,color="black",lw=.5)
    finish(fig,"cost_sensitivity","Cost sensitivity: fixed-trade repricing, borrow/financing retained")
    fig,axs=plt.subplots(1,2,figsize=(13,4))
    variants=["base","remove_best","remove_momentum","hard10","hard20","no_beta","no_turnover"]
    for ax,fold in zip(axs,folds):
        for off,method in enumerate(("pfl","dfl")):
            values=[]
            for v in variants:
                name=method if v=="base" else v+"_"+method if v.startswith("remove") else method+"_"+v
                g=m[(m.fold==fold)&(m.method==name)]
                if v=="base":g=g[g.run.str.endswith("s"+str(cfg["seeds"][0]))]
                values.append(g.net_sharpe.mean())
            ax.bar(np.arange(len(variants))+(off-.5)*.35,values,width=.35,label=method,color=COLORS[method])
        ax.set_xticks(range(len(variants)),variants,rotation=40,ha="right",fontsize=8);ax.set_ylabel("Annualized net Sharpe");ax.set_title(fold+" | seed 16");ax.legend();ax.axhline(0,color="black",lw=.5)
    finish(fig,"ablations","Prespecified ablations; feature removals retrained, constraint changes at inference")
    fig,axs=plt.subplots(4,2,figsize=(12,11))
    for col,fold in enumerate(folds):
        for method in ("pfl","dfl"):
            traces=[pd.read_csv(ev/f"{fold}_{k}_trace.csv",parse_dates=["exit_time"]) for k in selection["folds"][fold]["models"][method]]
            date=traces[0].exit_time
            for row,field in enumerate(("gross_exposure","net_exposure","beta_exposure","turnover")):
                vals=np.mean([t[field].to_numpy() for t in traces],axis=0)
                axs[row,col].plot(date,pd.Series(vals).rolling(8,min_periods=1).mean(),label=method,color=COLORS[method]);axs[row,col].set_title(fold)
                axs[row,col].set_ylabel(field+" (capital units)");axs[row,col].tick_params(axis="x",rotation=25);axs[row,col].legend()
                if field=="net_exposure":axs[row,col].set_ylim(-.01,.01)
                if field=="beta_exposure":axs[row,col].set_ylim(-.12,.12)
                if field=="gross_exposure":axs[row,col].set_ylim(0,1.05)
    finish(fig,"exposures_turnover","Eight-rebalance mean target exposures and dollar turnover")
    summary=m.groupby(["fold","method"])[["net_sharpe","gross_sharpe","mse","rank_ic","annual_return","max_drawdown","average_turnover","average_gross","realized_beta"]].agg(["mean","std"])
    summary.to_csv(tables/"strategy_summary.csv")
    ensemble_rows=[]
    for fold in folds:
        e=pd.read_csv(ev/f"{fold}_ensembles.csv")
        for method in ("pfl","dfl"):
            ensemble_rows.append({"fold":fold,"method":method,"net_sharpe":float(e[method].mean()/e[method].std()*np.sqrt(252/cfg["rebalance_sessions"]))})
    ensemble_table=pd.DataFrame(ensemble_rows);ensemble_table.to_csv(tables/"ensemble_sharpe.csv",index=False)
    _write_report(cfg,m,primary,selection,figures,ensemble_table)
    save_json(ROOT/"reports/manifest.json",{"source_metrics_sha256":sha256(ev/"metrics.csv"),"primary_sha256":sha256(ev/"primary_comparisons.csv"),
                    "reproduction_summary_sha256":sha256(tables/"reproduction.csv"),
                    "reproduction_runs_sha256":sha256(tables/"reproduction_runs.csv"),
                    "report_pdf_sha256":sha256(ROOT/"reports/research_report.pdf"),
                    "figures":{p.name:sha256(p) for p in figures.glob("*.png")}})
    return ROOT/"reports/research_report.pdf"

def _write_report(cfg,m,primary,selection,figures,ensemble_table):
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
    from xml.sax.saxutils import escape
    output=ROOT/"reports/research_report.pdf"
    reproduction=pd.read_csv(ROOT/"reports/tables/reproduction.csv").set_index("method")
    source_result=(
        "Our unchanged EuroStoxx50 OSCAR runs used 47 stocks, k=5, 300 updates and 412 test dates "
        "for each of the five seeds listed in the authors' aggregation script. Mean daily Sharpe "
        "(seed SD) was "
        + ", ".join(f"{method} {reproduction.loc[method,'our_mean_daily_sharpe']:.6f} "
                    f"({reproduction.loc[method,'our_seed_sd_daily_sharpe']:.6f})"
                    for method in ("HIST","PFL","DFL"))
        + ". The paper's corresponding five-seed means were "
        + ", ".join(f"{method} {reproduction.loc[method,'reported_paper_euro_k5']:.3f}"
                    for method in ("HIST","PFL","DFL"))
        + ". All soft portfolios held 47 positions on average at the recorded threshold; gross exposure "
        "was well above one and net exposure approximately one. The published numerical result, "
        "exact-k holdings and market neutrality were not reproduced."
    )
    styles=getSampleStyleSheet();styles.add(ParagraphStyle(name="Lead",parent=styles["BodyText"],fontSize=12,leading=18,spaceAfter=14,textColor=colors.HexColor("#25344A")))
    styles["BodyText"].fontSize=9.5;styles["BodyText"].leading=14;styles["BodyText"].spaceAfter=8
    styles["Heading1"].textColor=colors.HexColor("#1C3D59");styles["Heading1"].spaceBefore=12;styles["Heading1"].keepWithNext=True
    story=[];markdown=[]
    def para(text,style="BodyText"):
        story.append(Paragraph(escape(text),styles[style]));markdown.append(text+"\n")
    def heading(text):story.append(Paragraph(escape(text),styles["Heading1"]));markdown.append("## "+text+"\n")
    para("Decision-Focused Alpha Learning and Market-Neutral Portfolio Optimization","Title")
    para("Research extension of an ICML 2026 paper","Lead")
    para("Reproducible empirical study | fixed survivor-selected US equities | computational EuroStoxx50 reproduction")
    findings=[]
    for _,r in primary.iterrows():
        findings.append(f"{r.fold}: DFL minus PFL seed-ensemble net Sharpe = {r.difference:.3f}; paired 95% block-bootstrap interval [{r.ci95_low:.3f}, {r.ci95_high:.3f}].")
    heading("Abstract")
    para("We investigate whether portfolio-aware training improves a conventional return-prediction network under identical dollar-neutral, risk, beta and turnover controls. The independent implementation uses thirty price/volume/risk features, training-only calibration, delayed execution, three neural seeds, two chronological test periods and explicit trading, borrow and financing costs. The original public OSCAR pipelines are executed separately and audited for leakage, risk-factor orientation and actual holdings cardinality.")
    for f in findings:para(f,"Lead")
    dfl_sharpes=ensemble_table[ensemble_table.method=="dfl"].net_sharpe.tolist()
    economic_finding=f"DFL seed-ensemble net Sharpe is {dfl_sharpes[0]:.3f} and {dfl_sharpes[1]:.3f}, respectively. Both are negative; both improvement intervals include zero. This study does not establish a profitable strategy or a statistically supported DFL advantage."
    para(economic_finding,"Lead")
    para("These are conditional retrospective results, not evidence of deployable alpha. The stock universe is selected from surviving liquid names and lacks historical constituents and delistings. Read the full result tables, failed attempts and acceptance ledger before making a resume or investment claim.")
    story.append(PageBreak())
    sections=[
      ("Motivation and literature","MSE treats each asset prediction error as interchangeable, while a constrained optimizer emphasizes errors in feasible, risk-adjusted directions. Decision-focused learning may improve those decisions but can overfit noisy realized utility. Jeon et al. (ICML 2026) combine return prediction, differentiable conic optimization and smooth selection. CVXPYlayers supplies implicit conic differentiation; conventional mean-variance optimization supplies the economic risk framework. This project tests the learning objective, rather than assuming a DFL advantage."),
      ("Original research and reproduction","The paper's training objective is a mixture of negative next-period return and MSE, not a sample-Sharpe derivative. The public data loader standardizes before splitting; the soft layer masks means without restricting holdings; and its lower-Cholesky risk constraint differs from the stated covariance. " + source_result + " Detailed mathematics and source discrepancies appear in docs/paper_analysis.md."),
      ("Hypothesis and independent contribution","The central hypothesis is that portfolio-aware alpha combination improves net out-of-sample portfolio performance relative to a capacity-matched MLP trained with MSE. Independent contributions are the source audit, causal feature library, risk- and turnover-aware neutral conic layer, delayed event-accounting pipeline, sealed validation selection, and controlled real-data experiments. Upstream implementation and results are attributed separately; this is not an ICML publication by the project owner."),
      ("Data provenance","The extension uses 36 prespecified liquid US stocks and SPY, 2013-01-02 to 2025-12-31, downloaded from Yahoo with raw prices, adjusted close, volume and corporate actions. Immutable snapshots and processed datasets have SHA-256 manifests. Selection in 2026 is survivor biased; historical membership, delistings, borrow availability and effective dated sector labels are absent. Open Source Asset Pricing documentation was inspected; underlying CRSP stock return reconstruction requires data access not available here. No synthetic returns appear in empirical result charts."),
      ("Mathematical methodology","The optimizer minimizes [-mu'w + 5||Aw||^2 + .001||w-p||_1]/.02 + 1e-6||w||^2, subject to sum(w)=0, gross<=1, per-stock weight<=5% and liquidity capacity, annualized forecast volatility<=12%, and absolute estimated SPY beta<=.1. A is the transposed Cholesky factor of five-session shrunk covariance. Zero is feasible. Optional hard support selection is followed by constrained re-optimization and guarantees at most k holdings, not exact cardinality or differentiability of discrete selection."),
      ("Feature engineering and baselines","Thirty features cover momentum, reversal, volatility, liquidity, risk and trend shape. Each registry entry specifies formula, direction, inputs, lookback, availability and weaknesses. Cross-sectional ranks use only contemporaneous eligible assets. Baselines include equal/IC-weighted ensembles, Ridge, XGBoost, PFL MLP, single-signal and quantile strategies, plus random, zero and shuffled-label controls. Alpha values 0, .5, .9 and 1 share seeds, model capacity and training blocks. All validation candidates are retained. DFL receives an extra objective-selection grid; this budget difference is disclosed."),
      ("Experimental setup and execution","Signals formed after close execute at the following close and hold five sessions. Models train on twelve seeded contiguous blocks of 32 dates, with state reset at block starts. Decisions are ordered chronologically; no random train/test split occurs. Validation years are 2019 and 2022, with test years 2020-2022 and 2023-2025. Test predictions are saved and hashed before evaluation. Costs are 10bp per dollar traded, 100bp annual short borrow and 50bp long financing spread. Entry and terminal trading, drift and pretrade capital normalization are recorded. This remains a close-price proxy without order-book fills."),
      ("Statistical significance and robustness","Primary comparisons use the equal-weight average of separately costed seed accounts. Paired circular block bootstrap uses eight weekly observations per block and 1,000 resamples. Both 95% and Bonferroni 97.5% intervals are saved. These intervals condition on fitted selected models and do not correct survivor selection or all researcher degrees of freedom. Annual/regime slices are descriptive. Feature removal, hard support, beta-off and turnover-off ablations are prespecified; constraint ablations change inference, while feature ablations retrain."),
      ("Limitations","No claim of production readiness or institutional realism is made. Data are survivor-selected and retrospectively adjusted; borrow availability, realistic impact, corporate-action reconciliation, sector histories and permanent identifiers are missing. Training is a small CPU budget with truncated state gradients. Weekly risk aggregation assumes stationary covariance and ignores serial correlation. Conic solver accuracy warnings are retained. Cost sensitivity reprices fixed trades rather than relearning an optimal policy. Broader universes, daily rebalancing, additional paper markets and a licensed point-in-time replication remain unfinished."),
      ("Conclusion","The code, stored decisions and uncertainty estimates support a narrow empirical comparison on the documented panel. Positive, negative and inconclusive outcomes must all be reported. The mathematical audit demonstrates why a successful code run is distinct from confirming a paper's numerical, sparsity or market-neutrality claims. The next decisive research step is replication on point-in-time data with delisting and execution information, not promoting the best observed variant."),
      ("References","Jeon, Choi, Bae, Lee and Kim (2026), Decision-focused Sparse Tangent Portfolio Optimization, PMLR 306, https://proceedings.mlr.press/v306/jeon26a.html. Official MIT code: github.com/feuerwerksh/Diffble-card-SR, revision 8bc1e802. Agrawal et al. (2019), Differentiable Convex Optimization Layers; official CVXPYlayers documentation. Chen and Zimmermann (2022), Open Source Cross-Sectional Asset Pricing; official data/code documentation. All local methodology, attribution and data manifests are linked from README.md.")]
    for title,body in sections:
        heading(title);para(body)
        if title=="Experimental setup and execution":
            heading("Results and uncertainty")
            for f in findings:para(f)
            para("Output inspection found that a quantile baseline sorted tied zero-calibrated forecasts. It was mechanically corrected to rank raw ensemble scores, with original results retained. Every non-quantile net Sharpe, including the primary comparisons, is identical. The correction occurred after initial test evaluation; it is not a new untouched test.")
            data=[["Fold","Method","Mean net SR","Seed SD","Rank IC"]]
            for (fold,method),g in m[m.method.isin(COLORS)].groupby(["fold","method"]):
                def fmt(v):return "undefined" if not np.isfinite(v) else f"{v:.3f}"
                data.append([fold,method,fmt(g.net_sharpe.mean()),fmt(g.net_sharpe.std()),fmt(g.rank_ic.mean())])
            table=Table(data,repeatRows=1,colWidths=[70,100,100,85,85]);table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#193B55")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),8.5),("BOTTOMPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),7),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#F1F4F6"),colors.white])]))
            story.append(table);story.append(Spacer(1,10));para("Undefined Sharpe indicates a zero/constant return path; a one-run baseline has no seed standard deviation. Mean seed Sharpe in this table differs from the Sharpe of the seed-ensemble primary comparison.")
            markdown.append(pd.DataFrame(data[1:],columns=data[0]).to_markdown(index=False)+"\n")
    figure_specs=[
        ("cumulative","Cumulative net returns",True,"Each fold starts flat. Neural curves average separately costed seed accounts. Final liquidation is included."),
        ("drawdown","Drawdown comparison",False,"Drawdowns include initial unit equity in the running peak. Lower values mean greater peak-to-trough losses."),
        ("yearly","Annual performance",True,"Calendar-year slices are descriptive and never used to select the headline strategy. Bars average per-seed annualized ratios."),
        ("rank_ic","Rank IC time series",False,"Thirteen-rebalance rolling mean for prespecified seed 16. This seed was not selected after observing test performance."),
        ("alpha_correlation","Training alpha correlation matrix",True,"Only first-fold training observations enter this matrix. Feature-family correlations are visible; no test-based feature pruning uses this chart."),
        ("prediction_quality","Prediction accuracy comparison",True,"Points average seeds where available. All selected methods are retained; lower prediction error need not imply higher portfolio utility."),
        ("portfolio_performance","Net Sharpe comparison",False,"Bars are mean seed Sharpe and whiskers are seed standard deviation, not confidence intervals. These differ from the primary seed-ensemble Sharpe."),
        ("cost_sensitivity","Transaction-cost sensitivity",True,"Zero trading cost still includes borrowing and financing. Repricing holds baseline trades fixed; it is not a relearned cost-optimal strategy."),
        ("ablations","Model and constraint ablations",False,"Feature removals retrain each model. Other ablations change inference only. With 5% name caps, k=10 also limits gross exposure to 50%, confounding a pure cardinality interpretation."),
        ("exposures_turnover","Exposure and turnover",True,"Backward-looking eight-rebalance means of target exposures and turnover. Constraints apply to pretrade capital; positions drift between rebalances.")]
    for name,caption,new_page,note in figure_specs:
        if new_page:story.append(PageBreak())
        heading(caption)
        from PIL import Image as PILImage
        path=figures/(name+".png");im=PILImage.open(path);width=480;height=min(620,width*im.height/im.width)
        width=height*im.width/im.height;story.append(Image(str(path),width=width,height=height))
        para(note)
        markdown.append(f"![{caption}](figures/{name}.png)\n")
    def page(canvas,doc):
        canvas.saveState();canvas.setFont("Helvetica",8);canvas.setFillColor(colors.HexColor("#677686"));canvas.drawString(45,25,"Decision-Focused Alpha | Limited-data research study");canvas.drawRightString(A4[0]-45,25,str(doc.page));canvas.restoreState()
    SimpleDocTemplate(str(output),pagesize=A4,rightMargin=45,leftMargin=45,topMargin=42,bottomMargin=42,title="Decision-Focused Alpha Research",author="Decision-Focused Alpha project").build(story,onFirstPage=page,onLaterPages=page)
    (ROOT/"reports/research_report.md").write_text("\n".join(markdown))
    lines=["# Experimental results\n","All results below come from the sealed configurations and snapshots; no performance is synthetic.\n",*findings,economic_finding,
           f"\nSee reports/tables/metrics.csv for every strategy/seed, primary_comparisons.csv for paired uncertainty, and artifacts/{cfg['name']}/validation_candidates.csv for all tuning attempts.\n",
           f"Final tables use artifacts/{cfg['name']}/evaluation_corrected/. A tied-score quantile bug was mechanically repaired after initial test evaluation; original outputs remain and all non-quantile net Sharpes are identical. This is not a new untouched test.",
           "The equal-signal and strongest-single-signal calibrated baselines abstained because their training-fitted nonnegative amplitude was zero. Undefined Sharpe is retained as missing. The raw-score quantile comparator remains active. Ridge outperformed mean DFL net Sharpe in both folds.",
           "Resume claims must qualify survivor selection, costs, test dates and uncertainty. No institutionally realistic alpha conclusion is supported."]
    (ROOT/"docs/experimental_results.md").write_text("\n\n".join(lines))
