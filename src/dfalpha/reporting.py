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

def report(cfg: dict) -> Path:
    root=ROOT/"artifacts"/cfg["name"];ev=root/"evaluation"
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
    fig,axs=plt.subplots(2,2,figsize=(12,7))
    for col,fold in enumerate(folds):
        for method in ("pfl","dfl"):
            traces=[pd.read_csv(ev/f"{fold}_{k}_trace.csv",parse_dates=["exit_time"]) for k in selection["folds"][fold]["models"][method]]
            date=traces[0].exit_time
            for row,field in enumerate(("gross_exposure","turnover")):
                vals=np.mean([t[field].to_numpy() for t in traces],axis=0)
                axs[row,col].plot(date,pd.Series(vals).rolling(8,min_periods=1).mean(),label=method,color=COLORS[method]);axs[row,col].set_title(fold)
                axs[row,col].set_ylabel(field+" (capital units)");axs[row,col].tick_params(axis="x",rotation=25);axs[row,col].legend()
    finish(fig,"exposures_turnover","Eight-rebalance average gross exposure and dollar turnover")
    summary=m.groupby(["fold","method"])[["net_sharpe","gross_sharpe","mse","rank_ic","annual_return","max_drawdown","average_turnover","average_gross","realized_beta"]].agg(["mean","std"])
    summary.to_csv(tables/"strategy_summary.csv")
    _write_report(cfg,m,primary,selection,figures)
    save_json(ROOT/"reports/manifest.json",{"source_metrics_sha256":sha256(ev/"metrics.csv"),"primary_sha256":sha256(ev/"primary_comparisons.csv"),
                    "figures":{p.name:sha256(p) for p in figures.glob("*.png")}})
    return ROOT/"reports/research_report.pdf"

def _write_report(cfg,m,primary,selection,figures):
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
    from xml.sax.saxutils import escape
    output=ROOT/"reports/research_report.pdf"
    styles=getSampleStyleSheet();styles.add(ParagraphStyle(name="Lead",parent=styles["BodyText"],fontSize=12,leading=18,spaceAfter=14,textColor=colors.HexColor("#25344A")))
    styles["BodyText"].fontSize=9.5;styles["BodyText"].leading=14;styles["BodyText"].spaceAfter=8
    styles["Heading1"].textColor=colors.HexColor("#1C3D59");styles["Heading1"].spaceBefore=12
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
    para("These are conditional retrospective results, not evidence of deployable alpha. The stock universe is selected from surviving liquid names and lacks historical constituents and delistings. Read the full result tables, failed attempts and acceptance ledger before making a resume or investment claim.")
    story.append(PageBreak())
    sections=[
      ("Motivation and literature","MSE treats each asset prediction error as interchangeable, while a constrained optimizer emphasizes errors in feasible, risk-adjusted directions. Decision-focused learning may improve those decisions but can overfit noisy realized utility. Jeon et al. (ICML 2026) combine return prediction, differentiable conic optimization and smooth selection. CVXPYlayers supplies implicit conic differentiation; conventional mean-variance optimization supplies the economic risk framework. This project tests the learning objective, rather than assuming a DFL advantage."),
      ("Original research and reproduction","The paper's training objective is a mixture of negative next-period return and MSE, not a sample-Sharpe derivative. The public data loader standardizes before splitting; the soft layer masks means without restricting holdings; and its lower-Cholesky risk constraint differs from the stated covariance. Our unmodified EuroStoxx50 run used 47 stocks, k=5, seed 0, 300 updates and 412 test dates. Historic, PFL and DFL daily Sharpe were 0.099914, 0.036573 and 0.049782. Every soft portfolio held 47 positions at the recorded threshold on average, with gross exposure around 6.6-6.9. The published numerical result and exact-k holdings were not reproduced. Detailed mathematics and source discrepancies appear in docs/paper_analysis.md."),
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
            data=[["Fold","Method","Mean net SR","Seed SD","Rank IC"]]
            for (fold,method),g in m[m.method.isin(COLORS)].groupby(["fold","method"]):
                def fmt(v):return "undefined" if not np.isfinite(v) else f"{v:.3f}"
                data.append([fold,method,fmt(g.net_sharpe.mean()),fmt(g.net_sharpe.std()),fmt(g.rank_ic.mean())])
            table=Table(data,repeatRows=1,colWidths=[70,100,100,85,85]);table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#193B55")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),8.5),("BOTTOMPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),7),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#F1F4F6"),colors.white])]))
            story.append(table);story.append(Spacer(1,10));para("Undefined Sharpe indicates a zero/constant return path; a one-run baseline has no seed standard deviation. Mean seed Sharpe in this table differs from the Sharpe of the seed-ensemble primary comparison.")
            markdown.append(pd.DataFrame(data[1:],columns=data[0]).to_markdown(index=False)+"\n")
    for name,caption in [("cumulative","Cumulative net returns"),("drawdown","Drawdown comparison"),("yearly","Annual performance"),("alpha_correlation","Training alpha correlation matrix"),("rank_ic","Rank IC time series"),("prediction_quality","Prediction accuracy comparison"),("portfolio_performance","Net Sharpe comparison"),("cost_sensitivity","Transaction-cost sensitivity"),("ablations","Model and constraint ablations"),("exposures_turnover","Exposure and turnover")]:
        story.append(PageBreak());heading(caption)
        from PIL import Image as PILImage
        path=figures/(name+".png");im=PILImage.open(path);width=480;height=min(620,width*im.height/im.width)
        width=height*im.width/im.height;story.append(Image(str(path),width=width,height=height))
        para("Generated from immutable experiment outputs. The survivor-selected dataset and economic assumptions limit external validity. Full machine-readable results accompany this figure.")
        markdown.append(f"![{caption}](figures/{name}.png)\n")
    def page(canvas,doc):
        canvas.saveState();canvas.setFont("Helvetica",8);canvas.setFillColor(colors.HexColor("#677686"));canvas.drawString(45,25,"Decision-Focused Alpha | Limited-data research study");canvas.drawRightString(A4[0]-45,25,str(doc.page));canvas.restoreState()
    SimpleDocTemplate(str(output),pagesize=A4,rightMargin=45,leftMargin=45,topMargin=42,bottomMargin=42,title="Decision-Focused Alpha Research",author="Decision-Focused Alpha project").build(story,onFirstPage=page,onLaterPages=page)
    (ROOT/"reports/research_report.md").write_text("\n".join(markdown))
    lines=["# Experimental results\n","All results below come from the sealed configurations and snapshots; no performance is synthetic.\n",*findings,
           f"\nSee reports/tables/metrics.csv for every strategy/seed, primary_comparisons.csv for paired uncertainty, and artifacts/{cfg['name']}/validation_candidates.csv for all tuning attempts.\n",
           "Resume claims must qualify survivor selection, costs, test dates and uncertainty. No institutionally realistic alpha conclusion is supported."]
    (ROOT/"docs/experimental_results.md").write_text("\n\n".join(lines))
