from __future__ import annotations
import copy
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from dfalpha.data import Samples,load_panel,prepare_samples,split_masks
from dfalpha.features import build_features,registry,definitions
from dfalpha.models import SignalModel,FlatModel,train_mlp
from dfalpha.backtesting import backtest
from dfalpha.evaluation import metrics,prediction_metrics,signal_diagnostics,bootstrap_difference
from dfalpha.utils import ROOT,sha256,canonical_hash,save_json,environment

def prepare(cfg: dict) -> Path:
    dest=ROOT/"data/processed"/cfg["name"]
    dest.mkdir(parents=True,exist_ok=True)
    panel=load_panel(ROOT/"data/raw"/cfg["dataset"],cfg["tickers"],cfg["market"])
    manifest=ROOT/"data/raw"/cfg["dataset"]/"manifest.json"
    key=canonical_hash({"config":cfg,"raw_sha256":sha256(manifest),"feature_source":sha256(ROOT/"src/dfalpha/features.py"),"data_source":sha256(ROOT/"src/dfalpha/data.py")})
    if (dest/"manifest.json").exists():
        old=json.loads((dest/"manifest.json").read_text())
        if old["version"]!=key:raise ValueError("Processed dataset exists with changed source/config; version it explicitly")
        for name,digest in old["checksums"].items():
            if sha256(dest/name)!=digest:raise ValueError("Processed snapshot mutated")
        return dest
    raw,features=build_features(panel,cfg["min_dollar_volume"])
    s=prepare_samples(panel,features,cfg);s.save(dest/"samples.npz")
    records=pd.concat({name:frame.stack(future_stack=True) for name,frame in features.items()},axis=1)
    records.index.names=["signal_date","asset"]
    records.reset_index().to_parquet(dest/"features.parquet",index=False)
    coverage=pd.DataFrame({name:f.notna().mean(axis=1) for name,f in raw.items()})
    coverage.to_csv(dest/"raw_feature_coverage.csv",index_label="date")
    save_json(dest/"registry.json",registry())
    save_json(dest/"manifest.json",dict(version=key,raw_manifest_sha256=sha256(manifest),config=cfg,
               samples=len(s.x),assets=len(s.assets),features=len(s.names),first_signal=str(s.signal.min()),last_exit=str(s.exit.max()),
               checksums={p.name:sha256(p) for p in dest.iterdir() if p.is_file()}))
    print("Prepared",dest,len(s.x),"decisions",len(s.assets),"assets",flush=True)
    return dest

def train(cfg: dict) -> Path:
    processed=prepare(cfg);s=Samples.load(processed/"samples.npz")
    root=ROOT/"artifacts"/cfg["name"]
    root.mkdir(parents=True,exist_ok=True)
    if (root/"selection.json").exists():raise FileExistsError("Selection already frozen; do not overwrite")
    if (root/"run.json").exists():raise FileExistsError("Prior run exists; retain it and use a new run name")
    start=time.perf_counter()
    run=dict(status="training",config=cfg,config_hash=canonical_hash(cfg),dataset_sha256=sha256(processed/"samples.npz"),environment=environment())
    save_json(root/"run.json",run)
    try:
        selected={};candidates=[]
        for fold in cfg["folds"]:
            fd=root/fold["id"];fd.mkdir(exist_ok=True)
            masks=split_masks(s,fold);tr,va,te=[s.subset(masks[k]) for k in ("train","validation","test")]
            info={k:dict(n_dates=int(m.sum()),first_signal=str(s.signal[m].min()),last_exit=str(s.exit[m].max())) for k,m in masks.items()}
            save_json(fd/"split.json",info)
            diag,series=signal_diagnostics(tr);diag.to_csv(fd/"training_signals.csv",index=False)
            series.to_parquet(fd/"training_signal_series.parquet",index=False)
            corr=pd.DataFrame(tr.x.reshape(-1,len(tr.names)),columns=tr.names).corr()
            corr.to_csv(fd/"training_feature_correlation.csv")
            strongest=diag.iloc[np.argmax(np.abs(diag.rank_ic.to_numpy()))].feature
            models={};test_specs={}
            mean=float(np.nanmean(tr.y[tr.eligible]));selection={"train_mean":mean,"strongest_training_signal":strongest,"models":{}}
            def fit_save(key,model,history=None,test_samples=te,validation_samples=va):
                pv=model.predict(validation_samples.x);pt=model.predict(test_samples.x)
                np.savez_compressed(fd/(key+"_predictions.npz"),validation=pv,test=pt)
                if isinstance(model,torch.nn.Module):torch.save(model.state_dict(),fd/(key+".pt"))
                else:joblib.dump(model,fd/(key+".joblib"))
                if history is not None:pd.DataFrame(history).to_csv(fd/(key+"_training.csv"),index=False)
                trace,_=backtest(va,pv,cfg)
                trace.to_csv(fd/(key+"_validation_trace.csv"),index=False)
                score=metrics(trace,252/cfg["rebalance_sessions"])["net_sharpe"]
                candidates.append({"fold":fold["id"],"candidate":key,"validation_net_sharpe":score,**prediction_metrics(pv,va.y,va.eligible,mean)})
                print(fold["id"],key,"validation Sharpe",round(score,4),flush=True)
                models[key]=model
                return score
            for kind in ("equal_signal","ic_signal"):
                model=SignalModel(kind).fit(tr.x,tr.y,tr.eligible);fit_save(kind,model)
                selection["models"][kind]=[kind]
            for kind,grid in [("ridge",cfg["ridge_grid"]),("xgboost",cfg["xgb_grid"])]:
                scores={}
                for value in grid:
                    key=f"{kind}_{value}"
                    scores[key]=fit_save(key,FlatModel(kind,value).fit(tr.x,tr.y,tr.eligible))
                best=max(scores,key=lambda k: scores[k] if np.isfinite(scores[k]) else -np.inf)
                selection["models"][kind]=[best]
            alpha_scores={}
            for alpha in cfg["alphas"]:
                scores=[];keys=[]
                for seed in cfg["seeds"]:
                    key=f"mlp_a{alpha}_s{seed}"
                    model,history=train_mlp(tr,cfg,seed,alpha)
                    scores.append(fit_save(key,model,history));keys.append(key)
                alpha_scores[str(alpha)]=float(np.nanmean(scores))
                if alpha==0:selection["models"]["pfl"]=keys
            best_alpha=max([a for a in cfg["alphas"] if a>0],key=lambda a:alpha_scores[str(a)])
            selection["selected_alpha"]=best_alpha;selection["alpha_validation_scores"]=alpha_scores
            selection["models"]["dfl"]=[f"mlp_a{best_alpha}_s{seed}" for seed in cfg["seeds"]]
            # Control only permutes training labels, never mixes observations across split boundaries.
            key=f"shuffled_s{cfg['seeds'][0]}"
            model,history=train_mlp(tr,cfg,cfg["seeds"][0],0.,shuffle=True);fit_save(key,model,history)
            selection["models"]["shuffled"]=[key]
            for variant in ("remove_best","remove_momentum"):
                drop=[strongest] if variant=="remove_best" else [f.id for f in definitions() if f.family=="momentum"]
                keep=[i for i,name in enumerate(tr.names) if name not in drop]
                trs,vas,tes=copy.deepcopy(tr),copy.deepcopy(va),copy.deepcopy(te)
                for part in (trs,vas,tes):part.x=part.x[:,:,keep];part.names=[part.names[i] for i in keep]
                for alpha,method in [(0.,"pfl"),(best_alpha,"dfl")]:
                    key=f"{variant}_{method}_s{cfg['seeds'][0]}"
                    model,history=train_mlp(trs,cfg,cfg["seeds"][0],alpha)
                    fit_save(key,model,history,tes,vas)
                    selection["models"][variant+"_"+method]=[key]
                save_json(fd/(variant+".json"),dict(dropped=drop,kept=trs.names,selection_period="training only"))
            # Strongest training signal economic baseline, with training-fitted amplitude.
            j=tr.names.index(strongest)
            fit=SignalModel("equal_signal").fit(tr.x[:,:,j:j+1],tr.y,tr.eligible)
            np.savez_compressed(fd/"single_signal_predictions.npz",validation=fit.predict(va.x[:,:,j:j+1]),test=fit.predict(te.x[:,:,j:j+1]))
            selection["models"]["single_signal"]=["single_signal"]
            selection["prediction_hashes"]={p.name:sha256(p) for p in fd.glob("*_predictions.npz")}
            selected[fold["id"]]=selection
        pd.DataFrame(candidates).to_csv(root/"validation_candidates.csv",index=False)
        # Seal selection before any test backtest or test metric is calculated.
        save_json(root/"selection.json",{"config_hash":canonical_hash(cfg),"folds":selected,"environment":environment()})
        run.update(status="trained",seconds=time.perf_counter()-start,selection_sha256=sha256(root/"selection.json"));save_json(root/"run.json",run)
    except Exception as exc:
        run.update(status="failed",exception=repr(exc),seconds=time.perf_counter()-start);save_json(root/"run.json",run);raise
    return root

def evaluate(cfg: dict, revision: str = "evaluation_corrected") -> Path:
    root=ROOT/"artifacts"/cfg["name"];selection=json.loads((root/"selection.json").read_text())
    run=json.loads((root/"run.json").read_text())
    if sha256(root/"selection.json")!=run["selection_sha256"]:raise ValueError("Selection seal broken")
    if canonical_hash(cfg)!=selection["config_hash"]:raise ValueError("Config changed after selection")
    if not revision.replace("_","").isalnum():raise ValueError("Invalid evaluation directory")
    output=root/revision
    if output.exists():raise FileExistsError("Keep prior test results; do not overwrite")
    output.mkdir()
    source=ROOT/"data/processed"/cfg["name"]/"samples.npz"
    if sha256(source)!=run["dataset_sha256"]:raise ValueError("Dataset changed")
    s=Samples.load(source);all_metrics=[];comparisons=[];cost_rows=[];year_rows=[]
    for fold in cfg["folds"]:
        fd=root/fold["id"];sel=selection["folds"][fold["id"]]
        for file,h in sel["prediction_hashes"].items():
            if sha256(fd/file)!=h:raise ValueError("Prediction seal broken")
        masks=split_masks(s,fold);te=s.subset(masks["test"]);tr=s.subset(masks["train"])
        for partition in ("validation","test"):
            diag,series=signal_diagnostics(s.subset(masks[partition]));diag.to_csv(output/f"{fold['id']}_{partition}_signals.csv",index=False)
            series.to_parquet(output/f"{fold['id']}_{partition}_signal_series.parquet",index=False)
        paths={};ensemble={}
        def record(method,key,pred,variant_cfg=cfg,hard_k=None,quantile=False,is_score=False):
            trace,holdings=backtest(te,pred,variant_cfg,hard_k,quantile)
            path=output/f"{fold['id']}_{key}"
            trace.to_csv(str(path)+"_trace.csv",index=False);holdings.to_parquet(str(path)+"_holdings.parquet",index=False)
            row={"fold":fold["id"],"method":method,"run":key,"test_first_entry":str(te.entry.min().date()),"test_last_exit":str(te.exit.max().date()),
                 **metrics(trace,252/cfg["rebalance_sessions"]),**prediction_metrics(pred,te.y,te.eligible,sel["train_mean"])}
            if is_score:row.update(mse=np.nan,oos_r2=np.nan)
            all_metrics.append(row);paths[key]=trace
            for year,g in trace.groupby(pd.to_datetime(trace.exit_time).dt.year):
                year_rows.append({"fold":fold["id"],"method":method,"run":key,"year":year,**metrics(g,252/cfg["rebalance_sessions"])})
            # Fixed-trade repricing: compare identical transactions; no claim of optimized high-cost policy.
            for bps in cfg["cost_scenarios_bps"]:
                repriced=trace.copy();ratio=bps/cfg["cost_bps"]
                repriced["total_cost"]=trace.borrow_cost+trace.financing_cost+(trace.trading_cost+trace.terminal_cost)*ratio
                repriced["net_return"]=trace.gross_return-repriced.total_cost
                cost_rows.append({"fold":fold["id"],"method":method,"run":key,"bps":bps,**metrics(repriced,252/cfg["rebalance_sessions"])})
            return trace
        for method,keys in sel["models"].items():
            traces=[]
            for key in keys:
                with np.load(fd/(key+"_predictions.npz")) as a:pred=a["test"]
                traces.append(record(method,key,pred))
            ensemble[method]=np.mean([t.net_return.to_numpy() for t in traces],axis=0)
        record("zero","zero",np.zeros_like(te.y))
        rng=np.random.default_rng(cfg["seeds"][0]);record("random","random",rng.normal(0,.005,te.y.shape))
        # A ranking portfolio must use raw ensemble scores. Zero calibrated return forecasts
        # discard all ranking information and must not induce arbitrary alphabetical positions.
        record("quantile","quantile",te.x.mean(axis=-1),quantile=True,is_score=True)
        for method in ("pfl","dfl"):
            key=sel["models"][method][0]
            with np.load(fd/(key+"_predictions.npz")) as a:pred=a["test"]
            for k in (10,20):record(method+f"_hard{k}",method+f"_hard{k}",pred,hard_k=k)
            record(method+"_no_beta",method+"_no_beta",pred,{**cfg,"beta_limit":None})
            record(method+"_no_turnover",method+"_no_turnover",pred,{**cfg,"turnover_penalty":0.})
        comparisons.append({"fold":fold["id"],"selected_alpha":sel["selected_alpha"],**bootstrap_difference(ensemble["dfl"],ensemble["pfl"],252/cfg["rebalance_sessions"],cfg["bootstrap_reps"],cfg["bootstrap_block"])})
        pd.DataFrame({"date":te.exit,**ensemble}).to_csv(output/f"{fold['id']}_ensembles.csv",index=False)
    pd.DataFrame(all_metrics).to_csv(output/"metrics.csv",index=False)
    pd.DataFrame(comparisons).to_csv(output/"primary_comparisons.csv",index=False)
    pd.DataFrame(cost_rows).to_csv(output/"cost_sensitivity.csv",index=False)
    pd.DataFrame(year_rows).to_csv(output/"yearly.csv",index=False)
    save_json(output/"evaluation_manifest.json",dict(config_hash=canonical_hash(cfg),selection_sha256=sha256(root/"selection.json"),revision=revision,
               environment=environment(),checksums={p.name:sha256(p) for p in output.iterdir() if p.is_file()}))
    run.update(status="evaluated",evaluation_environment=environment(),evaluation_directory=revision);save_json(root/"run.json",run)
    return output
