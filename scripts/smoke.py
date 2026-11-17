"""CPU synthetic engineering run. Never used as real-market performance evidence."""
import json
import numpy as np
import pandas as pd
from dfalpha.data import Panel,prepare_samples
from dfalpha.features import build_features
from dfalpha.models import train_mlp
from dfalpha.backtesting import backtest
from dfalpha.utils import ROOT,save_json,environment

cfg=json.loads((ROOT/"configs/study.json").read_text())
cfg.update(epochs=2,training_block=8,min_dollar_volume=1,position_limit=.25,beta_limit=None)
rng=np.random.default_rng(31415);dates=pd.bdate_range("2015-01-01",periods=450)
prices=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(450,8)),axis=0)),index=dates,columns=[f"SYN{i}" for i in range(8)])
panel=Panel(prices,prices,prices*0+1e6,prices.mean(axis=1),{"synthetic":True})
raw,features=build_features(panel,1);s=prepare_samples(panel,features,cfg)
train=s.subset(np.arange(len(s.x))<20);test=s.subset(np.arange(len(s.x))>=20)
out=ROOT/"artifacts/synthetic_smoke";out.mkdir(exist_ok=True)
for alpha in (0.,.5):
    model,history=train_mlp(train,cfg,16,alpha)
    trace,holdings=backtest(test,model.predict(test.x),cfg)
    assert np.isfinite(trace.net_return).all()
    assert np.max(np.abs(trace.net_exposure))<1e-5
    pd.DataFrame(history).to_csv(out/f"alpha{alpha}_training.csv",index=False)
    trace.to_csv(out/f"alpha{alpha}_trace.csv",index=False)
save_json(out/"result.json",{"status":"passed","data":"SYNTHETIC ENGINEERING ONLY","config":cfg,"environment":environment()})
print("Synthetic feature -> PFL/DFL -> backtest integration passed")
