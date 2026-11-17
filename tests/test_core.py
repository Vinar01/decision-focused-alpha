import copy
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from dfalpha.data import Panel,forward_labels,prepare_samples,split_masks
from dfalpha.features import build_features,definitions,cross_rank
from dfalpha.optimization import NeutralOptimizer,drift
from dfalpha.backtesting import costs,backtest
from dfalpha.models import train_mlp,MLP
from dfalpha.evaluation import metrics
from dfalpha.utils import ROOT,seed_all
import json

@pytest.fixture
def cfg():
    c=json.loads((ROOT/"configs/study.json").read_text())
    c.update(position_limit=.4,min_dollar_volume=1,feature_warmup=252,epochs=2,training_block=8)
    return c

@pytest.fixture
def panel():
    rng=np.random.default_rng(4);dates=pd.bdate_range("2015-01-01",periods=900)
    r=rng.normal(.0001,.01,(900,6));c=pd.DataFrame(100*np.exp(np.cumsum(r,axis=0)),index=dates,columns=list("ABCDEF"))
    v=c*0+1e6;m=pd.Series(100*np.exp(np.cumsum(r.mean(1))),index=dates)
    return Panel(c,c.copy(),v,m,{"synthetic":True})

def test_feature_hand_examples_and_prefix_invariance(panel,cfg):
    raw,f=build_features(panel,1)
    assert len(raw)==30 and len({x.id for x in definitions()})==30
    assert raw["mom_21"].iloc[300,0]==pytest.approx(panel.close.iloc[300,0]/panel.close.iloc[279,0]-1)
    assert raw["vol_21"].iloc[300,0]==pytest.approx(panel.close.pct_change(fill_method=None).iloc[280:301,0].std())
    modified=copy.deepcopy(panel);modified.close.iloc[500:]*=10;modified.volume.iloc[500:]*=3
    _,g=build_features(modified,1)
    for name in f:pd.testing.assert_frame_equal(f[name].iloc[:500],g[name].iloc[:500])
    eligible=panel.close.notna();eligible.iloc[:,0]=False
    z=cross_rank(panel.close,eligible)
    assert z.iloc[:,0].isna().all()
    assert z.iloc[0,1:].min()==-1 and z.iloc[0,1:].max()==1

def test_labels_and_splits(panel,cfg):
    label=forward_labels(panel.close,5)
    assert label.iloc[300,0]==pytest.approx(panel.close.iloc[306,0]/panel.close.iloc[301,0]-1)
    _,f=build_features(panel,1);s=prepare_samples(panel,f,cfg)
    fold=dict(train_end="2016-12-31",val_start="2017-01-01",val_end="2017-06-30",test_start="2017-07-01",test_end="2018-12-31")
    masks=split_masks(s,fold)
    assert s.exit[masks["train"]].max()<s.signal[masks["validation"]].min()
    assert s.signal[0]<s.entry[0]<s.exit[0]

def test_risk_not_future_and_missing_prices(panel,cfg):
    _,f=build_features(panel,1);s=prepare_samples(panel,f,cfg)
    modified=copy.deepcopy(panel);modified.close.iloc[600:]*=1.2
    _,f2=build_features(modified,1);s2=prepare_samples(modified,f2,cfg)
    cutoff=s.signal<panel.close.index[600]
    np.testing.assert_array_equal(s.factor[cutoff],s2.factor[cutoff])
    modified=copy.deepcopy(panel);modified.close.iloc[258,0]=np.nan
    _,f2=build_features(modified,1)
    with pytest.raises(ValueError,match="Unavailable future"):prepare_samples(modified,f2,cfg)

def test_dpp_feasibility_sparsity_and_analytic_optimum(cfg):
    c={**cfg,"beta_limit":None,"risk_aversion":1.,"turnover_penalty":0.,"annual_vol_limit":10.,"gross_limit":10.}
    o=NeutralOptimizer(4,c)
    a=np.eye(4);mu=np.array([.4,.2,-.2,-.4]);z=np.zeros(4);caps=np.ones(4)
    w=o.solve(mu,a,z,caps,z)
    np.testing.assert_allclose(w,mu/2,atol=1e-5)
    o.assert_feasible(w,a,caps,z)
    w=o.solve(mu,a,z,caps,z,hard_k=2)
    assert (np.abs(w)>1e-6).sum()<=2 and abs(w.sum())<1e-6

def test_cholesky_identity_and_sector_constraint(cfg):
    s=np.array([[.02,.01],[.01,.03]])
    a=np.linalg.cholesky(s).T;w=np.array([.2,-.2])
    assert np.sum((a@w)**2)==pytest.approx(w@s@w)
    c={**cfg,"sector_limit":.01,"beta_limit":.05}
    o=NeutralOptimizer(4,c,sectors=np.array([[1,0],[1,0],[0,1],[0,1]]))
    w=o.solve(np.array([.1,.05,-.05,-.1]),np.eye(4)*.02,np.zeros(4),np.ones(4)*.4,np.array([1,2,1,2]))
    o.assert_feasible(w,np.eye(4)*.02,np.ones(4)*.4,np.array([1,2,1,2]))

def test_gradient_finite_difference(cfg):
    seed_all(1)
    c={**cfg,"risk_aversion":1.,"turnover_penalty":0.,"beta_limit":None,"annual_vol_limit":10.,"gross_limit":10.}
    o=NeutralOptimizer(4,c)
    mu=torch.tensor([.1,.2,-.1,-.2],dtype=torch.double,requires_grad=True)
    a=torch.eye(4,dtype=torch.double);p=torch.zeros(4,dtype=torch.double);caps=torch.ones(4,dtype=torch.double)
    g=torch.tensor([1.,2.,3.,4.],dtype=torch.double)
    loss=o.differentiable(mu,a,p,caps,p)@g;loss.backward();gradient=mu.grad.numpy()
    assert np.isfinite(gradient).all() and np.linalg.norm(gradient)>0
    eps=1e-4;fd=[]
    for j in range(4):
        d=np.zeros(4);d[j]=eps
        fd.append(((o.solve(mu.detach().numpy()+d,a.numpy(),p.numpy(),caps.numpy(),p.numpy())-o.solve(mu.detach().numpy()-d,a.numpy(),p.numpy(),caps.numpy(),p.numpy()))@g.numpy())/(2*eps))
    np.testing.assert_allclose(gradient,fd,atol=2e-3,rtol=2e-3)

def test_short_pnl_turnover_drift_and_zero(cfg,panel):
    w=np.array([.5,-.5]);r=np.array([.1,-.1])
    assert w@r==pytest.approx(.1)
    assert costs(w,np.zeros(2),7,cfg)[0]==1.
    np.testing.assert_allclose(drift(w,r),w*(1+r)/1.1)
    _,f=build_features(panel,1);s=prepare_samples(panel,f,cfg);s=s.subset(np.arange(len(s.x))<10)
    t,_=backtest(s,np.zeros_like(s.y),cfg)
    assert np.max(np.abs(t.net_return))==0 and np.max(t.gross_exposure)==0
    tq,_=backtest(s,np.zeros_like(s.y),cfg,quantile=True)
    assert np.max(tq.gross_exposure)==0
    pred=s.x[:,:,0]*.01
    a,_=backtest(s,pred,{**cfg,"cost_bps":0})
    b,_=backtest(s,pred,{**cfg,"cost_bps":25})
    assert b.total_cost.sum()>a.total_cost.sum()
    mutated=copy.deepcopy(s);mutated.y[0]*=2
    _,ha=backtest(s,pred,cfg);_,hb=backtest(mutated,pred,cfg)
    # Same decision even after changing its future realized return; later drift may differ.
    np.testing.assert_allclose(ha.target_weight.iloc[:6],hb.target_weight.iloc[:6])

def test_training_checkpoint_and_reproducibility(cfg,panel,tmp_path):
    _,f=build_features(panel,1);s=prepare_samples(panel,f,cfg)
    s=s.subset(np.arange(len(s.x))<10)
    # Controlled target: known feature-linear predictive signal.
    s.y=s.x[:,:,0]*.01
    c={**cfg,"epochs":5,"training_block":10,"beta_limit":None,"turnover_penalty":0.}
    model,h=train_mlp(s,c,16,0.)
    assert h[-1]["loss"]<h[0]["loss"]
    same,_=train_mlp(s,c,16,0.)
    np.testing.assert_allclose(model.predict(s.x),same.predict(s.x),atol=1e-12)
    path=tmp_path/"model.pt";torch.save(model.state_dict(),path)
    loaded=MLP(30,c["hidden_dims"],c["return_scale"]).double();loaded.load_state_dict(torch.load(path,weights_only=True))
    np.testing.assert_allclose(model.predict(s.x),loaded.predict(s.x))
    d,h=train_mlp(s,{**c,"epochs":1},16,.5)
    assert h[-1]["gradient_norm"]>0 and h[-1]["prediction_change"]>0
    repeated,_=train_mlp(s,{**c,"epochs":1},16,.5)
    np.testing.assert_allclose(d.predict(s.x),repeated.predict(s.x),atol=1e-8,rtol=1e-8)

def test_upstream_audited_behavior():
    upstream=ROOT/"third_party/Diffble-card-SR/src"
    if not upstream.exists():pytest.skip("Restore pinned upstream to run audit tests")
    sys.path.insert(0,str(upstream))
    from oscar import DiffbleOSCAR
    from selector import soft_topk_1d
    from data import normalize_returns
    x=torch.arange(5,dtype=torch.double,requires_grad=True)
    gate=soft_topk_1d(x,2,alpha=1.)
    assert float(gate.sum())==pytest.approx(2,abs=1e-8)
    assert int((gate>1e-8).sum())>2
    torch.autograd.gradcheck(lambda z:soft_topk_1d(z,2,alpha=1.),(x,),eps=1e-5,atol=1e-4)
    d=pd.DataFrame({"a":[1.,2.,3.,4.]});v=d.copy();v.iloc[-1]=100
    assert normalize_returns(d).iloc[0,0]!=normalize_returns(v).iloc[0,0]
    mu=torch.tensor([.1,.2,.3,.4,.5],dtype=torch.double)
    w,_=DiffbleOSCAR(5,2)(mu,torch.eye(5,dtype=torch.double)*.01)
    assert int((w.abs()>1e-5).sum())>2

def test_corporate_action_return_convention():
    # A 2:1 split is not a -50% total return. Use adjusted price consistently.
    dates=pd.bdate_range("2020-01-01",periods=5)
    raw=pd.DataFrame({"A":[100,100,50,51,52]},index=dates)
    adjusted=pd.DataFrame({"A":[50,50,50,51,52]},index=dates)
    assert forward_labels(adjusted,1).iloc[0,0]==0
    assert forward_labels(raw,1).iloc[0,0]==-.5

def test_drawdown_initial_loss_and_cost_formula(cfg):
    trace=pd.DataFrame(dict(net_return=[-.1,0.],gross_return=[-.1,0.],market_return=[-.02,.01],
          turnover=[0,0],gross_exposure=[1,1],net_exposure=[0,0],beta_exposure=[0,0],total_cost=[0,0],trades=[0,0],active_positions=[2,2]))
    assert metrics(trace,52)["max_drawdown"]==pytest.approx(.1)
    turnover,trading,borrow,finance=costs(np.array([.5,-.5]),np.zeros(2),365,cfg)
    assert trading==pytest.approx(.001)
    assert borrow==pytest.approx(.005)
    assert finance==pytest.approx(.0025)

def test_same_problem_training_inference_solver_agreement(cfg):
    seed_all(221);rng=np.random.default_rng(221);n=8
    o=NeutralOptimizer(n,cfg);a=np.eye(n)*.03;mu=rng.normal(0,.003,n);prev=np.zeros(n);cap=np.ones(n)*.05;beta=rng.normal(1,.2,n)
    values=[mu,a,prev,cap,beta]
    w=o.differentiable(*[torch.tensor(v,dtype=torch.double) for v in values]).detach().numpy()
    direct=o.solve(*values)
    # Different canonicalizations have slightly different weight accuracy even at the same
    # objective/feasibility tolerances. Bound disagreement to 0.05bp of portfolio capital.
    np.testing.assert_allclose(w,direct,atol=5e-6,rtol=0)
    def objective(x):return (-mu@x+cfg["risk_aversion"]*np.sum((a@x)**2)+cfg["turnover_penalty"]*np.abs(x-prev).sum())/cfg["return_scale"]+1e-6*x@x
    assert abs(objective(w)-objective(direct))<1e-8
