from __future__ import annotations
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from dfalpha.evaluation import corr
from dfalpha.optimization import NeutralOptimizer, drift
from dfalpha.utils import seed_all

class SignalModel:
    def __init__(self, kind: str): self.kind=kind
    def fit(self,x,y,eligible):
        ic=np.array([np.nanmean([corr(a[e,j],b[e],True) for a,b,e in zip(x,y,eligible)]) for j in range(x.shape[-1])])
        self.weights=np.ones(x.shape[-1]) if self.kind=="equal_signal" else np.nan_to_num(ic)
        self.weights/=max(np.abs(self.weights).sum(),1e-12)
        score=x@self.weights
        valid=eligible&np.isfinite(y)
        # Preserve prespecified signal directions for equal weighting; IC signs are training-only.
        self.slope=max(float(np.sum(score[valid]*y[valid])/max(np.sum(score[valid]**2),1e-12)),0.)
        return self
    def predict(self,x): return (x@self.weights)*self.slope

class FlatModel:
    def __init__(self,kind: str,value: float,seed: int=16):
        self.model=Ridge(alpha=value) if kind=="ridge" else XGBRegressor(n_estimators=100,max_depth=int(value),learning_rate=.03,
                    subsample=.8,colsample_bytree=.8,reg_lambda=10,objective="reg:squarederror",random_state=seed,n_jobs=1,tree_method="hist")
    def fit(self,x,y,eligible):
        mask=eligible&np.isfinite(y); self.model.fit(x[mask],y[mask]);return self
    def predict(self,x): return self.model.predict(x.reshape(-1,x.shape[-1])).reshape(x.shape[:2])

class MLP(nn.Module):
    def __init__(self,features: int,hidden: list[int],scale: float):
        super().__init__(); layers=[]; n=features
        for h in hidden:layers.extend([nn.Linear(n,h),nn.Tanh()]);n=h
        layers.extend([nn.Linear(n,1),nn.Tanh()]);self.net=nn.Sequential(*layers);self.scale=scale
    def forward(self,x):return self.net(x).squeeze(-1)*self.scale
    def predict(self,x):
        self.eval()
        with torch.no_grad():return self(torch.as_tensor(x,dtype=torch.float64)).numpy()

def train_mlp(s,cfg: dict,seed: int,alpha: float,shuffle: bool=False) -> tuple[MLP,list[dict]]:
    seed_all(seed)
    model=MLP(s.x.shape[-1],cfg["hidden_dims"],cfg["return_scale"]).double()
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    layer=NeutralOptimizer(len(s.assets),cfg)
    rng=np.random.default_rng(seed)
    y=s.y.copy()
    if shuffle:
        control_rng=np.random.default_rng(seed+70000)
        for t,e in enumerate(s.eligible):
            idx=np.flatnonzero(e);y[t,idx]=y[t,control_rng.permutation(idx)]
    history=[];scale=cfg["return_scale"]
    initial=model.predict(s.x[:1]).copy()
    for epoch in range(cfg["epochs"]):
        length=min(cfg.get("training_block",32),len(s.x))
        start=int(rng.integers(0,len(s.x)-length+1))
        previous=np.zeros(len(s.assets));losses=[];decisions=[];predictions=[];gradnorms=[]
        model.train()
        for t in range(start,start+length):
            x=torch.tensor(s.x[t],dtype=torch.float64); target=torch.tensor(np.nan_to_num(y[t]),dtype=torch.float64)
            mu=model(x);eligible=torch.tensor(s.eligible[t])
            mse=(mu[eligible]-target[eligible]).square().mean()/scale**2
            if alpha>0:
                prev=drift(previous,s.prior_entry_to_signal[t]) if t>start else previous
                a,b,c,p=[torch.tensor(v,dtype=torch.float64) for v in [s.factor[t],s.beta[t],s.caps[t],prev]]
                w=layer.differentiable(mu,a,p,c,b)
                if not torch.isfinite(w).all():raise FloatingPointError("Nonfinite decision")
                layer.assert_feasible(w.detach().numpy(),s.factor[t],s.caps[t],s.beta[t],tol=2e-4)
                # One-step supervised utility; previous portfolio state is detached (truncated gradient).
                decision=(-w@target+cfg["risk_aversion"]*torch.sum((a@w)**2)+cfg["turnover_penalty"]*torch.abs(w-p).sum())/scale
                previous=w.detach().numpy()
            else:decision=mu.sum()*0
            loss=(1-alpha)*mse+alpha*decision
            optimizer.zero_grad();loss.backward()
            gradnorm=float(torch.sqrt(sum(p.grad.square().sum() for p in model.parameters())))
            if not np.isfinite(gradnorm):raise FloatingPointError("Nonfinite model gradient")
            nn.utils.clip_grad_norm_(model.parameters(),10.)
            optimizer.step()
            losses.append(float(loss.detach()));decisions.append(float(decision.detach()));predictions.append(float(mse.detach()));gradnorms.append(gradnorm)
        history.append(dict(epoch=epoch,loss=np.mean(losses),decision=np.mean(decisions),prediction=np.mean(predictions),
                            gradient_norm=np.mean(gradnorms),block_start=str(s.signal[start]),block_end=str(s.signal[start+length-1])))
    change=float(np.max(np.abs(initial-model.predict(s.x[:1]))))
    if change<1e-12:raise AssertionError("Training did not change predictions")
    history[-1]["prediction_change"]=change
    return model,history
