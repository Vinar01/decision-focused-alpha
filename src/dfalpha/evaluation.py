from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def corr(x: np.ndarray, y: np.ndarray, rank: bool = False) -> float:
    keep = np.isfinite(x)&np.isfinite(y)
    x,y=x[keep],y[keep]
    if len(x)<3 or np.std(x)<1e-12 or np.std(y)<1e-12: return np.nan
    if rank: x,y=rankdata(x),rankdata(y)
    return float(np.corrcoef(x,y)[0,1])

def sharpe(r: np.ndarray, periods: float) -> float:
    sd=np.std(r,ddof=1)
    return float(np.mean(r)/sd*np.sqrt(periods)) if sd>1e-12 else np.nan

def metrics(trace: pd.DataFrame, periods: float) -> dict:
    r=trace.net_return.to_numpy(); gross=trace.gross_return.to_numpy()
    if np.any(r<=-1): raise ValueError("Insolvent path")
    wealth=np.r_[1.,np.cumprod(1+r)]
    dd=wealth/np.maximum.accumulate(wealth)-1
    downside=np.sqrt(np.mean(np.minimum(r,0)**2))
    market=trace.market_return.to_numpy()
    beta=np.cov(r,market)[0,1]/np.var(market,ddof=1) if np.var(market)>0 else np.nan
    return dict(n_periods=len(r), annual_return=float(wealth[-1]**(periods/len(r))-1),
                annual_vol=float(np.std(r,ddof=1)*np.sqrt(periods)), net_sharpe=sharpe(r,periods),
                gross_sharpe=sharpe(gross,periods), sortino=float(np.mean(r)/downside*np.sqrt(periods)) if downside>0 else np.nan,
                max_drawdown=float(-dd.min()), average_turnover=float(trace.turnover.mean()),
                annual_turnover=float(trace.turnover.mean()*periods), average_gross=float(trace.gross_exposure.mean()),
                average_net=float(trace.net_exposure.mean()), realized_beta=float(beta),
                average_exante_beta=float(trace.beta_exposure.mean()),
                annual_cost_drag=float(trace.total_cost.mean()*periods),
                trades=int(trace.trades.sum()), active_positions=float(trace.active_positions.mean()))

def prediction_metrics(pred: np.ndarray, y: np.ndarray, eligible: np.ndarray, train_mean: float=0.) -> dict:
    mask=eligible & np.isfinite(y) & np.isfinite(pred)
    error=np.mean((pred[mask]-y[mask])**2)
    denom=np.mean((y[mask]-train_mean)**2)
    ic=np.array([corr(p[e],r[e],True) for p,r,e in zip(pred,y,eligible)])
    finite=ic[np.isfinite(ic)]
    return {"mse":float(error), "oos_r2":float(1-error/denom),
            "rank_ic":float(finite.mean()) if len(finite) else np.nan,
            "ic_stability":float(finite.mean()/finite.std(ddof=1)) if len(finite)>1 and finite.std()>0 else np.nan}

def bootstrap_difference(a: np.ndarray,b: np.ndarray, periods: float,reps: int=1000,block: int=8,seed: int=20261117) -> dict:
    if len(a)!=len(b): raise ValueError("Paired observations required")
    rng=np.random.default_rng(seed); n=len(a)
    samples=[]
    for _ in range(reps):
        starts=rng.integers(0,n,size=int(np.ceil(n/block)))
        idx=np.concatenate([(s+np.arange(block))%n for s in starts])[:n]
        samples.append(sharpe(a[idx],periods)-sharpe(b[idx],periods))
    v=np.asarray(samples)
    return {"difference":sharpe(a,periods)-sharpe(b,periods),
            "ci95_low":float(np.nanquantile(v,.025)),"ci95_high":float(np.nanquantile(v,.975)),
            "ci97_5_low":float(np.nanquantile(v,.0125)),"ci97_5_high":float(np.nanquantile(v,.9875)),
            "bootstrap_fraction_nonpositive":float(np.mean(v<=0)),"block":block,"reps":reps,"seed":seed}

def signal_diagnostics(s) -> tuple[pd.DataFrame,pd.DataFrame]:
    rows=[]; series=[]
    for j,name in enumerate(s.names):
        prev=np.zeros(len(s.assets)); ics=[]; ranks=[]; spreads=[]; turns=[]
        for t in range(len(s.x)):
            valid=s.eligible[t]&np.isfinite(s.y[t]); x=s.x[t,:,j]; y=s.y[t]
            ic=corr(x[valid],y[valid]); ric=corr(x[valid],y[valid],True)
            idx=np.flatnonzero(valid); q=max(1,len(idx)//5); ordered=idx[np.argsort(x[idx],kind="stable")]
            w=np.zeros(len(x));w[ordered[-q:]]=.5/q;w[ordered[:q]]=-.5/q
            spread=float(w@np.nan_to_num(y)); turn=np.abs(w-prev).sum();prev=w
            ics.append(ic);ranks.append(ric);spreads.append(spread);turns.append(turn)
            series.append(dict(date=s.signal[t],feature=name,ic=ic,rank_ic=ric,quantile_spread=spread,turnover=turn))
        rows.append(dict(feature=name,ic=np.nanmean(ics),rank_ic=np.nanmean(ranks),
                         ic_stability=np.nanmean(ranks)/(np.nanstd(ranks,ddof=1)+1e-12),
                         quantile_spread=np.mean(spreads),turnover=np.mean(turns),coverage=float(s.eligible.mean())))
    return pd.DataFrame(rows),pd.DataFrame(series)
