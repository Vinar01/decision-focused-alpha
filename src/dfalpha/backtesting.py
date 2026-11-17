"""Fixed target-weight orders, one-session latency, drifted holdings and explicit costs."""
from __future__ import annotations
import numpy as np
import pandas as pd
from dfalpha.optimization import NeutralOptimizer, drift

def costs(w: np.ndarray, prev: np.ndarray, days: int, cfg: dict) -> tuple[float,float,float,float]:
    turnover=float(np.abs(w-prev).sum())
    trading=turnover*cfg["cost_bps"]*1e-4
    borrow=float(np.maximum(-w,0).sum())*cfg["borrow_bps_annual"]*1e-4*days/365
    finance=float(np.maximum(w,0).sum())*cfg["financing_bps_annual"]*1e-4*days/365
    return turnover,trading,borrow,finance

def backtest(s,pred: np.ndarray,cfg: dict, hard_k: int | None=None, quantile: bool=False) -> tuple[pd.DataFrame,pd.DataFrame]:
    if pred.shape!=s.y.shape or not np.isfinite(pred).all(): raise ValueError("Invalid predictions")
    assert np.all(s.signal<s.entry) and np.all(s.entry<s.exit)
    opt=NeutralOptimizer(len(s.assets),cfg)
    previous=np.zeros(len(s.assets)); entry_cost=0.; prev_execution=np.zeros_like(previous)
    rows=[]; holdings=[]
    for t in range(len(pred)):
        if t and s.entry[t]!=s.exit[t-1]: raise ValueError("Noncontiguous holding periods; explicit liquidation required")
        prev_signal=drift(previous,s.prior_entry_to_signal[t],entry_cost) if t else previous.copy()
        # Optimizer inputs contain only signal-day information. Execution drift is used solely for accounting.
        if quantile and (s.eligible[t].sum()<2 or np.ptp(pred[t,s.eligible[t]])<1e-12):
            w=np.zeros_like(previous)
        elif quantile:
            idx=np.flatnonzero(s.eligible[t]); q=max(1,len(idx)//5); order=idx[np.argsort(pred[t,idx],kind="stable")]
            w=np.zeros_like(previous);w[order[-q:]]=.5/q;w[order[:q]]=-.5/q
            scale=min(1.,np.min(s.caps[t,np.abs(w)>0]/np.abs(w[np.abs(w)>0])),
                      opt.vol_limit/(np.linalg.norm(s.factor[t]@w)+1e-15))
            if cfg.get("beta_limit") is not None: scale=min(scale,cfg["beta_limit"]/(abs(s.beta[t]@w)+1e-15))
            w*=scale;opt.assert_feasible(w,s.factor[t],s.caps[t],s.beta[t])
        elif np.all(pred[t]==0) and np.max(np.abs(prev_signal))<1e-10:
            w=np.zeros_like(previous)
        else:
            w=opt.solve(pred[t],s.factor[t],prev_signal,s.caps[t],s.beta[t],hard_k)
        if np.any((np.abs(w)>2e-5)&~s.eligible[t]):raise AssertionError("Ineligible trade")
        held=np.abs(w)>1e-8
        if not np.isfinite(s.y[t,held]).all():raise ValueError("Missing held asset mark")
        r=np.nan_to_num(s.y[t]); days=(s.exit[t]-s.entry[t]).days
        turnover,trading,borrow,finance=costs(w,prev_execution,days,cfg)
        terminal=0.;terminal_turnover=0.
        if t==len(pred)-1:
            terminal_turnover=float(np.abs(w*(1+r)).sum())
            terminal=terminal_turnover*cfg["cost_bps"]*1e-4
        total=trading+borrow+finance+terminal
        gross=float(w@r); net=gross-total
        rows.append(dict(signal_time=s.signal[t],entry_time=s.entry[t],exit_time=s.exit[t],
                         info_cutoff=s.signal[t],gross_return=gross,net_return=net,turnover=turnover+terminal_turnover,
                         entry_turnover=turnover,terminal_turnover=terminal_turnover,
                         trading_cost=trading,borrow_cost=borrow,financing_cost=finance,terminal_cost=terminal,total_cost=total,
                         gross_exposure=np.abs(w).sum(),net_exposure=w.sum(),beta_exposure=s.beta[t]@w,
                         exante_annual_vol=np.linalg.norm(s.factor[t]@w)*np.sqrt(252/cfg["rebalance_sessions"]),
                         market_return=s.market_returns[t],trades=int((np.abs(w-prev_execution)>1e-6).sum())+(int((np.abs(w)>1e-6).sum()) if t==len(pred)-1 else 0),
                         active_positions=int((np.abs(w)>1e-6).sum())))
        for j,asset in enumerate(s.assets):
            holdings.append(dict(signal_time=s.signal[t],entry_time=s.entry[t],exit_time=s.exit[t],asset=asset,
                                 prediction=pred[t,j],target_weight=w[j],executed_weight=w[j],
                                 previous_at_signal=prev_signal[j],previous_at_execution=prev_execution[j],
                                 realized_return=s.y[t,j],eligible=bool(s.eligible[t,j]),position_cap=s.caps[t,j],beta=s.beta[t,j]))
        prev_execution=drift(w,r,total)
        previous=w; entry_cost=trading
    return pd.DataFrame(rows),pd.DataFrame(holdings)
