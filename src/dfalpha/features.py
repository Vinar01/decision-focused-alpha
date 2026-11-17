"""Thirty distinct price/volume/risk hypotheses; raw missingness stays explicit."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd
from dfalpha.data import Panel, eligibility

@dataclass(frozen=True)
class Feature:
    id: str
    family: str
    formula: str
    lookback: int
    direction: int
    hypothesis: str
    weakness: str
    inputs: str = "adjusted close"
    available: str = "after signal-day close; execution no earlier than next session"
    missing: str = "retain NaN in raw; contemporaneous eligible cross-sectional rank; then neutral zero for model"
    normalization: str = "2*(average rank - 1)/(finite eligible count - 1)-1, times fixed direction; no fitted full-sample moments"

def definitions() -> list[Feature]:
    f = []
    def add(i, family, formula, days, sign, hyp, weak, inputs="adjusted close"):
        f.append(Feature(i, family, formula, days, sign, hyp, weak, inputs))
    for h in (21, 63, 126, 252):
        add(f"mom_{h}", "momentum", f"C[t]/C[t-{h}]-1", h, 1, "persistent gradual information diffusion", "momentum crashes and overlapping hypotheses")
    add("mom_skip", "momentum", "C[t-21]/C[t-252]-1", 252, 1, "long momentum excluding recent reversal", "slow adaptation")
    add("mom_risk", "momentum", "(C[t]/C[t-63]-1)/(std(r,63)*sqrt(63))", 63, 1, "trend quality per unit risk", "unstable low-vol denominator")
    for h in (1, 5):
        add(f"rev_{h}", "reversal", f"C[t]/C[t-{h}]-1", h, -1, "temporary liquidity pressure reverses", "spread and execution sensitivity")
    add("rev_scaled", "reversal", "sum(r,5)/(std(r,21)*sqrt(5))", 21, -1, "volatility-scaled dislocation", "reversal may instead be news")
    add("level_deviation", "reversal", "C[t]/mean(C,21)-1", 21, -1, "deviation from recent reference", "trends can persist")
    add("vol_21", "volatility", "std(r,21)", 21, -1, "low-risk anomaly candidate", "may be sector exposure")
    add("vol_63", "volatility", "std(r,63)", 63, -1, "persistent risk demand", "correlated with short volatility")
    add("downside_vol", "volatility", "sqrt(mean(min(r,0)^2,21))", 21, -1, "downside-risk aversion", "asymmetric news")
    add("vol_change", "volatility", "std(r,5)/std(r,63)-1", 63, -1, "risk expansion warning", "ambiguous return direction")
    add("skew_63", "volatility", "rolling skew(r,63)", 63, -1, "lottery demand", "noisy higher moments")
    add("tail_max", "volatility", "max(r,21)", 21, -1, "lottery-like extreme returns", "event confounding")
    add("rel_volume", "liquidity", "V[t]/mean(V,21)-1", 21, 1, "attention/information arrival", "direction not universal", "volume")
    add("volume_surprise", "liquidity", "(log(1+V)-mean(log(1+V),63))/std(log(1+V),63)", 63, -1, "attention reversal", "volume revisions/splits", "volume")
    add("amihud", "liquidity", "mean(abs(r)/(raw_close*V),21)", 21, 1, "illiquidity compensation", "costs may dominate", "adjusted close, raw close, volume")
    add("dollar_volume", "liquidity", "log(mean(raw_close*V,21))", 21, -1, "liquidity/size proxy", "not share turnover or market cap", "raw close, volume")
    add("signed_volume", "liquidity", "sum(sign(r)*V,21)/sum(V,21)", 21, 1, "persistent directional flow proxy", "not actual order flow", "adjusted close, volume")
    add("price_volume_corr", "liquidity", "corr(r,change(log(1+V)),21)", 22, -1, "crowded volume-return response", "noise and event sensitivity", "adjusted close, volume")
    add("beta_63", "risk", "cov(r,m,63)/var(m,63)", 63, -1, "low-beta candidate", "risk model errors", "adjusted close, SPY adjusted close")
    add("market_corr", "risk", "corr(r,m,63)", 63, -1, "idiosyncratic diversification", "not necessarily rewarded", "adjusted close, SPY adjusted close")
    add("residual_mom", "risk", "sum(r,21)-beta_63*sum(m,21)", 63, 1, "market-adjusted trend", "one-factor residual only", "adjusted close, SPY adjusted close")
    add("residual_rev", "risk", "r[t]-beta_63*m[t]", 63, -1, "stock-specific reversal", "beta instability", "adjusted close, SPY adjusted close")
    add("idio_vol", "risk", "sqrt(max(var(r,63)-beta_63^2*var(m,63),0))", 63, -1, "idiosyncratic volatility anomaly", "one-factor misspecification", "adjusted close, SPY adjusted close")
    add("high_distance", "trend_shape", "C[t]/max(C,252)-1", 252, 1, "52-week high anchoring", "price adjustment sensitivity")
    add("drawdown_63", "trend_shape", "C[t]/max(C,63)-1", 63, 1, "shorter drawdown persistence", "overlap with high distance")
    add("trend_consistency", "trend_shape", "mean(sign(r),63)", 63, 1, "steady directional persistence", "ignores return magnitude")
    return f

def cross_rank(frame: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    x = frame.where(eligible).replace([np.inf, -np.inf], np.nan)
    count = x.notna().sum(axis=1)
    return (2 * x.rank(axis=1, method="average").sub(1).div((count-1).replace(0, np.nan), axis=0)-1).where(x.notna())

def build_features(panel: Panel, min_dollar_volume: float = 1e7) -> tuple[dict, dict]:
    c, v = panel.close, panel.volume
    r = c.pct_change(fill_method=None)
    m = panel.market_close.pct_change(fill_method=None)
    dollar = panel.raw_close * v
    vol21, vol63 = r.rolling(21).std(), r.rolling(63).std()
    beta = r.rolling(63).cov(m).div(m.rolling(63).var(), axis=0)
    lv = np.log1p(v)
    raw = {f"mom_{h}": c/c.shift(h)-1 for h in (21, 63, 126, 252)}
    raw.update(mom_skip=c.shift(21)/c.shift(252)-1,
        mom_risk=(c/c.shift(63)-1)/(vol63*np.sqrt(63)), rev_1=r,
        rev_5=c/c.shift(5)-1, rev_scaled=r.rolling(5).sum()/(vol21*np.sqrt(5)),
        level_deviation=c/c.rolling(21).mean()-1, vol_21=vol21, vol_63=vol63,
        downside_vol=np.sqrt(r.clip(upper=0).pow(2).rolling(21).mean()),
        vol_change=r.rolling(5).std()/vol63-1, skew_63=r.rolling(63).skew(), tail_max=r.rolling(21).max(),
        rel_volume=v/v.rolling(21).mean()-1, volume_surprise=(lv-lv.rolling(63).mean())/lv.rolling(63).std(),
        amihud=(r.abs()/dollar.replace(0, np.nan)).rolling(21).mean(), dollar_volume=np.log(dollar.rolling(21).mean()),
        signed_volume=(np.sign(r)*v).rolling(21).sum()/v.rolling(21).sum(), price_volume_corr=r.rolling(21).corr(lv.diff()),
        beta_63=beta, market_corr=r.rolling(63).corr(m),
        residual_mom=r.rolling(21).sum()-beta.mul(m.rolling(21).sum(), axis=0),
        residual_rev=r-beta.mul(m, axis=0),
        idio_vol=np.sqrt((vol63.pow(2)-beta.pow(2).mul(m.rolling(63).var(), axis=0)).clip(lower=0)),
        high_distance=c/c.rolling(252).max()-1, drawdown_63=c/c.rolling(63).max()-1,
        trend_consistency=np.sign(r).rolling(63).mean())
    eligible = eligibility(panel, min_dollar_volume)
    specs = definitions()
    assert set(raw) == {f.id for f in specs}
    ranked = {f.id: cross_rank(raw[f.id], eligible) * f.direction for f in specs}
    return raw, ranked

def registry() -> list[dict]:
    return [asdict(f) for f in definitions()]
