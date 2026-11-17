"""Causal panel preparation and explicit decision/entry/exit alignment."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
from dfalpha.utils import sha256

@dataclass
class Panel:
    close: pd.DataFrame  # total-return adjusted close
    raw_close: pd.DataFrame
    volume: pd.DataFrame
    market_close: pd.Series
    manifest: dict

@dataclass
class Samples:
    x: np.ndarray
    y: np.ndarray
    factor: np.ndarray
    beta: np.ndarray
    caps: np.ndarray
    eligible: np.ndarray
    signal: pd.DatetimeIndex
    entry: pd.DatetimeIndex
    exit: pd.DatetimeIndex
    market_returns: np.ndarray
    returns_between_entries: np.ndarray
    prior_entry_to_signal: np.ndarray
    names: list[str]
    assets: list[str]

    def subset(self, mask: np.ndarray) -> "Samples":
        return Samples(**{k: v if k in ("names", "assets") else v[mask] for k, v in vars(self).items()})

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{k: np.asarray(v) for k,v in vars(self).items()})

    @classmethod
    def load(cls, path: Path) -> "Samples":
        with np.load(path, allow_pickle=False) as data:
            values={k:data[k] for k in data.files}
        for k in ("signal","entry","exit"): values[k]=pd.DatetimeIndex(values[k])
        for k in ("names","assets"):values[k]=values[k].tolist()
        return cls(**values)

def load_panel(path: Path, tickers: list[str], market: str) -> Panel:
    manifest = json.loads((path / "manifest.json").read_text())
    for name, digest in manifest["checksums"].items():
        if sha256(path / name) != digest:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    d = pd.read_parquet(path / "panel.parquet")
    d["date"] = pd.to_datetime(d["date"])
    if d.duplicated(["date", "asset"]).any(): raise ValueError("Duplicate identifier-date")
    wide = {f: d.pivot(index="date", columns="asset", values=f).sort_index() for f in ["Adj Close", "Close", "Volume"]}
    calendar = wide["Adj Close"][market].dropna().index
    if not calendar.is_unique or not calendar.is_monotonic_increasing: raise ValueError("Invalid calendar")
    c = wide["Adj Close"].reindex(calendar)
    if (c.stack() <= 0).any(): raise ValueError("Nonpositive observed price")
    if (wide["Volume"].stack() < 0).any(): raise ValueError("Negative observed volume")
    return Panel(c[tickers], wide["Close"].reindex(calendar)[tickers],
                 wide["Volume"].reindex(calendar)[tickers], c[market], manifest)

def eligibility(panel: Panel, min_dollar_volume: float) -> pd.DataFrame:
    # Only observed history, no backward fill and no full-history screen.
    count = panel.close.notna().rolling(60, min_periods=60).sum()
    adv = (panel.raw_close * panel.volume).rolling(20, min_periods=20).mean()
    return (count == 60) & (adv >= min_dollar_volume) & panel.close.notna()

def forward_labels(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """At signal t, trade close t+1, exit close t+1+h. Never trade signal close."""
    return close.shift(-(horizon + 1)) / close.shift(-1) - 1

def prepare_samples(panel: Panel, features: dict[str, pd.DataFrame], cfg: dict) -> Samples:
    n = len(panel.close.columns)
    h, window = cfg["rebalance_sessions"], cfg["risk_window"]
    raw_r = panel.close.pct_change(fill_method=None)
    market_r = panel.market_close.pct_change(fill_method=None)
    elig = eligibility(panel, cfg["min_dollar_volume"])
    labels = forward_labels(panel.close, h)
    adv = (panel.raw_close * panel.volume).rolling(20, min_periods=20).mean()
    names = list(features)
    X, Y, A, B, C, E, signals, entries, exits, mr, dr, sd = [], [], [], [], [], [], [], [], [], [], [], []
    for t in range(max(cfg["feature_warmup"], window), len(panel.close) - h - 1, h):
        e = elig.iloc[t].to_numpy().copy()
        history = raw_r.iloc[t-window+1:t+1].to_numpy()
        e &= np.isfinite(history).all(axis=0)
        # Ineligible columns have zero capacity; fill their risk history solely to keep fixed shape.
        history = np.where(np.isfinite(history), history, 0.0)
        cov = np.cov(history, rowvar=False)
        cov = 0.9 * cov + 0.1 * np.trace(cov) / n * np.eye(n) + 1e-8 * np.eye(n)
        a = np.linalg.cholesky(cov * h).T
        m = market_r.iloc[t-window+1:t+1].to_numpy()
        beta = ((history-history.mean(0)).T @ (m-m.mean())) / max(np.sum((m-m.mean())**2), 1e-12)
        x = np.stack([features[f].iloc[t].to_numpy() for f in names], axis=-1)
        # Features already normalized cross-sectionally; missing value is neutral, no temporal imputation.
        x = np.where(np.isfinite(x), x, 0.0)
        y = labels.iloc[t].to_numpy()
        if not np.isfinite(y[e]).all():
            raise ValueError(f"Unavailable future execution/mark for eligible holding at {panel.close.index[t]}; require explicit delisting/mark policy")
        caps = np.minimum(cfg["position_limit"], cfg["participation_limit"] * adv.iloc[t].to_numpy() / cfg["capital"])
        caps = np.where(e, caps, 0.0)
        X.append(x); Y.append(y); A.append(a); B.append(beta); C.append(caps); E.append(e)
        signals.append(panel.close.index[t]); entries.append(panel.close.index[t+1]); exits.append(panel.close.index[t+1+h])
        mr.append(panel.market_close.iloc[t+1+h] / panel.market_close.iloc[t+1] - 1)
        dr.append(panel.close.iloc[t+1+h].to_numpy() / panel.close.iloc[t+1].to_numpy() - 1)
        sd.append(panel.close.iloc[t].to_numpy() / panel.close.iloc[t-h+1].to_numpy() - 1)
    return Samples(np.asarray(X), np.asarray(Y), np.asarray(A), np.asarray(B), np.asarray(C), np.asarray(E),
                   pd.DatetimeIndex(signals), pd.DatetimeIndex(entries), pd.DatetimeIndex(exits), np.asarray(mr),
                   np.asarray(dr), np.asarray(sd), names, list(panel.close.columns))

def split_masks(s: Samples, fold: dict) -> dict[str, np.ndarray]:
    # Strict label exit < following partition's start: purging plus >= one calendar boundary embargo.
    train = (s.exit <= pd.Timestamp(fold["train_end"])) & (s.signal < pd.Timestamp(fold["val_start"]))
    val = (s.signal >= pd.Timestamp(fold["val_start"])) & (s.exit <= pd.Timestamp(fold["val_end"]))
    test = (s.signal >= pd.Timestamp(fold["test_start"])) & (s.exit <= pd.Timestamp(fold["test_end"]))
    if not all(np.any(x) for x in (train, val, test)): raise ValueError("Empty temporal partition")
    assert s.exit[train].max() < s.signal[val].min()
    assert s.exit[val].max() < s.signal[test].min()
    return dict(train=train, validation=val, test=test)
