"""Download-only command. Immutable, checksummed provider snapshots, no price imputation."""
from __future__ import annotations
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import yfinance as yf
from dfalpha.utils import ROOT, sha256, save_json

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/study.json")
    args = p.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    dest = ROOT / "data/raw" / cfg["dataset"]
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        for name, h in m["checksums"].items():
            assert sha256(dest / name) == h, f"snapshot changed: {name}"
        print("Verified existing immutable snapshot", dest)
        return
    yf.set_tz_cache_location(str(ROOT / "tmp/yf-cache"))
    status = {}
    frames = []
    for ticker in [*cfg["tickers"], cfg["market"]]:
        path = dest / (ticker + ".csv")
        if path.exists():
            df = pd.read_csv(path, index_col=0, parse_dates=True)
        else:
            df = yf.Ticker(ticker).history(start=cfg["start"], end=cfg["end"],
                                         auto_adjust=False, actions=True, raise_errors=True)
            if df.empty:
                raise RuntimeError(f"No data for {ticker}; universe is not silently changed")
            df.index = df.index.tz_localize(None).normalize()
            df.index.name = "date"
            df.to_csv(path)
        status[ticker] = {"rows": len(df), "start": str(df.index.min().date()),
                          "end": str(df.index.max().date()), "missing": df.isna().sum().to_dict()}
        print(ticker, status[ticker], flush=True)
        df = df.copy()
        df["asset"] = ticker
        frames.append(df.reset_index())
    panel = pd.concat(frames, ignore_index=True)
    panel.to_parquet(dest / "panel.parquet", index=False)
    save_json(manifest_path, {"dataset": cfg["dataset"], "download_utc": datetime.now(timezone.utc).isoformat(),
                             "source": "Yahoo Finance via yfinance", "yfinance": yf.__version__,
                             "config": cfg, "status": status,
                             "limitations": ["fixed survivor-selected universe", "no historical constituents", "no complete delisting database", "revised adjustments", "no borrow availability"],
                             "checksums": {f.name: sha256(f) for f in sorted(dest.glob("*")) if f.is_file()}})

if __name__ == "__main__":
    main()
