"""Aggregate only completed, pinned upstream runs; preserve every seed separately."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts/reproduction"
TABLES = ROOT / "reports/tables"
SEEDS = (16, 37, 47, 214, 1947)
PAPER = {"HIST": 0.156, "PFL": 0.809, "DFL": 0.955}


def main() -> None:
    rows = []
    dataset_hashes = set()
    for seed in SEEDS:
        directory = RUNS / f"e300_s{seed}_paper_seed"
        for mode in ("historic", "pfl", "dfl"):
            meta = json.loads((RUNS / f"{mode}_e300_s{seed}_paper_seed.json").read_text())
            if meta["status"] != "completed" or meta["exit_code"] != 0:
                raise RuntimeError(f"Incomplete upstream reproduction: {mode}, seed {seed}")
            dataset_hashes.add(meta["dataset_sha256"])
            kind = {"historic": "HIST", "pfl": "PFL", "dfl": "DFL"}[mode]
            # The upstream historical estimator is deterministic and labels its
            # output seed0 even when the CLI seed is one of the paper's seeds.
            recorded_seed = 0 if kind == "HIST" else seed
            match = list(directory.glob(f"euro50_*seed{recorded_seed}/summary_metrics.csv"))
            match = [p for p in match if pd.read_csv(p).iloc[0]["method"] == kind]
            if len(match) != 1:
                raise RuntimeError(f"Expected one {kind} summary for seed {seed}: {match}")
            p = match[0]
            metrics = pd.read_csv(p).iloc[0]
            trace = pd.read_csv(p.with_name("test_trace.csv"))
            if len(trace) != 412 or trace.date.iloc[0] != "2024-05-22" or trace.date.iloc[-1] != "2025-12-30":
                raise RuntimeError(f"Unexpected test interval: {p}")
            rows.append({
                "method": kind, "seed": seed, "daily_sharpe": float(metrics.test_raw_sr),
                "source_mdd": float(metrics.test_raw_mdd), "mean_nnz": float(trace["weight_nnz_1e-8"].mean()),
                "mean_gross": float(trace.weight_abs_sum.mean()), "mean_net": float(trace.weight_sum.mean()),
                "mean_gate_mass": float(trace.gate_sum.mean()), "first_test_date": trace.date.iloc[0],
                "last_test_date": trace.date.iloc[-1], "n_test": len(trace),
                "dataset_sha256": meta["dataset_sha256"], "seconds": meta["seconds"],
                "summary_path": str(p.relative_to(ROOT)),
            })
    if len(dataset_hashes) != 1:
        raise RuntimeError("Source dataset changed between seeds")
    TABLES.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows).sort_values(["method", "seed"])
    runs.to_csv(TABLES / "reproduction_runs.csv", index=False)
    aggregate = []
    for method, group in runs.groupby("method"):
        aggregate.append({
            "method": method, "reported_paper_euro_k5": PAPER[method], "n_seeds": len(group),
            "our_mean_daily_sharpe": group.daily_sharpe.mean(),
            "our_seed_sd_daily_sharpe": group.daily_sharpe.std(ddof=1),
            "our_mean_source_mdd": group.source_mdd.mean(),
            "our_mean_nnz": group.mean_nnz.mean(), "our_mean_gross": group.mean_gross.mean(),
            "our_mean_net": group.mean_net.mean(), "our_mean_gate_mass": group.mean_gate_mass.mean(),
            "first_test_date": group.first_test_date.iloc[0], "last_test_date": group.last_test_date.iloc[0],
            "n_test_per_seed": int(group.n_test.iloc[0]), "dataset_sha256": group.dataset_sha256.iloc[0],
        })
    pd.DataFrame(aggregate).to_csv(TABLES / "reproduction.csv", index=False)
    print(f"Saved {len(runs)} source runs and {len(aggregate)} aggregate rows; dataset {next(iter(dataset_hashes))}")


if __name__ == "__main__":
    main()
