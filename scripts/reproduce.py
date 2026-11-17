"""Execute unmodified upstream; every outcome is saved, including failed commands."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfalpha.utils import ROOT, environment, sha256, save_json

UPSTREAM_COMMIT = "8bc1e802b834bf82fe144e98cdd9e2227607c3e7"

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--attempt", default="initial")
    args = p.parse_args()
    upstream = ROOT / "third_party/Diffble-card-SR"
    actual_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
    if actual_commit != UPSTREAM_COMMIT:
        raise RuntimeError(f"Expected pinned upstream {UPSTREAM_COMMIT}, found {actual_commit}")
    out = ROOT / "artifacts/reproduction"
    out.mkdir(parents=True, exist_ok=True)
    cmds = []
    if args.download:
        cmds.append(("download", ["src/data_generator.py", "--data", "euro50", "--start", "2016-01-01", "--end", "2025-12-31"]))
    else:
        for mode in ["historic", "pfl", "dfl"]:
            cmds.append((f"{mode}_e{args.epochs}_s{args.seed}_{args.attempt}", ["src/main.py", "--mode", mode,
               "--dataset", "euro50", "--cuda", "-1", "--selector", "oscar", "--k_list", "10",
               "--seed", str(args.seed), "--epochs", str(args.epochs), "--splits", "test",
               "--save_dir", str(out / f"e{args.epochs}_s{args.seed}_{args.attempt}"), "--print_every", "100"]))
    for name, cmd in cmds:
        meta_path = out / (name + ".json")
        if meta_path.exists():
            raise FileExistsError(f"Keep prior attempt; use a distinct configuration: {meta_path}")
        t0 = time.perf_counter()
        meta = {"name": name, "status": "running", "command": [sys.executable, *cmd], "cwd": str(upstream),
                "upstream_commit": actual_commit, "environment": environment()}
        data = upstream / "data/daily/euro50_160101_251231.csv"
        if data.exists(): meta["dataset_sha256"] = sha256(data)
        save_json(meta_path, meta)
        with (out / (name + ".log")).open("w") as log:
            run = subprocess.run([sys.executable, "-u", *cmd], cwd=upstream, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})
        meta.update(status="completed" if run.returncode == 0 else "failed", exit_code=run.returncode, seconds=time.perf_counter()-t0)
        if data.exists(): meta["dataset_sha256"] = sha256(data)
        save_json(meta_path, meta)
        print(name, meta["status"], round(meta["seconds"], 1), flush=True)

if __name__ == "__main__": main()
