"""Reproducible synthetic solver/gradient comparison; no market performance claims."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from dfalpha.optimization import NeutralOptimizer
from dfalpha.utils import ROOT,save_json,environment

cfg=json.loads((ROOT/"configs/study.json").read_text())
rng=np.random.default_rng(221);n=36
o=NeutralOptimizer(n,cfg)
a=np.eye(n)*.03;mu=rng.normal(0,.003,n);prev=np.zeros(n);cap=np.ones(n)*.05;beta=rng.normal(1,.2,n)
g=torch.tensor(rng.normal(size=n),dtype=torch.double)
args=[torch.tensor(v,dtype=torch.double,requires_grad=(i==0)) for i,v in enumerate([mu,a,prev,cap,beta])]
records=[]
for name,solver in [("SCS",{"eps":1e-7,"max_iters":20000}),("Clarabel",{"solve_method":"Clarabel","tol_gap_abs":1e-9,"tol_feas":1e-9,"tol_gap_rel":1e-9,"max_iter":300})]:
    t=time.perf_counter();w,=o.layer(*args,solver_args=solver);(w@g).backward();elapsed=time.perf_counter()-t
    o.assert_feasible(w.detach().numpy(),a,cap,beta)
    records.append({"solver":name,"seconds":elapsed,"weights":w.detach().numpy().tolist(),"gradient":args[0].grad.numpy().tolist(),
                    "max_error_vs_direct":float(np.max(np.abs(w.detach().numpy()-o.solve(mu,a,prev,cap,beta)))),
                    "finite_gradient":bool(torch.isfinite(args[0].grad).all())})
    args[0].grad.zero_()
save_json(ROOT/"artifacts/solver_comparison.json",{"data":"synthetic independent diagonal covariance; seed 221", "environment":environment(),"results":records})
print([(r["solver"],r["seconds"],r["max_error_vs_direct"]) for r in records])
