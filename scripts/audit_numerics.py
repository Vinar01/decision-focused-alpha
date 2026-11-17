"""Save exact synthetic optimizer and finite-difference evidence."""
import json
import numpy as np
import torch
from dfalpha.optimization import NeutralOptimizer
from dfalpha.utils import ROOT,save_json,environment

cfg=json.loads((ROOT/"configs/study.json").read_text())
cfg.update(risk_aversion=1.,turnover_penalty=0.,beta_limit=None,annual_vol_limit=10.,gross_limit=10.)
o=NeutralOptimizer(4,cfg)
mu=torch.tensor([.1,.2,-.1,-.2],dtype=torch.double,requires_grad=True)
a=torch.eye(4,dtype=torch.double);p=torch.zeros(4,dtype=torch.double);caps=torch.ones(4,dtype=torch.double)
g=torch.tensor([1.,2.,3.,4.],dtype=torch.double)
w=o.differentiable(mu,a,p,caps,p);(w@g).backward()
eps=1e-4;fd=[]
for j in range(4):
    d=np.zeros(4);d[j]=eps
    fd.append(((o.solve(mu.detach().numpy()+d,a.numpy(),p.numpy(),caps.numpy(),p.numpy())-o.solve(mu.detach().numpy()-d,a.numpy(),p.numpy(),caps.numpy(),p.numpy()))@g.numpy())/(2*eps))
evidence=dict(data="SYNTHETIC ENGINEERING ONLY",config=cfg,mu=mu.detach().tolist(),weights=w.detach().tolist(),
    analytic_weights=(mu.detach().numpy()/(2+2e-6*cfg["return_scale"])).tolist(),gradient=mu.grad.tolist(),finite_difference=fd,
    finite_difference_epsilon=eps,max_gradient_error=float(np.max(np.abs(mu.grad.numpy()-fd))),
    net_exposure=float(w.detach().sum()),gross_exposure=float(w.detach().abs().sum()),environment=environment())
save_json(ROOT/"artifacts/numerical_audit.json",evidence)
print(evidence["max_gradient_error"])
