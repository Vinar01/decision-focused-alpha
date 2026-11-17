"""DPP-compliant, strictly convex, dollar-neutral risk/turnover optimization."""
from __future__ import annotations
import cvxpy as cp
import numpy as np
import torch
from cvxpylayers.torch import CvxpyLayer

class NeutralOptimizer:
    def __init__(self, n: int, cfg: dict, sectors: np.ndarray | None = None):
        self.n, self.cfg, self.sectors = n, cfg, sectors
        w = cp.Variable(n)
        mu, a, prev, caps, beta = cp.Parameter(n), cp.Parameter((n,n)), cp.Parameter(n), cp.Parameter(n, nonneg=True), cp.Parameter(n)
        scale = cfg.get("return_scale", .02)
        risk = cfg.get("risk_aversion", 5.)
        tc = cfg.get("turnover_penalty", .001)
        objective = cp.Minimize((-mu@w + risk*cp.sum_squares(a@w) + tc*cp.norm1(w-prev))/scale + 1e-6*cp.sum_squares(w))
        self.vol_limit = cfg.get("annual_vol_limit", .12)*np.sqrt(cfg.get("rebalance_sessions",5)/252)
        constraints = [cp.sum(w)==0, cp.norm1(w)<=cfg.get("gross_limit",1.), cp.abs(w)<=caps, cp.norm(a@w)<=self.vol_limit]
        if cfg.get("beta_limit") is not None:
            constraints += [cp.abs(beta@w)<=cfg["beta_limit"]]
        if sectors is not None and cfg.get("sector_limit") is not None:
            constraints += [cp.abs(sectors.T@w)<=cfg["sector_limit"]]
        self.problem = cp.Problem(objective, constraints)
        assert self.problem.is_dpp()
        self.params, self.w = [mu, a, prev, caps, beta], w
        active_ids={p.id for p in self.problem.parameters()}
        self.active=[i for i,p in enumerate(self.params) if p.id in active_ids]
        self.layer = CvxpyLayer(self.problem, parameters=[self.params[i] for i in self.active], variables=[w])

    def differentiable(self, mu: torch.Tensor, a: torch.Tensor, prev: torch.Tensor, caps: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        args=[mu,a,prev,caps,beta]
        solver_args=({"solve_method":"Clarabel","tol_gap_abs":1e-9,"tol_feas":1e-9,"tol_gap_rel":1e-9,"max_iter":300}
                     if self.cfg.get("differentiable_solver","Clarabel")=="Clarabel"
                     else {"eps":1e-7,"max_iters":20000})
        w, = self.layer(*[args[i] for i in self.active], solver_args=solver_args)
        return w

    def solve(self, mu: np.ndarray, a: np.ndarray, prev: np.ndarray, caps: np.ndarray, beta: np.ndarray, hard_k: int | None = None) -> np.ndarray:
        for p,v in zip(self.params, [mu,a,prev,caps,beta]): p.value = np.asarray(v, dtype=float)
        self.problem.solve(solver="CLARABEL", tol_gap_abs=1e-9, tol_feas=1e-9, tol_gap_rel=1e-9)
        if self.problem.status != "optimal" or self.w.value is None:
            raise RuntimeError(f"Optimizer failed: {self.problem.status}")
        w = np.asarray(self.w.value).copy()
        if hard_k is not None:
            if not 2 <= hard_k <= self.n: raise ValueError("hard_k must be between 2 and N")
            # Separate sign budgets, then reoptimize. At most k, possibly fewer, never exact-k claim.
            lo = np.flatnonzero(w>1e-9); sh = np.flatnonzero(w < -1e-9)
            long = lo[np.argsort(-w[lo], kind="stable")[:hard_k//2]]
            short = sh[np.argsort(w[sh], kind="stable")[:hard_k-hard_k//2]]
            restricted = np.zeros_like(caps)
            idx = np.r_[long,short]
            restricted[idx] = caps[idx]
            w = self.solve(mu,a,prev,restricted,beta)
            caps = restricted
        self.assert_feasible(w,a,caps,beta)
        return w

    def assert_feasible(self, w: np.ndarray, a: np.ndarray, caps: np.ndarray, beta: np.ndarray, tol: float = 2e-5) -> None:
        if not np.isfinite(w).all(): raise AssertionError("Nonfinite weights")
        assert abs(w.sum()) <= tol
        assert np.abs(w).sum() <= self.cfg.get("gross_limit",1.)+tol
        assert np.all(np.abs(w)<=caps+tol)
        assert np.linalg.norm(a@w)<=self.vol_limit+tol
        if self.cfg.get("beta_limit") is not None: assert abs(beta@w)<=self.cfg["beta_limit"]+tol
        if self.sectors is not None and self.cfg.get("sector_limit") is not None:
            assert np.max(np.abs(self.sectors.T@w))<=self.cfg["sector_limit"]+tol

def drift(w: np.ndarray, returns: np.ndarray, entry_cost: float = 0.) -> np.ndarray:
    held = np.abs(w)>1e-8
    if not np.isfinite(returns[held]).all(): raise ValueError("Cannot mark a held security")
    r = np.where(np.isfinite(returns), returns, 0.)
    nav = 1 + w@r-entry_cost
    if nav<=0: raise ValueError("Portfolio insolvent")
    return w*(1+r)/nav
