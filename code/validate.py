"""Week-3 validation: operator adjointness, gradient correctness, and agreement of
GD / NAG / L-BFGS with an independent conjugate-gradient solve."""
import json
import os
import time

import numpy as np

from metrics import rel_error
from optim import Monitor, gradient_descent, lbfgs, nesterov, solve_reference
from setup_problem import RESULTS, load_dataset, make_problem

rng = np.random.default_rng(1)
acq, grid, A, y, cfg = load_dataset("jhu_cyst")
out = {}

prob = make_problem(acq, grid, A, y, keep_frac=0.5, lam_rel=1e-2)
x = rng.standard_normal(grid.n) + 1j * rng.standard_normal(grid.n)
r = rng.standard_normal(prob.A.shape[0]) + 1j * rng.standard_normal(prob.A.shape[0])
lhs, rhs = np.vdot(r, prob.fwd(x)), np.vdot(prob.adj(r), x)
out["adjoint_rel_mismatch"] = float(abs(lhs - rhs) / abs(lhs))

for reg in ["identity", "smooth"]:
    prob = make_problem(acq, grid, A, y, keep_frac=0.5, lam_rel=1e-2, reg=reg)
    x0 = 1e-3 * (rng.standard_normal(grid.n) + 1j * rng.standard_normal(grid.n))
    f0, g0 = prob.f_and_grad(x0)
    errs = []
    for d in [rng.standard_normal(grid.n) + 0j, 1j * rng.standard_normal(grid.n)]:
        h = 1e-4
        fd = (prob.f(x0 + h * d) - prob.f(x0 - h * d)) / (2 * h)
        errs.append(abs(fd - np.vdot(g0, d).real) / abs(fd))
    out[f"gradcheck_{reg}"] = [float(e) for e in errs]

prob = make_problem(acq, grid, A, y, keep_frac=0.5, lam_rel=1e-2)
t = time.time()
x_star, f_star, info = solve_reference(prob, tol=1e-12, maxiter=3000)
out["cg_time_s"] = time.time() - t
out["cg_info"] = int(info)
out["L_data"], out["lam"] = prob.L_data, prob.lam
for name, fn, it in [("GD", gradient_descent, 3000), ("NAG", nesterov, 1500), ("L-BFGS", lbfgs, 400)]:
    mon = Monitor(prob, x_star, f_star, every=50)
    xk = fn(prob, it, mon)
    out[f"{name}_iters"] = it
    out[f"{name}_relerr_to_xstar"] = float(np.linalg.norm(xk - x_star) / np.linalg.norm(x_star))
    out[f"{name}_rel_subopt"] = float((prob.f(xk) - f_star) / abs(f_star))

print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(RESULTS, "validation.json"), "w"), indent=1)
