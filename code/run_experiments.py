"""All experiments of the project.  Usage:  python run_experiments.py [stage ...]

Stages
  sparsity  : 100/75/50/25 % random receive channels   (GD, NAG, NAG+restart, L-BFGS, DAS)
  noise     : 50 % channels, added channel noise SNR = inf/20/10/0 dB
  reg       : 50 % channels, lambda sweep x {identity, smoothness} regularizer
  pattern   : 25 % channels, random vs regular (uniform) decimation
  sim       : known-truth numerical phantom simulated with the same geometry
  points    : point-target (resolution) phantom, DAS vs regularized LS
Results go to ../results/<stage>.json (+ .npz with images / iterates).
"""
import gc
import json
import os
import sys
import time

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

from metrics import all_metrics, bmode, cnr, psnr, ssim
from optim import Monitor, cg_lanczos, gradient_descent, lbfgs, nesterov, solve_reference
from setup_problem import RESULTS, add_noise, load_dataset, make_problem

N_ITER = 300
KEEP_ITERS = (1, 2, 5, 10, 20, 50, 100, 200, 300)
LAM_DEFAULT = 1e-2
MAIN = dict(tx=[0, 9, 10, 19, 20],
            x_lim=(-15e-3, 15e-3), z_lim=(15e-3, 50e-3))
METHODS = {
    "GD": lambda p, n, m: gradient_descent(p, n, m),
    "NAG": lambda p, n, m: nesterov(p, n, m),
    "NAG-restart": lambda p, n, m: nesterov(p, n, m, restart=True),
    "L-BFGS": lambda p, n, m: lbfgs(p, n, m, m=10),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def save(stage, payload, arrays=None):
    json.dump(to_jsonable(payload), open(os.path.join(RESULTS, f"{stage}.json"), "w"), indent=1)
    if arrays:
        np.savez_compressed(os.path.join(RESULTS, f"{stage}.npz"), **arrays)
    log(f"saved {stage}")


def iters_to(hist, key, tol):
    """First iteration (and compute time) at which hist[key] <= tol."""
    for k, t, v in zip(hist["iter"], hist["time"], hist[key]):
        if v <= tol:
            return k, t
    return None, None


def condition_number(prob):
    """kappa = lambda_max(H) / lambda_min(H) of the Hessian, via Lanczos (eigsh)."""
    n = prob.A.shape[1]
    H = LinearOperator((n, n), matvec=prob.hess_vec, dtype=prob.A.dtype)
    lmax = eigsh(H, k=1, which="LA", tol=1e-3, return_eigenvectors=False)[0]
    try:
        lmin = eigsh(H, k=1, which="SA", tol=1e-2, maxiter=1500, return_eigenvectors=False)[0]
    except ArpackNoConvergence:
        return float(lmax), float("nan"), float("nan")
    return float(lmax), float(lmin), float(lmax / lmin)


def run_all_methods(prob, x_star, f_star, ref_img, grid, cysts, methods=METHODS, n_iter=N_ITER):
    """Run every optimizer from x0 = 0 for n_iter iterations; return histories + metrics."""
    out, finals = {}, {}
    for name, fn in methods.items():
        mon = Monitor(prob, x_star, f_star, every=1, keep_iterates=KEEP_ITERS)
        x = fn(prob, n_iter, mon)
        h = mon.hist
        f0 = h["f"][0]
        h["subopt"] = [max((f - f_star) / (f0 - f_star), 1e-16) for f in h["f"]]
        per_iter_ms = 1e3 * h["time"][-1] / n_iter
        quality = {int(k): all_metrics(xk, ref_img, grid, cysts) for k, xk in mon.iterates.items()}
        res = {"hist": h, "per_iter_ms": per_iter_ms, "quality_vs_full_ref": quality,
               "matvecs_total": h["matvec"][-1]}
        for tol in (1e-1, 1e-2, 1e-3):
            k, t = iters_to(h, "relerr", tol)
            res[f"iters_relerr_{tol:g}"], res[f"time_relerr_{tol:g}"] = k, t
        out[name] = res
        finals[name] = x
        log(f"   {name:12s} relerr@{n_iter}={h['relerr'][-1]:.2e}  subopt={h['subopt'][-1]:.1e}  "
            f"it(1e-2)={res['iters_relerr_0.01']}  {per_iter_ms:.0f} ms/it")
    return out, finals


def full_reference(D, lam_rel, reg="identity"):
    """Full-array (100 % channel) reconstructions used as references."""
    acq, grid, A, y, cfg = D
    p = make_problem(acq, grid, A, y, 1.0, lam_rel, reg=reg)
    x_ls, _, _ = solve_reference(p, tol=1e-10, maxiter=5000)
    x_das = p.das()
    del p
    gc.collect()
    return x_ls, x_das


def stage_sparsity():
    D = load_dataset("jhu_cyst", **MAIN)
    acq, grid, A, y, cfg = D
    log(f"grid {grid.shape} = {grid.n} px, A {A.shape} nnz {A.nnz/1e6:.1f}M")
    ref_ls, ref_das = full_reference(D, LAM_DEFAULT)
    payload, arrays = {"grid_shape": grid.shape, "extent_mm": grid.extent_mm, "cysts": cfg["cysts"]}, {}
    arrays["ref_ls"], arrays["ref_das"] = ref_ls, ref_das
    for keep in (1.0, 0.75, 0.5, 0.25):
        log(f"keep {keep}")
        p = make_problem(acq, grid, A, y, keep, LAM_DEFAULT)
        t = time.time()
        x_star, f_star, info = solve_reference(p, tol=1e-10, maxiter=5000)
        t_cg = time.time() - t
        x_das = p.das()
        lmax, lmin, kappa = condition_number(p)
        log(f"   CG {t_cg:.1f}s info={info}  kappa={kappa:.1f}  (bound {1 + 1 / LAM_DEFAULT:.0f})")
        runs, finals = run_all_methods(p, x_star, f_star, ref_ls, grid, cfg["cysts"])
        payload[str(keep)] = {
            "n_rows": p.A.shape[0], "n_pix": grid.n, "n_kept": int(len(p.kept)),
            "L_data": p.L_data, "lam": p.lam, "lipschitz": p.lipschitz,
            "hess_lmax": lmax, "hess_lmin": lmin, "kappa": kappa,
            "cg_time": t_cg,
            "das_vs_full_das": all_metrics(x_das, ref_das, grid, cfg["cysts"]),
            "ls_vs_full_ls": all_metrics(x_star, ref_ls, grid, cfg["cysts"]),
            "das_vs_full_ls": all_metrics(x_das, ref_ls, grid, cfg["cysts"]),
            "ls_vs_full_das": all_metrics(x_star, ref_das, grid, cfg["cysts"]),
            "runs": runs,
        }
        arrays[f"das_{keep}"], arrays[f"ls_{keep}"] = x_das, x_star
        for name, x in finals.items():
            arrays[f"{name}_{keep}"] = x
        arrays[f"kept_{keep}"] = p.kept
        save("sparsity", payload, arrays)
        del p
        gc.collect()


def stage_noise():
    D = load_dataset("jhu_cyst", **MAIN)
    acq, grid, A, y, cfg = D
    ref_ls, ref_das = full_reference(D, LAM_DEFAULT)
    rng = np.random.default_rng(7)
    payload, arrays = {}, {}
    for snr in (np.inf, 20.0, 10.0, 0.0):
        log(f"SNR {snr}")
        y_n = add_noise(y, snr, rng)
        p = make_problem(acq, grid, A, y_n, 0.5, LAM_DEFAULT)
        x_star, f_star, _ = solve_reference(p, tol=1e-10, maxiter=5000)
        x_das = p.das()
        runs, _ = run_all_methods(p, x_star, f_star, ref_ls, grid, cfg["cysts"])
        lam_q = {}
        for lr in (1e-3, 1e-2, 1e-1, 1.0):
            q = make_problem(acq, grid, A, y_n, 0.5, lr)
            xs, _, _ = solve_reference(q, tol=1e-8, maxiter=5000)
            lam_q[str(lr)] = {"vs_full_ls": all_metrics(xs, ref_ls, grid, cfg["cysts"]),
                              "vs_full_das": all_metrics(xs, ref_das, grid, cfg["cysts"])}
            arrays[f"ls_snr{snr}_lam{lr}"] = xs
            del q
        payload[str(snr)] = {
            "runs": runs, "lam_sweep": lam_q,
            "das_vs_full_das": all_metrics(x_das, ref_das, grid, cfg["cysts"]),
            "das_vs_full_ls": all_metrics(x_das, ref_ls, grid, cfg["cysts"]),
            "ls_vs_full_ls": all_metrics(x_star, ref_ls, grid, cfg["cysts"]),
        }
        arrays[f"das_snr{snr}"], arrays[f"ls_snr{snr}"] = x_das, x_star
        save("noise", payload, arrays)
        del p
        gc.collect()


def stage_reg():
    D = load_dataset("jhu_cyst", **MAIN)
    acq, grid, A, y, cfg = D
    payload, arrays = {}, {}
    ref_das = full_reference(D, LAM_DEFAULT)[1]
    for reg in ("identity", "smooth"):
        for lr in (1e-4, 1e-3, 1e-2, 1e-1):
            log(f"{reg} lam_rel {lr}")
            ref_ls, _ = full_reference(D, lr, reg)
            p = make_problem(acq, grid, A, y, 0.5, lr, reg=reg)
            x_star, f_star, info, (tmin, tmax), n_cg = cg_lanczos(p, tol=1e-10, maxiter=8000)
            n = p.A.shape[1]
            lmax = float(eigsh(LinearOperator((n, n), matvec=p.hess_vec, dtype=p.A.dtype),
                               k=1, which="LA", tol=1e-3, return_eigenvectors=False)[0])
            kappa_eff = tmax / tmin
            kappa = lmax / p.lam if reg == "identity" else float("nan")
            lmin = p.lam if reg == "identity" else float("nan")
            log(f"   CG its={n_cg} info={info}  kappa_eff(Krylov)={kappa_eff:.1f}  kappa(full)={kappa:.1f}")
            runs, _ = run_all_methods(p, x_star, f_star, ref_ls, grid, cfg["cysts"])
            payload[f"{reg}_{lr}"] = {
                "reg": reg, "lam_rel": lr, "lam": p.lam, "lipschitz": p.lipschitz,
                "hess_lmax": lmax, "hess_lmin": lmin, "kappa": kappa, "kappa_eff": kappa_eff,
                "ritz_min": tmin, "ritz_max": tmax, "cg_iters": n_cg, "cg_info": int(info),
                "runs": runs,
                "ls_vs_full_ls": all_metrics(x_star, ref_ls, grid, cfg["cysts"]),
                "ls_vs_full_das": all_metrics(x_star, ref_das, grid, cfg["cysts"]),
            }
            arrays[f"ls_{reg}_{lr}"] = x_star
            save("reg", payload, arrays)
            del p
            gc.collect()


def stage_pattern():
    D = load_dataset("jhu_cyst", **MAIN)
    acq, grid, A, y, cfg = D
    ref_ls, ref_das = full_reference(D, LAM_DEFAULT)
    payload, arrays = {}, {}
    for kind in ("random", "regular"):
        for seed in ((0, 1, 2) if kind == "random" else (0,)):
            p = make_problem(acq, grid, A, y, 0.25, LAM_DEFAULT, pattern=kind, seed=seed)
            x_star, _, _ = solve_reference(p, tol=1e-10, maxiter=5000)
            x_das = p.das()
            payload[f"{kind}_{seed}"] = {
                "kept": p.kept.tolist(),
                "das_vs_full_das": all_metrics(x_das, ref_das, grid, cfg["cysts"]),
                "ls_vs_full_ls": all_metrics(x_star, ref_ls, grid, cfg["cysts"]),
            }
            arrays[f"das_{kind}_{seed}"], arrays[f"ls_{kind}_{seed}"] = x_das, x_star
            log(f"{kind} seed {seed}: DAS {payload[f'{kind}_{seed}']['das_vs_full_das']}")
            log(f"               LS  {payload[f'{kind}_{seed}']['ls_vs_full_ls']}")
            del p
            gc.collect()
    save("pattern", payload, arrays)


def phantom(grid, cysts, rng):
    """Known-truth baseband reflectivity: smoothed complex speckle x echogenicity map."""
    from scipy.ndimage import gaussian_filter
    sp = rng.standard_normal(grid.shape) + 1j * rng.standard_normal(grid.shape)
    sp = gaussian_filter(sp.real, 1.0) + 1j * gaussian_filter(sp.imag, 1.0)
    Z, X = np.meshgrid(grid.z, grid.x, indexing="ij")
    echo = np.ones(grid.shape)
    for (cx, cz, r), level in zip(cysts, (0.0, 10 ** (-10 / 20))):
        echo[np.hypot(X - cx, Z - cz) <= r] = level
    echo[np.hypot(X - 0.0, Z - 25e-3) <= 3e-3] = 10 ** (10 / 20)
    x = sp * echo
    for px, pz in [(-8e-3, 20e-3), (0.0, 32e-3), (8e-3, 20e-3)]:
        i, j = np.argmin(np.abs(grid.z - pz)), np.argmin(np.abs(grid.x - px))
        x[i, j] += 25 * np.abs(sp).mean()
    return x.ravel()


def stage_sim():
    D = load_dataset("jhu_cyst", **MAIN)
    acq, grid, A, y_real, cfg = D
    rng = np.random.default_rng(3)
    x_true = phantom(grid, cfg["cysts"], rng)
    rows = np.where(acq.row_gate)[0]
    y = np.zeros_like(y_real)
    y[rows] = A[rows] @ x_true
    y /= np.abs(y[rows]).max()
    payload, arrays = {"note": "data simulated with the same forward model (inverse crime: best case)"}, {"x_true": x_true}
    for snr in (30.0, 10.0):
        y_n = add_noise(y, snr, np.random.default_rng(11))
        y_n[~acq.row_gate] = 0
        for keep in (1.0, 0.5, 0.25):
            p = make_problem(acq, grid, A, y_n, keep, LAM_DEFAULT)
            x_das = p.das()
            ent = {"das": all_metrics(x_das, x_true, grid, cfg["cysts"])}
            arrays[f"das_{snr}_{keep}"] = x_das
            for lr in (1e-3, 1e-2, 1e-1):
                q = make_problem(acq, grid, A, y_n, keep, lr)
                xs, _, _ = solve_reference(q, tol=1e-8, maxiter=5000)
                ent[f"ls_{lr}"] = all_metrics(xs, x_true, grid, cfg["cysts"])
                arrays[f"ls_{snr}_{keep}_{lr}"] = xs
                del q
            payload[f"{snr}_{keep}"] = ent
            log(f"sim snr {snr} keep {keep}: " + "; ".join(
                f"{k}: psnr {v['psnr']:.1f} ssim {v['ssim']:.2f} cnr {v['cnr0']:.2f}" for k, v in ent.items()))
            del p
            gc.collect()
    x_true_m = {"truth": all_metrics(x_true, x_true, grid, cfg["cysts"])}
    payload["truth_cnr"] = {k: v for k, v in x_true_m["truth"].items() if "cnr" in k or "contrast" in k}
    save("sim", payload, arrays)


def fwhm_lateral(img_env, grid, x0, z0, win=2.5e-3):
    """Lateral -6 dB width (mm) of the brightest point near (x0, z0)."""
    Z, X = np.meshgrid(grid.z, grid.x, indexing="ij")
    m = (np.abs(X - x0) < win) & (np.abs(Z - z0) < win)
    env = np.where(m, img_env, 0)
    i, j = np.unravel_index(np.argmax(env), env.shape)
    prof = img_env[i, :] / img_env[i, j]
    left, right = j, j
    while left > 0 and prof[left] > 0.5:
        left -= 1
    while right < len(prof) - 1 and prof[right] > 0.5:
        right += 1
    xl = np.interp(0.5, [prof[left], prof[left + 1]], [grid.x[left], grid.x[left + 1]])
    xr = np.interp(0.5, [prof[right], prof[right - 1]], [grid.x[right], grid.x[right - 1]])
    w = xr - xl
    side = np.abs(grid.x - grid.x[j]) > 1.5 * w
    side &= np.abs(grid.x - grid.x[j]) < 6e-3
    psl = 20 * np.log10(prof[side].max()) if side.any() else np.nan
    return float((xr - xl) * 1e3), float(psl), (float(grid.x[j]), float(grid.z[i]))


def stage_points():
    D = load_dataset("oslo_points", tx=[0, 4, 7, 10, 14], x_lim=(-12e-3, 12e-3), z_lim=(8e-3, 40e-3))
    acq, grid, A, y, cfg = D
    log(f"points grid {grid.shape}, A nnz {A.nnz/1e6:.1f}M")
    targets = [(-6.8e-3, 17.9e-3), (0.9e-3, 24.1e-3), (-6.8e-3, 26.8e-3), (2.4e-3, 35.7e-3)]
    payload, arrays = {"grid_shape": grid.shape, "extent_mm": grid.extent_mm}, {}
    for keep in (1.0, 0.5, 0.25):
        for kind in ("random", "regular"):
            if keep == 1.0 and kind == "regular":
                continue
            p = make_problem(acq, grid, A, y, keep, LAM_DEFAULT, pattern=kind)
            recs = {"DAS": p.das()}
            for lr in (1e-3, 1e-2):
                q = make_problem(acq, grid, A, y, keep, lr, pattern=kind)
                recs[f"LS {lr:g}"] = solve_reference(q, tol=1e-8, maxiter=5000)[0]
                del q
            ent = {}
            for name, x in recs.items():
                env = np.abs(x).reshape(grid.shape)
                ent[name] = [fwhm_lateral(env, grid, tx, tz) for tx, tz in targets]
                arrays[f"{name}_{kind}_{keep}"] = x
            payload[f"{kind}_{keep}"] = ent
            log(f"points {kind} {keep}: " + "; ".join(
                f"{k}: fwhm {np.mean([e[0] for e in v]):.3f}mm psl {np.mean([e[1] for e in v]):.1f}dB" for k, v in ent.items()))
            del p
            gc.collect()
    save("points", payload, arrays)


if __name__ == "__main__":
    stages = sys.argv[1:] or ["sparsity", "noise", "reg", "pattern", "sim", "points"]
    for s in stages:
        log(f"===== stage {s}")
        t = time.time()
        globals()[f"stage_{s}"]()
        log(f"===== stage {s} done in {time.time() - t:.0f}s")
