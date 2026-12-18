"""Figures and summary tables for the slides / report.  Run after run_experiments.py."""
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import bmode
from setup_problem import DATASETS, FIGS, RESULTS

C = {"GD": "#257de0", "NAG": "#f47230", "NAG-restart": "#00b894", "L-BFGS": "#6a4ce2",
     "DAS": "#7a7a7a", "LS": "#6a4ce2"}
LS = {"GD": "-", "NAG": "-", "NAG-restart": "--", "L-BFGS": "-"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": "#b0b0b0", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "lines.linewidth": 2.0, "legend.frameon": False, "savefig.dpi": 220,
    "savefig.bbox": "tight", "text.color": INK,
})
METHODS = ["GD", "NAG", "NAG-restart", "L-BFGS"]


def load(stage):
    j = json.load(open(os.path.join(RESULTS, f"{stage}.json")))
    z = np.load(os.path.join(RESULTS, f"{stage}.npz")) if os.path.exists(os.path.join(RESULTS, f"{stage}.npz")) else None
    return j, z


def show_img(ax, x, shape, extent, title=None, cysts=(), sub=None):
    ax.imshow(bmode(x, shape), cmap="gray", vmin=0, vmax=1, extent=extent, aspect="equal")
    for c in cysts:
        ax.add_patch(plt.Circle((c[0] * 1e3, c[1] * 1e3), c[2] * 1e3, fill=False, color="#f2a600", lw=0.8, ls=":"))
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, pad=3)
    if sub:
        ax.text(0.03, 0.03, sub, transform=ax.transAxes, color="white", fontsize=8, va="bottom",
                bbox=dict(boxstyle="round,pad=0.25", fc="black", ec="none", alpha=0.55))


def end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", color=INK, fontsize=9,
                va="center", ha="left")
    ax.plot([x], [y], "o", ms=4, color=color)


def fig_background():
    """Raw channel data (with dropped channels) and full vs sparse DAS."""
    from setup_problem import load_dataset, make_problem
    from run_experiments import MAIN
    acq, grid, A, y, cfg = load_dataset("jhu_cyst", **MAIN)
    p_full = make_problem(acq, grid, A, y, 1.0, 1e-2)
    p_sp = make_problem(acq, grid, A, y, 0.25, 1e-2)
    iq = acq.iq[2]
    i0 = int(np.argmin(np.abs(acq.angles)))
    iq = acq.iq[i0]
    t = (acq.initial_times[i0] + np.arange(iq.shape[0]) / acq.fs_iq) * 1e6
    sel = (t > 18) & (t < 68)
    env = np.abs(iq[sel])
    db = 20 * np.log10(env / env.max() + 1e-9)
    mask = np.ones(acq.n_el, bool)
    mask[p_sp.kept] = False
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axs[0]
    ax.imshow(db, cmap="gray", vmin=-50, vmax=0, aspect="auto",
              extent=[0.5, acq.n_el + 0.5, t[sel][-1], t[sel][0]])
    for e in np.where(mask)[0]:
        ax.axvspan(e + 0.5, e + 1.5, color="#f47230", alpha=0.38, lw=0)
    ax.set_xlabel("receive element (channel)")
    ax.set_ylabel("time (µs)")
    ax.set_title("Channel data y (0° plane wave)\norange = channels removed (75 %)", fontsize=10)
    ax.grid(False)
    show_img(axs[1], p_full.das(), grid.shape, grid.extent_mm, "DAS, 128 channels", cfg["cysts"])
    show_img(axs[2], p_sp.das(), grid.shape, grid.extent_mm, "DAS, 32 random channels", cfg["cysts"])
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_background.png"))
    plt.close(fig)


def fig_images():
    j, z = load("sparsity")
    shape, ext, cysts = tuple(j["grid_shape"]), j["extent_mm"], j["cysts"]
    keeps = ["1.0", "0.5", "0.25"]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.9))
    for c, k in enumerate(keeps):
        e = j[k]
        md, ml = e["das_vs_full_das"], e["ls_vs_full_ls"]
        lab = f"{int(float(k) * 128)} ch ({int(float(k) * 100)} %)"
        show_img(axs[0, c], z[f"das_{k}"], shape, ext, lab, cysts,
                 f"CNR {md['cnr0']:.2f}" + ("" if k == "1.0" else f" · SSIM {md['ssim']:.2f}"))
        show_img(axs[1, c], z[f"ls_{k}"], shape, ext, None, cysts,
                 f"CNR {ml['cnr0']:.2f}" + ("" if k == "1.0" else f" · SSIM {ml['ssim']:.2f}"))
    axs[0, 0].set_ylabel("DAS  (A$^H$P$^T$y)", fontsize=10)
    axs[1, 0].set_ylabel("Regularized LS\n(λ = 0.01‖PA‖²)", fontsize=10)
    for a in axs[:, 0]:
        a.yaxis.label.set_visible(True)
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    fig.savefig(os.path.join(FIGS, "fig_images.png"))
    plt.close(fig)


def fig_quality():
    j, _ = load("sparsity")
    keeps = ["1.0", "0.75", "0.5", "0.25"]
    pct = [100, 75, 50, 25]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for key, lab, col in [("das_vs_full_das", "DAS", C["DAS"]), ("ls_vs_full_ls", "LS", C["LS"])]:
        ss = [j[k][key]["ssim"] for k in keeps]
        cn = [j[k][key]["cnr0"] for k in keeps]
        axs[0].plot(pct[1:], ss[1:], "-o", color=col, ms=5)
        axs[1].plot(pct, cn, "-o", color=col, ms=5)
        end_label(axs[0], pct[-1], ss[-1], lab, col)
        end_label(axs[1], pct[-1], cn[-1], lab, col)
    axs[0].set_title("SSIM vs. full-array image", fontsize=10)
    axs[1].set_title("CNR, anechoic cyst", fontsize=10)
    for a in axs:
        a.set_xlabel("receive channels kept (%)")
        a.set_xlim(105, 12)
        a.set_xticks(pct)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_quality.png"))
    plt.close(fig)


def fig_convergence(keep="0.25"):
    j, _ = load("sparsity")
    runs = j[keep]["runs"]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for m in METHODS:
        h = runs[m]["hist"]
        it, tt, re = np.array(h["iter"]), np.array(h["time"]), np.maximum(np.array(h["relerr"]), 1e-16)
        axs[0].semilogy(it, re, LS[m], color=C[m], lw=1.8)
        axs[1].semilogy(tt, re, LS[m], color=C[m], lw=1.8)
    for a in axs:
        a.axhline(1e-2, color=INK2, lw=0.8, ls=":")
        a.set_ylim(1e-9, 2)
        a.set_ylabel("‖x$_k$ − x*‖ / ‖x*‖")
    axs[0].set_xlabel("iteration (1 forward + 1 adjoint each)")
    axs[1].set_xlabel("compute time (s)")
    axs[0].set_xlim(0, 300)
    def lab(ax, m, k, txt, dy=0):
        h = runs[m]["hist"]
        y = max(h["relerr"][k], 1e-16)
        ax.annotate(txt, (h["iter"][k], y), xytext=(6, dy), textcoords="offset points", fontsize=8.5,
                    va="center", color=INK)
    lab(axs[0], "GD", 300, "GD", 0)
    lab(axs[0], "NAG", 300, "NAG", 7)
    lab(axs[0], "NAG-restart", 300, "NAG + restart", -2)
    k_l = int(np.argmin(np.abs(np.array(runs["L-BFGS"]["hist"]["relerr"]) - 1e-6)))
    lab(axs[0], "L-BFGS", k_l, "L-BFGS", 0)
    axs[0].text(115, 1.25e-2, "1 % error", fontsize=8, color=INK2, va="bottom")
    n_ch = int(round(float(keep) * 128))
    axs[0].set_title(f"{n_ch} of 128 channels, λ = 0.01‖PA‖²", fontsize=10)
    axs[1].set_title("same runs vs. wall-clock time", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_convergence.png"))
    plt.close(fig)


def fig_kappa():
    """Iterations to 1 % error vs measured condition number (identity regularizer)."""
    j, _ = load("reg")
    fig, ax = plt.subplots(figsize=(3.9, 3.0))
    keys = [k for k in j if k.startswith("identity_")]
    keys.sort(key=lambda k: j[k]["kappa"] if np.isfinite(j[k]["kappa"]) else 1 + 1 / j[k]["lam_rel"])
    for m in ["GD", "NAG", "L-BFGS"]:
        ks, its = [], []
        for k in keys:
            kap = j[k]["kappa"] if np.isfinite(j[k]["kappa"]) else 1 + 1 / j[k]["lam_rel"]
            n = j[k]["runs"][m]["iters_relerr_0.01"]
            ks.append(kap)
            its.append(n if n is not None else np.nan)
        ks, its = np.array(ks), np.array(its, float)
        ax.loglog(ks, its, "-o", color=C[m], ms=5)
        miss = np.isnan(its)
        if miss.any():
            dx = {"GD": 0.86, "NAG": 1.16}.get(m, 1.0)
            ax.loglog(ks[miss] * dx, np.full(miss.sum(), 300), "^", color=C[m], ms=7, mfc="white", mew=1.5)
        ok = ~miss
        if ok.any():
            end_label(ax, ks[ok][-1], its[ok][-1], m, C[m])
    k_ref = [k for k in keys if k == "identity_0.01"]
    if k_ref:
        e = j[k_ref[0]]
        kk = np.array([min(j[k]["kappa"] for k in keys), max(j[k]["kappa"] for k in keys)])
        for m, pw, txt, k_lab in [("GD", 1.0, "∝ κ", 330), ("NAG", 0.5, "∝ √κ", 2500), ("L-BFGS", 0.5, "∝ √κ", 2500)]:
            n0 = e["runs"][m]["iters_relerr_0.01"]
            if n0:
                yy = n0 * (kk / e["kappa"]) ** pw
                ax.loglog(kk, yy, ls=(0, (3, 3)), color=C[m], lw=0.9, alpha=0.7)
                y_lab = n0 * (k_lab / e["kappa"]) ** pw
                ax.annotate(txt, (k_lab, y_lab), xytext=(-4, 5), textcoords="offset points", fontsize=8,
                            color=INK2, ha="right", va="bottom")
    ax.axhline(300, color=INK2, lw=0.8, ls=":")
    ax.text(0.97, 0.04, "dotted: 300-iteration budget\n△: not reached within it", transform=ax.transAxes,
            fontsize=7.5, color=INK2, ha="right", va="bottom")
    ax.set_ylim(top=1500)
    ax.set_title("λ sets κ: iterations to 1 % error", fontsize=10)
    ax.set_xlabel("condition number κ of the Hessian")
    ax.set_ylabel("iterations to 1 % error")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_kappa.png"))
    plt.close(fig)


def fig_noise():
    j, z = load("noise")
    snrs = ["inf", "20.0", "10.0", "0.0"]
    xl = ["none", "20", "10", "0"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    das = [j[s]["das_vs_full_das"]["cnr0"] for s in snrs]
    axs[0].plot(range(4), das, "-o", color=C["DAS"], ms=5, label="DAS")
    for lr, col, ls, lab in [("0.1", "#00b894", "--", "LS, λ = 0.1‖PA‖²"), ("0.01", C["LS"], "-", "LS, λ = 0.01‖PA‖²")]:
        v = [j[s]["lam_sweep"][lr]["vs_full_das"]["cnr0"] for s in snrs]
        axs[0].plot(range(4), v, ls + "o", color=col, ms=5, label=lab)
    axs[0].legend(loc="lower left", fontsize=8, handlelength=2.2)
    axs[0].set_xticks(range(4), xl)
    axs[0].set_xlabel("added channel-noise SNR (dB)")
    axs[0].set_title("CNR of the anechoic cyst (64 channels)", fontsize=10)
    axs[0].set_ylim(0, None)
    for m in METHODS:
        v = np.array([j[s]["runs"][m]["iters_relerr_0.01"] or np.nan for s in snrs], float)
        axs[1].plot(range(4), v, LS[m] + "o", color=C[m], ms=5)
        miss = np.isnan(v)
        if miss.any():
            axs[1].plot(np.arange(4)[miss], np.full(miss.sum(), 300), "^", color=C[m], ms=7, mfc="white", mew=1.5)
        k = 3 if not miss[3] else int(np.where(~miss)[0][-1])
        lab = {"NAG-restart": "NAG + restart"}.get(m, m)
        if miss[3]:
            axs[1].annotate(f"{lab} (> 300)", (3, 300), xytext=(6, 0), textcoords="offset points",
                            fontsize=8.5, va="center", color=INK)
        else:
            end_label(axs[1], 3, v[3], lab, C[m])
    axs[1].set_xticks(range(4), xl)
    axs[1].set_xlabel("added channel-noise SNR (dB)")
    axs[1].set_title("iterations to 1 % error", fontsize=10)
    axs[1].set_ylim(0, 330)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_noise.png"))
    plt.close(fig)


def fig_lambda_path():
    """Regularization path: small lambda -> noisy pseudo-inverse, large lambda -> DAS."""
    j, z = load("reg")
    s, _ = load("sparsity")
    shape, ext, cysts = tuple(s["grid_shape"]), s["extent_mm"], s["cysts"]
    _, zs = load("sparsity")
    lams = ["0.0001", "0.001", "0.01", "0.1"]
    fig, axs = plt.subplots(1, 5, figsize=(9.6, 2.6))
    for i, l in enumerate(lams):
        e = j[f"identity_{l}"]
        show_img(axs[i], z[f"ls_identity_{l}"], shape, ext, f"λ = {float(l):g}·‖PA‖²", cysts,
                 f"CNR {e['ls_vs_full_das']['cnr0']:.2f}")
    show_img(axs[4], zs["das_0.5"], shape, ext, "DAS (λ → ∞)", cysts,
             f"CNR {s['0.5']['das_vs_full_das']['cnr0']:.2f}")
    fig.tight_layout(w_pad=0.3)
    fig.savefig(os.path.join(FIGS, "fig_lambda_path.png"))
    plt.close(fig)


def fig_sim():
    j, z = load("sim")
    s, _ = load("sparsity")
    shape, ext, cysts = tuple(s["grid_shape"]), s["extent_mm"], s["cysts"]
    fig, axs = plt.subplots(1, 4, figsize=(8.4, 2.9))
    show_img(axs[0], z["x_true"], shape, ext, "ground truth", cysts)
    e = j["30.0_0.25"]
    show_img(axs[1], z["das_30.0_1.0"], shape, ext, "DAS, 100 %", cysts,
             f"SSIM {j['30.0_1.0']['das']['ssim']:.2f}")
    show_img(axs[2], z["das_30.0_0.25"], shape, ext, "DAS, 25 %", cysts, f"SSIM {e['das']['ssim']:.2f}")
    best = max([k for k in e if k.startswith("ls_")], key=lambda k: e[k]["ssim"])
    show_img(axs[3], z[f"ls_30.0_0.25_{best[3:]}"], shape, ext, f"LS, 25 % (λ={best[3:]})", cysts,
             f"SSIM {e[best]['ssim']:.2f}")
    fig.tight_layout(w_pad=0.3)
    fig.savefig(os.path.join(FIGS, "fig_sim.png"))
    plt.close(fig)


def fig_points():
    j, z = load("points")
    shape, ext = tuple(j["grid_shape"]), j["extent_mm"]
    fig, axs = plt.subplots(1, 4, figsize=(8.4, 3.1))
    cases = [("DAS_random_1.0", "DAS, 100 %", "random_1.0", "DAS"),
             ("DAS_regular_0.25", "DAS, 25 % regular", "regular_0.25", "DAS"),
             ("DAS_random_0.25", "DAS, 25 % random", "random_0.25", "DAS"),
             ("LS 0.01_random_0.25", "LS, 25 % random", "random_0.25", "LS 0.01")]
    for a, (key, title, jk, mk) in zip(axs, cases):
        v = j[jk][mk]
        fw = np.mean([t[0] for t in v])
        psl = np.mean([t[1] for t in v])
        show_img(a, z[key], shape, ext, title, (), f"FWHM {fw:.2f} mm · PSL {psl:.0f} dB")
    fig.tight_layout(w_pad=0.3)
    fig.savefig(os.path.join(FIGS, "fig_points.png"))
    plt.close(fig)


def tables():
    """Print the numbers quoted in the slides / script."""
    out = {}
    s, _ = load("sparsity")
    print("=== sparsity (lambda_rel = 0.01, 5 plane waves)")
    for k in ["1.0", "0.75", "0.5", "0.25"]:
        e = s[k]
        print(f" keep {k}: rows {e['n_rows']}  pix {e['n_pix']}  kappa {e['kappa']:.1f}  "
              f"DAS ssim {e['das_vs_full_das']['ssim']:.3f} psnr {e['das_vs_full_das']['psnr']:.2f} cnr {e['das_vs_full_das']['cnr0']:.2f}/{e['das_vs_full_das']['cnr1']:.2f}  | "
              f"LS ssim {e['ls_vs_full_ls']['ssim']:.3f} psnr {e['ls_vs_full_ls']['psnr']:.2f} cnr {e['ls_vs_full_ls']['cnr0']:.2f}/{e['ls_vs_full_ls']['cnr1']:.2f}  | "
              f"LS vs fullDAS ssim {e['ls_vs_full_das']['ssim']:.3f} DAS vs fullLS ssim {e['das_vs_full_ls']['ssim']:.3f}")
        for m in METHODS:
            r = e["runs"][m]
            q = r["quality_vs_full_ref"]
            print(f"     {m:12s} it(1e-1) {r['iters_relerr_0.1']}  it(1e-2) {r['iters_relerr_0.01']}  it(1e-3) {r['iters_relerr_0.001']}  "
                  f"t(1e-2) {r['time_relerr_0.01']}  ms/it {r['per_iter_ms']:.1f}  relerr300 {r['hist']['relerr'][-1]:.1e}  "
                  f"ssim@10 {q['10']['ssim']:.3f} @50 {q['50']['ssim']:.3f} @300 {q['300']['ssim']:.3f}")
    for stage in ["reg", "noise", "pattern", "sim", "points"]:
        if not os.path.exists(os.path.join(RESULTS, f"{stage}.json")):
            continue
        j, _ = load(stage)
        print(f"=== {stage}")
        if stage == "reg":
            for k, e in j.items():
                its = {m: e["runs"][m]["iters_relerr_0.01"] for m in METHODS}
                print(f" {k:16s} kappa {e['kappa']:.1f} kappa_eff {e.get('kappa_eff', float('nan')):.1f} cg_its {e.get('cg_iters')} lmin {e['hess_lmin']:.3g} lmax {e['hess_lmax']:.3g} lam {e['lam']:.3g} it(1e-2) {its}  "
                      f"LS vs fullLS ssim {e['ls_vs_full_ls']['ssim']:.3f} | vs fullDAS ssim {e['ls_vs_full_das']['ssim']:.3f} cnr {e['ls_vs_full_das']['cnr0']:.2f}")
        elif stage == "noise":
            for k, e in j.items():
                its = {m: e["runs"][m]["iters_relerr_0.01"] for m in METHODS}
                lam = {l: round(v["vs_full_ls"]["ssim"], 3) for l, v in e["lam_sweep"].items()}
                lam_cnr = {l: round(v["vs_full_das"]["cnr0"], 2) for l, v in e["lam_sweep"].items()}
                print(f" SNR {k}: DAS ssim {e['das_vs_full_das']['ssim']:.3f} cnr {e['das_vs_full_das']['cnr0']:.2f}  LS(0.01) ssim {e['ls_vs_full_ls']['ssim']:.3f}  it {its}  lam-sweep ssim {lam} cnr {lam_cnr}")
        elif stage == "pattern":
            for k, e in j.items():
                print(f" {k}: DAS ssim {e['das_vs_full_das']['ssim']:.3f} cnr {e['das_vs_full_das']['cnr0']:.2f}  LS ssim {e['ls_vs_full_ls']['ssim']:.3f} cnr {e['ls_vs_full_ls']['cnr0']:.2f}")
        elif stage == "sim":
            for k, e in j.items():
                if isinstance(e, dict) and "das" in e:
                    print(f" {k}: " + "; ".join(f"{m}: psnr {v['psnr']:.2f} ssim {v['ssim']:.3f} relerr {v['relerr']:.3f} cnr {v['cnr0']:.2f}" for m, v in e.items()))
            print(" truth", j.get("truth_cnr"))
        elif stage == "points":
            for k, e in j.items():
                if isinstance(e, dict):
                    print(f" {k}: " + "; ".join(f"{m}: fwhm {np.mean([t[0] for t in v]):.3f} psl {np.mean([t[1] for t in v]):.1f}" for m, v in e.items()))
    return out


if __name__ == "__main__":
    os.makedirs(FIGS, exist_ok=True)
    which = sys.argv[1:] or ["background", "images", "quality", "convergence", "kappa", "noise",
                             "lambda_path", "sim", "points", "tables"]
    for w in which:
        fn = globals()["tables" if w == "tables" else f"fig_{w}"]
        try:
            fn()
            print("ok", w)
        except FileNotFoundError as e:
            print("skip", w, "(missing results)", e)
