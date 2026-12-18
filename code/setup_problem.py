"""Shared dataset / grid / operator configuration for all experiments."""
import os

import numpy as np

from forward import Grid, build_A, data_vector, element_rows, sampling_pattern, SparseArrayProblem
from usdata import load_zea, rf_to_iq, select_transmits

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figures")

DATASETS = {
    "jhu_cyst": dict(file="JHU_Alpinion_L3-8_CPWC_hypoechoic.hdf5", tx=[0], decim=2,
                     x_lim=(-19e-3, 19e-3), z_lim=(5e-3, 50e-3),
                     cysts=[(-6.7e-3, 40.8e-3, 3.4e-3), (6.0e-3, 40.9e-3, 3.4e-3)]),
    "oslo_points": dict(file="L7_CPWC_193328.hdf5", tx=[7], decim=1,
                        x_lim=(-20e-3, 20e-3), z_lim=(5e-3, 45e-3), cysts=[]),
}


def load_dataset(key, f_number=1.0, apod="rect", gate=True, dtype=np.complex128, **override):
    cfg = dict(DATASETS[key], **override)
    acq = load_zea(os.path.join(DATA, cfg["file"]))
    rf_to_iq(acq, decim=cfg["decim"])
    select_transmits(acq, cfg["tx"])
    lam_wave = acq.c / acq.fc
    grid = Grid(cfg["x_lim"], cfg["z_lim"], lam_wave / 2, lam_wave / 2)
    A, row_gate = build_A(acq, grid, f_number=f_number, apod=apod, dtype=dtype)
    if not gate:
        row_gate[:] = True
    y = data_vector(acq).astype(dtype)
    y /= np.abs(y[row_gate]).max()
    acq.row_gate = row_gate
    return acq, grid, A, y, cfg


def add_noise(y_full, snr_db, rng):
    """Complex white Gaussian noise at a given channel-data SNR (relative to mean signal power)."""
    if snr_db is None or np.isinf(snr_db):
        return y_full
    p_sig = np.mean(np.abs(y_full[y_full != 0]) ** 2)
    sigma = np.sqrt(p_sig / 10 ** (snr_db / 10) / 2)
    n = sigma * (rng.standard_normal(y_full.shape) + 1j * rng.standard_normal(y_full.shape))
    return y_full + n.astype(y_full.dtype)


def make_problem(acq, grid, A, y_full, keep_frac, lam_rel, reg="identity", pattern="random", seed=0):
    kept = sampling_pattern(acq.n_el, keep_frac, pattern, seed)
    rows = element_rows(acq, kept)
    rows = rows[acq.row_gate[rows]]
    prob = SparseArrayProblem(A, y_full, rows, grid, lam_rel=lam_rel, reg=reg)
    prob.kept = kept
    return prob
