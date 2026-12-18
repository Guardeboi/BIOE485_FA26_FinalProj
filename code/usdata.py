"""Loading Open-H-RF (zea HDF5) plane-wave acquisitions and converting RF -> IQ.

Every file stores raw pre-beamformed channel data under
    tracks/track_0/data/raw_data   shape (n_frames, n_tx, n_ax, n_el, n_ch)
plus the full acquisition description under tracks/track_0/scan and /probe.
"""
from dataclasses import dataclass

import h5py
import hdf5plugin
import numpy as np
from scipy.signal import hilbert


@dataclass
class Acquisition:
    name: str
    rf: np.ndarray
    fs: float
    fc: float
    fdemod: float
    c: float
    elem_x: np.ndarray
    t0_delays: np.ndarray
    tx_apod: np.ndarray
    initial_times: np.ndarray
    angles: np.ndarray
    iq: np.ndarray = None
    fs_iq: float = None

    @property
    def n_el(self):
        return self.rf.shape[2]


def load_zea(path, frame=0):
    with h5py.File(path, "r") as h:
        tr = h["tracks/track_0"]
        sc = tr["scan"]
        raw = tr["data/raw_data"][frame]
        assert raw.shape[-1] == 1, "expected RF data (n_ch == 1)"
        acq = Acquisition(
            name=path.split("/")[-1].replace(".hdf5", ""),
            rf=np.ascontiguousarray(raw[..., 0], dtype=np.float32),
            fs=float(sc["sampling_frequency"][()]),
            fc=float(sc["center_frequency"][()]),
            fdemod=float(sc["demodulation_frequency"][()]),
            c=float(sc["sound_speed"][()]),
            elem_x=h["probe/probe_geometry"][:, 0].astype(np.float64),
            t0_delays=sc["t0_delays"][()].astype(np.float64),
            tx_apod=sc["tx_apodizations"][()].astype(np.float64),
            initial_times=sc["initial_times"][()].astype(np.float64),
            angles=sc["polar_angles"][()].astype(np.float64),
        )
    return acq


def select_transmits(acq, idx):
    """Keep only the transmits (plane-wave angles) listed in idx."""
    idx = np.atleast_1d(idx)
    acq.rf = acq.rf[idx]
    acq.t0_delays = acq.t0_delays[idx]
    acq.tx_apod = acq.tx_apod[idx]
    acq.initial_times = acq.initial_times[idx]
    acq.angles = acq.angles[idx]
    if acq.iq is not None:
        acq.iq = acq.iq[idx]
    return acq


def rf_to_iq(acq, decim=1):
    """Baseband (IQ) demodulation: analytic signal x exp(-j 2 pi f_d t).

    The Hilbert transform removes negative frequencies, so after the frequency
    shift the signal sits around 0 Hz and can be decimated without a separate
    low-pass filter as long as fs/decim stays above the pulse bandwidth.
    Time axis: t_k = initial_time + k / fs  (per transmit).
    """
    n_tx, n_ax, _ = acq.rf.shape
    rf = acq.rf - acq.rf.mean(axis=1, keepdims=True)
    analytic = hilbert(rf, axis=1)
    iq = np.empty_like(analytic, dtype=np.complex64)
    k = np.arange(n_ax)
    for m in range(n_tx):
        t = acq.initial_times[m] + k / acq.fs
        iq[m] = analytic[m] * np.exp(-2j * np.pi * acq.fdemod * t)[:, None]
    acq.iq = np.ascontiguousarray(iq[:, ::decim, :])
    acq.fs_iq = acq.fs / decim
    return acq
