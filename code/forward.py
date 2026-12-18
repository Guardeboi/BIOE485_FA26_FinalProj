"""Linear ultrasound forward model  y = P A x  and the regularizers.

x : complex image on an (n_z, n_x) pixel grid (baseband / IQ reflectivity)
A : maps the image to IQ channel data (n_tx, n_t, n_el).  For pixel p,
    transmit m and receive element e the round-trip time of flight is

        tau(p,m,e) = t_tx(p,m) + |r_p - r_e| / c

    and pixel p contributes x_p * exp(-j 2 pi f_d tau) at fractional time
    sample (tau - t_init[m]) * fs, spread over the two nearest samples
    (linear interpolation).  An F-number acceptance mask models element
    directivity.  A is stored as a sparse matrix (2 non-zeros per
    pixel/element/transmit that is in view).
P : keeps only the receive channels (elements) of a sparse array.

Delay-and-sum (DAS) beamforming is exactly the adjoint:  x_DAS = A^H P^T y.
"""
import numpy as np
import scipy.sparse as sp


class Grid:
    def __init__(self, x_lim, z_lim, dx, dz):
        self.x = np.arange(x_lim[0], x_lim[1] + 1e-12, dx)
        self.z = np.arange(z_lim[0], z_lim[1] + 1e-12, dz)
        self.shape = (len(self.z), len(self.x))
        self.n = self.shape[0] * self.shape[1]
        Z, X = np.meshgrid(self.z, self.x, indexing="ij")
        self.X, self.Z = X.ravel(), Z.ravel()

    @property
    def extent_mm(self):
        return [self.x[0] * 1e3, self.x[-1] * 1e3, self.z[-1] * 1e3, self.z[0] * 1e3]


def transmit_times(acq, grid, m):
    """First-arrival transmit time from t=0 to every pixel (zea convention):
    min over firing elements of (t0_delay_e + |r_p - r_e| / c)."""
    active = np.where(acq.tx_apod[m] != 0)[0]
    t = np.full(grid.n, np.inf)
    for e in active:
        d = np.sqrt((grid.X - acq.elem_x[e]) ** 2 + grid.Z ** 2)
        t = np.minimum(t, acq.t0_delays[m, e] + d / acq.c)
    return t


def build_A(acq, grid, f_number=1.0, t_peak=0.0, apod="rect", dtype=np.complex64):
    """Sparse matrix A of shape (n_el * n_tx * n_t, n_pix), plus a time gate.

    Rows are ordered (element, transmit, time sample) so that the sampling
    operator P (dropping elements) is a selection of contiguous row blocks.

    The returned boolean `gate` marks the rows (time samples) that the image
    grid can explain: from the earliest echo of any grid pixel to the earliest
    echo of the deepest grid row.  Later samples are dominated by echoes from
    tissue below the grid, earlier ones by tissue above it; leaving them in
    would force the reconstruction to explain signal it cannot model.
    """
    n_tx, n_t, n_el = acq.iq.shape
    rows, cols, vals = [], [], []
    gate = np.zeros(n_el * n_tx * n_t, dtype=bool)
    pix = np.arange(grid.n)
    bottom = grid.Z >= grid.z[-1] - 1e-9
    for m in range(n_tx):
        t_tx = transmit_times(acq, grid, m) + t_peak
        for e in range(n_el):
            dxe = grid.X - acq.elem_x[e]
            u = np.abs(dxe) / (grid.Z / (2.0 * f_number))
            ok = u <= 1.0
            w = np.ones_like(u) if apod == "rect" else np.cos(0.5 * np.pi * np.minimum(u, 1)) ** 2
            tau = t_tx + np.sqrt(dxe ** 2 + grid.Z ** 2) / acq.c
            s = (tau - acq.initial_times[m]) * acq.fs_iq
            k0 = np.floor(s).astype(np.int64)
            ok &= (k0 >= 0) & (k0 + 1 < n_t)
            base = (e * n_tx + m) * n_t
            if ok.any():
                lo = int(np.floor(s[ok].min()))
                hi = int(np.ceil(s[ok & bottom].min())) if (ok & bottom).any() else int(np.ceil(s[ok].max()))
                gate[base + max(lo, 0): base + min(hi + 2, n_t)] = True
            p, k0, frac, tau, w = pix[ok], k0[ok], (s - np.floor(s))[ok], tau[ok], w[ok]
            ph = w * np.exp(-2j * np.pi * acq.fdemod * (tau - 2.0 * grid.Z[p] / acq.c))
            rows += [base + k0, base + k0 + 1]
            cols += [p, p]
            vals += [(1.0 - frac) * ph, frac * ph]
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals).astype(dtype)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n_el * n_tx * n_t, grid.n))
    return A, gate


def data_vector(acq):
    """IQ data (n_tx, n_t, n_el) -> vector ordered (element, transmit, time)."""
    return np.ascontiguousarray(acq.iq.transpose(2, 0, 1)).ravel()


def element_rows(acq, kept_elements):
    n_tx, n_t, _ = acq.iq.shape
    blk = n_tx * n_t
    return np.concatenate([np.arange(e * blk, (e + 1) * blk) for e in kept_elements])


def sampling_pattern(n_el, keep_frac, kind="random", seed=0):
    n_keep = int(round(keep_frac * n_el))
    if n_keep >= n_el:
        return np.arange(n_el)
    if kind == "random":
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(n_el, n_keep, replace=False))
    if kind == "regular":
        return np.round(np.linspace(0, n_el - 1, n_keep)).astype(int)
    raise ValueError(kind)


class SparseArrayProblem:
    """f(x) = 1/2 ||P A x - y||^2 + lam/2 ||L x||^2   (x complex, viewed in R^{2n}).

    grad f(x) = A^H P^T (P A x - y) + lam L^H L x
    Hessian  H = A^H P^T P A + lam L^H L     (constant: f is quadratic, convex)
    """

    def __init__(self, A_full, y_full, rows, grid, lam_rel=1e-2, reg="identity",
                 lip_iters=60, seed=0):
        self.A = A_full[rows]
        self.AH = self.A.conj().T.tocsr()
        self.y = y_full[rows]
        self.grid = grid
        self.reg = reg
        self.n_matvec = 0
        self.L_data = self._power_iteration(lip_iters, seed)
        self.lam = lam_rel * self.L_data
        self.reg_norm2 = 1.0 if reg == "identity" else 8.0
        self.lipschitz = self.L_data + self.lam * self.reg_norm2

    def fwd(self, x):
        self.n_matvec += 1
        return self.A @ x

    def adj(self, r):
        self.n_matvec += 1
        return self.AH @ r

    def LhL(self, x):
        """L^H L x.  identity -> x ;  smooth -> discrete (negative) Laplacian."""
        if self.reg == "identity":
            return x
        img = x.reshape(self.grid.shape)
        dz = np.diff(img, axis=0)
        dx = np.diff(img, axis=1)
        out = np.zeros_like(img)
        out[:-1] -= dz
        out[1:] += dz
        out[:, :-1] -= dx
        out[:, 1:] += dx
        return out.ravel()

    def reg_value(self, x):
        if self.reg == "identity":
            return np.vdot(x, x).real
        img = x.reshape(self.grid.shape)
        return (np.abs(np.diff(img, axis=0)) ** 2).sum() + (np.abs(np.diff(img, axis=1)) ** 2).sum()

    def f_and_grad(self, x):
        r = self.fwd(x) - self.y
        g = self.adj(r) + self.lam * self.LhL(x)
        f = 0.5 * np.vdot(r, r).real + 0.5 * self.lam * self.reg_value(x)
        return f, g

    def f(self, x):
        r = self.fwd(x) - self.y
        return 0.5 * np.vdot(r, r).real + 0.5 * self.lam * self.reg_value(x)

    def hess_vec(self, v):
        return self.adj(self.fwd(v)) + self.lam * self.LhL(v)

    def das(self):
        """Direct (non-iterative) reconstruction: zero-filled delay-and-sum."""
        return self.adj(self.y)

    def _power_iteration(self, iters, seed):
        rng = np.random.default_rng(seed)
        v = (rng.standard_normal(self.A.shape[1]) + 1j * rng.standard_normal(self.A.shape[1])).astype(np.complex64)
        v /= np.linalg.norm(v)
        lam = 0.0
        for _ in range(iters):
            w = self.AH @ (self.A @ v)
            lam = np.vdot(v, w).real
            v = w / np.linalg.norm(w)
        return float(lam) * 1.01
