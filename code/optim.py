"""Gradient Descent, Nesterov Accelerated Gradient and L-BFGS for

        minimize f(x) = 1/2 ||P A x - y||^2 + lam/2 ||L x||^2

x is complex; we treat C^n as R^{2n}, so every inner product is Re<a, b>.
All three methods start from x0 = 0 and cost ONE forward (A) and ONE adjoint
(A^H) product per iteration, so iteration counts are directly comparable.

Timing excludes the bookkeeping done in `monitor` (objective value, distance to
x*, image metrics), which is evaluated with a separate, non-counted matvec.
"""
import time
from collections import deque

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg


def rdot(a, b):
    return np.vdot(a, b).real


class Monitor:
    """Records per-iteration history without polluting the timing."""

    def __init__(self, prob, x_star=None, f_star=None, every=1, keep_iterates=()):
        self.prob, self.x_star, self.f_star = prob, x_star, f_star
        self.every = every
        self.keep_iterates = set(keep_iterates)
        self.hist = {"iter": [], "time": [], "f": [], "gnorm": [], "relerr": [], "matvec": []}
        self.iterates = {}
        self._t_compute = 0.0
        self._t_last = None

    def start(self):
        self._t_last = time.perf_counter()

    def __call__(self, k, x, g=None):
        now = time.perf_counter()
        self._t_compute += now - self._t_last
        if k % self.every == 0 or k in self.keep_iterates:
            n_mv = self.prob.n_matvec
            f = self.prob.f(x)
            self.prob.n_matvec = n_mv
            h = self.hist
            h["iter"].append(k)
            h["time"].append(self._t_compute)
            h["f"].append(f)
            h["gnorm"].append(np.nan if g is None else float(np.linalg.norm(g)))
            h["relerr"].append(np.nan if self.x_star is None else
                               float(np.linalg.norm(x - self.x_star) / np.linalg.norm(self.x_star)))
            h["matvec"].append(n_mv)
        if k in self.keep_iterates:
            self.iterates[k] = x.copy()
        self._t_last = time.perf_counter()


def gradient_descent(prob, n_iter, mon, x0=None):
    """x_{k+1} = x_k - (1/L) grad f(x_k)   (fixed step, L = Lipschitz const)."""
    x = np.zeros(prob.A.shape[1], dtype=prob.A.dtype) if x0 is None else x0.copy()
    alpha = 1.0 / prob.lipschitz
    prob.n_matvec = 0
    mon.start()
    for k in range(n_iter):
        _, g = prob.f_and_grad(x)
        mon(k, x, g)
        x = x - alpha * g
    mon(n_iter, x)
    return x


def nesterov(prob, n_iter, mon, x0=None, restart=False):
    """Nesterov accelerated gradient (FISTA momentum schedule).

        v_k     = x_k + ((t_{k-1} - 1) / t_k) (x_k - x_{k-1})
        x_{k+1} = v_k - (1/L) grad f(v_k)
        t_{k+1} = (1 + sqrt(1 + 4 t_k^2)) / 2

    restart=True adds the gradient-based adaptive restart of
    O'Donoghue & Candes (2015): reset momentum when it points uphill.
    """
    x = np.zeros(prob.A.shape[1], dtype=prob.A.dtype) if x0 is None else x0.copy()
    x_prev = x.copy()
    alpha = 1.0 / prob.lipschitz
    t = 1.0
    prob.n_matvec = 0
    mon.start()
    for k in range(n_iter):
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        v = x + ((t - 1.0) / t_next) * (x - x_prev)
        _, g = prob.f_and_grad(v)
        mon(k, x, g)
        x_prev, x = x, v - alpha * g
        t = t_next
        if restart and rdot(g, x - x_prev) > 0:
            t = 1.0
    mon(n_iter, x)
    return x


def lbfgs(prob, n_iter, mon, x0=None, m=10):
    """Limited-memory BFGS with the two-loop recursion (Nocedal & Wright, Alg. 7.4).

    Because f is quadratic, the line search along d is solved EXACTLY:
        alpha = -Re<g, d> / Re<d, H d>,
    which satisfies the strong Wolfe conditions.  H d costs one forward and one
    adjoint product, and the new gradient follows for free: g+ = g + alpha H d.
    The true gradient is recomputed every 50 iterations to remove round-off drift.
    """
    x = np.zeros(prob.A.shape[1], dtype=prob.A.dtype) if x0 is None else x0.copy()
    S, Y, RHO = deque(maxlen=m), deque(maxlen=m), deque(maxlen=m)
    prob.n_matvec = 0
    mon.start()
    _, g = prob.f_and_grad(x)
    for k in range(n_iter):
        mon(k, x, g)
        q = g.copy()
        alphas = []
        for s, y, rho in zip(reversed(S), reversed(Y), reversed(RHO)):
            a = rho * rdot(s, q)
            q -= a * y
            alphas.append(a)
        if S:
            gamma = rdot(S[-1], Y[-1]) / rdot(Y[-1], Y[-1])
        else:
            gamma = 1.0 / prob.lipschitz
        r = gamma * q
        for (s, y, rho), a in zip(zip(S, Y, RHO), reversed(alphas)):
            b = rho * rdot(y, r)
            r += (a - b) * s
        d = -r
        Hd = prob.hess_vec(d)
        gd, dHd = rdot(g, d), rdot(d, Hd)
        if gd >= 0:
            d, Hd = -g, prob.hess_vec(-g)
            gd, dHd = rdot(g, d), rdot(d, Hd)
        step = -gd / dHd
        s = step * d
        y = step * Hd
        x = x + s
        if (k + 1) % 50 == 0:
            _, g = prob.f_and_grad(x)
        else:
            g = g + y
        sy = rdot(s, y)
        if sy > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            S.append(s), Y.append(y), RHO.append(1.0 / sy)
    mon(n_iter, x, g)
    return x


def cg_lanczos(prob, tol=1e-10, maxiter=5000):
    """Conjugate gradient on H x = A^H P^T y from x0 = 0, recording its Lanczos tridiagonal.

    CG's step sizes alpha_j and ratios beta_j define the Lanczos matrix T_k of H on the
    Krylov space K_k(H, b) (Golub & Van Loan 11.3).  Its extreme eigenvalues (Ritz values)
    converge to the extreme eigenvalues of H *restricted to the space every method here
    explores from x0 = 0*, so theta_max / theta_min is the effective condition number that
    governs GD / Nesterov / L-BFGS -- obtained for free from the reference solve.
    returns x, f(x), info (0 = converged), (theta_min, theta_max), iterations
    """
    from scipy.linalg import eigh_tridiagonal

    b = prob.adj(prob.y)
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = rdot(r, r)
    bnorm = np.sqrt(rr)
    alphas, betas = [], []
    info = 1
    for k in range(maxiter):
        Hp = prob.hess_vec(p)
        a = rr / rdot(p, Hp)
        x += a * p
        r -= a * Hp
        rr_new = rdot(r, r)
        alphas.append(a)
        if np.sqrt(rr_new) <= tol * bnorm:
            info = 0
            break
        bta = rr_new / rr
        betas.append(bta)
        p = r + bta * p
        rr = rr_new
    al = np.array(alphas)
    be = np.array(betas[: len(al) - 1])
    d = 1.0 / al
    d[1:] += be / al[:-1]
    e = np.sqrt(be) / al[:-1]
    m = len(d)
    tmin = eigh_tridiagonal(d, e, eigvals_only=True, select="i", select_range=(0, 0))[0]
    tmax = eigh_tridiagonal(d, e, eigvals_only=True, select="i", select_range=(m - 1, m - 1))[0]
    return x, prob.f(x), info, (float(tmin), float(tmax)), len(al)


def solve_reference(prob, tol=1e-10, maxiter=5000):
    """High-accuracy minimizer x* via conjugate gradient on the normal equations
    (A^H P^T P A + lam L^H L) x = A^H P^T y  -- an independent check on the three methods."""
    n = prob.A.shape[1]
    H = LinearOperator((n, n), matvec=prob.hess_vec, dtype=prob.A.dtype)
    b = prob.adj(prob.y)
    x, info = cg(H, b, rtol=tol, maxiter=maxiter)
    f = prob.f(x)
    return x, f, info
