"""Binned likelihoods for Monte Carlo simulations with reused parent events.

A parent (e.g. an air shower) is simulated once and reused for several children
(e.g. detector simulations).  Children of one parent are correlated, so the MC
uncertainty of a histogram has to be computed from the parents.

    mc = ParentMC(parent, stratum, bin, n_parents, n_bins)
    lam, K = mc.predict(w)              # w: weight of every child at the current model
    m2lnL = gauss_p(n, lam, K)

Every likelihood returns -2 ln L without the terms that do not depend on the model.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import xlogy

__version__ = "1.0.0"
__all__ = ["ParentMC", "gauss_p", "diag_p", "gg_p", "gg_m", "par_p"]


class ParentMC:
    """The children of a simulation, with the parent of each of them.

    parent    : (N,) identifier of the parent; needs to be unique only within a stratum
    stratum   : (N,) integer 0..J-1, group of parents drawn from the same distribution
                (e.g. primary particle and generated energy bin)
    bin       : (N,) integer analysis bin; children outside 0..n_bins-1 are not selected
    n_parents : (J,) number of GENERATED parents of each stratum, including the parents
                without any selected child
    n_bins    : number of analysis bins
    """

    def __init__(self, parent, stratum, bin, n_parents, n_bins):
        parent, stratum, bin = (np.asarray(x) for x in (parent, stratum, bin))
        if parent.ndim != 1 or not parent.shape == stratum.shape == bin.shape:
            raise ValueError("parent, stratum and bin must be 1D arrays of the same length")
        if not (np.issubdtype(stratum.dtype, np.integer) and np.issubdtype(bin.dtype, np.integer)):
            raise TypeError("stratum and bin must be integers")
        self.n_bins = int(n_bins)
        self.n_parents = np.atleast_1d(np.asarray(n_parents, float))
        J = self.n_parents.size
        if stratum.size and (stratum.min() < 0 or stratum.max() >= J):
            raise ValueError("stratum must be in 0..len(n_parents)-1")
        if np.any(self.n_parents < 2):
            raise ValueError("at least two generated parents are needed in every stratum")
        self.n_children = parent.size
        self._sel = np.flatnonzero((bin >= 0) & (bin < self.n_bins))
        st, b = stratum[self._sel], bin[self._sel].astype(np.int64)
        # rows of S: parents with at least one selected child, ordered by stratum
        _, pid = np.unique(parent[self._sel], return_inverse=True)
        n_id = int(pid.max()) + 1 if pid.size else 1
        rows, row = np.unique(st.astype(np.int64) * n_id + pid, return_inverse=True)
        self.stratum = rows // n_id                       # stratum of every row
        observed = np.bincount(self.stratum, minlength=J)
        self.n_empty = self.n_parents - observed          # parents without selected child
        if np.any(self.n_empty < 0):
            raise ValueError("n_parents is smaller than the number of parents in the sample")
        cells, self._cell = np.unique(row * self.n_bins + b, return_inverse=True)
        self._ij = (cells // self.n_bins, cells % self.n_bins)

    def parent_histograms(self, w):
        """Sparse (P, n_bins) matrix of the parent histograms S_j for the child weights w (N,).

        Parents without selected child have S_j = 0 and are not stored; their number per
        stratum is `n_empty`.  `stratum` is the stratum of every row.
        """
        w = np.asarray(w, float)
        if w.shape != (self.n_children,):
            raise ValueError(f"expected one weight per child, shape ({self.n_children},)")
        v = np.bincount(self._cell, weights=w[self._sel], minlength=self._ij[0].size)
        return csr_matrix((v, self._ij), shape=(self.stratum.size, self.n_bins))

    def predict(self, w, centered=True):
        """Weighted histogram lam (n_bins,) and its MC covariance (n_bins, n_bins).

        centered=True  : K-hat, for gauss_p, gg_p and gg_m
        centered=False : K-hat^u (second moments about zero), for diag_p
        """
        S = self.parent_histograms(w)
        if not centered:
            return np.asarray(S.sum(0)).ravel(), (S.T @ S).toarray()
        lam, K = np.zeros(self.n_bins), np.zeros((self.n_bins, self.n_bins))
        edge = np.searchsorted(self.stratum, np.arange(self.n_parents.size + 1))
        for N, i, j in zip(self.n_parents, edge[:-1], edge[1:]):
            Sk = S[i:j]
            T = np.asarray(Sk.sum(0)).ravel()
            lam += T
            K += N / (N - 1) * ((Sk.T @ Sk).toarray() - np.outer(T, T) / N)
        return lam, K


def gauss_p(n, lam, K):
    """L_Gauss^p: Poisson data, Gaussian MC fluctuation with the full covariance K, profiled.

    The prediction including the MC fluctuation is restricted to be non-negative.
    """
    n, lam, K = _check(n, lam, K)
    if lam is None:
        return np.inf
    # mu = lam + K y with y_b = n_b / mu_b - 1 minimizes the convex dual function below.
    # In a bin with n_b = 0 the bound is y_b >= -1: either y_b = -1, or mu_b = 0.
    zero = n == 0

    def dual(y):
        if np.any(y[~zero] <= -1):
            return np.inf
        return y @ K @ y / 2 + lam @ y - n[~zero] @ np.log1p(y[~zero])

    tol = 1e-13 * (1 + n.sum() + lam.sum())   # rounding level of the dual function
    y = np.where(zero, -1.0, 0.0)
    val = dual(y)
    for _ in range(200):                      # projected Newton
        curv = np.divide(n, (1 + y) ** 2, out=np.zeros_like(y), where=~zero)
        grad = lam + K @ y - np.divide(n, 1 + y, out=np.zeros_like(y), where=~zero)
        free = ~(zero & (y <= -1) & (grad >= 0))
        H = K[np.ix_(free, free)] + np.diag(curv[free])
        newton, scaled = np.zeros_like(y), np.zeros_like(y)
        newton[free] = -_solve(H, grad[free])
        scaled[free] = -grad[free] / np.diag(H)
        decrement = -grad @ newton
        for step in (newton, scaled):         # the second is used if the projection spoils the first
            t = 1.0
            while t > 1e-10:
                trial = y + t * step
                trial[zero] = np.maximum(trial[zero], -1.0)
                new = dual(trial)
                if new <= val + 1e-4 * min(grad @ (trial - y), 0.0) + 1e-14 * (1 + abs(val)):
                    break
                t /= 2
            if t > 1e-10:
                y, val = trial, new
                break
        if decrement < tol:
            break
    else:
        warnings.warn("gauss_p: Newton iteration did not converge", RuntimeWarning, stacklevel=2)
    d = K @ y
    return float(_deviance(n, np.maximum(lam + d, 0.0)) + y @ d)


def diag_p(n, lam, Ku):
    """L_diag^p: as gauss_p, but without bin-to-bin correlation (closed form).

    Ku : uncentered moments, mc.predict(w, centered=False)[1], or their diagonal (n_bins,).
    With one child per parent this is Conway's likelihood (arXiv:1103.0354).
    """
    Ku = np.asarray(Ku, float)
    n, lam, V = _check(n, lam, np.diag(Ku) if Ku.ndim == 1 else Ku)
    if lam is None:
        return np.inf
    v = np.diag(V)
    h = lam - v
    root = np.sqrt(h**2 + 4 * v * n)
    # positive root of mu^2 - h mu - v n = 0, written without cancellation for h < 0
    mu = np.where(h >= 0, (h + root) / 2, 2 * v * n / np.where(h >= 0, 1.0, root - h))
    pull = np.divide((mu - lam) ** 2, v, out=np.zeros_like(v), where=v > 0)
    return float(_deviance(n, mu) + pull.sum())


def gg_m(n, lam, K):
    """L_GG^m: Gaussian data and MC fluctuation, marginalized: chi2 + ln det(D + K), D = diag(lam)."""
    n, lam, K = _check(n, lam, K)
    if lam is None:
        return np.inf
    chi2, logdet = _chi2(n - lam, np.diag(lam) + K)
    return float(chi2 + logdet)


def gg_p(n, lam, K):
    """L_GG^p: as gg_m, but profiled: the same chi2 with ln det D."""
    n, lam, K = _check(n, lam, K)
    if lam is None:
        return np.inf
    return float(_chi2(n - lam, np.diag(lam) + K)[0] + np.log(lam).sum())


def par_p(n, mc, w):
    """L_par^p: one weight u_j per parent, profiled (empirical likelihood, no covariance used).

    min over u of  deviance(n, sum_j u_j S_j) - 2 sum_j ln u_j,  with sum_j u_j = N_k in every stratum.

    Solved through the dual: u_j = 1 / (c_k - S_j.y) with y_b = n_b / lam_b - 1, which leaves one
    unknown per bin and one per stratum, whatever the number of parents.
    """
    S = mc.parent_histograms(w)
    n = np.asarray(n, float)
    if n.shape != (mc.n_bins,):
        raise ValueError(f"expected {mc.n_bins} bins")
    if S.nnz and S.data.min() < 0:
        raise ValueError("par_p needs non-negative parent histograms")
    filled = np.asarray(S.sum(0)).ravel() > 0
    if np.any(n[~filled] > 0):
        return np.inf
    N, empty, st, J = mc.n_parents, mc.n_empty, mc.stratum, mc.n_parents.size
    pos = np.flatnonzero(n > 0)               # y_b = -1 exactly in the bins with n_b = 0
    s0 = np.asarray(S[:, n == 0].sum(1)).ravel()
    S, npos, B = S[:, pos], n[pos], pos.size
    member = csr_matrix((np.ones(st.size), (np.arange(st.size), st)), shape=(st.size, J))

    def dual(x):                              # to be minimized; convex
        y, c = x[:B], x[B:]
        d = c[st] - S @ y + s0                # = 1 / u_j
        if np.any(y <= -1) or np.any(d <= 0) or np.any(c[empty > 0] <= 0):
            return np.inf, d
        return (c @ N - npos @ np.log1p(y) - np.log(d).sum()
                - np.sum(empty * np.log(np.where(empty > 0, c, 1.0)))), d

    tol = 1e-13 * (1 + n.sum() + N.sum())     # rounding level of the dual function
    x = np.r_[np.zeros(B), np.ones(J)]
    val, d = dual(x)
    for _ in range(200):
        u, (y, c) = 1 / d, (x[:B], x[B:])
        u0 = np.divide(1.0, c, out=np.zeros(J), where=empty > 0)     # weight of the empty parents
        grad = np.r_[S.T @ u - npos / (1 + y), N - member.T @ u - empty * u0]
        Su, Mu = S.multiply(u[:, None]).tocsr(), member.multiply(u[:, None]).tocsr()
        SM = (Su.T @ Mu).toarray()
        H = np.block([[(Su.T @ Su).toarray() + np.diag(npos / (1 + y) ** 2), -SM],
                      [-SM.T, (Mu.T @ Mu).toarray() + np.diag(empty * u0**2)]])
        step = -_solve(H, grad)
        decrement = -grad @ step
        t = 1.0
        while True:
            new, d_new = dual(x + t * step)
            if new <= val - 1e-4 * t * decrement + 1e-13 * (1 + abs(val)) or t < 1e-10:
                break
            t /= 2
        if np.isfinite(new):
            x, val, d = x + t * step, new, d_new
        if decrement < tol:
            break
    else:
        warnings.warn("par_p: Newton iteration did not converge", RuntimeWarning, stacklevel=2)
    u = 1 / d
    c = np.where(empty > 0, x[B:], 1.0)
    return float(_deviance(npos, S.T @ u) + 2 * (s0 @ u) - 2 * np.log(u).sum() + 2 * np.sum(empty * np.log(c)))


# ---------------------------------------------------------------------------------------------

def _deviance(n, mu):
    """-2 ln Pois(n | mu) relative to mu = n."""
    return 2 * np.sum(xlogy(n, n) - xlogy(n, mu) - n + mu)


def _solve(H, g):
    """H^-1 g for a positive semidefinite H, scaled to unit diagonal."""
    scale = 1 / np.sqrt(np.where(np.diag(H) > 0, np.diag(H), 1.0))
    return scale * np.linalg.lstsq(H * np.outer(scale, scale), scale * g, rcond=None)[0]


def _chi2(r, V):
    L = np.linalg.cholesky(V)
    z = np.linalg.solve(L, r)
    return z @ z, 2 * np.log(np.diag(L)).sum()


def _check(n, lam, K):
    """Drop the bins without MC (lam = 0); lam is None if one of them contains data (L = 0)."""
    n, lam, K = np.asarray(n, float), np.asarray(lam, float), np.asarray(K, float)
    if n.ndim != 1 or lam.shape != n.shape or K.shape != (n.size, n.size):
        raise ValueError("shapes must be n (B,), lam (B,), K (B, B)")
    ok = lam > 0
    if np.any(n[~ok] > 0):
        return n, None, K
    return n[ok], lam[ok], K[np.ix_(ok, ok)]
