import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import xlogy

import clmc


def sample(rng, N=(30, 40), m=8, B=5):
    """Two strata; a parent has a location x, its children are smeared around it."""
    parent, stratum, bins, weight = [], [], [], []
    for k, Nk in enumerate(N):
        x = np.repeat(rng.normal(1.5 + k, 0.8, Nk), m)
        parent.append(np.repeat(np.arange(Nk), m))            # identifiers repeat in the strata
        stratum.append(np.full(Nk * m, k))
        bins.append(np.floor(x + rng.normal(0, 0.6, Nk * m)).astype(int))
        weight.append(60.0 * (1 + 0.3 * np.sin(x)) / (Nk * m))
    parent, stratum, bins, weight = map(np.concatenate, (parent, stratum, bins, weight))
    return clmc.ParentMC(parent, stratum, bins, N, B), parent, stratum, bins, weight


def deviance(n, mu):
    return 2 * np.sum(xlogy(n, n) - xlogy(n, mu) - n + mu)


def test_predict_matches_definition():
    N, B = (30, 40), 5
    mc, parent, stratum, bins, w = sample(np.random.default_rng(1), N, B=B)
    lam, K, Ku = np.zeros(B), np.zeros((B, B)), np.zeros((B, B))
    for k, Nk in enumerate(N):
        S = np.zeros((Nk, B))
        for j, s, b, wi in zip(parent, stratum, bins, w):
            if s == k and 0 <= b < B:
                S[j, b] += wi
        lam += S.sum(0)
        K += Nk * np.cov(S.T)
        Ku += S.T @ S
    lam1, K1 = mc.predict(w)
    lam2, Ku1 = mc.predict(w, centered=False)
    assert np.allclose(lam1, lam) and np.allclose(lam2, lam)
    assert np.allclose(K1, K) and np.allclose(Ku1, Ku)


def test_covariance_is_unbiased():
    rng = np.random.default_rng(2)
    out = [(lambda s: s[0].predict(s[-1]))(sample(rng)) for _ in range(3000)]
    emp = np.cov(np.array([o[0] for o in out]).T)
    assert np.abs(np.mean([o[1] for o in out], 0) - emp).max() < 0.1 * np.abs(emp).max()


def test_empty_parents_count():
    parent, stratum = np.arange(20), np.zeros(20, int)
    bins = np.where(parent < 12, parent % 3, -1)
    a = clmc.ParentMC(parent, stratum, bins, [20], 3)
    b = clmc.ParentMC(parent[:12], stratum[:12], bins[:12], [20], 3)
    assert a.n_empty[0] == b.n_empty[0] == 8
    assert np.allclose(a.predict(np.ones(20))[1], b.predict(np.ones(12))[1])
    n = np.array([3.0, 5.0, 4.0])
    assert clmc.par_p(n, a, np.ones(20)) == pytest.approx(clmc.par_p(n, b, np.ones(12)))


def test_gauss_p_matches_direct_minimization():
    rng = np.random.default_rng(3)
    mc, *_, w = sample(rng)
    lam, K = mc.predict(w)
    G = np.linalg.cholesky(K)
    n = rng.poisson(lam).astype(float)

    def f(z):
        mu = lam + G @ z
        return deviance(n, mu) + z @ z if np.all(mu > 0) else 1e10
    ref = minimize(f, np.zeros(lam.size), method="Nelder-Mead",
                   options=dict(xatol=1e-9, fatol=1e-11, maxiter=20000, maxfev=20000)).fun
    assert clmc.gauss_p(n, lam, K) == pytest.approx(ref, abs=1e-6)


def test_diag_p_is_gauss_p_with_diagonal_covariance():
    rng = np.random.default_rng(4)
    mc, *_, w = sample(rng)
    lam, Ku = mc.predict(w, centered=False)
    n = rng.poisson(lam).astype(float)
    n[0] = 0
    ref = clmc.gauss_p(n, lam, np.diag(np.diag(Ku)))
    assert clmc.diag_p(n, lam, Ku) == pytest.approx(ref, abs=1e-8)
    assert clmc.diag_p(n, lam, np.diag(Ku)) == pytest.approx(ref, abs=1e-8)


def test_gauss_p_with_a_bin_at_the_boundary():
    """n_b = 0 and K_bb > lam_b: the profiled prediction of the bin is zero."""
    lam = np.array([0.5, 4.0, 6.0])
    K = np.array([[2.0, 0.5, -0.3], [0.5, 3.0, 1.0], [-0.3, 1.0, 2.0]])
    n = np.array([0.0, 7.0, 3.0])
    Ki = np.linalg.inv(K)
    ref = minimize(lambda mu: deviance(n, mu) + (mu - lam) @ Ki @ (mu - lam), lam,
                   bounds=[(0, None), (1e-6, None), (1e-6, None)], method="L-BFGS-B",
                   options=dict(ftol=1e-15, gtol=1e-10))
    assert ref.x[0] == 0
    assert clmc.gauss_p(n, lam, K) == pytest.approx(ref.fun, abs=1e-7)


def test_gg_is_a_multivariate_normal():
    from scipy.stats import multivariate_normal
    mc, *_, w = sample(np.random.default_rng(5))
    lam, K = mc.predict(w)
    n = np.round(lam) + 2
    ref = -2 * multivariate_normal(lam, np.diag(lam) + K).logpdf(n) - lam.size * np.log(2 * np.pi)
    assert clmc.gg_m(n, lam, K) == pytest.approx(ref)
    diff = np.linalg.slogdet(np.diag(lam) + K)[1] - np.log(lam).sum()
    assert clmc.gg_m(n, lam, K) - clmc.gg_p(n, lam, K) == pytest.approx(diff)


@pytest.mark.parametrize("empty_bin", [False, True])
def test_par_p_matches_direct_minimization(empty_bin):
    rng = np.random.default_rng(6)
    N = (12, 15)
    mc, *_, w = sample(rng, N)
    S = mc.parent_histograms(w).toarray()
    n = rng.poisson(S.sum(0)).astype(float)
    if empty_bin:
        n[1] = 0
    full = np.vstack([np.vstack([S[mc.stratum == k], np.zeros((int(mc.n_empty[k]), S.shape[1]))])
                      for k in range(2)])
    st = np.repeat([0, 1], N)

    def f(t):
        u = np.empty(st.size)
        for k in range(2):
            e = np.exp(t[st == k] - t[st == k].max())
            u[st == k] = N[k] * e / e.sum()
        return deviance(n, u @ full) - 2 * np.log(u).sum()
    ref = minimize(f, np.zeros(st.size), method="BFGS", options=dict(gtol=1e-7, maxiter=5000)).fun
    assert clmc.par_p(n, mc, w) == pytest.approx(ref, abs=1e-5)


def test_all_reduce_to_poisson_for_a_large_production():
    rng = np.random.default_rng(7)
    mc, *_, w = sample(rng, (50000, 50000), m=1)
    lam, K = mc.predict(w)
    n = rng.poisson(lam).astype(float)
    ref = deviance(n, lam)
    for val in (clmc.gauss_p(n, lam, K), clmc.par_p(n, mc, w),
                clmc.diag_p(n, lam, mc.predict(w, centered=False)[1])):
        assert val == pytest.approx(ref, rel=0.01)


def test_bins_without_mc():
    bins = np.array([0, 0, 2, 2, 0, 2])
    mc = clmc.ParentMC(np.arange(6), np.zeros(6, int), bins, [10], 3)
    w = np.ones(6)
    lam, K = mc.predict(w)
    for n, finite in (([2, 0, 4], True), ([2, 1, 4], False)):
        n = np.array(n, float)
        vals = [clmc.gauss_p(n, lam, K), clmc.diag_p(n, lam, K), clmc.gg_m(n, lam, K),
                clmc.gg_p(n, lam, K), clmc.par_p(n, mc, w)]
        assert np.all(np.isfinite(vals)) if finite else np.all(np.isposinf(vals))


def test_input_errors():
    p, s, b = np.arange(4), np.zeros(4, int), np.zeros(4, int)
    with pytest.raises(ValueError):
        clmc.ParentMC(p, s, b, [3], 2)                 # fewer generated than observed parents
    with pytest.raises(ValueError):
        clmc.ParentMC(p, s + 1, b, [10], 2)            # stratum out of range
    with pytest.raises(TypeError):
        clmc.ParentMC(p, s, b + 0.5, [10], 2)
    with pytest.raises(ValueError):
        clmc.ParentMC(p, s, b, [10], 2).predict(np.ones(3))
