"""Template fit of two components with a simulation in which every parent is reused 50 times.

Needs iminuit (pip install iminuit).
"""
import numpy as np
from iminuit import Minuit

import clmc

rng = np.random.default_rng(1)
edges = np.arange(600, 1001, 20.0)
n_bins = edges.size - 1
LOC, SCALE = np.array([765.0, 695.0]), np.array([43.0, 16.0])     # two primaries


def simulate(primary, n_parents, m):
    """Bin index of m reconstructions (resolution 20) of every parent."""
    x = np.repeat(rng.gumbel(LOC[primary], SCALE[primary], n_parents), m)
    b = np.digitize(x + rng.normal(0, 20, x.size), edges) - 1
    return np.where(b < n_bins, b, -1)


# simulation: 200 parents per primary, 50 children each
N, m = 200, 50
parent = np.tile(np.repeat(np.arange(N), m), 2)
stratum = np.repeat([0, 1], N * m)
bins = np.concatenate([simulate(k, N, m) for k in (0, 1)])
mc = clmc.ParentMC(parent, stratum, bins, n_parents=[N, N], n_bins=n_bins)

# data: 2000 events of each primary, one reconstruction per event
obs = np.concatenate([simulate(k, rng.poisson(2000), 1) for k in (0, 1)])
n = np.bincount(obs[obs >= 0], minlength=n_bins)


def weights(a):
    return np.asarray(a)[stratum] / (N * m)                       # any function of the model


def no_mc_uncertainty(a):
    lam, K = mc.predict(weights(a))
    return clmc.gauss_p(n, lam, 0 * K)


def gauss(a):
    return clmc.gauss_p(n, *mc.predict(weights(a)))


def diag(a):
    return clmc.diag_p(n, *mc.predict(weights(a), centered=False))


def par(a):
    return clmc.par_p(n, mc, weights(a))


for f in (no_mc_uncertainty, diag, gauss, par):
    fit = Minuit(f, [1500.0, 2500.0])
    fit.errordef = 1                                              # f is -2 ln L
    fit.limits = (1, None)
    fit.migrad()
    fit.minos()
    print(f"{f.__name__:18s}" + "   ".join(
        f"a{k} = {fit.values[k]:6.0f} {fit.merrors[k].lower:+5.0f} {fit.merrors[k].upper:+5.0f}" for k in (0, 1)))
