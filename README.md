# clmc

Binned likelihoods for finite Monte Carlo (MC) simulations in which a **parent** event is reused for several
**children**, for example one air shower passed many times through the detector simulation.
The children of one parent are correlated, so `sum w^2` underestimates the MC uncertainty of a histogram.
`clmc` computes the uncertainty from the parents and includes it in the likelihood.

The method is described in K. Fujisue, *A binned likelihood for finite Monte Carlo simulations with correlated events*
([arXiv:2612.50066](https://arxiv.org/abs/2612.50066)).

One file, `clmc.py`; needs only numpy and scipy.

```bash
pip install .
```

## Usage

```python
import clmc

mc = clmc.ParentMC(parent=shower_id, stratum=primary, bin=ibin,   # one entry per child
                   n_parents=[200, 200, 200],                     # generated parents per stratum
                   n_bins=19)

def m2lnL(a):                              # a: fit parameters
    w = weights(a)                         # your model: weight of every child
    lam, K = mc.predict(w)                 # weighted histogram and its MC covariance
    return clmc.gauss_p(n_obs, lam, K)     # -2 ln L
```

`m2lnL` can be passed to any minimizer. `examples/quickstart.py` is a complete template fit with iminuit.

- **stratum**: a group of parents drawn from the same distribution with a fixed number of parents,
  - for example, a primary particle in a bin of generated energy.
- **n_parents** counts all generated parents, *including those without any selected child*.
- **bin**: children outside `0..n_bins-1` are treated as not selected.
- **weights** may depend on the fit parameters in any way. They must be normalized to the full
  production, so that `lam` is the expected number of events.

## Which likelihood?

| function | paper | data | MC fluctuation | cost |
|---|---|---|---|---|
| `gauss_p(n, lam, K)` | $L_\mathrm{Gauss}^\mathrm{p}$ | Poisson | Gaussian, full covariance | `n_bins` equations |
| `diag_p(n, lam, K0)` | $L_\mathrm{diag}^\mathrm{p}$ | Poisson | Gaussian, no bin-to-bin correlation | closed form |
| `gg_p(n, lam, K)`, `gg_m(n, lam, K)` | $L_\mathrm{GG}^\mathrm{p}$, $L_\mathrm{GG}^\mathrm{m}$ | Gaussian | Gaussian, full covariance | closed form |
| `par_p(n, mc, w)` | $L_\mathrm{par}^\mathrm{p}$ | Poisson | one weight per parent | convex problem in `n_bins` + strata |

(`p`: nuisance parameters profiled, `m`: marginalized.)

Recommendation:
- Use `par_p` if the computing time allows. It does not rely on an estimated covariance.
  - It needs non-negative weights.
- Otherwise, use `gauss_p`. It is adequate unless only a few parents feed the bins in which the
  MC fluctuation dominates.
- `diag_p` is a further simplification, adequate only if each parent feeds one or two bins.
  It takes the uncentered moments, `lam, K0 = mc.predict(w, centered=False)`.
  With one child per parent, it is Conway's likelihood.
- `gg_p` and `gg_m` need large observed counts in all bins and an MC fluctuation that does not dominate.

If a bin contains data but no MC events, the prediction is zero and the result is `inf`.
Merge such a bin with its neighbour, or exclude it from the fit range.

## Bayesian analyses

In the marginal likelihoods $L_\mathrm{Gauss}^\mathrm{m}$ 
and $L_\mathrm{par}^\mathrm{m}$, the nuisance parameters are sampled together with the
model parameters. Stan programs for a template fit are in `examples/template_fit_gauss.stan` and
`examples/template_fit_par.stan`.

## Tests

```bash
pip install ".[test]" && pytest
```

## Citation

If you use this code, please cite the paper: K. Fujisue, *A binned likelihood for finite Monte Carlo
simulations with correlated events*, [arXiv:2612.50066](https://arxiv.org/abs/2612.50066)

```bibtex
@article{Fujisue:2026clmc,
    author = "Fujisue, Kozo",
    title = "{A binned likelihood for finite Monte Carlo simulations with correlated events}",
    eprint = "2612.50066",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.IM",
    year = "2026"
}
```

## License

MIT, see [LICENSE](LICENSE).
