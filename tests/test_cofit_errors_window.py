"""Co-fit: the recipe's window, registry bounds, inert parameters and error
bars with one noise level per dataset (findings 17#1, 09#10, 17#11, 01#3,
08#5, 17#4 of paper/measurements/audit20).

The data are analytic Gaussians plus white noise of known size; the error
bars are checked against the scatter of the fitted values over noise draws.
"""
import copy

import numpy as np
import pytest

from larmor import multifit
from larmor.recipe import Param, Recipe, SiteModel

X = np.linspace(-100.0, 100.0, 2001)
SHARE = ("isotropic_chemical_shift_ppm", "shift_fwhm_ppm")


def _g(c, w, a=1.0):
    return a * np.exp(-4 * np.log(2) * ((X - c) / w) ** 2)


def _site(pos, w, amp, label="A", bounded=True, amp_vary=True):
    lo = {"min": 0.0} if bounded else {}
    return SiteModel(model="gauss_lor", label=label, params={
        "isotropic_chemical_shift_ppm": Param(pos),
        "shift_fwhm_ppm": Param(w, **lo),
        "amplitude": Param(amp, vary=amp_vary, **lo),
        "gl": Param(1.0, vary=False)})


def _recipe(sites, window=None):
    return Recipe(nucleus="27Al", larmor_frequency_MHz=130.3, spin_rate_Hz=0.0,
                  sites=sites, fit_window_ppm=window)


def test_cofit_uses_the_recipe_window():
    """A line at 0 ppm and an unmodelled one at 60 ppm, window -20 .. 20 in
    the recipe: the co-fit sees only the window, as the single fit does."""
    y = _g(0.0, 8.0) + _g(60.0, 10.0, 3.0)
    recs = [_recipe([_site(1.0, 10.0, 0.8)], window=(20.0, -20.0)) for _ in range(2)]
    res = multifit.fit_cofit([(recs[0], (X, y)), (recs[1], (X, y))], share=SHARE)
    n_in = int(((X >= -20.0) & (X <= 20.0)).sum())
    assert res.points == [n_in, n_in]
    p = recs[0].sites[0].params
    assert p["shift_fwhm_ppm"].value == pytest.approx(8.0, rel=1e-3)
    assert p["amplitude"].value == pytest.approx(1.0, rel=1e-3)


def test_cofit_errors_follow_each_datasets_own_noise():
    """Two spectra of one line (shared position and width, own amplitudes),
    noise 0.2 % and 5 % of the peak. Over 60 noise draws the quoted error of
    each amplitude must match its scatter; one pooled variance quoted the
    quiet one about 8 times too large and the noisy one 3 times too small."""
    rng = np.random.default_rng(11)
    vals, errs = {0: [], 1: []}, {0: [], 1: []}
    for _ in range(60):
        ya = _g(0.0, 8.0) + rng.normal(0, 0.002, X.size)
        yb = _g(0.0, 8.0, 0.7) + rng.normal(0, 0.05, X.size)
        recs = [_recipe([_site(0.5, 9.0, 0.9)]), _recipe([_site(0.5, 9.0, 0.6)])]
        multifit.fit_cofit([(recs[0], (X, ya)), (recs[1], (X, yb))], share=SHARE)
        for k in (0, 1):
            p = recs[k].sites[0].params["amplitude"]
            vals[k].append(p.value)
            errs[k].append(p.stderr)
    for k in (0, 1):
        ratio = np.mean(errs[k]) / np.std(vals[k], ddof=1)
        assert 0.7 < ratio < 1.4, (k, ratio)


def test_cofit_applies_registry_bounds_to_unbounded_parameters():
    """A second line absent from the data, its amplitude stored without
    bounds: the model's own lower bound (0) holds in the co-fit as in a
    single fit (negative in 17 of 20 co-fits before 0.17)."""
    rng = np.random.default_rng(5)
    for _ in range(10):
        y = [_g(0.0, 8.0) + rng.normal(0, 0.01, X.size) for _ in range(2)]
        recs = [_recipe([_site(0.0, 8.0, 1.0, bounded=False),
                         _site(30.0, 8.0, 0.01, label="B", bounded=False)])
                for _ in range(2)]
        multifit.fit_cofit([(recs[0], (X, y[0])), (recs[1], (X, y[1]))], share=SHARE)
        for r in recs:
            assert r.sites[1].params["amplitude"].value >= 0.0


def test_cofit_holds_a_parameter_without_effect_and_keeps_the_errors():
    """A site switched off (amplitude held at 0) with its position free: the
    position moves nothing, so the covariance was singular and no parameter
    of any dataset got an error. It is held; the others keep theirs."""
    rng = np.random.default_rng(2)
    y = [_g(0.0, 8.0) + rng.normal(0, 0.01, X.size) for _ in range(2)]
    recs = [_recipe([_site(0.3, 8.5, 0.9),
                     _site(40.0, 5.0, 0.0, label="off", amp_vary=False)])
            for _ in range(2)]
    res = multifit.fit_cofit([(recs[0], (X, y[0])), (recs[1], (X, y[1]))], share=SHARE)
    for r in recs:
        assert r.sites[0].params["amplitude"].stderr is not None
        assert r.sites[0].params["isotropic_chemical_shift_ppm"].stderr is not None
    assert res.held_inert and all("_s1_" in n for n in res.held_inert)
