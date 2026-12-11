"""The residual-structure check against processed noise (audit20 08#7).

Perfect-model fits have, by construction, no structure to find: noise that
went through a zero fill of x4 (analytic lag-1 rho(1) = sum w^2 cos(2 pi j /
SI) / sum w^2 = 0.64 with no window) made the white-noise test flag every
one. With the processing known (recipe.acquisition, as a TopSpin 1r gives
it) the check is made against that noise and stays quiet, while a line left
out of the model is still found."""
import json

import numpy as np
import pytest

from larmor import diagnostics, fit as fitmod, fithealth
from larmor.engine import make_context, simulate_site
from larmor.recipe import Param, Recipe, SiteModel

SF, SW, NC, ZF = 100.0, 50000.0, 512, 4


def _line(pos, w, a):
    return SiteModel(model="gauss_lor", label="L", params={
        "isotropic_chemical_shift_ppm": Param(pos, min=-400, max=400),
        "shift_fwhm_ppm": Param(w, min=0.05, max=300),
        "gl": Param(1.0, min=0, max=1, vary=False),
        "amplitude": Param(a, min=0)})


def _model(rec, x):
    ctx = make_context(rec, exp_ppm=x)
    return np.interp(x, ctx.x_ppm, np.sum([simulate_site(s, ctx) for s in rec.sites], axis=0))


def _processed_noise(rng, si):
    """Complex white noise on NC FID points, zero-filled to SI, real part of
    the FFT (no window): what TopSpin's 1r holds."""
    e = rng.normal(size=NC) + 1j * rng.normal(size=NC)
    return np.real(np.fft.fftshift(np.fft.fft(e, n=si))) / np.sqrt(NC)


def _assess(missing: float, seed: int, acquisition=True):
    si = NC * ZF
    x = -((np.arange(si) - si // 2) * SW / si) / SF
    truth = Recipe(nucleus="31P", larmor_frequency_MHz=SF,
                   sites=[_line(60.0, 45.0, 1000.0), _line(-40.0, 60.0, 500.0)])
    if acquisition:
        truth.acquisition = {"data_file": "pdata/1/1r", "td": 2 * NC, "si": si, "sw_Hz": SW,
                             "wdw": "none", "lb_hz": 0.0, "gb": 0.0, "ssb": 0.0, "tdeff": 0}
    y0 = _model(truth, x)
    extra = _model(Recipe(nucleus="31P", larmor_frequency_MHz=SF,
                          sites=[_line(10.0, 20.0, 1000.0)]), x)
    noise = _processed_noise(np.random.default_rng(seed), si)
    rec = Recipe.from_dict(json.loads(json.dumps(truth.to_dict())))
    fr = fitmod.fit(rec, x, y0 + missing * extra + 0.01 * y0.max() * noise)
    h = fithealth.assess(fr.recipe, fr.y_exp, fr.y_fit, lmfit_result=fr.lmfit_result,
                         at_bounds=fr.at_bounds or [], frozen=fr.frozen_sites or [],
                         window=fr.recipe.fit_window_ppm, rmsd=fr.rmsd, fitted=True,
                         ppm=fr.x_ppm, x_fit=fr.x_ppm)
    return h, np.asarray(fr.y_exp) - np.asarray(fr.y_fit)


def test_the_noise_of_a_zero_fill_is_not_structure():
    j = np.arange(NC)
    rho1 = float(np.sum(np.cos(2 * np.pi * j / (NC * ZF))) / NC)
    for seed in (1, 2, 3):
        h, resid = _assess(0.0, seed)
        # the white-noise test calls the noise itself structured ...
        assert diagnostics.lag1_autocorr(resid) == pytest.approx(rho1, abs=0.05)
        assert diagnostics.residual_structure(resid)["structured"]
        # ... the check against the processing does not
        assert not [f for f in h.flags if f.kind == "residual"], seed
        assert not h.structured


def test_a_missing_line_is_still_found_in_processed_noise():
    for seed in (1, 2, 3):
        h, _ = _assess(0.08, seed)
        assert [f for f in h.flags if f.kind == "residual"], seed


def test_without_a_processing_record_the_white_noise_rule_stands():
    h, resid = _assess(0.0, 1, acquisition=False)
    assert h.structured == diagnostics.residual_structure(resid)["structured"] is True


def test_the_correlated_runs_expectation_is_that_of_correlated_noise():
    """Neighbours of Gaussian noise with correlation rho change sign with
    probability arccos(rho)/pi: an AR(1) series of 200 000 points gives the
    expected count, z near 0."""
    rng = np.random.default_rng(0)
    rho, n = 0.6, 200_000
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = rho * x[i - 1] + np.sqrt(1 - rho * rho) * e[i]
    changes = np.mean(np.sign(x[1:]) != np.sign(x[:-1]))
    assert changes == pytest.approx(np.arccos(rho) / np.pi, abs=0.005)
    f = np.sqrt((1 + rho) / (1 - rho))
    assert abs(diagnostics.runs_test(x, rho, f)["z"]) < 3.0
    assert diagnostics.runs_test(x)["structured"]          # the white-noise test
