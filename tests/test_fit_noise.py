"""Correlated noise in fit.fit: the residual report, fit every k-th point,
correlation-corrected standard errors.

The reference is the truth of synthetic spectra: one broad Gaussian line
plus noise made here by the processing model (complex white noise on 400
FID points x EM 100 Hz, zero-filled to 2048, FFT, real part -- the
processing of the shipped 27Al example). Over many realisations the true
scatter of a fitted value is measured and compared with the error each
option reports (scatter / median reported error = 1 when the error is
right). The coverage study of 2026-12-08 measured 2.45-2.76 for the plain
covariance error on that processing, and 1.11-1.26 when every 5th point
is fitted; the same ranges are expected here.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("LARMOR_NO_SESSION", "1")

from larmor import fit as fitmod, noisecorr
from larmor.recipe import Param, Recipe, SiteModel

N, SI, NC, SW, LB = 2048, 2048, 400, 1e5, 100.0
TRUE = {"isotropic_chemical_shift_ppm": 0.0, "shift_fwhm_ppm": 40.0, "amplitude": 100.0}
PN = noisecorr.predict(td=2 * 1024, tdeff=2 * NC, si=SI, sw_hz=SW, wdw="EM", lb_hz=LB)


def _axis():
    return np.linspace(200.0, -200.0, N)                # descending, 0.1955 ppm / point


def _recipe(**over):
    p = dict(TRUE, **over)
    return Recipe(nucleus="1H", larmor_frequency_MHz=400.0, sites=[
        SiteModel(model="gauss_lor", label="a", params={
            "isotropic_chemical_shift_ppm": Param(p["isotropic_chemical_shift_ppm"]),
            "shift_fwhm_ppm": Param(p["shift_fwhm_ppm"], min=1.0, max=200.0),
            "amplitude": Param(p["amplitude"]), "gl": Param(1.0, vary=False)})])


def _truth(x):
    s = TRUE["shift_fwhm_ppm"] / 2.3548
    return TRUE["amplitude"] * np.exp(-0.5 * ((x - TRUE["isotropic_chemical_shift_ppm"]) / s) ** 2)


def _noise(rng, sigma):
    """The processing model, written here (not with noisecorr)."""
    w = np.exp(-np.pi * LB * np.arange(NC) / SW)
    z = np.zeros(SI, complex)
    z[:NC] = (rng.normal(size=NC) + 1j * rng.normal(size=NC)) * w
    s = np.fft.fft(z).real
    return sigma * s / np.sqrt(np.sum(w ** 2))


def _scatter_over_width(n_real, sigma=2.0, **fit_kw):
    x = _axis()
    clean = _truth(x)
    rng = np.random.default_rng(20261209)
    vals, errs = [], []
    for _ in range(n_real):
        r = _recipe()
        fitmod.fit(r, x, clean + _noise(rng, sigma), **fit_kw)
        p = r.sites[0].params
        vals.append([p[k].value for k in TRUE])
        errs.append([p[k].stderr for k in TRUE])
    vals, errs = np.array(vals), np.array(errs, float)
    rms = np.sqrt(np.mean((vals - np.array(list(TRUE.values()))) ** 2, axis=0))
    return rms / np.median(errs, axis=0)


def test_fit_every_k_is_a_fit_of_those_points():
    """fit_every=k evaluates the residual on every k-th window point in ppm
    order: the same fit as handing those points in directly."""
    x = _axis()
    y = _truth(x) + _noise(np.random.default_rng(1), 2.0)
    r1 = _recipe(isotropic_chemical_shift_ppm=1.0)
    res1 = fitmod.fit(r1, x, y, window_ppm=(150.0, -150.0), fit_every=5)
    sel, _hi, _lo = fitmod.fit_points(r1, x, (150.0, -150.0), 5)
    xs = x[sel]
    assert sel.sum() == int(np.ceil(((x >= -150) & (x <= 150)).sum() / 5))
    assert np.allclose(np.diff(np.sort(xs)), 5 * abs(x[1] - x[0]))
    r2 = _recipe(isotropic_chemical_shift_ppm=1.0)
    fitmod.fit(r2, xs, y[sel], window_ppm=(150.0, -150.0))
    for k in TRUE:
        assert r1.sites[0].params[k].value == pytest.approx(r2.sites[0].params[k].value, rel=1e-6, abs=1e-9)
        assert r1.sites[0].params[k].stderr == pytest.approx(r2.sites[0].params[k].stderr, rel=1e-4)
    assert res1.fit_every == 5 and r1.fit_noise["fit_every"] == 5
    # the full model curve still spans the whole axis
    assert res1.x_ppm.size == x.size
    # the recipe field does the same as the argument, and survives a save
    r3 = _recipe(isotropic_chemical_shift_ppm=1.0)
    r3.fit_every = 5
    fitmod.fit(r3, x, y, window_ppm=(150.0, -150.0))
    assert r3.sites[0].params["amplitude"].value == pytest.approx(
        r1.sites[0].params["amplitude"].value, rel=1e-9)
    back = Recipe.from_dict(r3.to_dict())
    assert back.fit_every == 5 and back.fit_noise["fit_every"] == 5
    assert "fit_every" not in _recipe().to_dict()        # the default is not written


def test_residual_correlation_is_reported_and_matches_the_data():
    """The reported lag-1 equals the ACF of data - model computed here."""
    x = _axis()
    y = _truth(x) + _noise(np.random.default_rng(2), 2.0)
    r = _recipe()
    res = fitmod.fit(r, x, y)
    e = (y - np.interp(x, res.x_ppm, res.y_fit))[::-1]           # ascending ppm
    e = e - e.mean()
    lag1 = np.dot(e[:-1], e[1:]) / np.dot(e, e)
    assert res.residual_correlation.lag1 == pytest.approx(lag1, abs=1e-9)
    assert res.residual_correlation.lag1 == pytest.approx(PN.lag1(), abs=0.03)
    assert r.fit_noise["residual"]["lag1"] == pytest.approx(lag1, abs=1e-9)
    assert any("lag-1 autocorrelation" in t for t in res.noise_lines())
    assert res.stderr_factor is None and r.fit_noise["stderr_factor"] is None


def test_covariance_errors_are_too_small_by_the_predicted_factor():
    """Plain covariance errors on processed noise: scatter/width = f (2.45-2.76
    measured in the coverage study for this processing; f = 2.64 predicted
    in the smooth-Jacobian limit)."""
    ratio = _scatter_over_width(120)
    assert np.all((ratio > 2.0) & (ratio < 3.2)), ratio


def test_fit_every_k_brings_the_errors_close_to_the_scatter():
    """Every 5th point (k = round(SI / 400)): scatter/width 1.11-1.26 in the
    coverage study; predicted 1.18."""
    assert PN.suggested_step == 5
    ratio = _scatter_over_width(120, fit_every=5)
    assert np.all((ratio > 0.85) & (ratio < 1.45)), ratio


def test_corrected_errors_from_the_residual_match_the_scatter():
    ratio = _scatter_over_width(120, stderr_correction="residual")
    assert np.all((ratio > 0.8) & (ratio < 1.25)), ratio


def test_corrected_errors_from_the_processing_match_the_scatter(monkeypatch):
    """The processing source, with the prediction this synthetic processing
    has (the data have no acqus/procs, so predict_for_recipe is replaced)."""
    monkeypatch.setattr(noisecorr, "predict_for_recipe", lambda rec, x=None: (PN, ""))
    ratio = _scatter_over_width(120, stderr_correction="processing")
    assert np.all((ratio > 0.8) & (ratio < 1.25)), ratio


def test_correction_scales_every_error_and_says_so(monkeypatch):
    """One fit, plain and corrected: every stderr, the covariance and the
    correlated amplitude used for populations scale by the same factor; the
    correlations do not change; the recipe says what was done."""
    monkeypatch.setattr(noisecorr, "predict_for_recipe", lambda rec, x=None: (PN, ""))
    x = _axis()
    y = _truth(x) + _noise(np.random.default_rng(5), 2.0)
    r0, r1 = _recipe(), _recipe()
    res0 = fitmod.fit(r0, x, y)
    res1 = fitmod.fit(r1, x, y, stderr_correction="processing")
    f = PN.inflation(1)
    assert res1.stderr_factor == pytest.approx(f)
    for k in TRUE:
        assert r1.sites[0].params[k].value == pytest.approx(r0.sites[0].params[k].value, rel=1e-12)
        assert r1.sites[0].params[k].stderr == pytest.approx(f * r0.sites[0].params[k].stderr, rel=1e-9)
    np.testing.assert_allclose(res1.lmfit_result.covar, f ** 2 * res0.lmfit_result.covar, rtol=1e-9)
    u0 = fitmod.amplitude_uvars(res0.lmfit_result, r0)[0]
    u1 = fitmod.amplitude_uvars(res1.lmfit_result, r1)[0]
    assert u1.std_dev == pytest.approx(f * u0.std_dev, rel=1e-9)
    assert any(n.startswith(fitmod.STDERR_NOTE_PREFIX) for n in r1.notes)
    assert not any(n.startswith(fitmod.STDERR_NOTE_PREFIX) for n in r0.notes)
    assert r1.fit_noise["stderr_correction"] == "processing"
    # a refit without the correction removes the note
    fitmod.fit(r1, x, y, stderr_correction="")
    assert not any(n.startswith(fitmod.STDERR_NOTE_PREFIX) for n in r1.notes)
    with pytest.raises(ValueError):
        fitmod.fit(_recipe(), x, y, stderr_correction="bogus")


def test_unavailable_processing_correction_leaves_the_errors_and_says_why():
    x = _axis()
    y = _truth(x) + _noise(np.random.default_rng(6), 2.0)
    r0, r1 = _recipe(), _recipe()
    fitmod.fit(r0, x, y)
    res = fitmod.fit(r1, x, y, stderr_correction="processing")
    assert res.stderr_factor is None
    assert r1.sites[0].params["amplitude"].stderr == pytest.approx(
        r0.sites[0].params["amplitude"].stderr, rel=1e-12)
    assert any(n.startswith("correlation-corrected errors (processing) not available")
               for n in r1.notes)
