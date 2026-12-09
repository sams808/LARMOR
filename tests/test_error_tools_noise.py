"""The χ² profile's open bounds and the correlated-noise Monte Carlo.

Synthetic spectra of one broad Gaussian line with noise made by the
processing model of the shipped 27Al example (see test_fit_noise.py, whose
helpers are reused). References: the delta-χ² 1σ interval of a linear
parameter equals its covariance error; the true scatter of fitted values
over independent processed-noise realisations.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("LARMOR_NO_SESSION", "1")

from larmor import autofit, fit as fitmod, noisecorr
from larmor.recipe import Param, SiteModel

from test_fit_noise import PN, TRUE, _axis, _noise, _recipe, _truth


# ------------------------------------------------------------------ profile
def test_profile_reports_an_open_side_and_a_rescan_that_closes_it():
    """Amplitude of a fixed-shape line is linear: its profile 1σ interval is
    ±stderr. A scan of ±0.2 stderr cannot reach it: both sides open, read as
    open bounds, with a wider, finer rescan proposed -- which brackets
    ±stderr."""
    x = _axis()
    y = _truth(x) + np.random.default_rng(7).normal(0.0, 2.0, x.size)
    r = _recipe()
    fitmod.fit(r, x, y)
    err = r.sites[0].params["amplitude"].stderr
    prof = autofit.error_profile(r, x, y, site=0, param="amplitude", n_points=5,
                                 span=0.2, parallel=False)
    assert prof.ci68 == (None, None) and prof.open_side == "both"
    assert "not bounded on either side" in prof.summary and "[1σ" not in prof.summary
    assert any("open bound" in n and "wider and finer" in n for n in prof.notes)
    assert prof.rescan == {"span": 2.0, "n_points": 31}
    again = autofit.error_profile(r, x, y, site=0, param="amplitude", parallel=False,
                                  **prof.rescan)
    lo, hi = again.ci68
    assert lo is not None and hi is not None and again.rescan is None
    assert (hi - lo) / 2 == pytest.approx(err, rel=0.1)


def test_profile_side_at_the_parameters_bound_is_named():
    """A second line barely in the data (fitted amplitude ~0.1 ± 0.3, min 0):
    χ² at amplitude 0 is less than 1σ above the minimum, so the profile has
    no lower crossing -- the scan starts at the bound, and the note says the
    data do not bound it there instead of asking for a wider scan."""
    x = _axis()
    ghost = np.exp(-0.5 * ((x - 120.0) / (10.0 / 2.3548)) ** 2)
    y = _truth(x) + np.random.default_rng(8).normal(0.0, 2.0, x.size) - 0.3 * ghost
    r = _recipe()
    r.sites.append(SiteModel(model="gauss_lor", label="ghost", params={
        "isotropic_chemical_shift_ppm": Param(120.0, vary=False),
        "shift_fwhm_ppm": Param(10.0, vary=False),
        "amplitude": Param(0.5, min=0.0), "gl": Param(1.0, vary=False)}))
    fitmod.fit(r, x, y)
    a = r.sites[1].params["amplitude"]
    assert 0.0 < a.value < a.stderr                  # less than 1σ from the bound
    prof = autofit.error_profile(r, x, y, site=1, param="amplitude", n_points=15,
                                 span=3.0, parallel=False)
    assert prof.values.min() == 0.0 and prof.ci68[0] is None and prof.ci68[1] is not None
    assert prof.at_param_bound == ("lower",) and prof.open_side == "lower"
    assert any("parameter's own minimum" in n for n in prof.notes)
    assert not any("wider and finer" in n for n in prof.notes) and prof.rescan is None
    assert "1σ: ≤" in prof.summary


def test_profile_summary_wording_for_one_open_side():
    p = autofit.ErrorProfile(site=1, param="isotropic_chemical_shift_ppm",
                             values=np.linspace(17.4, 29.8, 15), chi2=np.ones(15),
                             best_value=22.75, chi2_min=1.0, ci68=(22.8, None),
                             ci95=(None, None))
    assert p.open_side == "upper"
    assert p.summary == ("s1.isotropic_chemical_shift_ppm = 22.75; 1σ: ≥ 22.8 "
                         "(upper side not bounded within the scan, which ends at 29.8)")


# -------------------------------------------------------------- Monte Carlo
def test_correlated_monte_carlo_matches_the_true_scatter(monkeypatch):
    """White-noise Monte Carlo on processed noise is too narrow by f; with
    correlated noise (the processing prediction) its σ is the scatter of the
    fitted values over independent processed-noise realisations."""
    monkeypatch.setattr(noisecorr, "predict_for_recipe", lambda rec, x=None: (PN, ""))
    x = _axis()
    clean = _truth(x)
    rng = np.random.default_rng(9)
    vals = []
    for _ in range(80):
        r = _recipe()
        fitmod.fit(r, x, clean + _noise(rng, 2.0), compute_errorbars=False)
        vals.append([r.sites[0].params[k].value for k in TRUE])
    scatter = np.std(np.array(vals), axis=0)
    y = clean + _noise(rng, 2.0)
    r = _recipe()
    fitmod.fit(r, x, y)
    mc_w = autofit.monte_carlo_errors(r, x, y, n_trials=80, seed=1, parallel=False)
    mc_c = autofit.monte_carlo_errors(r, x, y, n_trials=80, seed=1, parallel=False,
                                      noise_model="correlated")
    sw = np.array([p.std for p in mc_w.params])
    sc = np.array([p.std for p in mc_c.params])
    assert mc_w.noise_model == "white" and mc_c.noise_model == "correlated"
    assert "processing" in mc_c.summary
    assert np.all((scatter / sw > 1.9) & (scatter / sw < 3.4)), scatter / sw
    assert np.all((scatter / sc > 0.75) & (scatter / sc < 1.33)), scatter / sc
    with pytest.raises(ValueError):
        autofit.monte_carlo_errors(r, x, y, n_trials=2, noise_model="pink")


def test_correlated_monte_carlo_falls_back_to_the_residual():
    x = _axis()
    y = _truth(x) + _noise(np.random.default_rng(10), 2.0)
    r = _recipe()
    fitmod.fit(r, x, y)
    mc = autofit.monte_carlo_errors(r, x, y, n_trials=4, seed=0, parallel=False,
                                    noise_model="correlated")
    assert "residual" in mc.noise_note and mc.n_ok == 4
