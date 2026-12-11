"""Population errors over the fit's full covariance (audit finding 08#1).

An integral is height x shape: when lines overlap, a width or position error
moves the population as much as an amplitude error does, and the two are
correlated. The rows of quantify() took each integral's error from its own
amplitude's standard error with the lines independent, and the family block's
"covariance" basis held integral/amplitude fixed. Reference here: the
scatter of the fitted populations over independent noise realisations of a
known spectrum (three overlapping lines tagged BO3 / BO3 / BO4, white noise
1 % of the maximum). On this ensemble the previous code quoted 0.47, 0.44
and 4.6 times that scatter for the three rows and 1.5 times it for the BO4
family; the full covariance quotes 0.92, 0.93, 0.97 and 0.97 times it
(paper/measurements/audit20/fix/m1c_popcov_check.log; the audit's own 300
realisations: e02_population_error.log).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

os.environ.setdefault("LARMOR_NO_SESSION", "1")

from larmor import fit as fitmod
from larmor import quantify as quantmod
from larmor.engine import make_context, simulate_site
from larmor.recipe import Param, Recipe, SiteModel

N_REAL = 120          # 1/sqrt(2N) = 6.5 % relative precision of a scatter


def _truth() -> Recipe:
    def line(label, fam, pos, fwhm, amp):
        return SiteModel(model="gauss_lor", label=label, family=fam, params={
            "isotropic_chemical_shift_ppm": Param(pos, min=-15, max=30),
            "shift_fwhm_ppm": Param(fwhm, min=0.3, max=30),
            "gl": Param(0.8, min=0, max=1, vary=False),
            "amplitude": Param(amp, min=0)})
    return Recipe(nucleus="11B", larmor_frequency_MHz=192.5, sites=[
        line("BO3 ring", "BO3", 14.0, 5.0, 700.0),
        line("BO3 non-ring", "BO3", 10.0, 6.0, 500.0),
        line("BO4", "BO4", 0.5, 2.5, 1000.0)])


def _clone(r: Recipe) -> Recipe:
    return Recipe.from_dict(json.loads(json.dumps(r.to_dict())))


def _model(r: Recipe, x: np.ndarray) -> np.ndarray:
    ctx = make_context(r, exp_ppm=x)
    y = np.sum([simulate_site(s, ctx) for s in r.sites], axis=0)
    return np.interp(x, ctx.x_ppm, y)


@pytest.fixture(scope="module")
def ensemble():
    x = np.linspace(30.0, -15.0, 700)
    truth = _truth()
    y0 = _model(truth, x)
    sigma = 0.01 * y0.max()
    rng = np.random.default_rng(13)
    fr_rows, fr_errs, fam_bo4, fam_errs, notes = [], [], [], [], set()
    for _ in range(N_REAL):
        rec = _clone(truth)
        fr = fitmod.fit(rec, x, y0 + rng.normal(0.0, sigma, x.size))
        assert not fr.at_bounds
        q = quantmod.quantify(rec, uvars=fitmod.amplitude_uvars(fr.lmfit_result, rec),
                              lmfit_result=fr.lmfit_result)
        fr_rows.append([r["fraction_pct"] for r in q["rows"]])
        fr_errs.append([r["fraction_err_pct"] for r in q["rows"]])
        bo4 = next(f for f in q["families"] if f["family"] == "BO4")
        fam_bo4.append(bo4["fraction_pct"])
        fam_errs.append(bo4["fraction_err_pct"])
        notes.add((q["note"], q["family_basis"], q["family_note"]))
    return (np.array(fr_rows), np.array(fr_errs, float),
            np.array(fam_bo4), np.array(fam_errs, float), notes)


def test_row_population_errors_match_the_scatter_over_noise(ensemble):
    vals, errs, _f, _fe, _n = ensemble
    scatter = vals.std(axis=0, ddof=1)
    quoted = np.median(errs, axis=0)
    # previous code: 0.47, 0.44, 4.6 times the scatter; now 1 within statistics
    assert quoted / scatter == pytest.approx(np.ones(3), abs=0.2)


def test_family_errors_match_the_scatter_over_noise(ensemble):
    _v, _e, fam, fam_err, _n = ensemble
    # previous code: 1.49 times the scatter (amplitude covariance, shape fixed)
    assert np.median(fam_err) / fam.std(ddof=1) == pytest.approx(1.0, abs=0.2)


def test_the_notes_name_the_full_covariance(ensemble):
    *_x, notes = ensemble
    (note, basis, fam_note), = notes
    assert "full covariance" in note and basis == "covariance"
    assert "lineshape parameters" in fam_note and "neglected" not in fam_note


def test_a_stale_covariance_falls_back_to_independent_rows():
    x = np.linspace(30.0, -15.0, 700)
    truth = _truth()
    rec = _clone(truth)
    y = _model(truth, x) + np.random.default_rng(3).normal(0.0, 10.0, x.size)
    fr = fitmod.fit(rec, x, y)
    assert quantmod.integral_uvars(rec, fr.lmfit_result) is not None
    rec.sites[0].params["shift_fwhm_ppm"].value += 0.5      # edited after the fit
    assert quantmod.integral_uvars(rec, fr.lmfit_result) is None
    q = quantmod.quantify(rec, lmfit_result=fr.lmfit_result)
    assert "lines independent" in q["note"]
