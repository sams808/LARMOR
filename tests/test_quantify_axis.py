"""quantify() populations against analytic areas.

A Gaussian of peak height A and FWHM w has area A w sqrt(pi / (4 ln 2)). Until
0.17 every line was integrated on the default axis (-300 .. 300 ppm on 2048
points): the 0.2 ppm line below was sampled at 0.29 ppm and the line at
-600 ppm counted 0 % (paper/measurements/audit20, findings 06#1, 07#0).
"""
import numpy as np
import pytest

from larmor.quantify import quantify, window_containing_tails
from larmor.recipe import Param, Recipe, SiteModel

K = np.sqrt(np.pi / (4.0 * np.log(2.0)))


def _gauss(label, pos, fwhm, amp):
    return SiteModel(model="gauss_lor", label=label, params={
        "isotropic_chemical_shift_ppm": Param(pos), "shift_fwhm_ppm": Param(fwhm),
        "amplitude": Param(amp), "gl": Param(1.0)})


LINES = [("narrow", 0.0, 0.2, 1.0), ("broad", 50.0, 5.0, 0.1), ("far", -600.0, 4.0, 0.2)]


def _recipe():
    return Recipe(nucleus="27Al", larmor_frequency_MHz=130.318, spin_rate_Hz=0.0,
                  sites=[_gauss(*ln) for ln in LINES])


def test_populations_match_the_analytic_areas():
    q = quantify(_recipe(), window_ppm=(100.0, -700.0))
    areas = np.array([a * w * K for _, _, w, a in LINES])
    want = 100.0 * areas / areas.sum()
    got = np.array([r["fraction_pct"] for r in q["rows"]])
    assert got == pytest.approx(want, abs=0.05)
    for r, (_, _, w, a) in zip(q["rows"], LINES):
        assert r["integral"] == pytest.approx(a * w * K, rel=2e-3)


def test_tails_window_holds_a_line_beyond_300_ppm():
    hi, lo, _ = window_containing_tails(_recipe())
    assert lo < -600.0 - 4.0 and hi > 50.0 + 5.0
