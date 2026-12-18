"""The amplitude pre-scale of fit.fit and the at-bound test of collapsed amplitudes.

Found by the start-sensitivity runs of 2026-12-17 (27Al example, far starts):
a start that overlaps the data only where they are negative gave a negative
pre-scale factor, every amplitude (lower bound 0) started clipped to 0, and the
fit stopped at once, "converged" on a zero model with nothing at a bound.
"""
import os

import numpy as np

os.environ.setdefault("LARMOR_NO_SESSION", "1")

from larmor import fit as fitmod
from larmor.recipe import Param, Recipe, SiteModel

X = np.linspace(-50, 50, 600)
#: the data: one Gaussian line (height 2, 1/e half-width 3 at 0) and a negative
#: dip at +20 that a positive line cannot describe
Y = 2.0 * np.exp(-(X / 3) ** 2) - 0.6 * np.exp(-((X - 20) / 6) ** 2)


def _recipe(b0, c0):
    return Recipe(nucleus="1H", larmor_frequency_MHz=100.0, sites=[SiteModel(
        model="function", label="fn", func="exp(-((x - b) / c)**2)", params={
            "amplitude": Param(1.0, min=0.0), "a": Param(0.0, vary=False),
            "b": Param(float(b0)), "c": Param(float(c0), min=0.1)})])


def test_a_negative_prescale_factor_is_not_applied():
    """Start at b = 12, c = 6: it overlaps the dip more than the line, so the
    least-squares factor of the start shape is negative (checked below). From
    the amplitude given, the fit finds the generator's line (b 0, c 3, height 2:
    the dip is 6.7 widths away and moves them by less than the tolerances)."""
    g = np.exp(-((X - 12) / 6) ** 2)
    assert float(Y @ g) / float(g @ g) < 0
    res = fitmod.fit(_recipe(12, 6), X, Y, window_ppm=(50.0, -50.0))
    p = res.recipe.sites[0].params
    assert abs(p["b"].value) < 0.05
    assert abs(p["c"].value - 3.0) < 0.05
    assert abs(p["amplitude"].value - 2.0) < 0.05
    assert res.at_bounds == []


def test_an_amplitude_that_collapsed_to_zero_is_at_its_bound():
    """Data that are nowhere positive (the dip alone): y . g <= 0 for every
    positive shape g, so whatever b and c do, the bounded optimum is amplitude
    0. With every amplitude near 0 the largest one left is near 0 too; the
    starting amplitude keeps the at-bound test's scale."""
    y = Y - 2.0 * np.exp(-(X / 3) ** 2)
    assert y.max() <= 0
    res = fitmod.fit(_recipe(20, 6), X, y, window_ppm=(50.0, -50.0))
    amp = res.recipe.sites[0].params["amplitude"].value
    assert amp < 1e-6
    assert "s0.amplitude" in res.at_bounds
