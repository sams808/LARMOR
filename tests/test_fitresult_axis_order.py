"""FitResult.x_ppm, y_exp and y_fit describe the same points.

``fit.fit`` simulates on the data's own axis sorted ascending
(``engine.make_context``), so ``x_ppm`` and ``y_fit`` are ascending. Until
0.17 ``y_exp`` was the caller's array unchanged: for a descending input (the
order a Bruker file is read in) ``plot(res.x_ppm, res.y_exp)`` drew the data
mirrored about the centre of the axis, under a correctly placed fit (found
2026-12-08 while plotting a fit for a figure).

Independent reference: the input data themselves. Whatever order FitResult
uses, the experimental value it pairs with each ppm must be the value the
caller gave at that ppm.
"""
from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("LARMOR_NO_SESSION", "1")

from larmor import fit as fitmod
from larmor.recipe import Param, Recipe, SiteModel


def _asymmetric_data(x):
    # two lines of different height so that a mirrored copy differs from the original
    g = lambda c, w: np.exp(-0.5 * ((x - c) / w) ** 2)   # noqa: E731
    return 1.0 * g(10.0, 2.0) + 0.4 * g(-20.0, 3.0)


def _recipe():
    return Recipe(nucleus="1H", larmor_frequency_MHz=400.0, spin_rate_Hz=0.0, sites=[
        SiteModel(model="gauss_lor", label="a", params={
            "isotropic_chemical_shift_ppm": Param(9.0),
            "shift_fwhm_ppm": Param(5.0, min=0.5, max=20.0),
            "amplitude": Param(1.0), "gl": Param(0.0, vary=False)}),
        SiteModel(model="gauss_lor", label="b", params={
            "isotropic_chemical_shift_ppm": Param(-19.0),
            "shift_fwhm_ppm": Param(7.0, min=0.5, max=20.0),
            "amplitude": Param(0.4), "gl": Param(0.0, vary=False)})])


def test_y_exp_is_paired_with_x_ppm_for_a_descending_axis():
    x = np.linspace(60.0, -60.0, 1201)                  # descending, as read from a Bruker file
    y = _asymmetric_data(x)
    res = fitmod.fit(_recipe(), x, y)
    xr = np.asarray(res.x_ppm, float)
    ye = np.asarray(res.y_exp, float)
    assert xr.size == ye.size == np.asarray(res.y_fit).size
    # the experimental value FitResult pairs with each of its ppm points is the caller's value there
    np.testing.assert_allclose(ye, _asymmetric_data(xr), atol=1e-12)
    # and the fit sits on the same points: its maximum is at the taller line, +10 ppm
    assert abs(xr[int(np.argmax(res.y_fit))] - 10.0) < 0.5


def test_the_three_arrays_do_not_depend_on_the_input_order():
    """Invariance: the same points handed in ascending, descending or
    shuffled give the same FitResult arrays (the fit sees the same data)."""
    x = np.linspace(60.0, -60.0, 601)
    y = _asymmetric_data(x)
    out = []
    perm = np.random.default_rng(3).permutation(x.size)
    for xi, yi in ((x, y), (x[::-1], y[::-1]), (x[perm], y[perm])):
        res = fitmod.fit(_recipe(), xi, yi)
        out.append((np.asarray(res.x_ppm), np.asarray(res.y_exp), np.asarray(res.y_fit)))
    for xr, ye, yf in out[1:]:
        np.testing.assert_array_equal(xr, out[0][0])
        np.testing.assert_array_equal(ye, out[0][1])
        np.testing.assert_allclose(yf, out[0][2], rtol=1e-6, atol=1e-9)
