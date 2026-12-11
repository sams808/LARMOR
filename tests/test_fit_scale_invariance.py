"""A least-squares fit is equivariant under a change of intensity units:
y -> k y moves every amplitude to k A and leaves every other value, every
relative error and the list of parameters at a bound unchanged. Until 0.17
the at-bound test used 1e-3 * max(1, |value|), an absolute 1e-3 below 1: an
amplitude below 1e-3 counted as "on its lower bound 0" whatever the data's
units, was held, lost its error, and the other errors shrank (findings
08#8, 09#6, 10#4 of the 20-angle audit)."""
from __future__ import annotations

import numpy as np
import pytest

from larmor import fit as fitmod
from larmor import models as model_registry
from larmor import paramstatus, quantify
from larmor.recipe import Param, Recipe, SiteModel


def _site(label, pos, fwhm, amp):
    params = {pd.name: Param(value=float(pd.default), vary=bool(pd.vary), min=pd.min, max=pd.max)
              for pd in model_registry.get("gauss_lor").params}
    params["isotropic_chemical_shift_ppm"].value = pos
    params["shift_fwhm_ppm"].value = fwhm
    params["amplitude"].value = amp
    params["gl"].value = 1.0
    return SiteModel(model="gauss_lor", label=label, params=params)


def _gauss(x, pos, fwhm, amp):
    s = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return amp * np.exp(-0.5 * ((x - pos) / s) ** 2)


def _fit_at(k):
    rng = np.random.default_rng(1)
    x = np.linspace(60.0, -60.0, 1201)
    y = _gauss(x, 10.0, 6.0, 1.0) + _gauss(x, -8.0, 8.0, 0.30) + rng.normal(0.0, 0.01, x.size)
    r = Recipe(nucleus="31P", larmor_frequency_MHz=162.0, spin_rate_Hz=0.0,
               sites=[_site("A", 11.0, 5.0, 0.8 * k), _site("B", -9.0, 7.0, 0.25 * k)])
    res = fitmod.fit(r, x, k * y, window_ppm=(40.0, -40.0))
    return r, res


@pytest.mark.parametrize("k", [1e-4, 1e-6])
def test_rescaled_intensities_keep_every_relative_error(k):
    r1, res1 = _fit_at(1.0)
    rk, resk = _fit_at(k)
    assert res1.at_bounds == []
    assert resk.at_bounds == []                 # was [s0.amplitude, s1.amplitude]
    for s1, sk in zip(r1.sites, rk.sites):
        for name in ("isotropic_chemical_shift_ppm", "shift_fwhm_ppm", "amplitude"):
            unit = k if name == "amplitude" else 1.0
            p1, pk = s1.params[name], sk.params[name]
            # values: the solver's termination is not exactly scale-free (at
            # k = 1e-6 it stops 28 evaluations in against 42, up to 0.02
            # standard errors away); the errors are the point here
            assert abs(pk.value / unit - p1.value) < 0.05 * p1.stderr
            assert pk.stderr is not None and pk.stderr > 0      # was 0 for the amplitudes
            assert pk.stderr / unit == pytest.approx(p1.stderr, rel=1e-3)
    rows = {q["label"]: q for q in quantify.quantify(rk, window_ppm=(40.0, -40.0))["rows"]}
    assert rows["A"]["fraction_err_pct"] is not None          # was None (no population error)


def test_bound_side_scales_amplitudes_with_the_recipe():
    # 6e-4 against a largest amplitude of 1e-3 is 60 % of the scale, far from 0
    assert paramstatus.bound_side(6e-4, 0.0, None) == "min"            # the old rule
    assert paramstatus.bound_side(6e-4, 0.0, None, scale=1e-3) is None
    assert paramstatus.bound_side(1e-10, 0.0, None, scale=1e-3) == "min"   # 1e-7 of it
    # a weak line is not a collapsed one: 0.08 % of the largest stays free
    assert paramstatus.bound_side(0.076, 0.0, None, scale=100.0) is None
    assert paramstatus.bound_side(0.0, 0.0, None, scale=0.0) == "min"  # on the bound itself
    r = Recipe(nucleus="31P", larmor_frequency_MHz=162.0,
               sites=[_site("A", 11.0, 5.0, 1e-3), _site("B", -9.0, 7.0, 6e-4)])
    st = paramstatus.recipe_statuses(r)
    assert st[(1, "amplitude")].kind == "free"
    # a width keeps the max(1, |value|) rule: 5e-4 ppm above its bound 0 is at it
    r.sites[1].params["shift_fwhm_ppm"] = Param(5e-4, min=0.0)
    assert paramstatus.recipe_statuses(r)[(1, "shift_fwhm_ppm")].kind == "at_bound"
