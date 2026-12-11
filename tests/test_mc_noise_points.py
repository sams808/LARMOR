"""The Monte-Carlo run draws noise at the level of the residual over the
points the fit used. A synthetic spectrum with a known noise sigma (0.01)
and an unmodelled line that the fit's zones (or the recipe's own window)
leave out: the noise the run uses must be that sigma. Until 0.17 it was the
residual std over window_ppm, or over the whole axis, and the unmodelled
line counted as noise (0.09, nine times too large; findings 08#2 and 09#4 of
the 20-angle audit)."""
from __future__ import annotations

import numpy as np
import pytest

from larmor import autofit
from larmor import models as model_registry
from larmor.recipe import Param, Recipe, SiteModel

SIGMA = 0.01


def _gauss(x, pos, fwhm, amp):
    s = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return amp * np.exp(-0.5 * ((x - pos) / s) ** 2)


def _case():
    rng = np.random.default_rng(3)
    x = np.linspace(50.0, -50.0, 1001)
    # the modelled line at 10 ppm; an unmodelled one at -25 ppm, outside the fit
    y = _gauss(x, 10.0, 6.0, 1.0) + _gauss(x, -25.0, 4.0, 0.5) + rng.normal(0.0, SIGMA, x.size)
    params = {pd.name: Param(value=float(pd.default), vary=bool(pd.vary), min=pd.min, max=pd.max)
              for pd in model_registry.get("gauss_lor").params}
    params["isotropic_chemical_shift_ppm"].value = 10.5
    params["shift_fwhm_ppm"].value = 5.5
    params["amplitude"].value = 0.9
    params["gl"].value = 1.0
    r = Recipe(nucleus="31P", larmor_frequency_MHz=162.0, spin_rate_Hz=0.0,
               sites=[SiteModel(model="gauss_lor", label="A", params=params)])
    return r, x, y


@pytest.mark.parametrize("how", ["zones", "recipe_window"])
def test_monte_carlo_noise_is_measured_on_the_fitted_points(how):
    r, x, y = _case()
    if how == "zones":
        r.fit_zones = [[30.0, -10.0]]
        window = (50.0, -50.0)          # the view range, as the dialog passes it
    else:
        r.fit_window_ppm = (30.0, -10.0)
        window = None                   # batch fits call it without a window
    mc = autofit.monte_carlo_errors(r, x, y, window_ppm=window, n_trials=8, seed=0,
                                    parallel=False)
    # 401 points: the std of the noise itself scatters by about 4 %
    assert mc.noise == pytest.approx(SIGMA, rel=0.15)       # was 0.09
