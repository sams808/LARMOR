"""2D (MQMAS) fits of a line whose F1 tail runs past the edge of the measured map.

Invariance: with an exact model and no noise, the fitted parameters must not
depend on where the experiment's F1 axis stops. Before twod.data_weight the
kernel points beyond the data (the kernel F1 window is padded 15 %) were
compared with zeros, so cropping the map through a line's tail moved the
fitted C_Q, delta_iso and F1 reference beta, and the objective jumped every
time beta carried a kernel row across the edge (an 11B BO4 site of the
pCABS2-4 3QMAS map: paper/measurements/smallcq2/bo4_beta_profile.py).
"""
import numpy as np
import pytest

from larmor import twod
from larmor.recipe import Param, Recipe, SiteModel

NUC, LARMOR = "11B", 160.462           # SF of the pCABS2-4 11B 3QMAS maps
TRUTH = {"isotropic_chemical_shift_ppm": 0.4, "sigma_Cq_MHz": 0.13,
         "shift_fwhm_ppm": 2.9, "line_fwhm_ppm": 1.3}


def _kernel(f1, f2):
    return twod.Kernel2D(f2_ppm=np.asarray(f2, float), f1_ppm=np.asarray(f1, float),
                         K=np.zeros((1, f1.size, f2.size)), cq_grid_MHz=np.array([1.0]),
                         eta_grid=np.array([0.0]),
                         f1_cs_scale=twod.f1_cs_scale(NUC, LARMOR, "3QMAS"),
                         nucleus=NUC, larmor_MHz=LARMOR, method="3QMAS")


def _site(values, free=True):
    return SiteModel(model="czjzek", label="BO4", params={
        "isotropic_chemical_shift_ppm": Param(values["isotropic_chemical_shift_ppm"]),
        "sigma_Cq_MHz": Param(values["sigma_Cq_MHz"], min=0.005, max=1.0),
        "shift_fwhm_ppm": Param(values["shift_fwhm_ppm"], min=0.05, max=10.0),
        "line_fwhm_ppm": Param(values["line_fwhm_ppm"], min=0.01, max=5.0),
        "amplitude": Param(1.0)})


@pytest.fixture(scope="module")
def maps():
    f2 = np.arange(-6.0, 6.0001, 0.1)
    f1 = np.arange(-6.0, 8.0001, 0.25)
    z = twod.simulate_site_2d(_site(TRUTH), _kernel(f1, f2))
    full = twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=z / z.max(), nucleus=NUC, larmor_MHz=LARMOR)
    cut = full.region(f1_range=(-2.2, 8.0))
    # the cut goes through the line: its F1 tail at the new edge is > 5 % of the peak
    row = np.argmin(np.abs(f1 - cut.f1_ppm.min()))
    assert full.z[row].max() > 0.05
    return full, cut


def _fit(data):
    kernel = _kernel(np.arange(-4.0, 8.0001, 0.1), data.f2_ppm)   # padded past the cut
    start = {"isotropic_chemical_shift_ppm": 0.6, "sigma_Cq_MHz": 0.18,
             "shift_fwhm_ppm": 2.5, "line_fwhm_ppm": 1.0}
    rec = Recipe(nucleus=NUC, larmor_frequency_MHz=LARMOR, spin_rate_Hz=30000.0,
                 sites=[_site(start)])
    rec.mqmas_f1_ref_ppm = 0.0
    rec.mqmas_f1_ref_vary = True
    r = twod.fit_2d(rec, data, kernel=kernel)
    p = r.recipe.sites[0].params
    return {k: p[k].value for k in TRUTH}, r.recipe.mqmas_f1_ref_ppm


def test_fit_does_not_depend_on_where_the_f1_axis_stops(maps):
    full, cut = maps
    for data in (full, cut):
        v, beta = _fit(data)
        assert abs(beta) < 0.01
        assert abs(v["isotropic_chemical_shift_ppm"] - 0.4) < 0.01
        assert abs(v["sigma_Cq_MHz"] / 0.13 - 1.0) < 0.02
        assert abs(v["shift_fwhm_ppm"] / 2.9 - 1.0) < 0.02
        assert abs(v["line_fwhm_ppm"] / 1.3 - 1.0) < 0.03


def test_data_weight_is_zero_off_the_data_and_continuous_at_the_edge(maps):
    _full, cut = maps
    lo, step = cut.f1_ppm.min(), cut.f1_ppm[1] - cut.f1_ppm[0]
    f1 = lo + np.array([-0.3, -1e-9, 0.0, 0.25, 0.5, 1.0, 2.0]) * step
    w = twod.data_weight(cut, f1, np.zeros_like(f1))
    np.testing.assert_allclose(w, [0.0, 0.0, 0.0, 0.25, 0.5, 1.0, 1.0], atol=1e-6)
    # outside the F2 range: no experiment value either
    assert twod.data_weight(cut, np.array([2.0]), np.array([7.0]))[0] == 0.0
