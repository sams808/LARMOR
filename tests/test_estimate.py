"""Starting values measured from the spectrum, and the engine limits that
made a broad-line fit impossible before them."""
import warnings

import numpy as np
import pytest

from larmor import engine, estimate
from larmor.recipe import Param, Recipe, SiteModel

warnings.filterwarnings("ignore")


def _quad(nucleus, mhz, cq, eta=0.6, width=50.0, pos=0.0):
    return Recipe(nucleus=nucleus, larmor_frequency_MHz=mhz, spin_rate_Hz=0.0,
                  sites=[SiteModel(model="quad_ct", label="q", params={
                      "isotropic_chemical_shift_ppm": Param(pos),
                      "Cq_MHz": Param(cq), "eta": Param(eta),
                      "shift_fwhm_ppm": Param(width), "amplitude": Param(1.0)})])


def test_kernel_window_follows_the_data():
    """THE bug behind 'my model is a flat line': the Czjzek kernel was built
    on a FIXED 150 kHz window, which is only 696 ppm at 216 MHz. A site
    outside it rendered as exactly zero."""
    x_wide = np.linspace(-6000.0, 6000.0, 4001)
    sw, ref = engine.kernel_window(x_wide, 216.0)
    assert sw > engine.KERNEL_MIN_SW_HZ
    assert sw / 216.0 >= 12000.0                      # covers the axis in ppm
    # the window is centred on 0 ppm (the kernel's delta_iso) and holds the
    # data window translated by any position inside it: +-1.25 spans, never
    # below the historical 150 kHz
    sw2, ref2 = engine.kernel_window(np.linspace(-100.0, 200.0, 1000), 130.3)
    assert (sw2, ref2) == (engine.KERNEL_MIN_SW_HZ, 0.0)
    sw3, ref3 = engine.kernel_window(np.linspace(600.0, 1100.0, 1000), 130.3)
    assert ref3 == 0.0 and sw3 / 130.3 >= 2 * 1.25 * 500.0


def test_a_wide_czjzek_site_is_not_rendered_as_zero():
    """A real 81Br site at 617 ppm fell outside the kernel's own -318..378 ppm
    window and came back all zeros -- the flat red line the user saw."""
    x = np.linspace(-6000.0, 6000.0, 3001)
    rec = Recipe(nucleus="81Br", larmor_frequency_MHz=216.0, spin_rate_Hz=0.0,
                 sites=[SiteModel(model="ext_czjzek", label="A", params={
                     "isotropic_chemical_shift_ppm": Param(617.0),
                     "Cq_MHz": Param(5.0), "eta": Param(0.2), "eps": Param(0.3),
                     "shift_fwhm_ppm": Param(50.0), "line_fwhm_ppm": Param(10.0),
                     "amplitude": Param(1.0)})])
    _, y, _ = engine.simulate(rec, exp_ppm=x)
    assert y.max() > 0.0
    # and the width must keep responding to Cq instead of saturating at the
    # kernel's edge (it stopped at ~694 ppm however large Cq got)
    widths = []
    for cq in (10.0, 20.0, 30.0):
        rec.sites[0].params["Cq_MHz"] = Param(cq)
        gx, yy, _ = engine.simulate(rec, exp_ppm=x)
        widths.append(estimate.band_width_ppm(gx, yy)[1])
    assert widths[1] > 1.3 * widths[0] and widths[2] > 1.2 * widths[1]


def test_cq_ceiling_reaches_the_heavy_halides():
    """40 MHz was below what a real 81Br glass needs (~34), so the ceiling
    sat on top of the answer."""
    from larmor.models.base import REGISTRY
    for name in ("ext_czjzek", "quad_ct", "quad_csa", "quad_first"):
        cq = next(p for p in REGISTRY[name].params if p.name == "Cq_MHz")
        assert cq.max >= 100.0, name


def test_diff_step_is_coarse_for_simulated_models_only():
    """A grid-simulated model's Jacobian is quantisation noise at scipy's
    ~1e-8 step; a closed-form one is smooth and wants the default."""
    from larmor.fit import diff_step_for
    assert diff_step_for(_quad("81Br", 216.0, 20.0)) == pytest.approx(1e-3)
    analytic = Recipe(nucleus="1H", larmor_frequency_MHz=400.0, sites=[
        SiteModel(model="gauss_lor", label="g", params={
            "isotropic_chemical_shift_ppm": Param(0.0),
            "shift_fwhm_ppm": Param(1.0), "gl": Param(0.5),
            "amplitude": Param(1.0)})])
    assert diff_step_for(analytic) is None


def test_band_width_measures_the_band_not_a_horn():
    x = np.linspace(-200.0, 200.0, 4001)
    y = np.exp(-((x - 30.0) / 20.0) ** 2)
    centre, fwhm = estimate.band_width_ppm(x, y)
    assert centre == pytest.approx(30.0, abs=1.0)
    assert fwhm == pytest.approx(2 * 20.0 * np.sqrt(np.log(2)), rel=0.05)
    # a low fraction reports the BREADTH, which is what a powder pattern needs
    assert estimate.band_width_ppm(x, y, frac=0.10)[1] > fwhm


def test_start_values_land_in_the_right_ballpark():
    """The point of seeding from data: a broad 81Br pattern must not start
    from a 5 MHz needle. Within a factor of ~2 is enough for the fit."""
    x = np.linspace(-6000.0, 6000.0, 4001)
    _, y, _ = engine.simulate(_quad("81Br", 216.0, 30.0, width=150.0), exp_ppm=x)
    got = estimate.start_values("quad_ct", x, y, "81Br", 216.0)
    assert 15.0 < got["Cq_MHz"] < 60.0            # the truth is 30
    # an analytic model just takes the observed width
    g = estimate.start_values("gauss_lor", x, y, "81Br", 216.0)
    assert g["shift_fwhm_ppm"] == pytest.approx(
        estimate.band_width_ppm(x, y)[1], rel=1e-6)
    # a flat/empty trace asks for nothing rather than inventing a number
    assert estimate.start_values("quad_ct", x, np.zeros_like(x), "81Br", 216.0) == {}


@pytest.mark.slow
def test_czjzek_grid_ceiling_follows_the_requested_sigma():
    """Fixing the kernel's spectral window was not enough: its (Cq, eta) GRID
    also stopped at 25 MHz, so a Czjzek distribution with weight above that
    saturated -- 81Br stuck at ~1013 ppm however large sigma got, against
    1488 ppm of real data. (Builds three static 81Br kernels at the 10-sigma
    headroom -- 50/100/200 MHz ladder steps, ~1 min -- hence slow.)"""
    # steps below 25 MHz exist for the narrow-width path only
    # (models/quadrupolar.py NARROW_CQ_MAX_MHZ); the full-window kernel
    # keeps its 25 MHz floor (STANDARD_CQ_FLOOR_MHZ)
    assert engine.kernel_cq_max(10.0) == 10.0
    assert engine.kernel_cq_max(12.0) == 25.0
    assert engine.kernel_cq_max(30.0) == 50.0
    assert engine.kernel_cq_max(300.0) == 400.0

    x = np.linspace(-8000.0, 8000.0, 4001)

    def width(sigma):
        rec = Recipe(nucleus="81Br", larmor_frequency_MHz=216.0,
                     spin_rate_Hz=0.0,
                     sites=[SiteModel(model="czjzek", label="c", params={
                         "isotropic_chemical_shift_ppm": Param(0.0),
                         "sigma_Cq_MHz": Param(float(sigma)),
                         "shift_fwhm_ppm": Param(50.0),
                         "line_fwhm_ppm": Param(0.0),
                         "amplitude": Param(1.0)})])
        gx, gy, _ = engine.simulate(rec, exp_ppm=x)
        return estimate.band_width_ppm(gx, gy)[1]

    w5, w10, w20 = width(5.0), width(10.0), width(20.0)
    assert w10 > 1.5 * w5                      # kept growing past the old wall
    assert w20 > 1.5 * w10
    assert w10 > 1400.0                        # can now reach real 81Br widths


def _ct_data(nucleus, larmor, cq, rate, span, width):
    from larmor.recipe import Param, Recipe, SiteModel
    from larmor import engine
    p = {"isotropic_chemical_shift_ppm": Param(0.0), "Cq_MHz": Param(cq),
         "eta": Param(0.5), "shift_fwhm_ppm": Param(width),
         "amplitude": Param(1.0)}
    r = Recipe(nucleus=nucleus, larmor_frequency_MHz=larmor, spin_rate_Hz=rate,
               sites=[SiteModel("quad_ct", "s", p)])
    gx, y, _ = engine.simulate(r, exp_ppm=np.linspace(-span, span, 4001))
    return gx, y


def test_seed_probe_respects_the_experiment_spin_rate():
    """The width->Cq probe used to be hard-coded static, under-seeding MAS
    data. Spinning faster than the static CT breadth (27Al, Cq 5 MHz at
    130.3 MHz: about 9 kHz static, 30 kHz MAS) narrows the second-order
    pattern, so the same breadth needs a larger Cq: MAS data seeded at its
    own rate must land near the true coupling, the static probe well below."""
    gx, y = _ct_data("27Al", 130.318, 5.0, 30000.0, 400.0, 2.0)
    mas_seed = estimate.start_values("quad_ct", gx, y, "27Al", 130.318,
                                     spin_rate_Hz=30000.0)
    static_seed = estimate.start_values("quad_ct", gx, y, "27Al", 130.318,
                                        spin_rate_Hz=0.0)
    assert mas_seed["Cq_MHz"] == pytest.approx(5.0, rel=0.15)
    assert static_seed["Cq_MHz"] < 0.7 * mas_seed["Cq_MHz"]


def test_seed_probe_slow_spinning_follows_the_static_envelope():
    """Spinning far slower than the CT breadth (81Br, Cq 30 MHz at 216 MHz:
    about 840 kHz static, 20 kHz MAS) breaks the pattern into a sideband
    manifold whose envelope follows the static powder pattern (Maricq and
    Waugh, J. Chem. Phys. 70, 3300 (1979)), so the MAS probe must give the
    static seed. Before 0.17 the probe kept a fixed number of sidebands that
    covered only part of the manifold, measured a breadth 2.5 times too
    small and seeded the coupling far too high."""
    gx, y = _ct_data("81Br", 216.0, 30.0, 0.0, 4000.0, 20.0)
    static_seed = estimate.start_values("quad_ct", gx, y, "81Br", 216.0,
                                        spin_rate_Hz=0.0)
    mas_seed = estimate.start_values("quad_ct", gx, y, "81Br", 216.0,
                                     spin_rate_Hz=20000.0)
    assert static_seed["Cq_MHz"] == pytest.approx(30.0, rel=0.35)
    assert mas_seed["Cq_MHz"] == pytest.approx(static_seed["Cq_MHz"], rel=0.10)
