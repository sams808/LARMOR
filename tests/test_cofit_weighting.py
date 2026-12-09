"""Co-fit weighting ("max" / "equal") and the default share of a 1D + 2D co-fit."""
from __future__ import annotations

import numpy as np
import pytest

from larmor.recipe import Param, Recipe, SiteModel


def _gauss(pos: float, fwhm: float = 20.0) -> Recipe:
    return Recipe(nucleus="11B", larmor_frequency_MHz=160.0, sites=[
        SiteModel(model="gauss_lor", label="A", params={
            "isotropic_chemical_shift_ppm": Param(pos, min=-20.0, max=40.0),
            "shift_fwhm_ppm": Param(fwhm, vary=False),
            "gl": Param(1.0, vary=False),
            "amplitude": Param(1.0, min=0.0)})])


def _two_conflicting(n_a: int = 1000, n_b: int = 100):
    """The same Gaussian line at 10 ppm (n_a points) and at 12 ppm (n_b points),
    both sampled uniformly over the same range, noise-free."""
    from larmor import engine

    out = []
    for pos, n in ((10.0, n_a), (12.0, n_b)):
        x = np.linspace(-60.0, 80.0, n)
        xc, tot, _ = engine.simulate(_gauss(pos), exp_ppm=x)
        out.append((x, np.interp(x, xc, tot)))
    return out


@pytest.mark.parametrize("weighting", ["max", "equal"])
def test_chi2_is_the_weighted_sum_the_option_defines(weighting):
    """By definition of the weights: "max" divides each residual by the
    dataset's max |data|, so chi2 = sum_k n_k RMSD_k^2 (RMSD normalised by that
    max); "equal" also divides by sqrt(n_k), so chi2 = sum_k RMSD_k^2."""
    from larmor.multifit import fit_cofit

    (xa, ya), (xb, yb) = _two_conflicting()
    res = fit_cofit([(_gauss(11.0), (xa, ya)), (_gauss(11.0), (xb, yb))],
                    share=("isotropic_chemical_shift_ppm",), weighting=weighting)
    assert res.points == [1000, 100] and res.weighting == weighting
    w = res.points if weighting == "max" else [1, 1]
    expect = sum(n * r ** 2 for n, r in zip(w, res.rmsd))
    assert res.lmfit_result.chisqr == pytest.approx(expect, rel=1e-9)


def test_equal_weight_puts_a_shared_position_halfway_between_two_spectra():
    """Two spectra of one Gaussian, 10 and 12 ppm, sharing its position. With
    equal weights each dataset's chi2 is the same even function of the distance
    to its own line (same shape, same range, sampled densely enough that the
    sum is the integral), so the optimum is exactly halfway, 11 ppm, whatever
    the point counts. With "max" the 1000-point spectrum outweighs the 100-point
    one ten to one, and the shared position is pulled towards 10 ppm (10.18 for
    a quadratic chi2, the n-weighted mean)."""
    from larmor.multifit import fit_cofit

    (xa, ya), (xb, yb) = _two_conflicting()
    share = ("isotropic_chemical_shift_ppm",)
    eq = fit_cofit([(_gauss(11.5), (xa, ya)), (_gauss(11.5), (xb, yb))], share=share,
                   weighting="equal")
    mx = fit_cofit([(_gauss(11.5), (xa, ya)), (_gauss(11.5), (xb, yb))], share=share,
                   weighting="max")
    pos_eq = eq.recipes[0].sites[0].params["isotropic_chemical_shift_ppm"].value
    pos_mx = mx.recipes[0].sites[0].params["isotropic_chemical_shift_ppm"].value
    assert pos_eq == pytest.approx(11.0, abs=0.02)
    assert 10.0 < pos_mx < 10.4
    # the same answer whichever dataset comes first
    eq2 = fit_cofit([(_gauss(11.5), (xb, yb)), (_gauss(11.5), (xa, ya))], share=share,
                    weighting="equal")
    assert eq2.recipes[0].sites[0].params["isotropic_chemical_shift_ppm"].value == \
        pytest.approx(pos_eq, abs=0.02)


def test_unknown_weighting_is_refused():
    from larmor.multifit import fit_cofit

    (xa, ya), (xb, yb) = _two_conflicting(100, 100)
    with pytest.raises(ValueError, match="weighting"):
        fit_cofit([(_gauss(11.0), (xa, ya)), (_gauss(11.0), (xb, yb))], weighting="points")


def test_default_share_leaves_distribution_widths_per_dataset_only_when_1d_and_2d_mix():
    from larmor.multifit import (DEFAULT_SHARE, MQMAS_1D_SHARE, MQMAS_UNSHARED,
                                 default_share)

    assert default_share(["1d", "1d"]) == DEFAULT_SHARE
    assert default_share(["2d", "2d"]) == DEFAULT_SHARE
    assert default_share(["2d", "1d"]) == MQMAS_1D_SHARE
    assert "isotropic_chemical_shift_ppm" in MQMAS_1D_SHARE
    assert not set(MQMAS_UNSHARED) & set(MQMAS_1D_SHARE)


@pytest.mark.slow
def test_mixed_cofit_by_default_recovers_a_map_and_a_1d_with_different_widths():
    """One Czjzek site, the same δiso (30 ppm) in a 1D and an MQMAS map, but the
    map simulated with a narrower C_Q distribution (σ 2.0 against 3.0 MHz), as a
    C_Q-selective excitation would show it. By default (share=None) the widths
    stay per dataset and both are recovered with the common δiso; tying σCq
    instead forces one value onto both and fits the 1D worse."""
    from larmor import engine, twod
    from larmor.multifit import DEFAULT_SHARE, fit_cofit

    def czjzek(pos, sigma):
        return Recipe(nucleus="27Al", larmor_frequency_MHz=195.5,
                      sites=[SiteModel(model="czjzek", label="A", params={
                          "isotropic_chemical_shift_ppm": Param(pos),
                          "sigma_Cq_MHz": Param(sigma, min=0.1, max=8.0),
                          "shift_fwhm_ppm": Param(2.0, min=0.1),
                          "amplitude": Param(1.0, min=0.0)})])

    x = np.linspace(-80, 120, 500)
    xc, tot, _ = engine.simulate(czjzek(30.0, 3.0), exp_ppm=x)
    y1 = np.interp(x, xc, tot)
    k = twod.build_mqmas_kernel("27Al", 195.5, (120, -80), (80, -40))
    zt, _ = twod.simulate_2d(czjzek(30.0, 2.0), k)
    d2 = twod.Data2D(f2_ppm=k.f2_ppm, f1_ppm=k.f1_ppm, z=zt, nucleus="27Al",
                     larmor_MHz=195.5)

    res = fit_cofit([(czjzek(28.0, 2.5), (x, y1)), (czjzek(28.0, 2.5), d2)])
    assert "sigma_Cq_MHz" not in res.share and "isotropic_chemical_shift_ppm" in res.share
    p1, p2 = (r.sites[0].params for r in res.recipes)
    assert p1["sigma_Cq_MHz"].value == pytest.approx(3.0, abs=0.1)
    assert p2["sigma_Cq_MHz"].value == pytest.approx(2.0, abs=0.1)
    assert p1["isotropic_chemical_shift_ppm"].value == pytest.approx(30.0, abs=0.3)
    assert p2["isotropic_chemical_shift_ppm"].value == pytest.approx(
        p1["isotropic_chemical_shift_ppm"].value, rel=1e-9)
    assert max(res.rmsd) < 0.02

    tied = fit_cofit([(czjzek(28.0, 2.5), (x, y1)), (czjzek(28.0, 2.5), d2)],
                     share=DEFAULT_SHARE)
    assert tied.rmsd[0] > 2 * res.rmsd[0]


def _bo4_maps():
    """Two noisy 3QMAS maps of one 11B Czjzek site (tests/test_twod_edge.py's): the whole map
    and the same map cut at F1 -2.2 ppm, through the line's tail, so that part of the padded
    kernel F1 window lies off the cut map."""
    from larmor import twod
    from test_twod_edge import LARMOR, NUC, TRUTH, _kernel, _site

    f2 = np.arange(-6.0, 6.0001, 0.1)
    f1 = np.arange(-6.0, 8.0001, 0.25)
    z = twod.simulate_site_2d(_site(TRUTH), _kernel(f1, f2))
    z = z / z.max() + np.random.default_rng(7).normal(0.0, 0.01, z.shape)
    full = twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=z, nucleus=NUC, larmor_MHz=LARMOR)
    return full, full.region(f1_range=(-2.2, 8.0)), _kernel, _site, NUC, LARMOR


@pytest.mark.parametrize("weighting", ["max", "equal"])
def test_chi2_bookkeeping_holds_for_2d_maps_with_kernel_points_off_the_map(weighting, monkeypatch):
    """The same definitions as above for MQMAS maps: a 2D dataset's residual points are the
    kernel points on the measured map (the kernel F1 window is padded past it and those points
    carry no residual since commit 35f8c14). Until 0.17 "equal" and the reported points used
    the whole kernel grid, which gave the cut map about 3/4 of an equal weight."""
    from larmor import twod
    from larmor.multifit import fit_cofit
    from larmor.recipe import Recipe

    full, cut, kern, site, nuc, lar = _bo4_maps()
    kernel = kern(np.arange(-4.0, 8.0001, 0.1), full.f2_ppm)
    monkeypatch.setattr(twod, "_kernel_for", lambda rec, d, method="3QMAS": kernel)

    def rec():
        r = Recipe(nucleus=nuc, larmor_frequency_MHz=lar, spin_rate_Hz=30000.0,
                   sites=[site({"isotropic_chemical_shift_ppm": 0.5, "sigma_Cq_MHz": 0.15,
                                "shift_fwhm_ppm": 2.7, "line_fwhm_ppm": 1.2})])
        r.mqmas_f1_ref_ppm = 0.0
        return r

    res = fit_cofit([(rec(), full), (rec(), cut)], weighting=weighting, compute_errorbars=False)
    n_grid = kernel.f1_ppm.size * kernel.f2_ppm.size
    assert res.points[1] < 0.9 * n_grid            # part of the kernel lies off the cut map
    w = res.points if weighting == "max" else [1, 1]
    expect = sum(n * r ** 2 for n, r in zip(w, res.rmsd))
    assert res.lmfit_result.chisqr == pytest.approx(expect, rel=1e-6)
