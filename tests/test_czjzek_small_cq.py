"""Czjzek lines at small widths (dmfit CQ of a few hundred kHz).

The references are independent of LARMOR's kernel code: a direct mrsimulator
ensemble on a fine (C_Q, eta) grid and a fine spectral axis, with the same
method settings as the engine (CT, 4 sidebands), and the closed-form centre
of gravity of a d = 5 Czjzek distribution, <C_Q^2 (1 + eta^2/3)> = 20 sigma^2,
which puts the CT centroid at the averaged second-order isotropic shift.

Tolerances come from paper/measurements/smallcq (m_smallcq_kernel.py,
proto_render_fix.py): the narrow-window render is within 0.02 % RMSD and
1e-4 ppm of the reference at sigma 0.05 / 0.125 MHz with dCS 2 ppm; the
render it replaced was 0.6-10 % and 0.03-0.26 ppm off.
"""
import numpy as np
import pytest

from larmor import models
from larmor.models import quadrupolar as q
from larmor.models.base import SimContext

AL27 = ("27Al", 130.3175616, 26000.0)      # the shipped 27Al example
B11 = ("11B", 160.4606499, 20000.0)        # the shipped 11B example
DCS_PPM = 2.0


def _qis_factor(nucleus):
    from mrsimulator.spin_system.isotope import Isotope
    i = float(Isotope(symbol=nucleus).spin)
    return (i * (i + 1) - 0.75) / (i ** 2 * (2 * i - 1) ** 2)


def _analytic_centroid_ppm(sigma, nucleus, larmor):
    return -(3.0 / 40.0) * 20.0 * sigma ** 2 / larmor ** 2 * _qis_factor(nucleus) * 1e6


def _reference(nucleus, larmor, spin, sigma, x_ppm, n_cq=160, n_eta=21, dx_fine=0.005):
    """Direct ensemble: C_Q at bin midpoints over 0-10 sigma, analytical
    Czjzek pdf, CT spectrum on a fine axis, Gaussian dCS, sampled at x_ppm."""
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import BlochDecayCTSpectrum
    from mrsimulator.models import CzjzekDistribution
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator
    from scipy.ndimage import gaussian_filter1d

    edges = np.linspace(0.0, 10.0 * sigma, n_cq + 1)
    cq = 0.5 * (edges[:-1] + edges[1:])
    eta = np.linspace(0.0, 1.0, n_eta)
    w = np.asarray(CzjzekDistribution(sigma=sigma).pdf(pos=[cq, eta])[-1]).ravel()
    CQ, ETA = np.meshgrid(cq, eta, indexing="xy")
    keep = w > 1e-14 * w.max()
    systems = single_site_system_generator(
        isotope=nucleus, isotropic_chemical_shift=0.0,
        quadrupolar={"Cq": CQ.ravel()[keep] * 1e6, "eta": ETA.ravel()[keep]},
        abundance=w[keep] / w[keep].sum() * 100.0, rtol=1e-12)
    lo, hi = float(np.min(x_ppm)) - 10.0, float(np.max(x_ppm)) + 10.0
    npts = int(np.ceil((hi - lo) / dx_fine))
    npts += npts % 2
    B0 = larmor / abs(Isotope(symbol=nucleus).gyromagnetic_ratio)
    method = BlochDecayCTSpectrum(
        channels=[nucleus], magnetic_flux_density=B0, rotor_frequency=spin,
        spectral_dimensions=[SpectralDimension(count=npts, spectral_width=npts * dx_fine * larmor,
                                               reference_offset=0.5 * (lo + hi) * larmor)])
    sim = Simulator(spin_systems=systems, methods=[method])
    sim.config.number_of_sidebands = 4
    sim.run()
    ds = sim.methods[0].simulation
    xf = np.asarray(ds.x[0].coordinates.value, float)
    yf = np.asarray(ds.y[0].components[0].real, float)
    o = np.argsort(xf)
    xf, yf = xf[o], yf[o]
    yf = gaussian_filter1d(yf, DCS_PPM / (2 * np.sqrt(2 * np.log(2))) / abs(xf[1] - xf[0]),
                           mode="constant")
    y = np.interp(x_ppm, xf, yf)
    return y / y.max()


def _render(model, nucleus, larmor, spin, x, **values):
    v = {"isotropic_chemical_shift_ppm": 0.0, "shift_fwhm_ppm": DCS_PPM,
         "line_fwhm_ppm": 0.0, "amplitude": 1.0}
    v.update(values)
    ctx = SimContext(nucleus=nucleus, larmor_MHz=larmor, spin_rate_Hz=spin, x_ppm=x)
    return models.get(model).render(v, ctx)


@pytest.mark.slow
@pytest.mark.parametrize("exp, sigma", [(AL27, 0.05), (AL27, 0.125), (B11, 0.05), (B11, 0.125)])
def test_small_sigma_matches_a_direct_ensemble(exp, sigma):
    nucleus, larmor, spin = exp
    x = np.arange(-8.0, 8.0, 0.05)
    y = _render("czjzek", nucleus, larmor, spin, x, sigma_Cq_MHz=sigma)
    ref = _reference(nucleus, larmor, spin, sigma, x)
    rmsd = float(np.sqrt(np.mean((y / y.max() - ref) ** 2)))
    assert rmsd < 1e-3                                       # 0.1 % of the peak
    cent = float((x * y).sum() / y.sum())
    cent_ref = float((x * ref).sum() / ref.sum())
    assert cent == pytest.approx(cent_ref, abs=2e-3)         # ppm


@pytest.mark.parametrize("exp", [AL27, B11])
@pytest.mark.parametrize("sigma", [0.05, 0.075, 0.125, 0.25])
def test_small_sigma_centroid_is_the_averaged_second_order_shift(exp, sigma):
    """Closed form, no simulation in the reference. The line is placed at
    +3 ppm, off every grid point, so a half-point placement error shows.
    sigma starts at the model's lower bound (0.05 MHz): below it the kernel's
    first C_Q node (0.05 MHz, engine.build_kernel) sits above the mode of the
    distribution, and 11B at sigma 0.0125 is 0.002 ppm off (measured). Above
    0.25 MHz the 4 spinning sidebands of the engine method move the centroid
    away from the closed form (11B, 0.5 MHz: 0.011 ppm, in the direct
    ensemble too), so the ensemble test covers those widths."""
    nucleus, larmor, spin = exp
    x = np.arange(-25.0, 18.0, 0.02)
    y = _render("czjzek", nucleus, larmor, spin, x, sigma_Cq_MHz=sigma,
                isotropic_chemical_shift_ppm=3.0)
    cent = float((x * y).sum() / y.sum())
    assert cent == pytest.approx(3.0 + _analytic_centroid_ppm(sigma, nucleus, larmor), abs=2e-3)


def test_small_sigma_line_does_not_depend_on_the_output_grid():
    """The old render sampled the line on the kernel axis and interpolated:
    the same line looked different on two data grids. Now the values at a
    point do not depend on which other points were asked for."""
    nucleus, larmor, spin = B11
    x1 = np.arange(-6.0, 6.0, 0.37)
    x2 = np.sort(np.concatenate([x1, np.arange(-6.0, 6.0, 0.011)]))
    v = dict(sigma_Cq_MHz=0.05, isotropic_chemical_shift_ppm=0.123)
    y1 = _render("czjzek", nucleus, larmor, spin, x1, **v)
    y2 = _render("czjzek", nucleus, larmor, spin, x2, **v)
    assert np.allclose(np.interp(x1, x2, y2), y1, atol=1e-9)


def test_narrow_path_keeps_the_family_identities():
    """czjzek_d at d = 5 and czjzek_corr at slope 0 are the plain czjzek model."""
    nucleus, larmor, spin = AL27
    x = np.arange(-6.0, 6.0, 0.05)
    base = _render("czjzek", nucleus, larmor, spin, x, sigma_Cq_MHz=0.1)
    d5 = _render("czjzek_d", nucleus, larmor, spin, x, sigma_Cq_MHz=0.1, czjzek_d=5.0)
    s0 = _render("czjzek_corr", nucleus, larmor, spin, x, sigma_Cq_MHz=0.1,
                 shift_slope_ppm_per_MHz=0.0)
    assert np.allclose(d5, base, atol=1e-9)
    assert np.allclose(s0, base, atol=1e-9)


def test_narrow_path_correlated_shift_moves_the_centroid_by_slope_times_spread():
    """czjzek_corr pivots at <C_Q>: the centre of gravity does not move with
    the slope (sum_q w_q (C_Q - <C_Q>) = 0), the line only broadens."""
    nucleus, larmor, spin = AL27
    x = np.arange(-15.0, 15.0, 0.02)
    y0 = _render("czjzek_corr", nucleus, larmor, spin, x, sigma_Cq_MHz=0.1,
                 shift_slope_ppm_per_MHz=0.0)
    y1 = _render("czjzek_corr", nucleus, larmor, spin, x, sigma_Cq_MHz=0.1,
                 shift_slope_ppm_per_MHz=20.0)
    c0 = float((x * y0).sum() / y0.sum())
    c1 = float((x * y1).sum() / y1.sum())
    var0 = float(((x - c0) ** 2 * y0).sum() / y0.sum())
    var1 = float(((x - c1) ** 2 * y1).sum() / y1.sum())
    assert c1 == pytest.approx(c0, abs=2e-3)
    assert var1 > var0 * 1.05


@pytest.mark.slow
def test_large_sigma_is_still_the_full_window_kernel():
    """sigma 1.2 MHz (10 sigma above the narrow ceiling) renders from the
    25 MHz full-window kernel: reweighted, broadened at 0 ppm on its own axis
    and read out once at x - delta_iso. Until 0.17 the pattern was translated
    on the kernel axis and interpolated a second time onto the points; that
    double interpolation (0.56 ppm grid here) moved the peak by up to 1.7 %
    of its height, but the centre of gravity must not move."""
    nucleus, larmor, spin = AL27
    x = np.arange(-60.0, 40.0, 0.37)
    v = {"isotropic_chemical_shift_ppm": 2.0, "sigma_Cq_MHz": 1.2, "shift_fwhm_ppm": DCS_PPM,
         "line_fwhm_ppm": 0.0, "amplitude": 1.0}
    ctx = SimContext(nucleus=nucleus, larmor_MHz=larmor, spin_rate_Hz=spin, x_ppm=x)
    assert q._narrow_kernel(ctx, 12.0) is None
    k = q._kernel_for(ctx, 12.0)
    assert k.cq_grid_MHz[-1] == pytest.approx(25.0)
    y = models.get("czjzek").render(v, ctx)
    yb = q._broaden(k.x_ppm, k.weights(1.2) @ k.K, DCS_PPM)
    assert np.allclose(y, np.interp(x - 2.0, k.x_ppm, yb) / yb.max(), atol=1e-12)
    y_old = q._broaden_shift(k.x_ppm, k.weights(1.2) @ k.K, 2.0, DCS_PPM)
    y_old = np.interp(x, k.x_ppm, y_old / y_old.max())
    assert float((x * y).sum() / y.sum()) == pytest.approx(
        float((x * y_old).sum() / y_old.sum()), abs=1e-3)


@pytest.mark.slow
def test_sideband_loss_falls_back_to_the_full_window_kernel():
    """27Al at 26 kHz with sigma 0.95 MHz: the narrow window (10 MHz step)
    would drop more than NARROW_MAX_LOST of the line in its first spinning
    sideband, so the full-window kernel renders it."""
    nucleus, larmor, spin = AL27
    x = np.arange(-60.0, 40.0, 0.37)
    ctx = SimContext(nucleus=nucleus, larmor_MHz=larmor, spin_rate_Hz=spin, x_ppm=x)
    nk = q._narrow_kernel(ctx, 9.5)
    assert nk is not None and q._narrow_lost(nk, nk.weights(0.95)) > q.NARROW_MAX_LOST
    v = {"isotropic_chemical_shift_ppm": 0.0, "sigma_Cq_MHz": 0.95, "shift_fwhm_ppm": 5.0,
         "line_fwhm_ppm": 0.0, "amplitude": 1.0}
    k = q._kernel_for(ctx, 9.5)
    y_full = q._broaden_shift(k.x_ppm, k.weights(0.95) @ k.K, 0.0, 5.0)
    y_full = np.interp(x, k.x_ppm, y_full / y_full.max())
    assert np.allclose(models.get("czjzek").render(v, ctx), y_full, atol=1e-12)
