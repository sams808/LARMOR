"""Czjzek sites in 2D (MQMAS): the scaled-unit-pattern render of twod.

The references are independent of the render: a direct mrsimulator ThreeQ_VAS
ensemble on a fine (C_Q, eta) grid and a fine square ppm grid with the shift
distribution applied by exact pixel shifts along the diagonal, and the
closed-form centre of gravity of a d = 5 Czjzek distribution,
<C_Q^2 (1 + eta^2/3)> = 20 sigma^2, which puts the F2 centroid of the map at
delta_iso plus the averaged second-order isotropic shift.

Tolerances come from paper/measurements/smallcq2 (twod_lineshapes.py and the
grid-convergence check in its README): on the 27Al example's fit grid the
render is within 0.1 % RMSD of a converged reference (0.02 ppm grid) with a
round broadening of 2-4 ppm, from sigma 0.2 to 2.4 MHz; the basis render it
replaced was 11-26 % off at sigma <= 0.4 MHz.
"""
import numpy as np
import pytest

from larmor import twod
from larmor.recipe import Param, SiteModel

NUC, LARMOR = "27Al", 130.3175616          # the shipped 27Al example
POS = 20.0


def _site(sigma, dcs, wid, pos=POS):
    return SiteModel(model="czjzek", label="t", params={
        "isotropic_chemical_shift_ppm": Param(pos), "sigma_Cq_MHz": Param(sigma),
        "shift_fwhm_ppm": Param(dcs), "line_fwhm_ppm": Param(wid), "amplitude": Param(1.0)})


def _grid_kernel(f1, f2):
    """A Kernel2D carrying only the grid and what the czjzek render needs
    (its basis is never used by a czjzek site)."""
    return twod.Kernel2D(f2_ppm=np.asarray(f2, float), f1_ppm=np.asarray(f1, float),
                         K=np.zeros((1, f1.size, f2.size)), cq_grid_MHz=np.array([1.0]),
                         eta_grid=np.array([0.0]), nucleus=NUC, larmor_MHz=LARMOR,
                         method="3QMAS")


def _reference(sigma, dcs, wid, f1_out, f2_out, n_cq=120, n_eta=11, dx=0.05):
    """Direct ensemble on a square dx grid (F1 delta1-iso as the kernel),
    isotropic Gaussian wid, Gaussian dCS along the diagonal by whole-pixel
    shifts, sampled at the output points."""
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import ThreeQ_VAS
    from mrsimulator.models import CzjzekDistribution
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter

    edges = np.linspace(0.0, 10.0 * sigma, n_cq + 1)
    cq = 0.5 * (edges[:-1] + edges[1:])
    eta = np.linspace(0.0, 1.0, n_eta)
    w = np.asarray(CzjzekDistribution(sigma=sigma).pdf(pos=[cq, eta])[-1]).ravel()
    CQ, ETA = np.meshgrid(cq, eta, indexing="xy")
    keep = w > 1e-14 * w.max()
    systems = single_site_system_generator(
        isotope=NUC, isotropic_chemical_shift=0.0,
        quadrupolar={"Cq": CQ.ravel()[keep] * 1e6, "eta": ETA.ravel()[keep]},
        abundance=w[keep] / w[keep].sum() * 100.0, rtol=1e-12)
    cs = twod.f1_cs_scale(NUC, LARMOR, "3QMAS")
    # both axes, delta_iso 0: the pattern (F2 >= -1.55 q, F1 <= 0.48 q at
    # C_Q = 10 sigma) plus room for the broadenings
    qq = (3.0 / 40.0) * (10.0 * sigma / LARMOR) ** 2 * 0.08 * (4.0 / 3.0) * 1e6
    lo, hi = -1.6 * qq - 20.0, 0.5 * qq + 20.0
    n = int(round((hi - lo) / dx))
    B0 = LARMOR / abs(Isotope(symbol=NUC).gyromagnetic_ratio)
    m = ThreeQ_VAS(channels=[NUC], magnetic_flux_density=B0, spectral_dimensions=[
        SpectralDimension(count=n, spectral_width=n * dx * abs(cs) * LARMOR,
                          reference_offset=cs * 0.5 * (lo + hi) * LARMOR),
        SpectralDimension(count=n, spectral_width=n * dx * LARMOR,
                          reference_offset=0.5 * (lo + hi) * LARMOR)])
    sim = Simulator(spin_systems=systems, methods=[m])
    sim.run()
    ds = sim.methods[0].simulation
    def ppm(c):
        return np.asarray(c.value if str(c.unit) == "ppm" else c.to("Hz").value / LARMOR, float)
    f2 = ppm(ds.x[0].coordinates)
    f1 = ppm(ds.x[1].coordinates) / cs
    o2, o1 = np.argsort(f2), np.argsort(f1)
    z = np.asarray(ds.y[0].components[0].real, float)[np.ix_(o1, o2)]
    f1, f2 = f1[o1], f2[o2]
    h = f2[1] - f2[0]
    assert np.allclose(np.diff(f1), h, rtol=1e-6)
    to_s = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    if wid > 0:
        z = gaussian_filter(z, wid * to_s / h, mode="constant", truncate=6.0)
    sd = dcs * to_s
    ks = np.arange(-int(np.ceil(6 * sd / h)), int(np.ceil(6 * sd / h)) + 1)
    wk = np.exp(-0.5 * (ks * h / sd) ** 2)
    wk /= wk.sum()
    out = np.zeros_like(z)
    for k, wi in zip(ks, wk):
        a, b = max(0, k), min(n, n + k)
        out[a:b, a:b] += wi * z[a - k:b - k, a - k:b - k]
    itp = RegularGridInterpolator((f1 + POS, f2 + POS), out, bounds_error=False, fill_value=0.0)
    G1, G2 = np.meshgrid(f1_out, f2_out, indexing="ij")
    return itp(np.stack([G1.ravel(), G2.ravel()], -1)).reshape(G1.shape)


def _rmsd_pct(a, b):
    a, b = a / a.max(), b / b.max()
    sel = b > 1e-3
    return 100.0 * float(np.sqrt(np.mean((a[sel] - b[sel]) ** 2)))


@pytest.mark.parametrize("sigma, dcs, wid, tol, dx", [
    (0.1, 4.0, 4.0, 0.1, 0.05),  # dmfit CQ 400 kHz; the basis render: 13 % (line 0)
    # dmfit CQ 1.6 MHz. Here the reference's own error is first order in its
    # grid step over the pattern width (0.41 % at 0.05 ppm, 0.205 % at 0.025,
    # against a render that moves by 0.003 % from 1024 to 2048 points;
    # paper/measurements/smallcq2), so the reference is the Richardson
    # extrapolation 2 ref(dx/2) - ref(dx)
    (0.4, 3.0, 4.0, 0.05, "richardson"),
    (0.8, 4.0, 4.0, 0.1, 0.05),  # dmfit CQ 3.2 MHz
])
def test_render_matches_a_direct_ensemble(sigma, dcs, wid, tol, dx):
    # the 27Al example's fit-grid steps (tutorial 05: 1.195 x 1.882 ppm)
    f2 = POS + np.arange(-30.0, 12.0, 1.195)
    f1 = POS + np.arange(-12.0, 16.0, 1.882)
    k = _grid_kernel(f1, f2)
    z = twod.simulate_site_2d(_site(sigma, dcs, wid), k)
    if dx == "richardson":
        ref = (2.0 * _reference(sigma, dcs, wid, f1, f2, dx=0.025)
               - _reference(sigma, dcs, wid, f1, f2, dx=0.05))
    else:
        ref = _reference(sigma, dcs, wid, f1, f2, dx=dx)
    assert _rmsd_pct(z, ref) < tol


@pytest.mark.parametrize("sigma", [0.3, 1.0, 2.5])
def test_f2_centroid_is_the_closed_form_czjzek_shift(sigma):
    # projection onto F2 of a map wide enough to hold the whole pattern
    q = twod._second_order_q(NUC, LARMOR, 10.0 * sigma)
    f2 = np.arange(POS - 2.0 * q - 20.0, POS + 20.0, 0.1)
    f1 = np.arange(POS - 0.2 * q - 20.0, POS + 0.7 * q + 20.0, 0.1)
    z = twod.simulate_site_2d(_site(sigma, 2.0, 1.0), _grid_kernel(f1, f2))
    p2 = z.sum(axis=0)
    cen = float((p2 * f2).sum() / p2.sum())
    # <C_Q^2 (1 + eta^2/3)> = 20 sigma^2 (d = 5): -(3/40) P_Q^2/nu0^2 f(I) in ppm
    i = 2.5
    fI = (i * (i + 1) - 0.75) / (i ** 2 * (2 * i - 1) ** 2)
    expect = POS - (3.0 / 40.0) * 20.0 * sigma ** 2 / LARMOR ** 2 * fI * 1e6
    # 0.1 ppm grid: centroid exact to well within a point
    assert cen == pytest.approx(expect, abs=0.01 + 2e-3 * abs(expect - POS))


def test_render_does_not_depend_on_the_output_grid():
    sigma, dcs, wid = 0.25, 3.0, 2.0
    f2a, f1a = np.arange(-10.0, 30.0, 0.4), np.arange(5.0, 35.0, 0.6)
    f2b, f1b = f2a[::3], f1a[::2]                       # every 3rd / 2nd point
    za = twod.simulate_site_2d(_site(sigma, dcs, wid), _grid_kernel(f1a, f2a))
    zb = twod.simulate_site_2d(_site(sigma, dcs, wid), _grid_kernel(f1b, f2b))
    # same continuous map, same normalisation (its own maximum, not the pixels')
    assert np.max(np.abs(za[::2, ::3] - zb)) < 2e-3


def test_unit_pattern_window_holds_the_pattern():
    f1, f2, h, U, levels = twod._czjzek_unit_2d(NUC, LARMOR, "3QMAS")
    # every border row and column is empty: nothing was cut off
    edge = max(U[0].sum(), U[-1].sum(), U[:, 0].sum(), U[:, -1].sum())
    assert edge <= 1e-6 * U.sum()
    assert np.allclose(np.diff(f1), h, rtol=1e-6) and np.allclose(np.diff(f2), h, rtol=1e-6)
    # every grouping level keeps the mass and the centre of mass of the pattern
    a0, b0, m0 = levels[0]
    for a, b, m in levels[1:]:
        assert m.sum() == pytest.approx(m0.sum(), rel=1e-9)
        assert (m * a).sum() / m.sum() == pytest.approx((m0 * a0).sum() / m0.sum(), abs=1e-9)
        assert (m * b).sum() / m.sum() == pytest.approx((m0 * b0).sum() / m0.sum(), abs=1e-9)


def test_kernel_without_its_simulation_settings_keeps_the_basis_render():
    k = twod.build_mqmas_kernel(NUC, LARMOR, (40, -20), (60, -20), n2=48, n1=32,
                                n_cq=12, n_eta=3, cq_max_MHz=12.0)
    assert k.nucleus == NUC and k.larmor_MHz == pytest.approx(LARMOR)
    bare = twod.Kernel2D(f2_ppm=k.f2_ppm, f1_ppm=k.f1_ppm, K=k.K, cq_grid_MHz=k.cq_grid_MHz,
                         eta_grid=k.eta_grid, f1_cs_scale=k.f1_cs_scale)
    z = twod.simulate_site_2d(_site(1.5, 4.0, 2.0, pos=10.0), bare)
    assert z.shape == k.shape and z.max() == pytest.approx(1.0)
