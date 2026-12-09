"""Three properties of `ext_czjzek`, each a check against something outside the
code under test (a model is a function of its parameters; the extended Czjzek
definition and its analytic second moment; C_Q enters the CT line squared).
They failed before 0.17 for the reasons below (measured in
paper/measurements/smallcq_models, 2026-12-08).

1. Determinism. `_render_ext_czjzek` called mrsimulator's
   ExtCzjzekDistribution(...).pdf, which in mrsimulator 1.0.0 has no analytical form:
   it histograms 400 000 draws of the UNSEEDED global numpy generator on every call.
   The same parameters render a different line each time (5.9e-4 of the peak,
   11B, C_Q 2.5 MHz, eta 0.2, eps 0.3, dCS 2 ppm, measured in explore.py), so the
   fit's finite-difference Jacobian (relative step ~1e-3 on a line whose
   derivative is of that order) is dominated by sampling noise.

2. eta = 0. mrsimulator 1.0.0 builds the dominant tensor only when
   `zeta != 0 and eta != 0` (models/czjzek.py, ExtCzjzekDistribution.rvs); at
   eta = 0 rho = 0 and every draw IS the dominant tensor, so eps does nothing and
   the line jumps by 27-61 % of its peak between eta = 0 and eta = 1e-6. The
   extended Czjzek model (Le Caer, Bureau & Massiot, J. Phys.: Condens. Matter 22,
   065402 (2010)) perturbs every dominant tensor; its second moment is
   <C_Q^2 (1 + eta^2/3)> = C0^2 (1 + eta0^2/3)(1 + eps^2) (derivation:
   ||S||^2 = (3/2) C_Q^2 (1 + eta^2/3) and E||rho S_C(1)||^2 = 30 rho^2 = eps^2 ||S0||^2),
   which fixes the CT centre of gravity.

3. Sign of C_Q. mrsimulator's ExtCzjzekDistribution returns SIGNED C_Q values; at
   eps = 1 a third of the draws are negative (smallcq_models/check_ext_sign.py:
   negative fraction 0.337, eta0 0.3). `_render_ext_czjzek` evaluates the pdf on its
   kernel grid, which starts at C_Q = 0.05 MHz, so the negative part of the ensemble is
   dropped. The CT line depends on C_Q^2 only, the dropped part has smaller |C_Q|,
   and the weights' second moment is 5 % too large (8.65 against the analytic 8.24
   MHz^2 for C0 2 MHz, eta0 0.3, eps 1): the centre of gravity is 5 % too far from
   delta_iso (11B: -8.36 against -8.00 ppm). The ensemble must be binned by |C_Q|.
"""
import numpy as np
import pytest

NU0, MAS = 160.4606499, 20000.0          # the shipped 11B example


def _ctx():
    from larmor.models.base import SimContext
    return SimContext(nucleus="11B", larmor_MHz=NU0, spin_rate_Hz=MAS,
                      x_ppm=np.arange(-80.0, 40.0, 0.0905736))


def _v(**kw):
    v = dict(isotropic_chemical_shift_ppm=0.0, Cq_MHz=2.5, eta=0.2, eps=0.3,
             shift_fwhm_ppm=2.0, line_fwhm_ppm=0.0, amplitude=1.0)
    v.update(kw)
    return v


@pytest.mark.slow
def test_ext_czjzek_render_is_a_function_of_its_parameters():
    from larmor.models import base
    m, ctx = base.get("ext_czjzek"), _ctx()
    a = m.render(_v(), ctx)
    b = m.render(_v(), ctx)
    assert np.max(np.abs(a - b)) <= 1e-12 * a.max()


@pytest.mark.slow
def test_ext_czjzek_render_is_the_same_in_a_fresh_process():
    """The same parameters in another process (no shared cache) give the same line."""
    import subprocess
    import sys
    from pathlib import Path
    from larmor.models import base
    a = base.get("ext_czjzek").render(_v(), _ctx())
    code = ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); "
            "import test_ext_czjzek_render as t; from larmor.models import base; "
            "y = base.get('ext_czjzek').render(t._v(), t._ctx()); "
            "sys.stdout.write(' '.join(repr(float(v)) for v in y))")
    out = subprocess.run([sys.executable, "-c", code, str(Path(__file__).parent)],
                         capture_output=True, text=True, timeout=600, check=True)
    b = np.array([float(v) for v in out.stdout.split()])
    assert b.shape == a.shape
    assert np.max(np.abs(a - b)) <= 1e-12 * a.max()


@pytest.mark.slow
def test_ext_czjzek_small_cq_matches_an_mrsimulator_ensemble():
    """A narrow line (C0 0.2 MHz, eps 0.3, dCS 1 ppm, 11B at 20 kHz) against an
    independent ensemble: mrsimulator's own ExtCzjzekDistribution.rvs (eta0 != 0,
    where it applies the perturbation), |C_Q| histogrammed, one mrsimulator CT site
    per bin on a 0.005 ppm axis, exact Gaussian dCS. Before 0.17 the line was built
    on the full-window kernel axis (0.46 ppm per point) and came out 9.3 % (RMSD of
    the peak) off (paper/measurements/smallcq_models); measured after: 0.02 %."""
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import BlochDecayCTSpectrum
    from mrsimulator.models import ExtCzjzekDistribution
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator
    from scipy.signal import fftconvolve
    from larmor.models import base
    from larmor.models.base import SimContext

    cq0, eta0, eps, dcs, pos = 0.2, 0.3, 0.3, 1.0, 0.1
    np.random.seed(20261209)
    c, e = ExtCzjzekDistribution({"Cq": cq0, "eta": eta0}, eps=eps).rvs(1_000_000)
    c = np.abs(np.asarray(c))
    H, ce, ee = np.histogram2d(c, np.asarray(e), bins=[np.linspace(0, c.max() * 1.001, 81),
                                                      np.linspace(0, 1, 41)])
    CQ, ET = np.meshgrid(0.5 * (ce[1:] + ce[:-1]), 0.5 * (ee[1:] + ee[:-1]), indexing="ij")
    keep = H.ravel() > 0
    systems = single_site_system_generator(
        isotope="11B", isotropic_chemical_shift=0.0,
        quadrupolar={"Cq": CQ.ravel()[keep] * 1e6, "eta": ET.ravel()[keep]},
        abundance=H.ravel()[keep] / H.sum() * 100.0, rtol=1e-14)
    dx, n = 0.005, 8000                                    # -20 .. +20 ppm, 0 on a point
    b0 = NU0 / abs(Isotope(symbol="11B").gyromagnetic_ratio)
    m = BlochDecayCTSpectrum(channels=["11B"], magnetic_flux_density=b0, rotor_frequency=MAS,
                             spectral_dimensions=[SpectralDimension(
                                 count=n, spectral_width=n * dx * NU0, reference_offset=0.0)])
    sim = Simulator(spin_systems=systems, methods=[m])
    sim.run()
    ds = sim.methods[0].simulation
    cr = ds.x[0].coordinates                    # ppm of the isotope's reference
    xr = cr.value if str(cr.unit) == "ppm" else cr.to("Hz").value / NU0
    yr = np.asarray(ds.y[0].components[0].real, float)
    o = np.argsort(xr)
    xr, yr = np.asarray(xr, float)[o], yr[o]
    s = dcs / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    t = np.arange(-n + 1, n) * dx
    yr = fftconvolve(yr, np.exp(-0.5 * (t / s) ** 2), mode="same")
    x = np.arange(-10.0, 10.0, 0.01)
    ref = np.interp(x - pos, xr, yr)
    ctx = SimContext(nucleus="11B", larmor_MHz=NU0, spin_rate_Hz=MAS, x_ppm=x)
    y = base.get("ext_czjzek").render(_v(Cq_MHz=cq0, eta=eta0, eps=eps, shift_fwhm_ppm=dcs,
                                         isotropic_chemical_shift_ppm=pos), ctx)
    y, ref = y / y.max(), ref / ref.max()
    mask = ref >= 1e-3
    rmsd = float(np.sqrt(np.mean((y[mask] - ref[mask]) ** 2)))
    assert rmsd < 3e-3, f"RMSD {100 * rmsd:.3f} % of the peak"


@pytest.mark.slow
@pytest.mark.parametrize("eps", [0.3, 1.0])
def test_ext_czjzek_continuous_at_eta_zero(eps):
    from larmor.models import base
    m, ctx = base.get("ext_czjzek"), _ctx()
    a = m.render(_v(eta=0.0, eps=eps), ctx)
    b = m.render(_v(eta=1e-4, eps=eps), ctx)
    assert np.max(np.abs(a - b)) / a.max() < 1e-2


@pytest.mark.slow
@pytest.mark.parametrize("eta0", [0.0, 0.3])
def test_ext_czjzek_centre_of_gravity_follows_the_second_moment(eta0):
    """CT centre of gravity = pos + QIS(<C_Q^2 (1 + eta^2/3)>), the analytic moment.

    Tolerance 0.2 ppm: on this -80 .. 40 ppm axis the independent reference
    (smallcq_models/check_ext_centroid.py: 4e6 draws, mrsimulator ensemble, exact
    Gaussian) has its centroid at -7.74 ppm (eta0 0) and -7.97 ppm (eta0 0.3) against
    the analytic -7.77 and -8.00 ppm. (Over its full axis the reference centroid is
    0.15-0.16 ppm more negative; not traced, it does not affect this axis.)
    LARMOR before 0.17: -3.68 ppm at eta0 0 (eps ignored, item 2) and -8.36 ppm at
    eta0 0.3 (negative C_Q dropped, item 3).
    """
    from larmor.models import base
    from mrsimulator.spin_system.isotope import Isotope
    cq0, eps = 2.0, 1.0
    ctx = _ctx()
    y = base.get("ext_czjzek").render(_v(Cq_MHz=cq0, eta=eta0, eps=eps, shift_fwhm_ppm=1.0), ctx)
    x = ctx.x_ppm
    iso = Isotope(symbol="11B")
    to_axis = NU0 / (float(iso.B0_to_ref_freq(NU0 / abs(iso.gyromagnetic_ratio))) / 1e6)
    f = (1.5 * 2.5 - 0.75) / (1.5 ** 2 * 2.0 ** 2)
    pq2 = cq0 ** 2 * (1 + eta0 ** 2 / 3) * (1 + eps ** 2)
    expected = -(3.0 / 40.0) * pq2 / NU0 ** 2 * f * 1e6 * to_axis
    assert float((x * y).sum() / y.sum()) == pytest.approx(expected, abs=0.2)
