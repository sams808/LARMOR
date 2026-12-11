"""`amorphous` at small
C_Q against mrsimulator run directly. Fails on ci-0.17-dev b7cfe38.

The amorphous render bins its (C_Q, eta) basis on the full 150 kHz / 2048-point
kernel axis (0.457 ppm per point for 11B at 160.46 MHz), the same defect the Czjzek
render had before b7b66a9: a line narrower than a kernel point lands on whichever
kernel point is nearest and is then translated by linear interpolation.
Measured (smallcq_models/amorphous_scan.py, 11B example axis, dCS 1 ppm):
C_Q 0.125 MHz -> 11.1 % RMSD, peak 0.21 ppm off; C_Q 0.5 MHz (on a C_Q node) 7.4 %.

The reference is one second-order CT site simulated by mrsimulator on a 0.005 ppm
axis and broadened by an exact Gaussian; with both distribution widths 0 the
model's documented definition IS that single site, so nothing about dmfit's
distribution conventions enters.
"""
import numpy as np
import pytest

NU0, MAS = 160.4606499, 20000.0          # the shipped 11B example (pCABS2-4, expno 1118)
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def _reference(cq_MHz, eta, pos, dcs, x_out):
    from mrsimulator import Simulator, Site, SpinSystem
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import BlochDecayCTSpectrum
    from mrsimulator.spin_system.isotope import Isotope
    from scipy.signal import fftconvolve

    iso = Isotope(symbol="11B")
    b0 = NU0 / abs(iso.gyromagnetic_ratio)
    dx, n = 0.005, 16000                                  # 0.005 ppm, -40 .. +40 ppm
    sys_ = SpinSystem(sites=[Site(isotope="11B", isotropic_chemical_shift=0.0,
                                  quadrupolar={"Cq": cq_MHz * 1e6, "eta": eta})])
    m = BlochDecayCTSpectrum(channels=["11B"], magnetic_flux_density=b0, rotor_frequency=MAS,
                             spectral_dimensions=[SpectralDimension(
                                 count=n, spectral_width=n * dx * NU0, reference_offset=0.0)])
    sim = Simulator(spin_systems=[sys_], methods=[m])
    sim.run()
    ds = sim.methods[0].simulation
    # the data's ppm: Hz / SF (mrsimulator's own ppm divides by the IUPAC
    # reference frequency, 0.016 % off for 11B)
    x = np.asarray(sim.methods[0].spectral_dimensions[0].coordinates_Hz(), float) / NU0
    y = np.asarray(ds.y[0].components[0].real, float)
    o = np.argsort(x)
    x, y = np.asarray(x, float)[o], y[o]
    s = dcs * FWHM_TO_SIGMA
    t = np.arange(-n + 1, n) * dx
    y = fftconvolve(y, np.exp(-0.5 * (t / s) ** 2), mode="same")
    return np.interp(np.asarray(x_out) - pos, x, y)


def _data_axis():
    # the 11B example's spacing (0.09057 ppm) over its fit window
    return np.arange(-30.0, 30.0, 0.0905736)


@pytest.mark.slow
@pytest.mark.parametrize("cq", [0.125, 0.5, 1.025])
def test_amorphous_narrow_line_matches_single_site(cq):
    from larmor.models import base
    from larmor.models.base import SimContext
    x = _data_axis()
    ctx = SimContext(nucleus="11B", larmor_MHz=NU0, spin_rate_Hz=MAS, x_ppm=x)
    v = dict(isotropic_chemical_shift_ppm=0.1, Cq_MHz=cq, eta=0.15, Cq_fwhm_MHz=0.0,
             eta_fwhm=0.0, shift_fwhm_ppm=1.0, line_fwhm_ppm=0.0, gl=0.0, amplitude=1.0)
    y = base.get("amorphous").render(v, ctx)
    r = _reference(cq, 0.15, 0.1, 1.0, x)
    y, r = y / y.max(), r / r.max()
    m = r >= 1e-3
    rmsd = np.sqrt(np.mean((y[m] - r[m]) ** 2))
    # the czjzek narrow path reaches <= 0.03 % here (smallcq/README "Done 2026-12-07");
    # 0.5 % leaves room for the C_Q / eta node interpolation of the delta path
    assert rmsd < 5e-3, f"RMSD {100 * rmsd:.2f} % of the peak"
    # centre of gravity: the analytic CT shift of the single site
    i = float((x * y).sum() / y.sum())
    j = float((x * r).sum() / r.sum())
    assert i == pytest.approx(j, abs=0.01)
