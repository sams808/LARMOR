"""`csa_czjzek` must render the CSA powder pattern averaged over a Gaussian of zeta
(help/lineshapes.md, "CSA distribution").

Two defects of the render before 0.17, separated in
paper/measurements/smallcq_models (check_csa_reference.py, check_csa_mechanism.py;
mrsimulator only):

1. Each node was rendered by `render_single_site` with amplitude 1, which divides the
   broadened node pattern by its own maximum (_singlesite.py lines 187-188) BEFORE the
   Gaussian weights are applied: node k was weighted by w_k / peak_k instead of w_k.
   Under MAS this was the whole error: area-weighted 5 nodes are within 0.003-0.2 % of
   the converged reference, the peak-normalised ones (= LARMOR to 0.1 %) 0.07-5.6 %
   (31P 161.98 MHz, zeta 80, eta 0.3, FWHM 1 ppm, sigma 10-40 ppm, 3 and 10 kHz).
2. The Gaussian was represented by FIVE nodes at zeta0 + (-2, -1, 0, 1, 2) sigma_zeta:
   the distribution is cut at 2 sigma, its variance is 0.924 sigma^2, and a static (or
   slowly spun) pattern becomes a sum of five patterns with five sets of edges when
   sigma_zeta exceeds the broadening (static, sigma 20: 5.1 % with area weights).
The fixed n_ssb=16 (instead of csa_mas' _n_ssb_for sizing) moved the 3 kHz, sigma 40
centroid by 0.24 ppm but the line by only 0.05 %; not asserted here.

Reference: mrsimulator BlochDecaySpectrum of a spin-1/2 site over 121 zeta bins
(exact Gaussian bin masses over +-6 sigma), Gaussian broadening by exact
convolution -- no LARMOR code.
"""
import numpy as np
import pytest

NUC, NU0 = "31P", 161.98
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def _reference(zeta0, sz, eta, fwhm, spin_hz, x_out):
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import BlochDecaySpectrum
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator
    from scipy.signal import fftconvolve
    from scipy.special import ndtr

    edges = np.linspace(zeta0 - 6 * sz, zeta0 + 6 * sz, 122)
    w = np.diff(ndtr((edges - zeta0) / sz))
    z = 0.5 * (edges[:-1] + edges[1:])
    systems = single_site_system_generator(
        isotope=NUC, isotropic_chemical_shift=0.0,
        shielding_symmetric={"zeta": z, "eta": np.full(z.size, eta)},
        abundance=w / w.sum() * 100, rtol=1e-14)
    iso = Isotope(symbol=NUC)
    b0 = NU0 / abs(iso.gyromagnetic_ratio)
    dx, n = 0.01, 64000                                    # -320 .. +320 ppm
    m = BlochDecaySpectrum(channels=[NUC], magnetic_flux_density=b0, rotor_frequency=spin_hz,
                           spectral_dimensions=[SpectralDimension(
                               count=n, spectral_width=n * dx * NU0, reference_offset=0.0)])
    sim = Simulator(spin_systems=systems, methods=[m])
    if spin_hz > 0:
        sim.config.number_of_sidebands = 256
    sim.run()
    ds = sim.methods[0].simulation
    # the data's ppm: Hz / SF (mrsimulator's own ppm divides by the IUPAC
    # reference frequency)
    x = np.asarray(sim.methods[0].spectral_dimensions[0].coordinates_Hz(), float) / NU0
    y = np.asarray(ds.y[0].components[0].real, float)
    o = np.argsort(x)
    x, y = np.asarray(x, float)[o], y[o]
    s = fwhm * FWHM_TO_SIGMA
    t = np.arange(-n + 1, n) * dx
    y = fftconvolve(y, np.exp(-0.5 * (t / s) ** 2), mode="same")
    return np.interp(x_out, x, y)


def _maxima(y, frac=0.05):
    c = y[1:-1]
    return int(np.count_nonzero((c > y[:-2]) & (c > y[2:]) & (c > frac * y.max())))


@pytest.mark.slow
@pytest.mark.parametrize("spin_hz", [0.0, 3000.0])
def test_csa_czjzek_matches_a_fine_zeta_ensemble(spin_hz):
    from larmor.models import base
    from larmor.models.base import SimContext
    x = np.round(np.arange(-300.0, 300.0 + 1e-9, 0.05), 6)
    ctx = SimContext(nucleus=NUC, larmor_MHz=NU0, spin_rate_Hz=spin_hz, x_ppm=x)
    v = dict(isotropic_chemical_shift_ppm=0.0, zeta_ppm=80.0, sigma_zeta_ppm=20.0, eta=0.3,
             shift_fwhm_ppm=1.0, amplitude=1.0)
    y = base.get("csa_czjzek").render(v, ctx)
    r = _reference(80.0, 20.0, 0.3, 1.0, spin_hz, x)
    y, r = y / y.max(), r / r.max()
    m = r >= 1e-3
    rmsd = float(np.sqrt(np.mean((y[m] - r[m]) ** 2)))
    assert rmsd < 5e-3, f"RMSD {100 * rmsd:.2f} % of the peak"
    assert _maxima(y) == _maxima(r)
