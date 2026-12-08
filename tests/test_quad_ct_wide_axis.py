"""The quad_ct pattern does not depend on how wide the requested axis is.

Reference outside LARMOR: mrsimulator run directly on the same axis
(BlochDecayCTSpectrum, 64 sidebands, integration density 120) with the same
Gaussian, applied through the time domain.

Before 0.17 the cached single-site simulation had min(len(axis), 2048) points
over the axis span, then was shifted and broadened on that grid. On a 400 kHz
axis its step (1.5 ppm for 27Al at 130 MHz) is coarser than a 2 ppm Gaussian:
max |LARMOR - mrsimulator| was 9.3 % of the maximum for 27Al (C_Q 5 MHz,
eta 0.3, 26 kHz MAS) against 0.3 % on a 40 kHz axis, and 11-17 % for 11B.
Found by comparison with ssNake 1.7-dev, which agrees with mrsimulator to
0.02 % RMSD on the same 400 kHz axis.
"""
import numpy as np
import pytest

from larmor import models as reg
from larmor.models.base import SimContext

pytest.importorskip("mrsimulator")


def _mrsim(nucleus, larmor_MHz, mas_Hz, iso, cq_MHz, eta, g_ppm, x_Hz):
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import BlochDecayCTSpectrum
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator
    B0 = larmor_MHz / abs(Isotope(symbol=nucleus).gyromagnetic_ratio)
    sysm = single_site_system_generator(isotope=nucleus, isotropic_chemical_shift=[iso],
                                        quadrupolar={"Cq": [cq_MHz * 1e6], "eta": [eta]})
    n = x_Hz.size
    sw = (x_Hz[1] - x_Hz[0]) * n
    m = BlochDecayCTSpectrum(channels=[nucleus], magnetic_flux_density=B0, rotor_frequency=mas_Hz,
                             spectral_dimensions=[SpectralDimension(count=n, spectral_width=sw,
                                                                    reference_offset=x_Hz[n // 2])])
    sim = Simulator(spin_systems=sysm, methods=[m])
    sim.config.number_of_sidebands = 64
    sim.config.integration_density = 120
    sim.run()
    y = np.asarray(sim.methods[0].simulation.y[0].components[0]).real
    t = np.fft.fftfreq(n, sw / n)
    w = np.exp(-((np.pi * g_ppm * larmor_MHz * t) ** 2) / (4 * np.log(2)))
    return np.real(np.fft.fftshift(np.fft.fft(np.fft.ifft(np.fft.ifftshift(y)) * w)))



CASES = [
    # nucleus, larmor MHz, MAS Hz, delta_iso ppm, C_Q MHz, eta
    ("27Al", 130.317561599976, 26000.0, 20.0, 5.0, 0.3),
    ("11B", 160.461579, 20000.0, 15.0, 2.6, 0.2),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("span_Hz", [40_000.0, 400_000.0])
def test_quad_ct_matches_mrsimulator_on_wide_and_narrow_axes(span_Hz, case):
    nucleus, larmor_MHz, mas_Hz, iso, cq, eta = case
    n = 2048
    x_Hz = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / span_Hz))
    ctx = SimContext(nucleus=nucleus, larmor_MHz=larmor_MHz, spin_rate_Hz=mas_Hz,
                     x_ppm=x_Hz / larmor_MHz)
    y_l = np.asarray(reg.get("quad_ct").render(
        {"isotropic_chemical_shift_ppm": iso, "Cq_MHz": cq, "eta": eta,
         "shift_fwhm_ppm": 2.0, "amplitude": 1.0}, ctx), float)
    # reference on a 16x finer axis, read at the requested points: the line
    # value at each point, not mrsimulator's own 2048-point binning (which is
    # itself 2.2 % from the fine pattern on the 400 kHz 27Al axis)
    xf_Hz = np.fft.fftshift(np.fft.fftfreq(16 * n, 1.0 / span_Hz))
    y_f = _mrsim(nucleus, larmor_MHz, mas_Hz, iso, cq, eta, 2.0, xf_Hz)
    y_r = np.interp(x_Hz, xf_Hz, y_f)
    y_l, y_r = y_l / y_l.max(), y_r / y_r.max()
    # measured after the fix: <= 0.5 % (2026-12-08)
    assert np.max(np.abs(y_l - y_r)) < 0.02
