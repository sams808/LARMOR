"""A crystalline quadrupolar site (quad_ct) fits its eta, not only its C_Q.

The reference spectrum is simulated here directly with mrsimulator (a
BlochDecayCTSpectrum of one site, Gaussian broadening by an explicit numpy
convolution), independently of LARMOR's render. Before the single-site
render interpolated between its cached (C_Q, eta) keys, eta was rounded to
1/1000 and the fit's finite-difference step at eta = 0.5 (5e-4) fell inside
one key: the Jacobian column of eta was zero and eta stayed at its start
(thenardite 23Na, paper/measurements/crystalline/fit_thenardite.py).
"""
import numpy as np
import pytest

from larmor.recipe import Param, Recipe, SiteModel

NUC, LARMOR_MHZ, MAS_HZ = "23Na", 158.65109, 35714.0      # the NMRFAM thenardite spectrum
TRUE = {"Cq_MHz": 2.5, "eta": 0.62, "delta_ppm": -3.0, "fwhm_ppm": 1.0}


def _mrsimulator_spectrum(x_ppm):
    from mrsimulator import Simulator, Site, SpinSystem
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import BlochDecayCTSpectrum
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.spin_system.tensors import SymmetricTensor

    b0 = LARMOR_MHZ / abs(Isotope(symbol=NUC).gyromagnetic_ratio)
    n = 4096
    lo, hi = -40.0, 30.0
    site = Site(isotope=NUC, isotropic_chemical_shift=TRUE["delta_ppm"],
                quadrupolar=SymmetricTensor(Cq=TRUE["Cq_MHz"] * 1e6, eta=TRUE["eta"]))
    m = BlochDecayCTSpectrum(channels=[NUC], magnetic_flux_density=b0, rotor_frequency=MAS_HZ,
                             spectral_dimensions=[SpectralDimension(
                                 count=n, spectral_width=(hi - lo) * LARMOR_MHZ,
                                 reference_offset=(hi + lo) / 2 * LARMOR_MHZ)])
    sim = Simulator(spin_systems=[SpinSystem(sites=[site])], methods=[m])
    sim.config.number_of_sidebands = 16
    sim.run()
    ds = sim.methods[0].simulation
    y = np.asarray(ds.y[0].components[0].real, float)
    c = ds.x[0].coordinates
    x = c.value if str(c.unit) == "ppm" else c.to("Hz").value / LARMOR_MHZ
    o = np.argsort(x)
    x, y = np.asarray(x)[o], y[o]
    dx = x[1] - x[0]
    s = TRUE["fwhm_ppm"] / (2 * np.sqrt(2 * np.log(2)))
    k = np.exp(-0.5 * (np.arange(-int(6 * s / dx), int(6 * s / dx) + 1) * dx / s) ** 2)
    y = np.convolve(y, k / k.sum(), mode="same")
    return np.interp(x_ppm, x, y / y.max())


@pytest.fixture(scope="module")
def spectrum():
    x = np.linspace(30.0, -40.0, 3000)
    return x, _mrsimulator_spectrum(x)


def _site(cq, eta, delta, fwhm):
    return SiteModel(model="quad_ct", label="t", params={
        "isotropic_chemical_shift_ppm": Param(delta), "Cq_MHz": Param(cq, min=0.5, max=6.0),
        "eta": Param(eta, min=0.0, max=1.0), "shift_fwhm_ppm": Param(fwhm, min=0.05, max=5.0),
        "amplitude": Param(1.0)})


def test_model_moves_with_a_finite_difference_step_of_eta():
    from larmor.engine import simulate_site
    from larmor.models.base import SimContext
    x = np.linspace(-40.0, 30.0, 3000)          # ascending, as SimContext requires
    ctx = SimContext(x_ppm=x, nucleus=NUC, larmor_MHz=LARMOR_MHZ, spin_rate_Hz=MAS_HZ)
    a = simulate_site(_site(2.5, 0.5, -3.0, 1.0), ctx)
    b = simulate_site(_site(2.5, 0.5005, -3.0, 1.0), ctx)    # the fit's 1e-3 relative step
    assert np.abs(b - a).max() > 1e-6


def test_fit_recovers_eta_and_cq_of_an_independent_simulation(spectrum):
    from larmor import fit as fitmod
    x, y = spectrum
    rec = Recipe(nucleus=NUC, larmor_frequency_MHz=LARMOR_MHZ, spin_rate_Hz=MAS_HZ,
                 sites=[_site(2.2, 0.3, -2.0, 1.5)])
    res = fitmod.fit(rec, x, y, window_ppm=(-30.0, 10.0))
    p = res.recipe.sites[0].params
    assert abs(p["eta"].value - TRUE["eta"]) < 0.01
    assert abs(p["Cq_MHz"].value - TRUE["Cq_MHz"]) < 0.01
    assert abs(p["isotropic_chemical_shift_ppm"].value - TRUE["delta_ppm"]) < 0.05
    assert p["eta"].stderr is not None
