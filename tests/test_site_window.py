"""Simulated patterns against independent references, away from the cases the
models were tuned on (paper/measurements/audit20, clusters H1-H3, 2026-12-10).

H1  every Czjzek-family kernel row carries enough spinning sidebands: its
    whole-manifold centre of gravity equals the analytic second-order CT shift
    (with the pre-0.17 fixed 4 sidebands: 9.9 ppm off for 27Al at 130 MHz and
    12.5 kHz, 105 ppm for 23Na at 105.84 MHz and 10 kHz).
H2  a csa_mas sideband comb sits at delta_iso + k nu_r / SF, the data's ppm
    (before 0.17: mrsimulator's reference-frequency ppm, 1.4 % stretched for
    207Pb, 9.6 ppm at the ninth sideband here).
H3  a site far from 0 ppm renders like a direct mrsimulator simulation at its
    true shift (before 0.17: all zeros when the data window did not hold
    0 ppm); a Czjzek line is the same on a narrow and on a wide data axis.
"""
import numpy as np
import pytest

from larmor.convert import ct_second_order_shift_ppm
from larmor.models.base import SimContext, get

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def _values(model, **kw):
    v = {p.name: p.default for p in get(model).params}
    v.update(kw)
    return v


def _direct(nucleus, sf, rate, site_kw, x_out, fwhm, ct, nssb=256, dx=0.01):
    """mrsimulator run directly at the site's TRUE shift on a fine window
    around ``x_out``, Gaussian broadening by FFT, peak-normalised; axis taken
    from mrsimulator's own Hz coordinates divided by the spectrometer
    frequency (the data's ppm)."""
    from mrsimulator import Simulator, Site, SpinSystem
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import BlochDecayCTSpectrum, BlochDecaySpectrum
    from mrsimulator.spin_system.isotope import Isotope
    from scipy.signal import fftconvolve

    lo, hi = float(np.min(x_out)), float(np.max(x_out))
    pad = 0.5 * (hi - lo)
    n = int(np.ceil((hi - lo + 2 * pad) / dx))
    n += n % 2
    iso = Isotope(symbol=nucleus)
    b0 = sf / abs(iso.gyromagnetic_ratio)
    # mrsimulator turns an ISOTROPIC shift into Hz with the IUPAC reference
    # frequency of the isotope (1.4 % below gamma B0 for 207Pb) but the
    # anisotropy and the quadrupolar terms with gamma B0 = SF; ask for the
    # shift whose offset is delta_iso * SF Hz, the data's ppm
    site_kw = dict(site_kw)
    site_kw["isotropic_chemical_shift"] = (
        site_kw["isotropic_chemical_shift"] * sf * 1e6 / float(iso.B0_to_ref_freq(b0)))
    cls = BlochDecayCTSpectrum if ct else BlochDecaySpectrum
    sd = SpectralDimension(count=n, spectral_width=n * dx * sf,
                           reference_offset=0.5 * (lo + hi) * sf)
    m = cls(channels=[nucleus], magnetic_flux_density=b0, rotor_frequency=rate,
            spectral_dimensions=[sd])
    sim = Simulator(spin_systems=[SpinSystem(sites=[Site(isotope=nucleus, **site_kw)])],
                    methods=[m])
    sim.config.number_of_sidebands = nssb
    sim.run()
    x = np.asarray(sim.methods[0].spectral_dimensions[0].coordinates_Hz(), float) / sf
    y = np.asarray(sim.methods[0].simulation.y[0].components[0].real, float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    s = fwhm * FWHM_TO_SIGMA / dx
    t = np.arange(-int(8 * s) - 1, int(8 * s) + 2)
    y = fftconvolve(y, np.exp(-0.5 * (t / s) ** 2), mode="same")
    return np.interp(x_out, x, y) / y.max()


@pytest.mark.parametrize("case", ["pb207_csa", "f19_csa", "al27_quad_ct"])
def test_site_far_from_zero_ppm_matches_a_direct_simulation(case):
    if case == "pb207_csa":
        nuc, sf, rate, pos = "207Pb", 104.6, 8000.0, 1500.0
        x = np.linspace(1000.0, 2000.0, 4001)
        model, v = "csa_mas", dict(zeta_ppm=-300.0, eta=0.3)
        site = dict(isotropic_chemical_shift=pos,
                    shielding_symmetric={"zeta": -300.0, "eta": 0.3})
        ct = False
    elif case == "f19_csa":
        nuc, sf, rate, pos = "19F", 564.7, 20000.0, -120.0
        x = np.linspace(-200.0, -40.0, 3201)
        model, v = "csa_mas", dict(zeta_ppm=60.0, eta=0.5)
        site = dict(isotropic_chemical_shift=pos,
                    shielding_symmetric={"zeta": 60.0, "eta": 0.5})
        ct = False
    else:
        nuc, sf, rate, pos = "27Al", 130.318, 14000.0, 60.0
        x = np.linspace(20.0, 100.0, 1601)       # does not hold 0 ppm
        model, v = "quad_ct", dict(Cq_MHz=4.0, eta=0.4)
        site = dict(isotropic_chemical_shift=pos,
                    quadrupolar={"Cq": 4.0e6, "eta": 0.4})
        ct = True
    fwhm = 1.0
    ctx = SimContext(nucleus=nuc, larmor_MHz=sf, spin_rate_Hz=rate, x_ppm=x)
    y = get(model).render(_values(model, isotropic_chemical_shift_ppm=pos,
                                  shift_fwhm_ppm=fwhm, amplitude=1.0, **v), ctx)
    ref = _direct(nuc, sf, rate, site, x, fwhm, ct)
    assert y.max() > 0.5, "the site rendered as (nearly) zero"
    rmsd = float(np.sqrt(np.mean((y - ref) ** 2)))
    assert rmsd < 5e-3, rmsd


def test_csa_sideband_comb_is_on_the_data_ppm_scale():
    sf, rate, iso = 104.6, 8000.0, 1500.0
    x = np.linspace(iso - 1500.0, iso + 1500.0, 60001)
    ctx = SimContext(nucleus="207Pb", larmor_MHz=sf, spin_rate_Hz=rate, x_ppm=x)
    y = get("csa_mas").render(_values("csa_mas", isotropic_chemical_shift_ppm=iso,
                                      zeta_ppm=-600.0, eta=0.3, shift_fwhm_ppm=0.3,
                                      amplitude=1.0), ctx)
    i = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > 0.02 * y.max())) + 1
    a, b, c = y[i - 1], y[i], y[i + 1]
    pos = x[i] + 0.5 * (a - c) / (a - 2 * b + c) * (x[1] - x[0])
    k = np.round((pos - iso) / (rate / sf))
    assert np.abs(k).max() >= 5
    assert np.abs(pos - (iso + k * rate / sf)).max() < 0.03


@pytest.mark.slow
@pytest.mark.parametrize("nuc,sf,rate", [("27Al", 130.318, 12500.0),
                                         ("23Na", 105.84, 10000.0)])
def test_kernel_rows_reach_the_analytic_centre_of_gravity(nuc, sf, rate):
    """Whole-manifold centre of gravity of every kernel row on a window that
    holds all its sidebands; 0.06 ppm is the discretisation of the smallest
    row (measured 0.01-0.05 ppm in direct runs, audit20/fix/h1_smallrow.py)."""
    from larmor import engine
    from mrsimulator.spin_system.isotope import Isotope

    cq_max = 8.0
    spin = float(Isotope(symbol=nuc).spin)
    # window: the static CT pattern (|shift| <= 12 x the eta = 1 isotropic
    # shift scale for any eta) plus eight sideband orders, either side
    f = (spin * (spin + 1) - 0.75) / (spin ** 2 * (2 * spin - 1) ** 2)
    static_hz = 12.0 * 0.075 * (cq_max / sf) ** 2 * f * (4.0 / 3.0) * 1e6 * sf
    sw = 2.0 * (static_hz + 8.0 * rate)
    npts = int(2 * np.ceil(sw / sf / 0.05 / 2))          # 0.05 ppm per point, even
    engine.clear_kernel_cache()
    k = engine.build_kernel(nuc, sf, rate, sw_Hz=sw, npts=npts, ref_offset_ppm=0.0,
                            cq_max_MHz=cq_max, n_cq=9, n_eta=2)
    x = k.x_ppm.astype(float)
    for ie, eta in enumerate(k.eta_grid):
        for ic, cq in enumerate(k.cq_grid_MHz):
            y = k.K[ie * k.cq_grid_MHz.size + ic].astype(float)
            ana = ct_second_order_shift_ppm(cq * np.sqrt(1 + eta ** 2 / 3), spin, sf)
            assert (x * y).sum() / y.sum() == pytest.approx(ana, abs=0.06), (cq, eta)


@pytest.mark.slow
def test_czjzek_line_is_the_same_on_a_narrow_and_a_wide_axis():
    """27Al Czjzek at 400 ppm: on a 1100 ppm axis centred at 750 ppm the
    pre-0.17 kernel window (750 +- 687 ppm) did not reach x - pos < 63 ppm and
    the low side of the line was cut."""
    sf, rate = 130.318, 14000.0
    v = _values("czjzek", isotropic_chemical_shift_ppm=400.0, sigma_Cq_MHz=2.0,
                shift_fwhm_ppm=8.0, amplitude=1.0)
    narrow = np.linspace(300.0, 500.0, 801)
    wide = np.linspace(200.0, 1300.0, 4401)
    yn = get("czjzek").render(v, SimContext("27Al", sf, rate, narrow))
    yw = get("czjzek").render(v, SimContext("27Al", sf, rate, wide))
    on = np.interp(narrow, wide, yw)
    assert float(np.abs(on - yn).max()) < 0.01 * yn.max()
