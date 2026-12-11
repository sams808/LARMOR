"""2D (MQMAS) sites rendered from scaled unit patterns, fitted at the map's own
points, and the 2D processing steps that feed them (0.17; findings 08#0, 12#0,
12#1, 02#3, 11#1, 06#7, 12#3, 12#4, 12#6, 12#7, 08#10 of
paper/measurements/audit20).

References, all independent of the render:
  - the second-order isotropic shift of the central transition,
    delta_QIS = -(3/40) (C_Q / nu0)^2 [I(I+1) - 3/4] / [I^2 (2I-1)^2]
    (1 + eta^2/3) 1e6 ppm (e.g. Freude, Encyclopedia of Analytical Chemistry,
    2000), the F2 centre of gravity of a site at infinite spinning;
  - in the delta1-isotropic F1 convention of the 2D model, a 3QMAS site of a
    spin 5/2 sits at delta_iso - (10/17) delta_QIS in F1 (Amoureux and
    Fernandez, Solid State NMR 10 (1998) 211);
  - a direct mrsimulator ThreeQ_VAS map of the same site on a fine grid with
    an exact Gaussian convolution;
  - limits and invariances: an extended-Czjzek ensemble at eps -> 0 is the
    single site; removing rows and columns without signal does not change a
    fit; a shear moves each column without changing its integral;
  - the analytic sum of a sampled damped exponential (the first-point ridge).
"""
import numpy as np
import pytest

from larmor import fourier, twod
from larmor.recipe import Param, Recipe, SiteModel


def _q_shift(nucleus, nu0, cq, eta):
    from mrsimulator.spin_system.isotope import Isotope

    i = float(Isotope(symbol=nucleus).spin)
    f = (i * (i + 1.0) - 0.75) / (i ** 2 * (2.0 * i - 1.0) ** 2)
    return -0.075 * (cq / nu0) ** 2 * f * (1.0 + eta ** 2 / 3.0) * 1e6


def _quad(iso, cq, eta, fw, model="quad_ct", amp=1.0):
    return SiteModel(model=model, label="s", params={
        "isotropic_chemical_shift_ppm": Param(iso, min=iso - 20, max=iso + 20),
        "Cq_MHz": Param(cq, min=0.1, max=20.0),
        "eta": Param(eta, min=0.0, max=1.0),
        "shift_fwhm_ppm": Param(fw, min=0.1, max=20.0),
        "amplitude": Param(amp, min=0.0)})


@pytest.mark.parametrize("nucleus,nu0,method", [
    ("27Al", 130.3, "3QMAS"), ("27Al", 130.3, "5QMAS"), ("11B", 160.46, "3QMAS"),
    ("23Na", 105.8, "3QMAS"), ("17O", 54.2, "3QMAS")])
@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_site_unit_holds_the_whole_pattern(nucleus, nu0, method, eta):
    """The unit pattern of a single site carries its whole intensity: its F2
    centre of gravity is the analytic second-order isotropic shift. On the
    Czjzek unit's window (the first version of this render) the tail was
    cut: 2.7 % short at eta 0.37 and an empty pattern at eta 1."""
    h0, levels = twod._site_unit_2d(nucleus, nu0, method, int(round(eta * 1000)))
    a, b, m = levels[0]
    assert m.sum() == pytest.approx(1.0)
    f2 = a + b                                       # a = F2 - F1, b = F1
    cog = float((m * f2).sum() / m.sum())
    assert cog == pytest.approx(_q_shift(nucleus, nu0, twod._SITE_UNIT_CQ0, eta), rel=2e-3)
    if nucleus == "27Al" and method == "3QMAS":
        f1 = float((m * b).sum() / m.sum())
        assert f1 == pytest.approx(-10.0 / 17.0 * cog, rel=5e-3)


def _direct_map(nucleus, nu0, iso, cq, eta, fwhm, f2w, f1w, n2=2048, n1=1024):
    """mrsimulator ThreeQ_VAS on a fine grid, F1 converted to the
    delta1-isotropic convention with the analytic factor (k - p)/(1 + k),
    exact Gaussian convolution; returns (f2, f1, z) with unit peak."""
    from mrsimulator import Simulator, Site, SpinSystem
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import ThreeQ_VAS
    from mrsimulator.spin_system.isotope import Isotope

    iso_t = Isotope(symbol=nucleus)
    spin = float(iso_t.spin)

    def c4(m):
        return m * (18.0 * spin * (spin + 1.0) - 34.0 * m * m - 5.0)
    r = c4(1.5) / c4(0.5)
    p = -3 if r < 0 else 3
    c = (abs(r) - p) / (1.0 + abs(r))
    nat = sorted((c * f1w[0], c * f1w[1]))
    m = ThreeQ_VAS(channels=[nucleus], magnetic_flux_density=nu0 / abs(iso_t.gyromagnetic_ratio),
                   spectral_dimensions=[
                       SpectralDimension(count=n1, spectral_width=(nat[1] - nat[0]) * nu0,
                                         reference_offset=0.5 * (nat[0] + nat[1]) * nu0),
                       SpectralDimension(count=n2, spectral_width=(f2w[1] - f2w[0]) * nu0,
                                         reference_offset=0.5 * (f2w[0] + f2w[1]) * nu0)])
    sys_ = SpinSystem(sites=[Site(isotope=nucleus, isotropic_chemical_shift=iso,
                                  quadrupolar={"Cq": cq * 1e6, "eta": eta})])
    sim = Simulator(spin_systems=[sys_], methods=[m])
    sim.config.integration_density = 120
    sim.run()
    ds = sim.methods[0].simulation
    def ppm(x):
        co = x.coordinates
        return np.asarray(co.value if str(co.unit) == "ppm" else co.to("Hz").value / nu0, float)
    f2 = ppm(ds.x[0])
    f1 = ppm(ds.x[1]) / c
    o2, o1 = np.argsort(f2), np.argsort(f1)
    f2, f1 = f2[o2], f1[o1]
    z = np.asarray(ds.y[0].components[0].real, float)[np.ix_(o1, o2)]
    s = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    k1 = np.fft.fftfreq(n1, d=f1[1] - f1[0])[:, None]
    k2 = np.fft.rfftfreq(n2, d=f2[1] - f2[0])[None, :]
    z = np.fft.irfft2(np.fft.rfft2(z) * np.exp(-2 * np.pi ** 2 * s * s * (k1 ** 2 + k2 ** 2)),
                      s=z.shape)
    return f2, f1, z / z.max()


@pytest.mark.slow
def test_discrete_site_matches_direct_mrsimulator_map():
    """A narrow quad_ct line on a map's own display grid (twod._kernel_for)
    against a direct simulation: within 2 % of the peak at every point. The
    0.16 basis render binned the pattern into the 192 x 96 kernel pixels
    (4.7 ppm along F2 on the shipped map) and moved it by interpolation:
    tens of percent off for narrow lines (findings 02#3, 11#1)."""
    nuc, nu0 = "27Al", 130.3
    f2, f1, zref = _direct_map(nuc, nu0, 60.0, 4.37, 0.37, 1.5, (-80.0, 140.0), (-60.0, 150.0))
    frame = twod.Data2D(f2_ppm=np.linspace(-200, 200, 801), f1_ppm=np.linspace(-20, 130, 151),
                        z=np.zeros((151, 801)), nucleus=nuc, larmor_MHz=nu0)
    rec = Recipe(nucleus=nuc, larmor_frequency_MHz=nu0, sites=[_quad(60.0, 4.37, 0.37, 1.5)])
    k = twod._kernel_for(rec, frame)
    z = twod.simulate_2d(rec, k)[0]
    from scipy.interpolate import RegularGridInterpolator
    it = RegularGridInterpolator((f1, f2), zref, bounds_error=False, fill_value=0.0)
    G1, G2 = np.meshgrid(k.f1_ppm, k.f2_ppm, indexing="ij")
    zr = it(np.stack([G1.ravel(), G2.ravel()], -1)).reshape(G1.shape)
    sel = (G1 > -40) & (G1 < 130) & (G2 > -60) & (G2 < 120)
    assert z.max() > 0.5 * zr.max()
    assert np.abs(z / z.max() - zr / zr.max())[sel].max() < 0.02


def test_czjzek_map_is_smooth_in_sigma():
    """sigma_Cq 3 MHz, line_fwhm 0 (the default), 27Al at 130.3 MHz: a 0.1 %
    step of sigma changes the map by about 0.2 % of its norm once the part
    proportional to the map (absorbed by the amplitude) is removed. The 0.16
    render drew each unit cell as a point: cells of 0.75 ppm against a
    smoothing of one grid point, a dot lattice that the same step moved by
    13-40 % (finding 08#0); fits returned sigma at its start."""
    rec = Recipe(nucleus="27Al", larmor_frequency_MHz=130.3, sites=[SiteModel(
        model="czjzek", label="g", params={
            "isotropic_chemical_shift_ppm": Param(62.0), "sigma_Cq_MHz": Param(3.0),
            "shift_fwhm_ppm": Param(8.0), "line_fwhm_ppm": Param(0.0, vary=False),
            "amplitude": Param(1.0)})])
    frame = twod.Data2D(f2_ppm=np.linspace(-20.0, 100.0, 384), f1_ppm=np.linspace(30.0, 110.0, 192),
                        z=np.zeros((192, 384)), nucleus="27Al", larmor_MHz=130.3)
    k = twod._kernel_for(rec, frame)
    m0 = twod.simulate_2d(rec, k)[0]
    rec.sites[0].params["sigma_Cq_MHz"].value = 3.003
    m1 = twod.simulate_2d(rec, k)[0]
    d = m1 - m0
    rest = d - (d * m0).sum() / (m0 * m0).sum() * m0
    assert np.linalg.norm(rest) / np.linalg.norm(m0) < 0.01


def test_line_width_below_one_point_still_moves_the_map():
    """The round width has a floor of one map point (sigma f = pix/sqrt 12),
    a smooth one (the width itself from 2f up): below it a larger width still
    broadens the map (for a discrete site the round width is shift_fwhm_ppm;
    test_twod_czjzek checks that a width above the floor does not depend on
    the grid). The floor was
    max(sl, f), flat below one point, so a co-fit that wandered there kept
    line_fwhm at 0.07 ppm with no derivative and no error (audit20 e09,
    paper/measurements/audit20/fix/h13_line_floor_probe_max.log)."""
    f2 = -414.41 + 0.8921 * np.arange(400, 600)           # the example's 0.89 ppm F2 step
    f1 = -16.86 + 2.2041 * np.arange(64)
    k = twod.target_kernel("27Al", 130.3, f2, f1)
    maps = [twod.simulate_site_2d(_quad(60.0, 4.0, 0.3, w), k) for w in (0.05, 0.15)]
    assert np.linalg.norm(maps[1] - maps[0]) / np.linalg.norm(maps[0]) > 1e-4


def test_ext_czjzek_at_small_eps_is_the_single_site():
    """eps -> 0 leaves the dominant tensor: the ext_czjzek map is the quad_ct
    map of (C_Q, eta). The 0.16 render blended the 40 x 6 (C_Q, eta) basis,
    nodes 0.41 MHz and 0.2 apart (finding 12#0)."""
    nuc, nu0 = "11B", 160.46
    frame = twod.Data2D(f2_ppm=np.linspace(-20, 40, 241), f1_ppm=np.linspace(-3, 31, 137),
                        z=np.zeros((137, 241)), nucleus=nuc, larmor_MHz=nu0)
    q = Recipe(nucleus=nuc, larmor_frequency_MHz=nu0, sites=[_quad(18.0, 2.6, 0.2, 1.5)])
    e = Recipe(nucleus=nuc, larmor_frequency_MHz=nu0, sites=[SiteModel(
        model="ext_czjzek", label="e", params={
            "isotropic_chemical_shift_ppm": Param(18.0), "Cq_MHz": Param(2.6),
            "eta": Param(0.2), "eps": Param(0.002), "shift_fwhm_ppm": Param(0.0),
            "line_fwhm_ppm": Param(1.5), "amplitude": Param(1.0)})])
    k = twod._kernel_for(q, frame)
    zq, ze = twod.simulate_2d(q, k)[0], twod.simulate_2d(e, k)[0]
    assert np.abs(ze - zq).max() < 0.03


_E01 = {}


def _e01_map(f2_out, f1_out):
    """The 27Al quad_ct site of paper/measurements/audit20 E1 (iso 60, C_Q
    4.37 MHz, eta 0.37, FWHM 3 ppm), direct map point-sampled at the output
    grid, unit maximum."""
    from scipy.interpolate import RectBivariateSpline

    if "map" not in _E01:
        _E01["map"] = _direct_map("27Al", 130.3, 60.0, 4.37, 0.37, 3.0,
                                  (-80.0, 140.0), (-60.0, 150.0))
    f2, f1, z = _E01["map"]
    out = RectBivariateSpline(f1, f2, z, kx=3, ky=3)(f1_out, f2_out)
    return twod.Data2D(f2_ppm=np.asarray(f2_out, float), f1_ppm=np.asarray(f1_out, float),
                       z=out / out.max(), nucleus="27Al", larmor_MHz=130.3)


def _fit(d, site):
    rec = Recipe(nucleus="27Al", larmor_frequency_MHz=130.3, sites=[site])
    rec.mqmas_f1_ref_vary = False
    return rec, twod.fit_2d(rec, d)


@pytest.mark.slow
def test_fit_2d_residual_is_the_map_and_crop_invariant():
    """A discrete site fitted on a direct map returns the truth; the residual
    has one entry per measured point (no kernel grid, no padded F1 rows;
    findings 12#1, 12#7, 08#10), and a crop that keeps the whole peak returns
    the same fit. 0.16 returned C_Q 4.360 / eta 0.368 / FWHM 2.77 on the full
    map (12-2d-fit-and-processing/e01_single_site.log), and on the crop raised
    'the model simulates to all zeros' (12#5)."""
    full = _e01_map(np.linspace(-40, 110, 301), np.linspace(-20, 110, 131))
    crop = full.region((30.0, 80.0), (40.0, 90.0))
    fits = []
    for d in (full, crop):
        rec, res = _fit(d, _quad(59.0, 4.0, 0.2, 2.0))
        assert res.lmfit_result.residual.size == d.z.size
        fits.append(rec.sites[0].params)
    a, b = fits
    for p in ("isotropic_chemical_shift_ppm", "Cq_MHz", "eta", "shift_fwhm_ppm"):
        assert b[p].value == pytest.approx(a[p].value, rel=1e-3, abs=1e-3)
    # the truth: measured 60.0002 / 4.3720 / 0.3694 / 3.010, the same with
    # reference bins 4 times finer (paper/measurements/audit20/fix/
    # h13_e01_bias_probe_after.log)
    assert a["isotropic_chemical_shift_ppm"].value == pytest.approx(60.0, abs=0.01)
    assert a["Cq_MHz"].value == pytest.approx(4.37, rel=1e-3)
    assert a["eta"].value == pytest.approx(0.37, abs=2e-3)
    assert a["shift_fwhm_ppm"].value == pytest.approx(3.0, rel=5e-3)


@pytest.mark.slow
def test_quad_csa_terms_the_2d_render_ignores_are_held():
    """zeta and eta_cs do not enter the 2D render (infinite spinning, no CSA
    term): free, they had a zero Jacobian column and no parameter got an
    error (finding 01#2)."""
    d = _e01_map(np.linspace(20, 80, 121), np.linspace(40, 90, 51))
    site = SiteModel(model="quad_csa", label="c", params={
        "isotropic_chemical_shift_ppm": Param(59.0, min=40, max=80),
        "Cq_MHz": Param(4.2, min=0.1, max=20), "eta_q": Param(0.3, min=0, max=1),
        "zeta_ppm": Param(20.0), "eta_cs": Param(0.5, min=0, max=1),
        "shift_fwhm_ppm": Param(2.5, min=0.1, max=20), "amplitude": Param(1.0, min=0)})
    rec, res = _fit(d, site)
    assert len(getattr(res, "held", ())) == 2
    assert res.lmfit_result.errorbars
    assert site.params["Cq_MHz"].stderr
    assert not site.params["zeta_ppm"].stderr
    assert site.params["Cq_MHz"].value == pytest.approx(4.37, rel=1e-3)


_NA = {}


def _na_map():
    """A narrow 23Na 3QMAS site (iso 5, C_Q 2.2 MHz, eta 0.5, FWHM 1 ppm,
    105.8 MHz; audit20 E8 iv), direct map point-sampled, unit maximum."""
    from scipy.interpolate import RectBivariateSpline

    if "map" not in _NA:
        _NA["map"] = _direct_map("23Na", 105.8, 5.0, 2.2, 0.5, 1.0,
                                 (-90.0, 70.0), (-50.0, 70.0))
    f2, f1, z = _NA["map"]
    f2o, f1o = np.arange(-60.0, 40.01, 0.2), np.arange(-20.0, 40.01, 0.25)
    out = RectBivariateSpline(f1, f2, z, kx=3, ky=3)(f1o, f2o)
    return twod.Data2D(f2_ppm=f2o, f1_ppm=f1o, z=out / out.max(),
                       nucleus="23Na", larmor_MHz=105.8)


def _na_fit(d, iso, cq, eta, fw):
    rec = Recipe(nucleus="23Na", larmor_frequency_MHz=105.8,
                 sites=[_quad(iso, cq, eta, fw)])
    rec.mqmas_f1_ref_vary = False
    return rec, twod.fit_2d(rec, d)


@pytest.mark.slow
def test_a_site_placed_on_the_ridge_maximum_fits_a_narrow_line():
    """A click on the ridge maximum places the site's own ridge maximum
    there, and the fit converges from that start. Until 0.17 a click set
    delta_iso to the clicked F1: with the model defaults (C_Q 3 MHz, eta 0.2,
    FWHM 2) the start ridge lay 12 ppm higher in F1 than a 1 ppm-wide 23Na
    ridge, with no overlap, and the fit stopped at amplitude 0
    (paper/measurements/audit20/fix/h13_click_seed_probe.log)."""
    d = _na_map()
    i1, i2 = np.unravel_index(int(np.argmax(d.z)), d.z.shape)
    c2, c1 = float(d.f2_ppm[i2]), float(d.f1_ppm[i1])
    v = {"isotropic_chemical_shift_ppm": c1, "Cq_MHz": 3.0, "eta": 0.2,
         "shift_fwhm_ppm": 2.0, "amplitude": 1.0}
    v.update(twod.place_site_on_map("quad_ct", v, d, c2, c1))
    rec = Recipe(nucleus="23Na", larmor_frequency_MHz=105.8,
                 sites=[_quad(v["isotropic_chemical_shift_ppm"], v["Cq_MHz"], 0.2, 2.0)])
    m = twod.model_on_data(rec, twod._kernel_for(rec, d), d.f1_ppm, d.f2_ppm, 0.0)
    j1, j2 = np.unravel_index(int(np.argmax(m)), m.shape)
    assert abs(d.f2_ppm[j2] - c2) <= 0.2 + 1e-9 and abs(d.f1_ppm[j1] - c1) <= 0.25 + 1e-9
    rec, res = _na_fit(d, v["isotropic_chemical_shift_ppm"], v["Cq_MHz"], 0.2, 2.0)
    p = rec.sites[0].params
    assert p["isotropic_chemical_shift_ppm"].value == pytest.approx(5.0, abs=0.01)
    assert p["Cq_MHz"].value == pytest.approx(2.2, rel=1e-3)
    assert p["eta"].value == pytest.approx(0.5, abs=2e-3)
    assert p["shift_fwhm_ppm"].value == pytest.approx(1.0, rel=1e-2)


@pytest.mark.slow
def test_fit_2d_refuses_a_start_that_misses_the_peaks():
    """A start whose pattern lies where the map is empty gives the fit no
    gradient. 0.17 before this check pre-scaled the amplitude to zero and
    returned amplitude 6e-8 with errors of 1e4 after 6 evaluations
    (12-2d-fit-and-processing/e08_discrete_wide_h13.log, case iv)."""
    d = _na_map()
    with pytest.raises(ValueError, match="do not overlap the measured peaks"):
        _na_fit(d, 4.0, 1.9, 0.3, 0.7)


# ---------------------------------------------------------------- processing

def test_shear_is_circular_and_keeps_every_column():
    """A shear moves each F2 column along F1: its integral is unchanged and
    what leaves one edge returns at the other. The 0.16 shear interpolated
    with zeros outside the window and dropped 8-10 % of the shipped map's
    signal (finding 12#3)."""
    rng = np.random.default_rng(3)
    f2, f1 = np.linspace(-50, 50, 64), np.linspace(-40, 40, 48)
    z = rng.random((48, 64))
    s = twod.shear(twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=z), 0.7, 10.0)
    assert np.allclose(s.z.sum(axis=0), z.sum(axis=0))
    # about the carrier: the carrier's column does not move
    j = int(np.argmin(np.abs(f2 - 10.0)))
    s2 = twod.shear(twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=z), 0.7, ref_ppm=f2[j])
    assert np.allclose(s2.z[:, j], z[:, j])
    # a whole-point shift is exact: column j + 3 moves by 0.7 * 3 * dF2 / dF1 points
    step1, step2 = f1[1] - f1[0], f2[1] - f2[0]
    fac = 2.0 * step1 / (3.0 * step2)                  # two points for three columns
    s3 = twod.shear(twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=z), fac, ref_ppm=f2[j])
    assert np.allclose(s3.z[:, j + 3], np.roll(z[:, j + 3], 2))


def test_shear_pivot_defaults_to_the_recorded_carrier():
    f2, f1 = np.linspace(-50, 50, 64), np.linspace(-40, 40, 48)
    z = np.random.default_rng(1).random((48, 64))
    d = twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=z, f2_carrier_ppm=12.5)
    assert np.allclose(twod.shear(d, -1.1).z, twod.shear(d, -1.1, ref_ppm=12.5).z)
    assert twod.shear(d, -1.1).f2_carrier_ppm == 12.5
    # a recorded op without a pivot (0.16 sessions) replays about 0 ppm
    r = twod.replay_ops(d, [{"op": "shear", "factor": -1.1}])
    assert np.allclose(r.z, twod.shear(d, -1.1, ref_ppm=0.0).z)


def _states_line(n1=11, n2=256, sw=1000.0, f1=120.0, f2=-200.0, t2s=0.02, t1s=0.004):
    t1 = np.arange(n1) / sw
    t2 = np.arange(n2) / sw
    direct = np.exp(2j * np.pi * f2 * t2 - t2 / t2s)[None, :]
    env = np.exp(-t1 / t1s)[:, None]
    ser = np.empty((2 * n1, n2), complex)
    ser[0::2] = env * np.cos(2 * np.pi * f1 * t1)[:, None] * direct
    ser[1::2] = env * np.sin(2 * np.pi * f1 * t1)[:, None] * direct
    return ser, env.ravel()


def test_ft2d_halves_the_first_t1_point():
    """Without the first t1 point halved, every F2 column with signal carries
    a constant of half that point along F1: 0.5 / sum(envelope) of the peak
    (analytic), 7-9 % with 11 increments (finding 12#4). TopSpin's proc2s
    FCOR is 0.5; so is FT2DParams.f1_fcor."""
    ser, env = _states_line()
    ridge = 0.5 / env.sum()

    def far_ridge(p):
        re = fourier.ft2d(ser, 1000.0, 1000.0, 100.0, 100.0, params=p)[2].real
        i1, i2 = np.unravel_index(int(np.argmax(re)), re.shape)
        far = np.abs(np.arange(re.shape[0]) - i1) > re.shape[0] // 4
        return float(re[far, i2].mean() / re.max())
    unscaled = fourier.FT2DParams(mode="States")
    unscaled.f1_fcor = 1.0
    assert far_ridge(unscaled) == pytest.approx(ridge, rel=0.25)      # the reference
    assert abs(far_ridge(fourier.FT2DParams(mode="States"))) < 0.2 * ridge


def test_ft2d_from_nmrdata_takes_the_mode_from_fnmode():
    """Parameters without a mode use the data's FnMODE. The main window passes
    parameters (its F2 window functions) without one, and until 0.17 every
    ser was then transformed as States: a States-TPPI line half the F1
    spectral width away (finding 12#6)."""
    from larmor.io.bruker import Axis, NMRData

    ser, _ = _states_line(n1=16)
    tppi = ser.copy()
    tppi[2::4] *= -1
    tppi[3::4] *= -1
    meta = {"larmor_MHz": 100.0, "nucleus": "27Al", "fnmode": "States-TPPI"}
    raw = NMRData(ndim=2, domain="time", data=tppi,
                  axes=[Axis("27Al", "s", None, obs_MHz=100.0, sw_Hz=1000.0),
                        Axis("27Al", "s", None, obs_MHz=100.0, sw_Hz=1000.0)],
                  meta=meta)
    a = fourier.ft2d_from_nmrdata(raw)
    b = fourier.ft2d_from_nmrdata(raw, fourier.FT2DParams(f2_ops=[{"op": "em", "lb_hz": 1.0}]))
    ia = np.unravel_index(int(np.argmax(a.z)), a.z.shape)
    ib = np.unravel_index(int(np.argmax(b.z)), b.z.shape)
    assert a.f1_ppm[ia[0]] == pytest.approx(1.2, abs=0.1)
    assert b.f1_ppm[ib[0]] == pytest.approx(a.f1_ppm[ia[0]], abs=1e-9)
