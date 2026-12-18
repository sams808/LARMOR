"""2D MQMAS engine: kernel, simulation, shear and fitting."""
import numpy as np
import pytest

from larmor import twod
from larmor.recipe import Param, Recipe, SiteModel

from conftest import BRUKER_2RR_MQMAS, CAALGLASS_MQ, require


def test_hypercomplex_phasing_is_exact():
    """With the imaginary quadrant present, a p0 rotation exactly recovers the
    absorption spectrum (Hilbert can only approximate this)."""
    n2, n1 = 256, 48
    f2 = np.linspace(-100, 100, n2); f1 = np.linspace(-50, 50, n1)
    x = (f2 - 10) / 2.0
    absorption = (1 / (1 + x ** 2))[None, :] * np.ones((n1, 1))
    dispersion = (x / (1 + x ** 2))[None, :] * np.ones((n1, 1))
    # rr + i*ri = (A + iD) * exp(-i*50deg): the error TopSpin's PHC0 = 50
    # undoes, as rr' = Re((rr + i*ri) * exp(+i*PHC0)) (p0 = PHC0 since 0.17)
    th = np.deg2rad(50.0)
    rr = absorption * np.cos(th) + dispersion * np.sin(th)
    ri = -absorption * np.sin(th) + dispersion * np.cos(th)
    d = twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=rr, ri=ri,
                    ir=np.zeros_like(rr), ii=np.zeros_like(rr))
    assert d.has_hyper
    fixed = d.phased("f2", 50.0, 0.0, pivot_ppm=10.0)
    assert np.max(np.abs(fixed.z - absorption)) < 1e-9
    # phase_line preview matches the applied row exactly
    line = d.phase_line("f2", n1 // 2, 50.0, 0.0, 10.0)
    assert np.allclose(line, fixed.z[n1 // 2], atol=1e-9)


def _small_kernel():
    """A deliberately small kernel: these tests check physics and plumbing,
    not resolution."""
    return twod.build_mqmas_kernel(
        "27Al", 195.483, f2_window=(150.0, -100.0), f1_window=(120.0, -60.0),
        n2=64, n1=48, n_cq=10, n_eta=3, cq_max_MHz=12.0)


def _czjzek_recipe(sigma=2.0, pos=60.0):
    return Recipe(nucleus="27Al", larmor_frequency_MHz=195.483,
                  spin_rate_Hz=0.0,
                  sites=[SiteModel(model="czjzek", label="AlO4", params={
                      "isotropic_chemical_shift_ppm": Param(pos, min=0, max=120),
                      "sigma_Cq_MHz": Param(sigma, min=0.2, max=8.0),
                      "shift_fwhm_ppm": Param(6.0, min=1.0, max=30.0),
                      "amplitude": Param(1.0, min=0.0)})])


# ---------------------------------------------------------------- kernel
@pytest.mark.slow
def test_kernel_shape_and_caching():
    k = _small_kernel()
    assert k.K.shape == (10 * 3, 48, 64)
    assert k.shape == (48, 64)
    assert np.all(np.diff(k.f2_ppm) > 0) and np.all(np.diff(k.f1_ppm) > 0)
    assert np.isfinite(k.K).all()
    # cached: the second call must be the very same object
    assert _small_kernel() is k


def test_unknown_method_rejected():
    with pytest.raises(ValueError, match="unknown 2D method"):
        twod.build_mqmas_kernel("27Al", 195.5, (100, -100), (100, -100),
                                method="17QMAS")


@pytest.mark.slow
def test_kernel_weights_normalize():
    k = _small_kernel()
    w = k.weights(2.0)
    assert w.shape == (30,)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()
    we = k.ext_weights(5.0, 0.2, 0.3)
    assert we.sum() == pytest.approx(1.0)


# ---------------------------------------------------------------- physics
@pytest.mark.slow
def test_mqmas_peak_lies_off_the_diagonal_by_the_quadrupolar_shift():
    """The whole point of MQMAS: a quadrupolar site is displaced from the
    F1 = F2 diagonal, and MORE so when Cq (here sigma) grows."""
    k = _small_kernel()

    def peak_of(sigma):
        r = _czjzek_recipe(sigma=sigma, pos=60.0)
        z, _ = twod.simulate_2d(r, k)
        i1, i2 = np.unravel_index(int(np.argmax(z)), z.shape)
        return k.f1_ppm[i1], k.f2_ppm[i2]

    f1_small, f2_small = peak_of(0.5)
    f1_big, f2_big = peak_of(4.0)
    # a small-Cq site sits close to its isotropic shift on both axes
    assert abs(f1_small - 60.0) < 25.0
    # a large-Cq site is pushed further from the diagonal
    assert abs(f1_big - f2_big) > abs(f1_small - f2_small)


@pytest.mark.slow
def test_wider_czjzek_broadens_the_2d_footprint():
    k = _small_kernel()
    def area(sigma):
        z, _ = twod.simulate_2d(_czjzek_recipe(sigma=sigma), k)
        return int((z > 0.5 * z.max()).sum())
    assert area(4.0) > area(1.0)


def _f2f1_correlation(z, k):
    """Intensity-weighted Pearson correlation between the F2 and F1 axes."""
    F2, F1 = np.meshgrid(k.f2_ppm, k.f1_ppm)      # z is (n1, n2)
    p = z / z.sum()
    m2 = (p * F2).sum(); m1 = (p * F1).sum()
    v2 = (p * (F2 - m2) ** 2).sum(); v1 = (p * (F1 - m1) ** 2).sum()
    cov = (p * (F2 - m2) * (F1 - m1)).sum()
    return cov / np.sqrt(v2 * v1)


@pytest.mark.slow
def test_dCS_distribution_elongates_the_peak_along_the_diagonal():
    """dmfit's dCS: a distribution of isotropic shifts moves F2 and F1 together,
    so growing it must raise the F2-F1 correlation toward the +1 diagonal."""
    k = _small_kernel()

    def corr(dcs):
        r = _czjzek_recipe(sigma=1.0, pos=50.0)
        r.sites[0].params["shift_fwhm_ppm"].value = dcs
        z, _ = twod.simulate_2d(r, k)
        return _f2f1_correlation(z, k)

    assert corr(25.0) > corr(3.0) + 0.1
    assert corr(25.0) > 0.6                       # strongly diagonal


@pytest.mark.slow
def test_line_broadening_is_round_not_diagonal():
    """The round point broadening (dmfit wid) must NOT elongate along the
    diagonal the way the CS distribution does -- that is the whole reason they
    are separate parameters."""
    k = _small_kernel()

    def corr_with(dcs, line):
        r = _czjzek_recipe(sigma=1.0, pos=50.0)
        r.sites[0].params["shift_fwhm_ppm"].value = dcs
        r.sites[0].params["line_fwhm_ppm"] = Param(line, min=0.0)
        z, _ = twod.simulate_2d(r, k)
        return _f2f1_correlation(z, k)

    # same tiny CS distribution; adding round broadening barely moves the
    # correlation, while the CS distribution drives it strongly positive
    round_corr = corr_with(2.0, 20.0)
    diag_corr = corr_with(20.0, 0.0)
    assert diag_corr > round_corr + 0.2


def test_czjzek_1d_line_broadening_adds_in_quadrature():
    """1D: dCS and the round line width both blur the single MAS dimension, so
    they combine in quadrature -- and line=0 reproduces the legacy width."""
    from larmor.models.quadrupolar import _czjzek_fwhm

    assert _czjzek_fwhm({"shift_fwhm_ppm": 10.0}) == pytest.approx(10.0)
    assert _czjzek_fwhm({"shift_fwhm_ppm": 10.0, "line_fwhm_ppm": 0.0}) == \
        pytest.approx(10.0)
    assert _czjzek_fwhm({"shift_fwhm_ppm": 8.0, "line_fwhm_ppm": 6.0}) == \
        pytest.approx(10.0)


@pytest.mark.slow
def test_amplitude_scales_linearly():
    k = _small_kernel()
    r1 = _czjzek_recipe()
    z1, _ = twod.simulate_2d(r1, k)
    r2 = _czjzek_recipe()
    r2.sites[0].params["amplitude"].value = 3.0
    z2, _ = twod.simulate_2d(r2, k)
    assert z2.max() == pytest.approx(3.0 * z1.max(), rel=1e-6)


@pytest.mark.slow
def test_unsupported_model_in_2d_is_rejected():
    k = _small_kernel()
    r = Recipe(nucleus="27Al", larmor_frequency_MHz=195.5,
               sites=[SiteModel(model="gauss_lor", params={
                   "isotropic_chemical_shift_ppm": Param(0.0),
                   "shift_fwhm_ppm": Param(5.0), "amplitude": Param(1.0),
                   "gl": Param(1.0)})])
    with pytest.raises(ValueError, match="no 2D implementation"):
        twod.simulate_2d(r, k)


# ---------------------------------------------------------------- data ops
def test_data2d_region_and_projection():
    f2 = np.linspace(-50, 50, 40)
    f1 = np.linspace(-20, 20, 30)
    z = np.zeros((30, 40))
    z[15, 20] = 1.0
    d = twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=z)
    r = d.region(f2_range=(-10, 10), f1_range=(-5, 5))
    assert r.z.shape[0] < 30 and r.z.shape[1] < 40
    assert d.projection("f2").shape == (40,)
    assert d.projection("f1").shape == (30,)
    assert d.projection("f2").max() == pytest.approx(1.0)
    assert d.normalized().z.max() == pytest.approx(1.0)


def test_shear_moves_intensity_predictably():
    f2 = np.linspace(-50, 50, 101)
    f1 = np.linspace(-50, 50, 101)
    z = np.zeros((101, 101))
    j = 75                       # f2 = +25 ppm
    i = 50                       # f1 = 0 ppm
    z[i, j] = 1.0
    d = twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=z)
    sh = twod.shear(d, factor=1.0, ref_ppm=0.0)
    # F1' = F1 + 1.0 * (F2 - 0) -> the point moves up by 25 ppm in F1
    i_new = int(np.argmax(sh.z[:, j]))
    assert f1[i_new] == pytest.approx(25.0, abs=1.5)
    assert any("sheared" in n for n in sh.notes)


# ---------------------------------------------------------------- fit
@pytest.mark.slow
def test_fit_2d_recovers_a_synthetic_czjzek_site():
    k = _small_kernel()
    truth = _czjzek_recipe(sigma=2.5, pos=65.0)
    z_true, _ = twod.simulate_2d(truth, k)
    rng = np.random.default_rng(0)
    data = twod.Data2D(f2_ppm=k.f2_ppm, f1_ppm=k.f1_ppm,
                       z=z_true + rng.normal(0, 0.004, z_true.shape),
                       nucleus="27Al", larmor_MHz=195.483)

    start = _czjzek_recipe(sigma=1.2, pos=60.0)      # δiso started near the peak
    res = twod.fit_2d(start, data, kernel=k)
    p = start.sites[0].params
    assert res.rmsd < 0.05
    assert p["sigma_Cq_MHz"].value == pytest.approx(2.5, abs=0.6)
    assert p["isotropic_chemical_shift_ppm"].value == pytest.approx(65.0, abs=6.0)
    assert res.z_fit.shape == k.shape
    assert len(res.per_site) == 1


@pytest.mark.slow
def test_fit_2d_recovers_the_f1_reference_offset():
    """The kernel is δ1-isotropic; an experiment whose F1 axis is referenced β
    ppm away is aligned by fitting that offset, and it is held when fixed."""
    k = _small_kernel()
    truth = _czjzek_recipe(sigma=2.0, pos=55.0)
    z, _ = twod.simulate_2d(truth, k)                # model on the iso grid
    # experiment: same lineshape but its F1 axis is referenced 12 ppm lower
    data = twod.Data2D(f2_ppm=k.f2_ppm, f1_ppm=k.f1_ppm - 12.0, z=z,
                       nucleus="27Al", larmor_MHz=195.483)

    # hold the physical params (δiso sets the diagonal via F2, so it can absorb
    # an F1 offset); with them fixed, β alone must take up the referencing shift
    auto = _czjzek_recipe(sigma=2.0, pos=55.0)
    for name in ("isotropic_chemical_shift_ppm", "sigma_Cq_MHz", "shift_fwhm_ppm"):
        auto.sites[0].params[name].vary = False
    twod.fit_2d(auto, data, kernel=k)
    assert auto.mqmas_f1_ref_ppm == pytest.approx(-12.0, abs=3.0)

    held = _czjzek_recipe(sigma=2.0, pos=55.0)        # user fixes the referencing
    held.mqmas_f1_ref_ppm = 5.0
    held.mqmas_f1_ref_vary = False
    twod.fit_2d(held, data, kernel=k)
    assert held.mqmas_f1_ref_ppm == 5.0              # untouched by the fit


@pytest.mark.slow
def test_fit_2d_reports_uncertainties():
    k = _small_kernel()
    truth = _czjzek_recipe(sigma=2.0, pos=60.0)
    z, _ = twod.simulate_2d(truth, k)
    rng = np.random.default_rng(1)
    data = twod.Data2D(f2_ppm=k.f2_ppm, f1_ppm=k.f1_ppm,
                       z=z + rng.normal(0, 0.01, z.shape),
                       nucleus="27Al", larmor_MHz=195.483)
    r = _czjzek_recipe(sigma=1.6, pos=57.0)
    res = twod.fit_2d(r, data, kernel=k)
    assert res.lmfit_result.errorbars
    assert r.sites[0].params["sigma_Cq_MHz"].stderr is not None
    assert "sigma" in res.report or "s0_sigma" in res.report


@pytest.mark.slow
def test_fit_2d_names_a_parameter_that_finished_on_a_bound():
    """A map simulated at sigma 1.0 MHz, fitted with sigma bounded below at
    2.0: the constrained optimum lies on that bound, so the fit must say so;
    the same map fitted with the bound below the truth must not (the notice
    is the 1D fit's rule, paramstatus.bound_side)."""
    k = _small_kernel()
    truth = _czjzek_recipe(sigma=1.0, pos=60.0)
    truth.sites[0].params["sigma_Cq_MHz"].min = 0.2
    z, _ = twod.simulate_2d(truth, k)
    data = twod.Data2D(f2_ppm=k.f2_ppm, f1_ppm=k.f1_ppm, z=z,
                       nucleus="27Al", larmor_MHz=195.483)

    pinned = _czjzek_recipe(sigma=3.0, pos=60.0)
    pinned.sites[0].params["sigma_Cq_MHz"].min = 2.0
    res = twod.fit_2d(pinned, data, kernel=k)
    assert pinned.sites[0].params["sigma_Cq_MHz"].value == pytest.approx(2.0, abs=2e-3)
    assert res.at_bounds == ["s0.sigma_Cq_MHz"]
    assert "finished at a bound" in res.report and "s0.sigma_Cq_MHz" in res.report

    free = _czjzek_recipe(sigma=1.5, pos=60.0)
    res = twod.fit_2d(free, data, kernel=k)
    assert free.sites[0].params["sigma_Cq_MHz"].value == pytest.approx(1.0, abs=0.2)
    assert res.at_bounds == []
    assert "finished at a bound" not in res.report


# ---------------------------------------------------------------- real file
def test_caalglass_mq_parses_as_2d():
    """The user's real MQMAS dmfit file: it must be recognized as 2D with
    its Czjzek sites (fitting it needs the full-size kernel; this asserts the
    import path the 2D engine consumes)."""
    from larmor.io import fxmla

    dm = fxmla.read(require(CAALGLASS_MQ))
    assert dm.is_2d
    assert dm.fit_mode == "MQMAS"
    dim = dm.dimensions[0]
    assert dim.nucleus == "27Al"
    assert all(ln.model_name == "CzSimple" for ln in dim.lines)
    recipe, warnings = fxmla.to_recipe(dm)
    assert [s.model for s in recipe.sites] == ["czjzek", "czjzek"]
    assert any("MQMAS" in w for w in warnings)


@pytest.mark.slow
def test_fit_2d_on_real_mqmas_data_gives_a_sane_fit():
    """Closes a real gap found in a code-generality survey: every existing
    fit_2d test (above) fits a SELF-GENERATED synthetic "experiment" (a pure
    round-trip on data twod.simulate_2d itself produced) -- 2D MQMAS fitting
    had never actually been run against a real experimental dataset in the
    suite. This fits a real 27Al 3QMAS 2rr (neg8A2O-0F/35) with one czjzek
    site and checks for a genuinely converged, physically sane result (not
    exact literature agreement -- an unknown real glass, one site is a
    simplification) so a real regression here would actually be caught."""
    require(BRUKER_2RR_MQMAS)
    data = twod.read_bruker_2d(str(BRUKER_2RR_MQMAS)).region(
        f2_range=(-50, 150), f1_range=(-20, 150)).normalized()
    # a modest kernel (not twod.MQMAS_SETTINGS' full-size default) -- plenty
    # for one site on a real spectrum, keeps this fast (~2 s total)
    k = twod.build_mqmas_kernel(
        data.nucleus, data.larmor_MHz, f2_window=(150.0, -50.0),
        f1_window=(150.0, -20.0), n2=96, n1=64, n_cq=12, n_eta=4,
        cq_max_MHz=14.0)
    rec = Recipe(nucleus=data.nucleus, larmor_frequency_MHz=data.larmor_MHz,
                spin_rate_Hz=data.spin_rate_Hz, sites=[
        SiteModel(model="czjzek", label="Al", params={
            "isotropic_chemical_shift_ppm": Param(65.0, min=30, max=100),
            "sigma_Cq_MHz": Param(3.0, min=0.2, max=8.0),
            "shift_fwhm_ppm": Param(6.0, min=1.0, max=25.0),
            "amplitude": Param(1.0, min=0.0)})])
    res = twod.fit_2d(rec, data, kernel=k)
    assert res.z_fit.shape == k.shape and len(res.per_site) == 1
    assert res.rmsd < 0.35                 # real spectrum: noise + unmodelled detail
    assert res.lmfit_result.errorbars      # real uncertainties, not just a point value
    p = rec.sites[0].params
    assert 40.0 < p["isotropic_chemical_shift_ppm"].value < 90.0
    assert 0.5 < p["sigma_Cq_MHz"].value < 6.0
    assert p["sigma_Cq_MHz"].stderr is not None and p["sigma_Cq_MHz"].stderr > 0


def test_2d_operations():
    """Transpose, reverse, and diagonal extraction (dmfit 2D ops)."""
    f2 = np.linspace(-40, 80, 60); f1 = np.linspace(20, 60, 30)
    Z = (np.exp(-((f2[None, :] - 30) / 6) ** 2)
         * np.exp(-((f1[:, None] - 40) / 6) ** 2))
    d = twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=Z, nucleus="27Al", larmor_MHz=156.0)
    dt = d.transposed()
    assert dt.z.shape == (60, 30) and np.allclose(dt.z, Z.T)
    assert np.allclose(dt.f2_ppm, f1) and np.allclose(dt.f1_ppm, f2)
    dr = d.reversed_axis("f2")
    assert np.allclose(dr.z, np.flip(Z, 1))
    g, amp = d.diagonal()
    assert g.size == 60 and amp.shape == g.shape


def test_2d_symmetrize():
    f2 = np.linspace(-40, 40, 50); f1 = np.linspace(-40, 40, 50)
    Z = (np.exp(-((f2[None, :] - 10) / 6) ** 2)
         * np.exp(-((f1[:, None] + 10) / 6) ** 2))
    ds = twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=Z).symmetrized()
    assert np.max(np.abs(ds.z - ds.z.T)) < 1e-9            # symmetric now


def _mrsimulator_3qmas_map(cq, eta, iso, fwhm, f2w, f1w, n2=256, n1=128, larmor=130.3):
    """27Al 3QMAS map of one site straight from mrsimulator's ThreeQ_VAS (not
    through larmor.twod): F1 converted to the δ1-isotropic convention with the
    analytic spin-5/2 scale -17/31, Gaussian broadening of `fwhm` ppm on both
    axes with scipy."""
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import ThreeQ_VAS
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator
    from scipy.ndimage import gaussian_filter

    cs = -17.0 / 31.0
    b0 = larmor / abs(Isotope(symbol="27Al").gyromagnetic_ratio)
    nat = sorted((cs * f1w[0], cs * f1w[1]))
    m = ThreeQ_VAS(channels=["27Al"], magnetic_flux_density=b0, spectral_dimensions=[
        SpectralDimension(count=n1, spectral_width=(nat[1] - nat[0]) * larmor,
                          reference_offset=0.5 * (nat[0] + nat[1]) * larmor),
        SpectralDimension(count=n2, spectral_width=(f2w[1] - f2w[0]) * larmor,
                          reference_offset=0.5 * (f2w[0] + f2w[1]) * larmor)])
    systems = single_site_system_generator(
        isotope="27Al", isotropic_chemical_shift=[iso],
        quadrupolar={"Cq": [cq * 1e6], "eta": [eta]}, abundance=[100.0])
    sim = Simulator(spin_systems=systems if isinstance(systems, list) else [systems],
                    methods=[m])
    sim.run()
    ds = sim.methods[0].simulation

    def ppm(c):
        return np.asarray(c.value if str(c.unit) == "ppm" else c.to("Hz").value / larmor)

    f2, f1 = ppm(ds.x[0].coordinates), ppm(ds.x[1].coordinates) / cs
    o2, o1 = np.argsort(f2), np.argsort(f1)
    f2, f1 = f2[o2], f1[o1]
    z = np.asarray(ds.y[0].components[0].real, float)[np.ix_(o1, o2)]
    sig = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    z = gaussian_filter(z, (sig / (f1[1] - f1[0]), sig / (f2[1] - f2[0])))
    return twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=z / z.max(), nucleus="27Al",
                       larmor_MHz=larmor)


@pytest.mark.parametrize("start", [(4.0, 0.6, 14.0), (4.8, 0.1, 16.0)])
def test_2d_discrete_site_fit_recovers_an_off_grid_cq_and_eta(start):
    """mrsimulator's own 3QMAS map of a 27Al site at C_Q 4.37 MHz, η 0.37
    (between the default basis points, 0.41 MHz and 0.2 apart) is fitted from
    starts 0.4 MHz and 0.27 in η away, with the F1 reference held at its true
    0. A discrete site took the nearest basis pattern until 2026-12-09: C_Q and
    η then stayed at the start exactly (the staircase had no gradient)."""
    twod.clear_kernel_cache()
    data = _mrsimulator_3qmas_map(4.37, 0.37, 15.0, 1.5, (-25.0, 40.0), (-15.0, 45.0))
    cq0, eta0, iso0 = start
    site = SiteModel(model="quad_ct", label="a", params={
        "isotropic_chemical_shift_ppm": Param(iso0),
        "Cq_MHz": Param(cq0, min=1.0, max=8.0), "eta": Param(eta0, min=0.0, max=1.0),
        "shift_fwhm_ppm": Param(2.0, min=0.1, max=10.0), "amplitude": Param(1.0, min=0.0)})
    r = Recipe(nucleus="27Al", larmor_frequency_MHz=130.3, sites=[site])
    r.mqmas_f1_ref_ppm = 0.0
    r.mqmas_f1_ref_vary = False
    twod.fit_2d(r, data)
    p = r.sites[0].params
    assert p["Cq_MHz"].value == pytest.approx(4.37, abs=0.02)
    assert p["eta"].value == pytest.approx(0.37, abs=0.02)
    assert p["isotropic_chemical_shift_ppm"].value == pytest.approx(15.0, abs=0.1)
    assert p["Cq_MHz"].stderr is not None and p["Cq_MHz"].stderr > 0


def _analytic_qis_slope(spin, p):
    """QIS-axis slope in the δ1-isotropic plane from the second-order coefficients
    of a symmetric (m, -m) transition, C0(m) = 2m[I(I+1) - 3m²] (isotropic) and
    C4(m) = 2m[18I(I+1) - 34m² - 5] (fourth rank): the echo ratio k cancels C4,
    F1 = p-quantum + k·CT, scaled so the CS axis is the diagonal."""
    a = spin * (spin + 1.0)
    c0 = lambda m: 2 * m * (a - 3 * m * m)
    c4 = lambda m: 2 * m * (18 * a - 34 * m * m - 5)
    m = p / 2.0
    k = -c4(m) / c4(0.5)
    return (c0(m) + k * c0(0.5)) / (p + k) / c0(0.5)


@pytest.mark.parametrize("nuc,larmor,method,spin,p", [
    ("27Al", 130.3, "3QMAS", 2.5, 3), ("27Al", 130.3, "5QMAS", 2.5, 5),
    ("11B", 64.2, "3QMAS", 1.5, 3), ("17O", 54.2, "3QMAS", 2.5, 3),
    ("51V", 131.5, "3QMAS", 3.5, 3)])
def test_qis_slope_matches_the_second_order_coefficients(nuc, larmor, method, spin, p):
    """The simulated QIS slope equals the analytic one (-10/17 in this convention
    for every spin and p), also at low field: fixed 1 and 6 MHz probes gave
    -0.5820 for 27Al at 130 MHz and NaN for 11B at 64 MHz (probe outside the
    simulation window)."""
    expected = _analytic_qis_slope(spin, p)
    assert expected == pytest.approx(-10 / 17, abs=1e-12)
    twod._QIS_SLOPE_CACHE.clear()
    assert twod.qis_slope(nuc, larmor, method) == pytest.approx(expected, abs=5e-4)


def test_qis_slope_is_spin_dependent():
    """The QIS-axis slope (and F1 CS-scale) are computed from the nucleus spin —
    27Al 3QMAS ≈ -0.58 with c = -17/31; a different spin gives different values."""
    s_al = twod.qis_slope("27Al", 130.323)
    c_al = twod.f1_cs_scale("27Al", 130.323)
    assert s_al == pytest.approx(-0.58, abs=0.05)
    assert c_al == pytest.approx(-17 / 31, abs=0.02)
    assert twod.f1_cs_scale("11B", 160.0) != pytest.approx(c_al, abs=0.1)


@pytest.mark.parametrize("nuc,larmor,c", [
    ("11B", 64.2, 17 / 8), ("27Al", 130.3, -17 / 31),
    ("51V", 131.5, -17 / 73), ("93Nb", 122.4, -17 / 127)])
def test_f1_cs_scale_is_the_analytic_ratio(nuc, larmor, c):
    """The F1 chemical-shift scale of the 3QMAS isotropic dimension is a pure
    number fixed by the MQMAS ratio k of Medek, Harwood and Frydman
    (J. Am. Chem. Soc. 117, 12779 (1995)): k = -7/9, 19/12, 101/45, 91/36 for
    I = 3/2, 5/2, 7/2, 9/2 give |c| = (3 + k)/(1 + |k|) = 17/8 and
    (3 - k)/(1 + k) = 17/31, 17/73, 17/127. Reading the probe on a Larmor-
    frequency axis instead put the reference/Larmor ratio into c (0.13 % for
    51V, 0.3 % for 93Nb) and moved the QIS slope by up to 1e-3."""
    twod._CS_SCALE_CACHE.clear()
    assert twod.f1_cs_scale(nuc, larmor, "3QMAS") == pytest.approx(c, rel=1e-4)


def test_fit_2d_kernel_window_does_not_zero_the_model():
    """Regression: a kernel window cropped tightly around the DATA ridge
    excludes the kernel's own deltaiso=0 basis patterns (simulated near
    F2 = delta2 <= 0 / F1 near 0, then translated) -- the model then
    simulates to all zeros, the amplitude pre-scale zeroes every site, and
    fit_2d used to "converge" instantly to a perfect-looking rmsd~0 fit of
    nothing, with the F1 reference pinned at a search bound. Found fitting
    real 11B 3QMAS data (validation section 5.8). It must refuse loudly."""
    f2 = np.linspace(2.0, 26.0, 40)
    f1 = np.linspace(15.0, 29.0, 20)
    Z = (np.exp(-((f2[None, :] - 14.0) / 4.0) ** 2)
         * np.exp(-((f1[:, None] - 22.0) / 2.0) ** 2))
    data = twod.Data2D(f2_ppm=f2, f1_ppm=f1, z=Z, nucleus="11B",
                       larmor_MHz=160.46)
    # the trap: windows that contain the data ridge but NOT deltaiso=0
    k = twod.build_mqmas_kernel(
        "11B", 160.46, f2_window=(26.0, 2.0), f1_window=(29.0, 15.0),
        n2=32, n1=16, n_cq=8, n_eta=3, cq_max_MHz=4.0)
    rec = Recipe(nucleus="11B", larmor_frequency_MHz=160.46, sites=[
        SiteModel(model="quad_ct", label="B", params={
            "isotropic_chemical_shift_ppm": Param(18.0, min=12, max=24),
            "Cq_MHz": Param(2.5, min=1.8, max=3.4),
            "eta": Param(0.2, min=0.0, max=1.0),
            "shift_fwhm_ppm": Param(3.0, min=0.5, max=8.0),
            "amplitude": Param(1.0, min=0.0)})])
    # since 0.17 a site renders from its own scaled unit pattern, not from the
    # kernel's basis: the cropped kernel gives the model of a wide one
    wide = twod.target_kernel("11B", 160.46, np.linspace(-40, 40, 64),
                              np.linspace(-40, 40, 64))
    m_crop = twod.simulate_2d(rec, k, f1=f1, f2=f2)[0]
    m_wide = twod.simulate_2d(rec, wide, f1=f1, f2=f2)[0]
    assert m_crop.max() > 0.5
    assert np.abs(m_crop - m_wide).max() < 1e-9
    # a model that is zero on the whole map is still refused, not "fitted"
    rec.sites[0].params["isotropic_chemical_shift_ppm"] = Param(-200.0, vary=False)
    with pytest.raises(ValueError, match="zero at every point"):
        twod.fit_2d(rec, data, kernel=k)
