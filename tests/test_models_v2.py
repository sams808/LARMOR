"""Physics tests for the extended model catalogue and fit zones."""
import numpy as np
import pytest

from larmor import models
from larmor import fit as fitmod
from larmor.models.base import SimContext
from larmor.recipe import Param, Recipe, SiteModel


CTX_AL = SimContext("27Al", 195.483, 20000.0, np.linspace(-150, 200, 2048))


def test_registry_has_seven_models():
    names = {m["name"] for m in models.describe_all()}
    assert {"gauss_lor", "czjzek", "ext_czjzek", "quad_ct", "quad_first",
            "quad_csa", "csa_mas"} <= names


@pytest.mark.slow
def test_ext_czjzek_physics():
    v = {"isotropic_chemical_shift_ppm": 30.0, "Cq_MHz": 6.0, "eta": 0.2,
         "eps": 0.2, "shift_fwhm_ppm": 2.0, "amplitude": 1.0}
    y1 = models.get("ext_czjzek").render(v, CTX_AL)
    y2 = models.get("ext_czjzek").render({**v, "eps": 1.0}, CTX_AL)
    assert np.isfinite(y1).all() and y1.max() == pytest.approx(1.0, abs=0.01)
    # QIS pulls the peak below delta_iso
    assert CTX_AL.x_ppm[y1.argmax()] < 30.0
    width = lambda y: int((y > y.max() / 2).sum())
    assert width(y2) > width(y1)   # more disorder -> broader


@pytest.mark.slow
def test_quad_first_satellites():
    ctx = SimContext("23Na", 132.29, 12500.0, np.linspace(-800, 800, 4096))
    v = {"isotropic_chemical_shift_ppm": 0.0, "Cq_MHz": 1.5, "eta": 0.1,
         "shift_fwhm_ppm": 1.0, "amplitude": 1.0}
    y = models.get("quad_first").render(v, ctx)
    far = np.abs(ctx.x_ppm) > 150
    assert y[far].sum() / y.sum() > 0.05   # satellite manifold present


@pytest.mark.slow
def test_quad_first_carries_enough_sidebands_at_slow_spinning():
    """First-order satellites conserve the centre of gravity (the second-order
    shift of C_Q 0.5 MHz is a fraction of a ppm). With the fixed 64 sidebands
    of LARMOR <= 0.16.1 the manifold at 4 kHz was cut and the centre of
    gravity fell to -4.5 ppm."""
    from larmor.models.quadrupolar import _n_ssb_satellites

    x = np.linspace(-3000, 3000, 24001)
    ctx = SimContext("27Al", 130.3, 4000.0, x)
    v = {"isotropic_chemical_shift_ppm": 0.0, "Cq_MHz": 0.5, "eta": 0.0,
         "shift_fwhm_ppm": 0.5, "amplitude": 1.0}
    assert _n_ssb_satellites(0.5, 0.0, ctx) >= 128
    assert _n_ssb_satellites(0.5, 0.0, SimContext("27Al", 130.3, 26000.0, x)) == 64
    y = models.get("quad_first").render(v, ctx)
    assert abs(float(np.sum(x * y) / np.sum(y))) < 0.5


def _manifold_centre_of_gravity(spin, larmor, cq, eta):
    """Whole-spectrum centre of gravity (ppm) at MAS: every transition m <-> m-1
    sits at its isotropic second-order shift
    -(3/40) [I(I+1) - 9m(m-1) - 3] / [I^2 (2I-1)^2] (P_Q/nu0)^2 1e6, weighted
    I(I+1) - m(m-1); m = 1/2 is the textbook central-transition shift."""
    a = spin * (spin + 1.0)
    ms = np.arange(spin, -spin, -1.0)
    w = a - ms * (ms - 1.0)
    d = (-(3.0 / 40.0) * (a - 9.0 * ms * (ms - 1.0) - 3.0)
         / (spin ** 2 * (2 * spin - 1) ** 2)
         * cq ** 2 * (1.0 + eta ** 2 / 3.0) / larmor ** 2 * 1e6)
    return float(np.sum(w * d) / np.sum(w))


@pytest.mark.parametrize("nuc,spin,larmor,rate,cq", [
    ("27Al", 2.5, 208.5, 10000.0, 1.0),     # was 64 sidebands: -0.32 ppm, analytic +0.110
    ("23Na", 1.5, 158.7, 10000.0, 0.576),   # was 64 sidebands: -0.22 ppm, analytic +0.264
    ("27Al", 2.5, 130.3, 4000.0, 0.5)])
def test_quad_first_centre_of_gravity_matches_the_second_order_shifts(nuc, spin, larmor,
                                                                       rate, cq):
    """The sideband count leaves a margin past the outer satellite: with the
    bare reach the manifold's centre of gravity fell 0.4-0.5 ppm short of the
    analytic second-order value when the reach was 90-95 % of the half-span."""
    x = np.linspace(-3000, 3000, 24001)
    ctx = SimContext(nuc, larmor, rate, x)
    v = {"isotropic_chemical_shift_ppm": 0.0, "Cq_MHz": cq, "eta": 0.0,
         "shift_fwhm_ppm": 3.0, "amplitude": 1.0}
    y = models.get("quad_first").render(v, ctx)
    cog = float(np.sum(x * y) / np.sum(y))
    assert cog == pytest.approx(_manifold_centre_of_gravity(spin, larmor, cq, 0.0), abs=0.01)


def test_transition_weights_are_the_textbook_ratios():
    from larmor.models._singlesite import transition_weights

    def share(spin):
        w = transition_weights(spin)
        return dict(w)[0.0] / sum(x for _, x in w)

    # 3:4:3, 5:8:9:8:5, 7:12:15:16:15:12:7, 9:16:21:24:25:...
    assert [round(x / 0.75 * 3) for _, x in transition_weights(1.5)] == [3, 4, 3]
    assert [round(x / dict(transition_weights(2.5))[-4.0] * 5)
            for _, x in transition_weights(2.5)] == [5, 8, 9, 8, 5]
    for spin, expected in ((1.5, 0.4), (2.5, 9 / 35), (3.5, 16 / 84), (4.5, 25 / 165)):
        assert share(spin) == pytest.approx(expected, rel=1e-12)
    # symmetric pairs, and mrsimulator's D label is 1 - 2m
    for spin in (1.0, 1.5, 2.5, 3.5, 4.5):
        w = transition_weights(spin)
        assert [d for d, _ in w] == sorted(d for d, _ in w)
        assert [x for _, x in w] == [x for _, x in reversed(w)]


@pytest.mark.slow
@pytest.mark.parametrize("nucleus,freq,share", [("23Na", 105.8, 0.4), ("27Al", 130.3, 9 / 35)])
def test_quad_first_central_line_carries_its_transition_probability(nucleus, freq, share):
    """A small C_Q keeps the central line narrow at 0 ppm while the satellites
    spread over hundreds of ppm: the area under the central line, over the total,
    is the central transition's share of the intensity of a non-selective pulse
    (equal weights would give 1/3 and 1/5)."""
    x = np.linspace(-4000, 4000, 60001)
    ctx = SimContext(nucleus, freq, 0.0, x)
    v = {"isotropic_chemical_shift_ppm": 0.0, "Cq_MHz": 0.3, "eta": 0.0,
         "shift_fwhm_ppm": 4.0, "amplitude": 1.0}
    y = models.get("quad_first").render(v, ctx)
    core, flank = np.abs(x) <= 10, (np.abs(x) > 10) & (np.abs(x) <= 20)
    central = np.trapezoid(y[core] - y[flank].mean(), x[core])
    assert central / np.trapezoid(y, x) == pytest.approx(share, abs=0.003)


@pytest.mark.slow
def test_quad_csa_differs_from_quad_ct():
    vqc = {"isotropic_chemical_shift_ppm": 30.0, "Cq_MHz": 4.0, "eta_q": 0.2,
           "zeta_ppm": 80.0, "eta_cs": 0.4, "shift_fwhm_ppm": 2.0,
           "amplitude": 1.0}
    vct = {"isotropic_chemical_shift_ppm": 30.0, "Cq_MHz": 4.0, "eta": 0.2,
           "shift_fwhm_ppm": 2.0, "amplitude": 1.0}
    yqc = models.get("quad_csa").render(vqc, CTX_AL)
    yct = models.get("quad_ct").render(vct, CTX_AL)
    assert float(np.abs(yqc - yct).max()) > 0.03


def _two_gauss_recipe():
    return Recipe(
        nucleus="27Al", larmor_frequency_MHz=195.5, spin_rate_Hz=0,
        sites=[
            SiteModel(model="gauss_lor", label="a", params={
                "isotropic_chemical_shift_ppm": Param(15.0),
                "shift_fwhm_ppm": Param(4.0, min=0.1),
                "amplitude": Param(100.0, min=0.0),
                "gl": Param(1.0, vary=False)}),
            SiteModel(model="gauss_lor", label="b", params={
                "isotropic_chemical_shift_ppm": Param(-15.0),
                "shift_fwhm_ppm": Param(4.0, min=0.1),
                "amplitude": Param(50.0, min=0.0),
                "gl": Param(1.0, vary=False)}),
        ],
    )


def test_fit_zones_union():
    """With zones set, data OUTSIDE the zones must not influence the fit."""
    from larmor.models.analytic import gauss_lor

    x = np.linspace(-60, 60, 3000)
    truth = gauss_lor(x, 15.0, 4.0, 100.0, 1.0) + gauss_lor(x, -15.0, 4.0, 50.0, 1.0)
    # a huge artifact far outside both zones
    artifact = gauss_lor(x, 45.0, 3.0, 500.0, 1.0)
    y = truth + artifact

    r = _two_gauss_recipe()
    r.fit_zones = [[25.0, 5.0], [-5.0, -25.0]]   # around each real peak only
    fitmod.fit(r, x, y)
    a0 = r.sites[0].params["amplitude"].value
    a1 = r.sites[1].params["amplitude"].value
    assert a0 == pytest.approx(100.0, rel=0.05)   # artifact ignored
    assert a1 == pytest.approx(50.0, rel=0.05)
    # zones survive the JSON round trip
    back = Recipe.from_dict(r.to_dict())
    assert back.fit_zones == [[25.0, 5.0], [-5.0, -25.0]]


def test_position_offset_link_hz_equivalent():
    """The Hz->ppm conversion used by the position-link dialog."""
    r = _two_gauss_recipe()
    larmor = r.larmor_frequency_MHz
    offset_hz = 1955.0
    expected_ppm = offset_hz / larmor    # 10 ppm at 195.5 MHz
    r.sites[1].params["isotropic_chemical_shift_ppm"].expr = \
        f"s0.isotropic_chemical_shift_ppm + {expected_ppm:.6g}"
    params = fitmod._make_params(r)
    assert params["s1_pos"].value == pytest.approx(15.0 + 10.0, abs=1e-6)


def test_spectrum_background_component_fits():
    """An external measured spectrum can be added as a fit component whose
    amplitude (and ppm shift) are optimized alongside the analytic lines."""
    x = np.linspace(-100, 100, 1024)
    bg = np.exp(-((x + 30) / 25) ** 2)            # unit-peak background
    peak = 1.0 / (1.0 + ((x - 10) / 2.0) ** 2)
    data = 3.0 * bg + 5.0 * peak

    rec = Recipe(nucleus="27Al", larmor_frequency_MHz=100.0)
    rec.sites = [
        SiteModel(model="spectrum", label="bg",
                  ref={"ppm": x.tolist(), "amp": bg.tolist()},
                  params={"amplitude": Param(1.0, min=0.0),
                          "shift_ppm": Param(0.0, min=-10, max=10)}),
        SiteModel(model="gauss_lor", label="pk", params={
            "isotropic_chemical_shift_ppm": Param(10.0),
            "shift_fwhm_ppm": Param(4.0, min=0.1),
            "amplitude": Param(1.0, min=0.0),
            "gl": Param(0.5, min=0.0, max=1.0)}),
    ]
    res = fitmod.fit(rec, x, data, window_ppm=(100.0, -100.0))
    assert res.recipe.sites[0].params["amplitude"].value == pytest.approx(3.0, abs=0.05)
    assert res.recipe.sites[1].params["amplitude"].value == pytest.approx(5.0, abs=0.05)
    assert res.rmsd < 1e-3


def test_voigt_is_true_convolution_and_fits():
    """The Voigt model has independent Gaussian and Lorentzian widths and is a
    genuine convolution (peak-normalized); the fit recovers both widths."""
    import numpy as np
    from larmor import engine
    x = np.linspace(-60, 60, 1000)
    r = Recipe(nucleus="1H", larmor_frequency_MHz=500.0, sites=[SiteModel(
        model="voigt", label="V", params={
            "isotropic_chemical_shift_ppm": Param(5.0),
            "gauss_fwhm_ppm": Param(4.0, min=0.0),
            "lorentz_fwhm_ppm": Param(6.0, min=0.0),
            "amplitude": Param(1.0, min=0.0)})])
    xc, y, _ = engine.simulate(r, exp_ppm=x)
    assert y.max() == pytest.approx(1.0, abs=1e-3)          # peak-normalized
    r2 = Recipe(nucleus="1H", larmor_frequency_MHz=500.0, sites=[SiteModel(
        model="voigt", label="V", params={
            "isotropic_chemical_shift_ppm": Param(0.0),
            "gauss_fwhm_ppm": Param(2.0, min=0.0),
            "lorentz_fwhm_ppm": Param(2.0, min=0.0),
            "amplitude": Param(0.5, min=0.0)})])
    res = fitmod.fit(r2, xc, y, window_ppm=(60.0, -60.0))
    p = res.recipe.sites[0].params
    assert p["gauss_fwhm_ppm"].value == pytest.approx(4.0, abs=0.1)
    assert p["lorentz_fwhm_ppm"].value == pytest.approx(6.0, abs=0.1)


def test_gl_norm_is_area_normalized():
    """GL-Norm amplitude is the integral: unit-area shape integrates to ~1."""
    import numpy as np
    from larmor.models import analytic
    x = np.linspace(-80, 80, 8000)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    assert float(trap(analytic.gl_unit_area(x, 0.0, 4.0, 1.0), x)) == pytest.approx(1.0, abs=1e-3)


def test_jmultiplet_binomial_pattern():
    """A quartet (n=3) is 1:3:3:1, split by J/ν0 in ppm."""
    import numpy as np
    from scipy.signal import find_peaks
    from larmor import engine
    x = np.linspace(-60, 60, 6000)
    r = Recipe(nucleus="1H", larmor_frequency_MHz=100.0, sites=[SiteModel(
        model="jmultiplet", label="J", params={
            "isotropic_chemical_shift_ppm": Param(0.0),
            "j_hz": Param(300.0), "n_j": Param(3.0),
            "shift_fwhm_ppm": Param(0.3), "amplitude": Param(1.0),
            "gl": Param(1.0)})])
    xc, y, _ = engine.simulate(r, exp_ppm=x)
    pk, _ = find_peaks(y, height=y.max() * 0.1, distance=50)
    assert len(pk) == 4                                   # quartet
    ratios = sorted(y[pk] / y[pk].max())
    assert ratios[0] == pytest.approx(1 / 3, abs=0.05)    # 1:3:3:1
    assert ratios[-1] == pytest.approx(1.0, abs=0.02)
    assert abs(xc[pk[1]] - xc[pk[0]]) == pytest.approx(3.0, abs=0.1)  # J/ν0


def test_sidebands_manifold():
    """Spinning sidebands at ±k·νrot with a geometric intensity ratio."""
    import numpy as np
    from scipy.signal import find_peaks
    from larmor import engine
    r = Recipe(nucleus="1H", larmor_frequency_MHz=100.0, spin_rate_Hz=1000.0,
               sites=[SiteModel(model="sidebands", label="S", params={
                   "isotropic_chemical_shift_ppm": Param(0.0),
                   "shift_fwhm_ppm": Param(1.0), "amplitude": Param(1.0),
                   "ssb_ratio": Param(0.4), "n_ssb": Param(3.0),
                   "gl": Param(1.0)})])
    x = np.linspace(-50, 50, 4000)
    xc, y, _ = engine.simulate(r, exp_ppm=x)
    pk, _ = find_peaks(y, height=y.max() * 0.02, distance=30)
    assert len(pk) == 7                                    # centre + 3 each side
    assert abs(xc[pk[1]] - xc[pk[0]]) == pytest.approx(10.0, abs=0.2)  # νrot/ν0


def test_function_fit_model():
    """A user y(x; a,b,c,d) expression fits, and the expression round-trips."""
    import numpy as np
    x = np.linspace(-50, 50, 600)
    truth = 2.5 * np.exp(-((x - 10) / 6) ** 2)
    r = Recipe(nucleus="1H", larmor_frequency_MHz=100.0, sites=[SiteModel(
        model="function", label="fn", func="exp(-((x - b) / c)**2)", params={
            "amplitude": Param(1.0, min=0.0), "a": Param(0.0), "b": Param(0.0),
            "c": Param(3.0, min=0.1), "d": Param(0.0)})])
    res = fitmod.fit(r, x, truth, window_ppm=(50.0, -50.0))
    p = res.recipe.sites[0].params
    assert p["amplitude"].value == pytest.approx(2.5, abs=0.05)
    assert p["b"].value == pytest.approx(10.0, abs=0.1)
    assert p["c"].value == pytest.approx(6.0, abs=0.1)
    assert Recipe.from_dict(r.to_dict()).sites[0].func == "exp(-((x - b) / c)**2)"


@pytest.mark.slow
def test_csa_czjzek_broadens_with_disorder():
    """A ζ distribution broadens the CSA powder pattern (disordered shielding)."""
    ctx = SimContext("13C", 100.0, 0.0, np.linspace(-150, 150, 2048))
    v = dict(isotropic_chemical_shift_ppm=0.0, zeta_ppm=80.0, eta=0.3,
             shift_fwhm_ppm=2.0, amplitude=1.0)
    y_single = models.get("csa_czjzek").render({**v, "sigma_zeta_ppm": 0.0}, ctx)
    y_dist = models.get("csa_czjzek").render({**v, "sigma_zeta_ppm": 40.0}, ctx)
    w = lambda y: int((y > y.max() / 2).sum())
    assert w(y_dist) > w(y_single)
    assert y_dist.max() == pytest.approx(1.0, abs=0.01)


def test_czjzek_sigma_has_a_representable_ceiling():
    """D6: sigma_Cq_MHz had NO upper bound and could run away past what the
    kernel's Cq ladder (<= 400 MHz, built at 10*sigma since the headroom fix:
    21 % of the mass lies beyond 5*sigma) can represent -- the lineshape
    saturated into a plain Gaussian that looked converged. The bound puts the
    runaway at a reportable at-bounds pin instead."""
    from larmor import models
    from larmor.engine import CQ_MAX_LADDER
    from larmor.models.quadrupolar import CZJZEK_KERNEL_HEADROOM

    assert CZJZEK_KERNEL_HEADROOM == 10.0
    # every Czjzek-family model (whatever carries a sigma_Cq_MHz) shares the
    # same kernel request rule, so the same ceiling must hold for each
    family = [n for n in models.REGISTRY
              if "sigma_Cq_MHz" in models.get(n).param_names]
    assert "czjzek" in family
    for name in family:
        pd = {p.name: p for p in models.get(name).params}["sigma_Cq_MHz"]
        assert pd.max is not None, name
        assert pd.max * CZJZEK_KERNEL_HEADROOM <= CQ_MAX_LADDER[-1], name
