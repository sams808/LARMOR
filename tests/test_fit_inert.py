"""Free parameters the model does not respond to (fit._inert_parameters).

Such a parameter has a zero Jacobian column, so the covariance is singular
and no parameter of the fit gets an error. The covariance pass holds it,
names it, and tries again -- up to fit.COVARIANCE_ROUNDS times when a round
ends on a lower residual without errors. When the covariance pass ends lower
than the first pass, the first pass starts again from there, up to
fit.CONVERGENCE_RESTARTS times.
"""
import os

import numpy as np

os.environ.setdefault("LARMOR_NO_SESSION", "1")
import lmfit
import pytest

from larmor import fit as fitmod
from larmor.recipe import Param, Recipe, SiteModel

WINDOW = (50.0, -50.0)


def _unused_parameter_case():
    """A Gaussian written as a user function that never reads ``d``, with
    ``d`` left free: the controlled case of a parameter without effect."""
    x = np.linspace(-50, 50, 600)
    y = 2.5 * np.exp(-((x - 10) / 6) ** 2)
    y = y + np.random.default_rng(0).normal(0, 0.01, x.size)
    r = Recipe(nucleus="1H", larmor_frequency_MHz=100.0, sites=[SiteModel(
        model="function", label="fn", func="exp(-((x - b) / c)**2)", params={
            "amplitude": Param(1.0, min=0.0), "a": Param(0.0, vary=False),
            "b": Param(8.0), "c": Param(4.0, min=0.1), "d": Param(0.3)})])
    return r, x, y


def _inert_notes(recipe):
    return [n for n in recipe.notes if n.startswith(fitmod.INERT_NOTE_PREFIX)]


def test_probe_names_only_the_free_parameters_without_effect():
    """Direct test of the probe on a residual whose dependence is known."""
    x = np.linspace(0, 1, 50)

    def residual(p):
        return p["a"].value * x + p["g"].value * x ** 2 + p["linked"].value

    params = lmfit.Parameters()
    params.add("a", value=2.0)                      # free, has an effect
    params.add("b", value=5.0)                      # free, no effect
    params.add("zero", value=0.0)                   # free, no effect, value 0
    params.add("c", value=1.0, vary=False)          # fixed: never reported
    params.add("linked", expr="2 * a")              # linked: never reported
    params.add("g", value=3.0, min=0.0, max=3.0)    # on its upper bound, has an effect
    before = {n: p.value for n, p in params.items()}
    for step in (None, 1e-3):
        assert fitmod._inert_parameters(residual, params, step) == ["b", "zero"]
    # the probe leaves the parameters where they were
    assert {n: p.value for n, p in params.items()} == before
    # nothing free: nothing to say
    for n in ("a", "b", "zero", "g"):
        params[n].vary = False
    assert fitmod._inert_parameters(residual, params, 1e-3) == []


def test_parameter_without_effect_is_held_named_and_the_rest_get_errors():
    r, x, y = _unused_parameter_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    p = r.sites[0].params

    assert res.inert_params == ["s0.d"]
    # the recipe keeps the parameter free, at its value, without an error
    assert p["d"].vary is True and p["d"].value == 0.3 and p["d"].stderr is None
    # the others are fitted to the truth, within their own errors
    for name, truth in (("amplitude", 2.5), ("b", 10.0), ("c", 6.0)):
        assert p[name].stderr is not None and p[name].stderr > 0
        assert abs(p[name].value - truth) < 5 * p[name].stderr
    notes = _inert_notes(r)
    assert len(notes) == 1 and notes[0].endswith("s0.d")

    # a second fit of the same recipe rewrites the note, it does not add one
    fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert len(_inert_notes(r)) == 1


def test_errors_equal_those_of_the_fit_with_the_parameter_fixed_by_hand():
    """Independent check: holding the parameter in the covariance pass must
    give the errors a user gets by fixing it themselves."""
    r, x, y = _unused_parameter_case()
    fitmod.fit(r, x, y, window_ppm=WINDOW)
    held = {n: (q.value, q.stderr) for n, q in r.sites[0].params.items()}

    r2, x, y = _unused_parameter_case()
    r2.sites[0].params["d"].vary = False
    res2 = fitmod.fit(r2, x, y, window_ppm=WINDOW)
    assert res2.inert_params == [] and _inert_notes(r2) == []
    for name in ("amplitude", "b", "c"):
        value, stderr = held[name]
        q = r2.sites[0].params[name]
        assert q.value == pytest.approx(value, rel=1e-4)
        assert q.stderr == pytest.approx(stderr, rel=1e-2)


def test_note_goes_when_the_next_fit_has_nothing_to_hold():
    r, x, y = _unused_parameter_case()
    fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert len(_inert_notes(r)) == 1
    r.sites[0].params["d"].vary = False
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert res.inert_params == [] and _inert_notes(r) == []


def test_parameters_without_effect_are_held_in_the_first_pass_too():
    """Also with compute_errorbars=False (the Monte-Carlo and profile refits):
    the parameter is held in the first pass, so it is reported, and the
    others are fitted to the truth."""
    r, x, y = _unused_parameter_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW, compute_errorbars=False)
    assert res.inert_params == ["s0.d"] and len(_inert_notes(r)) == 1
    assert r.sites[0].params["d"].value == 0.3 and r.sites[0].params["d"].stderr is None
    assert r.sites[0].params["b"].value == pytest.approx(10.0, abs=0.01)
    assert r.sites[0].params["c"].value == pytest.approx(6.0, abs=0.01)


def test_a_parameter_that_starts_without_effect_is_fitted_once_it_matters():
    """d is the width of a second peak whose amplitude a starts at 0: d has no
    effect at the start and is held; once a has grown, d matters, is released
    and fitted, and is not reported as held."""
    x = np.linspace(-50, 50, 800)
    y = (2.5 * np.exp(-((x - 10) / 6) ** 2) + 0.8 * np.exp(-((x - 30) / 3) ** 2)
         + np.random.default_rng(1).normal(0, 0.005, x.size))
    r = Recipe(nucleus="1H", larmor_frequency_MHz=100.0, sites=[SiteModel(
        model="function", label="fn",
        func="exp(-((x - b) / c)**2) + a * exp(-((x - 30) / d)**2)", params={
            "amplitude": Param(2.0, min=0.0), "a": Param(0.0), "b": Param(9.0),
            "c": Param(5.0, min=0.1), "d": Param(1.5, min=0.1)})])
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    p = r.sites[0].params
    assert res.inert_params == [] and _inert_notes(r) == []
    assert p["d"].value == pytest.approx(3.0, abs=0.05)
    assert p["a"].value * p["amplitude"].value == pytest.approx(0.8, abs=0.02)
    assert p["d"].stderr is not None and p["d"].stderr > 0


def test_no_hold_in_the_first_pass_when_switched_off(monkeypatch):
    monkeypatch.setattr(fitmod, "HOLD_INERT_IN_FIRST_PASS", False)
    calls = []
    real = fitmod._inert_parameters
    monkeypatch.setattr(fitmod, "_inert_parameters",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    r, x, y = _unused_parameter_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW, compute_errorbars=False)
    assert calls == [] and res.inert_params == [] and _inert_notes(r) == []
    assert all(q.stderr is None for q in r.sites[0].params.values())


def test_a_round_without_errors_but_a_lower_residual_is_diagnosed_again(monkeypatch):
    """Round 1 of the covariance pass is made to return no errors, a lower
    residual and a width on its bound: round 2 must start from there with
    that width held as well, and report both."""
    monkeypatch.setattr(fitmod, "HOLD_INERT_IN_FIRST_PASS", False)
    monkeypatch.setattr(fitmod, "CONVERGENCE_RESTARTS", 0)   # the rounds alone
    real = fitmod.lmfit.minimize
    seen = []

    def spy(fcn, params, **k):
        free = sorted(n for n, q in params.items() if q.vary)
        out = real(fcn, params, **k)
        seen.append((k.get("method"), free))
        if k.get("method") == "leastsq" and sum(m == "leastsq" for m, _ in seen) == 1:
            out.errorbars = False
            out.chisqr = 0.5 * out.chisqr
            out.params["s0_c"].value = 0.1          # its lower bound
        return out

    monkeypatch.setattr(fitmod.lmfit, "minimize", spy)
    r, x, y = _unused_parameter_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert [m for m, _ in seen] == ["least_squares", "leastsq", "leastsq"]
    assert seen[1][1] == ["s0_amp", "s0_b", "s0_c"]      # d held in round 1
    assert seen[2][1] == ["s0_amp", "s0_b"]              # c held too in round 2
    assert res.inert_params == ["s0.d"] and res.at_bounds == ["s0.c"]
    assert r.sites[0].params["c"].value == pytest.approx(0.1)
    assert r.sites[0].params["b"].stderr is not None


def test_a_covariance_pass_that_ends_on_a_bound_is_taken_again_with_it_held(monkeypatch):
    """Round 1 returns errors but leaves c on its lower bound (as the 11B
    example did with an eta width): its error was computed with c free at a
    one-sided minimum, so round 2 must run with c held, and the errors
    reported are round 2's."""
    monkeypatch.setattr(fitmod, "HOLD_INERT_IN_FIRST_PASS", False)
    monkeypatch.setattr(fitmod, "CONVERGENCE_RESTARTS", 0)   # the rounds alone
    real = fitmod.lmfit.minimize
    seen = []

    def spy(fcn, params, **k):
        free = sorted(n for n, q in params.items() if q.vary)
        out = real(fcn, params, **k)
        seen.append((k.get("method"), free))
        if k.get("method") == "leastsq" and sum(m == "leastsq" for m, _ in seen) == 1:
            assert out.errorbars
            out.params["s0_c"].value = 0.1          # its lower bound
        return out

    monkeypatch.setattr(fitmod.lmfit, "minimize", spy)
    r, x, y = _unused_parameter_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert [m for m, _ in seen] == ["least_squares", "leastsq", "leastsq"]
    assert seen[2][1] == ["s0_amp", "s0_b"]              # c held in round 2
    assert res.at_bounds == ["s0.c"] and res.inert_params == ["s0.d"]
    assert res.lmfit_result is not None and res.lmfit_result.errorbars
    assert "s0_c" not in res.lmfit_result.var_names      # its error is not reported
    assert r.sites[0].params["b"].stderr is not None


def _width_capped_case(c_free=True):
    """The Gaussian of _unused_parameter_case without d, with the width c capped
    at 5 below its true 6: a fit that ends with c on its upper bound."""
    x = np.linspace(-50, 50, 600)
    y = 2.5 * np.exp(-((x - 10) / 6) ** 2)
    y = y + np.random.default_rng(0).normal(0, 0.01, x.size)
    r = Recipe(nucleus="1H", larmor_frequency_MHz=100.0, sites=[SiteModel(
        model="function", label="fn", func="exp(-((x - b) / c)**2)", params={
            "amplitude": Param(1.0, min=0.0), "a": Param(0.0, vary=False),
            "b": Param(8.0), "c": Param(4.0 if c_free else 5.0, min=0.1, max=5.0, vary=c_free)})])
    return r, x, y


def test_first_pass_errors_with_a_parameter_on_a_bound_are_taken_again_with_it_held(monkeypatch):
    """least_squares returns errors with c on its bound: that error was taken with
    c free at a one-sided minimum. The covariance pass must hold c and give the
    errors a user gets by fixing c at the bound by hand (independent fit)."""
    monkeypatch.setattr(fitmod, "CONVERGENCE_RESTARTS", 0)
    real = fitmod.lmfit.minimize
    seen = []

    def spy(fcn, params, **k):
        out = real(fcn, params, **k)
        seen.append((k.get("method"), out.errorbars))
        return out

    monkeypatch.setattr(fitmod.lmfit, "minimize", spy)
    r, x, y = _width_capped_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert seen[0] == ("least_squares", True)            # errors already came out ...
    assert [m for m, _ in seen] == ["least_squares", "leastsq"]   # ... and were taken again
    assert res.at_bounds == ["s0.c"]
    assert r.sites[0].params["c"].value == pytest.approx(5.0)
    assert "s0_c" not in res.lmfit_result.var_names

    monkeypatch.setattr(fitmod.lmfit, "minimize", real)
    r2, x, y = _width_capped_case(c_free=False)
    res2 = fitmod.fit(r2, x, y, window_ppm=WINDOW)
    assert res2.at_bounds == []
    for name in ("amplitude", "b"):
        q, q2 = r.sites[0].params[name], r2.sites[0].params[name]
        assert q.value == pytest.approx(q2.value, rel=1e-4)
        assert q.stderr == pytest.approx(q2.stderr, rel=1e-2)


def test_rounds_stop_when_the_residual_does_not_go_down(monkeypatch):
    """No errors and no progress: one round, and the first pass stands with
    nothing reported as held (there is no error estimate to qualify)."""
    monkeypatch.setattr(fitmod, "HOLD_INERT_IN_FIRST_PASS", False)
    monkeypatch.setattr(fitmod, "CONVERGENCE_RESTARTS", 0)   # the rounds alone
    real = fitmod.lmfit.minimize
    methods = []

    def spy(fcn, params, **k):
        out = real(fcn, params, **k)
        methods.append(k.get("method"))
        if k.get("method") == "leastsq":
            out.errorbars = False
        return out

    monkeypatch.setattr(fitmod.lmfit, "minimize", spy)
    r, x, y = _unused_parameter_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert methods == ["least_squares", "leastsq"]
    assert res.inert_params == [] and _inert_notes(r) == []
    assert res.lmfit_result.method == "least_squares"
    assert r.sites[0].params["b"].value == pytest.approx(10.0, abs=0.1)


def test_rounds_are_bounded(monkeypatch):

    monkeypatch.setattr(fitmod, "HOLD_INERT_IN_FIRST_PASS", False)
    monkeypatch.setattr(fitmod, "CONVERGENCE_RESTARTS", 0)   # the rounds alone
    real = fitmod.lmfit.minimize
    methods = []

    def spy(fcn, params, **k):
        out = real(fcn, params, **k)
        methods.append(k.get("method"))
        if k.get("method") == "leastsq":
            out.errorbars = False
            out.chisqr = 0.5 * min(out.chisqr, spy.last)
            spy.last = out.chisqr
        else:
            spy.last = out.chisqr
        return out

    monkeypatch.setattr(fitmod.lmfit, "minimize", spy)
    r, x, y = _unused_parameter_case()
    fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert methods == ["least_squares"] + ["leastsq"] * fitmod.COVARIANCE_ROUNDS


def test_a_lower_point_found_by_the_covariance_pass_restarts_the_first_pass(monkeypatch):
    """Round 1 (Levenberg-Marquardt) is made to end lower than the first pass,
    with c moved onto its bound: the first pass must run again from that
    point with the user's free parameters free (c included), and the fit
    must report that pass, not the covariance round."""
    monkeypatch.setattr(fitmod, "HOLD_INERT_IN_FIRST_PASS", False)
    real = fitmod.lmfit.minimize
    seen = []

    def spy(fcn, params, **k):
        free = sorted(n for n, q in params.items() if q.vary)
        start_c = params["s0_c"].value
        out = real(fcn, params, **k)
        seen.append((k.get("method"), free, start_c))
        if k.get("method") == "leastsq" and sum(m == "leastsq" for m, _, _ in seen) == 1:
            out.errorbars = False
            out.chisqr = 0.5 * out.chisqr
            out.params["s0_c"].value = 0.1          # its lower bound
        return out

    monkeypatch.setattr(fitmod.lmfit, "minimize", spy)
    r, x, y = _unused_parameter_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    methods = [m for m, _, _ in seen]
    # the covariance rounds finish first (round 2 holds c), then the restart
    assert methods[:3] == ["least_squares", "leastsq", "leastsq"]
    assert methods.count("least_squares") >= 2
    restart = seen[methods.index("least_squares", 1)]
    assert restart[2] == pytest.approx(0.1)              # started where round 1 ended
    assert "s0_c" in restart[1]                          # c free again, not held
    # the restarted pass leaves the bound and finds the truth again
    p = r.sites[0].params
    assert p["c"].value == pytest.approx(6.0, abs=0.01) and res.at_bounds == []
    assert p["b"].value == pytest.approx(10.0, abs=0.01)


def test_restarts_are_bounded(monkeypatch):
    """A covariance pass that always claims a lower point: the first pass
    starts again CONVERGENCE_RESTARTS times, then the fit ends."""
    monkeypatch.setattr(fitmod, "HOLD_INERT_IN_FIRST_PASS", False)
    real = fitmod.lmfit.minimize
    methods = []

    def spy(fcn, params, **k):
        out = real(fcn, params, **k)
        methods.append(k.get("method"))
        if k.get("method") == "leastsq":
            out.errorbars = False
            out.chisqr = 0.5 * out.chisqr
        return out

    monkeypatch.setattr(fitmod.lmfit, "minimize", spy)
    r, x, y = _unused_parameter_case()
    fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert methods.count("least_squares") == 1 + fitmod.CONVERGENCE_RESTARTS


@pytest.mark.slow
def test_the_11b_example_fit_is_a_fixed_point():
    """Independent of how the fit gets there: fitting the fitted recipe again,
    from its own result, must not find a lower residual. On 0.17 before the
    restart it did (RMSD 0.003502 -> 0.003151, chi2 -24 %), which made the
    chi2 profiles of this fit jagged."""
    import copy
    from pathlib import Path

    from larmor import loader

    root = Path(__file__).resolve().parents[1]
    src = root / "examples" / "pCABS2-4_11B.recipe.json"
    if not src.exists():
        pytest.skip("example recipe not present")
    ppm, amp, rec, _meta, _w = loader.load_any(str(src))
    r = Recipe.from_dict(copy.deepcopy(rec))
    first = fitmod.fit(r, ppm, amp, window_ppm=(30, -30))
    again = fitmod.fit(r, ppm, amp, window_ppm=(30, -30))
    c1, c2 = first.lmfit_result.chisqr, again.lmfit_result.chisqr
    assert c2 >= (1 - 1e-4) * c1
    assert again.rmsd == pytest.approx(first.rmsd, rel=1e-4)
