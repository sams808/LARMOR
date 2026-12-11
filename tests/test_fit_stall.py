"""A first pass that stops on scipy's step test before the minimum.

scipy's trf ends when a trial step is shorter than xtol * |x| on the raw
parameter vector, which the amplitudes dominate: on a grid-simulated model a
few rejected steps are enough to stop it on a slope (measured on the shipped
11B example started at s0.eta = 0.1). fit.fit recognises the stop from the
Jacobian scipy returns (fit._predicted_decrease), goes on with the step test
off, sends a stalled pass through the covariance pass as well, and reports a
fit it could not finish (FitResult.not_converged, a recipe note, a health chip).
"""
import os
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("LARMOR_NO_SESSION", "1")
import pytest

from larmor import fit as fitmod
from larmor import fithealth
from larmor.recipe import Param, Recipe, SiteModel

WINDOW = (50.0, -50.0)
TRUE = {"amplitude": 2.5, "b": 10.0, "c": 6.0}


def _gauss_case(b=8.0, c=4.0):
    x = np.linspace(-50, 50, 600)
    y = TRUE["amplitude"] * np.exp(-((x - TRUE["b"]) / TRUE["c"]) ** 2)
    y = y + np.random.default_rng(0).normal(0, 0.01, x.size)
    r = Recipe(nucleus="1H", larmor_frequency_MHz=100.0, sites=[SiteModel(
        model="function", label="fn", func="exp(-((x - b) / c)**2)", params={
            "amplitude": Param(1.0, min=0.0), "a": Param(0.0, vary=False),
            "b": Param(b), "c": Param(c, min=0.1)})])
    return r, x, y


def _stop_first_pass_early(monkeypatch, xtol=0.5):
    """The first least_squares call gets a coarse xtol, so that it stops on the
    step test after its first steps, as the 11B pass does; every call is
    recorded as (method, xtol given, status)."""
    real = fitmod.lmfit.minimize
    calls = []

    def spy(fcn, params, **k):
        if k.get("method") == "least_squares" and not calls:
            k = dict(k, xtol=xtol)
        out = real(fcn, params, **k)
        calls.append((k.get("method"), k.get("xtol", "default"), getattr(out, "status", None)))
        return out

    monkeypatch.setattr(fitmod.lmfit, "minimize", spy)
    return calls


def _notes(recipe):
    return [n for n in recipe.notes if n.startswith(fitmod.NOT_CONVERGED_NOTE_PREFIX)]


# --------------------------------------------------------- the prediction
def _linear(seed=1):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(50, 3))
    y = A @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 0.1, 50)
    return A, y


def _fake(A, y, x):
    return SimpleNamespace(jac=A, fun=A @ x - y, var_names=["p0", "p1", "p2"])


def test_predicted_decrease_is_the_exact_decrease_of_a_linear_problem():
    A, y = _linear()
    x0 = np.array([0.0, 0.0, 0.0])
    chi0 = float(np.sum((A @ x0 - y) ** 2))
    xmin = np.linalg.lstsq(A, y, rcond=None)[0]
    chimin = float(np.sum((A @ xmin - y) ** 2))
    assert fitmod._predicted_decrease(_fake(A, y, x0)) == pytest.approx(
        (chi0 - chimin) / chi0, rel=1e-10)
    assert fitmod._predicted_decrease(_fake(A, y, xmin)) < 1e-20


def test_predicted_decrease_leaves_out_the_parameters_it_is_told_to():
    """With p2 skipped, the decrease available with p2 held where it is."""
    A, y = _linear()
    x0 = np.array([0.0, 0.0, 3.0])
    chi0 = float(np.sum((A @ x0 - y) ** 2))
    y2 = y - A[:, 2] * x0[2]
    x01 = np.linalg.lstsq(A[:, :2], y2, rcond=None)[0]
    chi_held = float(np.sum((A[:, :2] @ x01 - y2) ** 2))
    assert fitmod._predicted_decrease(_fake(A, y, x0), skip=["p2"]) == pytest.approx(
        (chi0 - chi_held) / chi0, rel=1e-10)


@pytest.mark.parametrize("side", ["min", "max"])
def test_a_bound_that_does_not_hold_its_parameter_is_not_skipped(side):
    """p2 sits at 0 with chi2 falling toward positive p2 (orthonormal
    columns: the gradient is -A2.y, about -0.5). A lower bound at 0 does not
    hold it, so the prediction is the unconstrained decrease; an upper bound
    at 0 does, so it is the decrease with p2 held (both by lstsq here)."""
    import lmfit

    rng = np.random.default_rng(2)
    A = np.linalg.qr(rng.normal(size=(50, 3)))[0]
    y = A @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 0.01, 50)
    x0 = np.array([0.0, 0.0, 0.0])
    chi0 = float(y @ y)
    full = np.linalg.lstsq(A, y, rcond=None)[0]
    chi_full = float(np.sum((A @ full - y) ** 2))
    held = np.linalg.lstsq(A[:, :2], y, rcond=None)[0]
    chi_held = float(np.sum((A[:, :2] @ held - y) ** 2))
    ps = lmfit.Parameters()
    ps.add("p0", 0.0)
    ps.add("p1", 0.0)
    ps.add("p2", 0.0, min=0.0 if side == "min" else -np.inf,
           max=np.inf if side == "min" else 0.0)
    res = SimpleNamespace(jac=A, fun=A @ x0 - y, var_names=["p0", "p1", "p2"], params=ps)
    want = (chi0 - (chi_full if side == "min" else chi_held)) / chi0
    assert fitmod._predicted_decrease(res, skip=["p2"]) == pytest.approx(want, rel=1e-10)


def test_predicted_decrease_is_none_without_a_jacobian():
    assert fitmod._predicted_decrease(SimpleNamespace(var_names=["a"])) is None
    bad = SimpleNamespace(jac=np.ones((3, 2)), fun=np.ones(3), var_names=["a"])
    assert fitmod._predicted_decrease(bad) is None


# --------------------------------------------------------------- the fit
def test_a_pass_stopped_on_a_slope_goes_on_to_the_minimum(monkeypatch):
    calls = _stop_first_pass_early(monkeypatch)
    r, x, y = _gauss_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert calls[0][0] == "least_squares" and calls[0][2] == 3      # stopped on the step test
    assert calls[1][:2] == ("least_squares", None)                  # went on with it off
    p = r.sites[0].params
    for name, true in TRUE.items():
        assert p[name].value == pytest.approx(true, abs=0.01)
    assert res.converged and _notes(r) == []


def test_without_the_continuation_the_covariance_pass_finds_the_minimum(monkeypatch):
    """The second mechanism alone: the stalled pass goes through the covariance
    pass, which ends lower, and the restarted first pass finishes the fit."""
    monkeypatch.setattr(fitmod, "FIRST_PASS_CONTINUATIONS", 0)
    calls = _stop_first_pass_early(monkeypatch)
    r, x, y = _gauss_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert calls[1][0] == "leastsq"
    p = r.sites[0].params
    for name, true in TRUE.items():
        assert p[name].value == pytest.approx(true, abs=0.01)
    assert res.converged


def test_a_stall_nothing_could_follow_is_reported(monkeypatch):
    """No continuation, no covariance pass (as in a Monte-Carlo trial): the
    fit ends on the slope, and says so in the result, the recipe and the
    health verdict; the next fit that converges takes the note away."""
    monkeypatch.setattr(fitmod, "FIRST_PASS_CONTINUATIONS", 0)
    # ... and no kick from the end point (fit.STALL_KICK), the other follower
    monkeypatch.setattr(fitmod, "STALL_KICKS", 0)
    calls = _stop_first_pass_early(monkeypatch)
    r, x, y = _gauss_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW, compute_errorbars=False)
    assert [c[0] for c in calls] == ["least_squares"]
    assert abs(r.sites[0].params["b"].value - TRUE["b"]) > 0.01      # really not there
    assert not res.converged and "step size" in res.not_converged
    assert len(_notes(r)) == 1
    h = fithealth.assess(r, y, res.y_fit, lmfit_result=res.lmfit_result)
    assert "unconverged" in h.kinds() and h.level == "check"

    monkeypatch.undo()
    res2 = fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert res2.converged and _notes(r) == []
    h2 = fithealth.assess(r, y, res2.y_fit, lmfit_result=res2.lmfit_result)
    assert "unconverged" not in h2.kinds()


def test_the_kick_alone_finishes_a_stall(monkeypatch):
    """Continuation off and no error pass: only the kick (fit.STALL_KICK)
    can leave the slope. It fits again from the end point moved a little
    each way, and the fit reaches the Gaussian it was generated from."""
    monkeypatch.setattr(fitmod, "FIRST_PASS_CONTINUATIONS", 0)
    calls = _stop_first_pass_early(monkeypatch)
    r, x, y = _gauss_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW, compute_errorbars=False)
    assert calls[0][2] == 3                                   # stopped on the step test
    assert [c[0] for c in calls[1:3]] == ["least_squares", "least_squares"]   # the two kicks
    p = r.sites[0].params
    for name, true in TRUE.items():
        assert p[name].value == pytest.approx(true, abs=0.01)
    assert res.converged and _notes(r) == []


def test_an_error_pass_cut_at_its_cap_hands_its_lowest_point_to_the_restart(monkeypatch):
    """The covariance pass gets COVARIANCE_JACOBIANS Jacobians' worth of
    evaluations (on the 11B example one ran 15 711, 473 s). Cut there, it
    has no errors but has been downhill; the restart must go on from the
    LOWEST point it evaluated -- lmfit's result holds the last one, a
    Jacobian probe or a rejected trial step (chi2 282 against 12.7 at the
    start of the pass on the hosted Linux runner) -- and reach the Gaussian
    the data were generated from. Continuation and kick off, so that nothing
    else can leave the slope."""
    monkeypatch.setattr(fitmod, "FIRST_PASS_CONTINUATIONS", 0)
    monkeypatch.setattr(fitmod, "STALL_KICKS", 0)
    monkeypatch.setattr(fitmod, "COVARIANCE_JACOBIANS", 3)
    real = fitmod.lmfit.minimize
    calls = []

    def spy(fcn, params, **k):
        rec = {"method": k.get("method"), "max_nfev": k.get("max_nfev"),
               "start": float(np.sum(np.square(fcn(params)))), "evaluated": []}
        if k.get("method") == "least_squares" and not calls:
            k = dict(k, xtol=0.5)                     # stop the first pass early
        if k.get("method") == "leastsq":
            inner = k.get("iter_cb")
            # its last evaluation before the cap behaves as a rejected trial
            # step does (100 x the residual), as on the Linux runner, so that
            # the last point is never the lowest on any platform
            n, cap, f0 = {"i": 0}, k.get("max_nfev"), fcn

            def fcn(p, *a, **kw):
                n["i"] += 1
                out = f0(p, *a, **kw)
                return 100.0 * out if cap and n["i"] == cap else out

            def seen(p, it, resid, *a, **kw):
                rec["evaluated"].append(float(np.sum(np.square(resid))))
                return inner(p, it, resid, *a, **kw) if inner is not None else None
            k = dict(k, iter_cb=seen)
        out = real(fcn, params, **k)
        rec["aborted"] = bool(getattr(out, "aborted", False))
        calls.append(rec)
        return out

    monkeypatch.setattr(fitmod.lmfit, "minimize", spy)
    r, x, y = _gauss_case()
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    cut = [c for c in calls if c["method"] == "leastsq" and c["aborted"]]
    assert cut, [(c["method"], c["aborted"]) for c in calls]   # the cap was reached ...
    assert cut[0]["max_nfev"] == 3 * (3 + 1)                     # ... at 3 Jacobians, 3 free
    lowest = min(cut[0]["evaluated"])
    assert lowest < calls[0]["start"]                    # the pass went downhill
    nxt = calls[calls.index(cut[0]) + 1]
    assert nxt["method"] == "least_squares"              # the restart ...
    assert nxt["start"] == pytest.approx(lowest, rel=1e-9)   # ... from the lowest point
    p = r.sites[0].params
    for name, true in TRUE.items():
        assert p[name].value == pytest.approx(true, abs=0.01)
    assert res.converged and _notes(r) == []


def test_a_pass_stopped_on_the_step_test_at_its_minimum_is_left_alone(monkeypatch):
    """The 27Al example stops on the step test at its minimum: no continuation
    and no extra pass may run (its evaluations, and the M1 timings, stand).
    Started a hair off the minimum, so that the step test (and not the
    gradient test, as from the minimum itself) ends the pass."""
    r0, x, y = _gauss_case()
    fitmod.fit(r0, x, y, window_ppm=WINDOW)
    start = {k: q.value for k, q in r0.sites[0].params.items()}
    calls = _stop_first_pass_early(monkeypatch)
    r, x, y = _gauss_case(b=start["b"] + 0.003, c=start["c"])
    r.sites[0].params["amplitude"].value = start["amplitude"]
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert calls[0][2] == 3
    assert [c[0] for c in calls] == ["least_squares"]
    assert res.converged


def test_a_health_verdict_before_any_fit_ignores_the_note():
    r, x, y = _gauss_case()
    r.notes.append(fitmod.NOT_CONVERGED_NOTE_PREFIX + ": left from somewhere")
    h = fithealth.assess(r, None, None, fitted=False)
    assert "unconverged" not in h.kinds()


@pytest.mark.slow
def test_the_11b_example_started_at_eta_01_reaches_a_minimum():
    """Measured before the fix: from s0.eta = 0.1 the fit stopped at chi2
    7.38e11 with the line positions unmoved and no warning; fitted again from
    there it went on (5.47e11). Now its end point must be a fixed point:
    fitting again from it finds nothing lower. Which minimum it reaches is not
    pinned: this example has several within 1 % of each other near eta = 0
    (6.641e11 and 6.694e11 were both measured, the first in a fresh process,
    the second after one unrelated LAPACK call had changed the rounding of
    the model at the 1e-7 level).

    Since the shipped recipe bounds the BO3 eta at 0.4 (2026-12-09) the same
    start found a second stall: restarted from the error pass's lower point,
    scipy stopped with status 4 (not 3) and 37 % still predicted, at chi2
    7.13e11, and the fit reported convergence; refits from nudges of 0.01 ppm
    reached 6.12e11. With status 1-4 tested and the stall kick (fit.
    STALL_KICK) it ends at 6.12e11, where no nudge lowers chi2
    (paper/measurements/scripts/m2q_b11_stall_probe.py).

    With the bound at 0.8 (same day) it ends at the shipped start's minimum
    (5.4116e11, eta 0.768), but one covariance pass took 15 711 evaluations
    (473 s) on the way; capped at COVARIANCE_JACOBIANS the fit takes 63 s
    to the same chi2 within 1e-5 (m2u_b11_call_log.py).

    After the Czjzek kernel took the sidebands of the spinning rate (d95d3a2)
    the hosted macOS runner ended this start at 5.79e11 'converged' and the
    refit went to 5.37e11. The point (5.798e11 here, reached from eta 0.05
    after two 27Al fits) is no minimum: refits from +-0.01 ppm nudges reach
    5.372e11; one Gauss-Newton step predicted 0.83 %, under the 1 % stall
    level (paper/measurements/audit20/fix/ci_b11_580_*.log). The grey-band
    kick (fit.STALL_GREY_DECREASE) leaves it here, but the hosted macOS
    runner still ended at 5.7908e11 on f8ac9f9 (CI run 48781263355) and at
    5.790717e11 on 568db94 and 2cc4f7b, a point predicting 2.2e-4: the band
    reaches down to 1e-4 since. The failure message carries the end recipe
    to refit locally."""
    import copy
    from pathlib import Path

    from larmor import loader

    src = Path(__file__).resolve().parents[1] / "examples" / "pCABS2-4_11B.recipe.json"
    if not src.exists():
        pytest.skip("example recipe not present")
    ppm, amp, rec, _meta, _w = loader.load_any(str(src))
    r = Recipe.from_dict(copy.deepcopy(rec))
    r.sites[0].params["eta"].value = 0.1
    first = fitmod.fit(r, ppm, amp, window_ppm=(30, -30))
    assert first.converged
    assert first.lmfit_result.chisqr < 0.95 * 7.377e11      # below where it used to stop
    # the end point, printed on failure so a runner's end can be refitted here
    import json
    end = json.dumps(r.to_dict())
    again = fitmod.fit(r, ppm, amp, window_ppm=(30, -30))
    # Ends in the minimum B spread over 0.1 %: 25 starts with the data
    # multiplied by 1 + 1e-9 N(0,1) ended at 5.3720-5.3778e11 and refits
    # from them gained 0-0.09 % (paper/measurements/audit20/fix/
    # grey_ens_*.log). The fit does not chase gains under STALL_GREY_GAIN,
    # so neither does this check; the 5.79e11 point is 7 % above B.
    assert again.lmfit_result.chisqr >= (1 - fitmod.STALL_GREY_GAIN) * first.lmfit_result.chisqr, (
        f"end chi2 {first.lmfit_result.chisqr:.6e}, refit {again.lmfit_result.chisqr:.6e}; "
        f"end recipe: {end}")


# ------------------------------------------- the prediction checked by kicks
def _count_least_squares(monkeypatch):
    real = fitmod.lmfit.minimize
    calls = []

    def spy(fcn, params, **k):
        calls.append(k.get("method"))
        return real(fcn, params, **k)

    monkeypatch.setattr(fitmod.lmfit, "minimize", spy)
    return calls


def test_a_stall_the_kicks_refute_is_not_reported(monkeypatch):
    """The Gauss-Newton prediction can be wrong (on the 11B example a pass at
    its minimum B predicted 9 % while refits from nudged starts came within
    0.017 %). Here every pass is told it stalled with 50 % to gain, from the
    Gaussian the data were made from: the kicked fits gain nothing, which
    refutes the prediction (fit.STALL_REFUTED), so the fit is reported as
    converged at that Gaussian. Before, it said "50 % still predicted"."""
    monkeypatch.setattr(fitmod, "_predicted_decrease", lambda *a, **k: 0.5)
    r, x, y = _gauss_case(b=TRUE["b"], c=TRUE["c"])
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    p = r.sites[0].params
    for name, true in TRUE.items():
        assert p[name].value == pytest.approx(true, abs=0.01)
    assert res.converged and _notes(r) == []


@pytest.mark.parametrize("predicted, kicked", [(5e-3, True), (5e-4, True), (5e-5, False)])
def test_a_grey_prediction_gets_one_kick(monkeypatch, predicted, kicked):
    """Between STALL_GREY_DECREASE and STALL_PREDICTED_DECREASE the prediction
    cannot tell a stall from a minimum (the 11B example: a stall 7 % above
    its minimum predicted 0.83 %, the minimum up to 0.61 %): such a pass is
    kicked once, two more least_squares passes, with or without a parameter
    on a bound (the first version needed one, and the hosted macOS runner
    still stopped at the stall). Below the band nothing is kicked. The band
    reaches down to 1e-4 since 2026-12-11: the hosted macOS runner's end
    predicted 2.2e-4 and was not kicked with 1e-3. Started
    at the truth, the kicks end where the pass did, which they do not
    replace (STALL_GREY_GAIN), and the fit is converged there."""
    monkeypatch.setattr(fitmod, "_predicted_decrease", lambda *a, **k: predicted)
    calls = _count_least_squares(monkeypatch)
    r, x, y = _gauss_case(b=TRUE["b"], c=TRUE["c"])
    res = fitmod.fit(r, x, y, window_ppm=WINDOW)
    assert res.at_bounds == []
    assert calls.count("least_squares") == (3 if kicked else 1)
    assert res.converged
    p = r.sites[0].params
    for name, true in TRUE.items():
        assert p[name].value == pytest.approx(true, abs=0.01)
