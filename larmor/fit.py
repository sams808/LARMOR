"""lmfit-based refinement of a LARMOR recipe against an experimental spectrum.

Parameter names, bounds and defaults come from the model registry
(larmor.models); the residual reuses cached kernels/lineshapes so a fit runs
in seconds. Fitted values AND their standard errors are written back into the
recipe's Param objects, and constraint expressions (Param.expr) are honored
with full error propagation.
"""
from __future__ import annotations

import dataclasses
import re
import warnings
from dataclasses import dataclass

import numpy as np
import lmfit

from larmor import models as model_registry
from larmor.paramstatus import (AT_BOUND_NOTE_PREFIX, NOT_CONVERGED_NOTE_PREFIX,
                                INTENSITY_PARAMS, bound_side, effective_bounds)
from larmor.engine import (KernelBuildCancelled, cancel_registered,
                           check_cancel, grid_restrictable, make_context,
                           simulate_site, site_width_margin)
from larmor.provenance import software_stamp
from larmor.recipe import Recipe

# user-facing constraint syntax: s<index>.<recipe param name>, e.g.
# "0.5 * s0.amplitude" -- translated to lmfit's internal "0.5 * s0_amp"
_EXPR_REF = re.compile(r"\bs(\d+)\.([A-Za-z_][A-Za-z0-9_]*)")


class ConstraintError(ValueError):
    """A constraint expression referenced an unknown site or parameter."""


def ftol_from_pct(pct) -> float | None:
    """Map a user 'completion threshold' — the % change in the residual stdev
    below which the fit is considered converged — to a scipy least_squares
    ``ftol``. Since stdev ∝ √cost, a relative change ``δ`` in stdev is ~½ the
    relative change in the cost, so ``ftol ≈ 2·pct/100``. ``None``/0 → solver
    default (fit to machine tolerance)."""
    try:
        p = float(pct)
    except (TypeError, ValueError):
        return None
    if p <= 0:
        return None
    return max(1e-15, 2.0 * p / 100.0)


#: models whose render() is a closed-form formula evaluated pointwise --
#: smooth to machine precision, so scipy's default finite-difference step is
#: the most accurate choice. Everything else simulates on a DISCRETE grid
#: (the Czjzek (Cq, eta) kernel; mrsimulator's own powder averaging), whose
#: quantisation swamps the true derivative at a ~1e-8 relative step.
_ANALYTIC_MODELS = frozenset({
    "gauss_lor", "gl_norm", "voigt", "jmultiplet", "sidebands",
    "spectrum", "function", "exchange2",
})

#: models that simulate on a DISCRETE grid and therefore need the coarse
#: SIMULATED_DIFF_STEP. Every registered model must appear in exactly one of
#: these two sets -- tests/test_model_tables.py enforces the partition, so
#: adding a model without deciding its Jacobian step fails a test instead of
#: silently getting the wrong derivative.
_SIMULATED_MODELS = frozenset({
    "czjzek", "czjzek_d", "czjzek_corr", "ext_czjzek", "amorphous",
    "quad_ct", "quad_first", "quad_csa", "csa_mas", "csa_czjzek",
})

#: relative finite-difference step for simulated (grid-based) models. At
#: scipy's default ~1.5e-8 the Jacobian of a Czjzek model is pure grid noise:
#: on a real 81Br dataset a step 1.3e6 times larger changed the model only 9x
#: as much, so the optimiser "converged" after 18 evaluations without moving a
#: single shape parameter. At 1e-3 the same fit explores properly (Cq 25 ->
#: 33.9 MHz, the value the linewidth implies) while the validated 27Al/11B
#: example fits are unchanged to five decimals.
SIMULATED_DIFF_STEP = 1e-3


def diff_step_for(recipe) -> float | None:
    """The finite-difference step a recipe needs, or None for scipy's default
    (analytic models only)."""
    for s in recipe.sites:
        if s.model not in _ANALYTIC_MODELS:
            return SIMULATED_DIFF_STEP
    return None


#: scipy least_squares ``x_scale`` for the primary pass. "jac" scales every
#: parameter by the norm of its Jacobian column, so a trust-region step and
#: the ``xtol`` step test mean the same change in the residual for all of
#: them. With scipy's default (None: every parameter in its own raw unit)
#: the amplitude, 1e5-1e7 counts, dominated both: a step that moved a
#: position by a few hundredths of a ppm already passed the step test, and
#: the solver "converged" on a slope. Measured (0.15.1): a single-line 23Na
#: Czjzek fit stopped at RMSD 0.116 with the position 60 ppm off (a second
#: fit from that point walked on), and reaches 0.073 with "jac"; the shipped
#: 27Al example goes from the 0.0468 of its file to 0.0458 -- the minimum a
#: 12-start Auto fit finds too (4 of 5 restarts) -- while the 11B example is
#: unchanged (0.00372); the 127 fit tests pass either way. None restores
#: the old behaviour (tests/test_error_tools_single_line.py).
X_SCALE = "jac"


def _scale_kws() -> dict:
    return {} if X_SCALE is None else {"x_scale": X_SCALE}


def _tol_kws(tol) -> dict:
    """Solver stop tolerance from a completion threshold: ``ftol`` on the
    cost only; empty when no threshold is set.

    Never ``xtol``: scipy's step test is ``|dx| < xtol * (xtol + |x|)`` on the
    WHOLE parameter vector, and |x| is the amplitude (1e5-1e7 on real data),
    so a matched xtol of 0.002 declared convergence as soon as the amplitude
    settled -- a position step of 1 ppm is 1e-6 of |x|. Measured on a
    synthetic gauss_lor started 6 ppm off: with xtol the fit stopped at
    61.1 ppm, with ftol alone it reaches 60.0. The threshold is a statement
    about the residual, and ftol is the residual test."""
    ft = ftol_from_pct(tol)
    return {} if ft is None else {"ftol": ft}


def _key(site, pname: str) -> str:
    return model_registry.get(site.model).key_of(pname)


def _lmfit_name(i: int, site, pname: str) -> str:
    return f"s{i}_{_key(site, pname)}"


def translate_expr(expr: str, recipe: Recipe) -> str:
    """Turn 's0.amplitude'-style references into lmfit parameter names."""

    def repl(m: re.Match) -> str:
        i, pname = int(m.group(1)), m.group(2)
        if i >= len(recipe.sites):
            raise ConstraintError(
                f"constraint {expr!r}: site s{i} does not exist "
                f"(recipe has {len(recipe.sites)} sites)")
        if pname not in recipe.sites[i].params:
            valid = ", ".join(recipe.sites[i].params)
            raise ConstraintError(
                f"constraint {expr!r}: s{i} has no parameter {pname!r} "
                f"(valid: {valid})")
        return _lmfit_name(i, recipe.sites[i], pname)

    return _EXPR_REF.sub(repl, expr)


def amplitude_uvars(lmfit_result, recipe: Recipe) -> dict | None:
    """``{site index: ufloat amplitude}`` from a finished fit's
    ``MinimizerResult.uvars`` (correlated ``uncertainties`` values built from
    the covariance, expr-linked amplitudes included) -- the input of the
    covariance basis of larmor.families.

    None when no covariance came out of the fit (``uvars`` None, e.g.
    ``compute_errorbars=False``), when a site has no amplitude entry, or when
    ANY nominal value differs from the recipe's current amplitude (the recipe
    was edited since the fit: a stale covariance must not be quoted, so
    callers fall back to the flagged independent basis)."""
    uv = getattr(lmfit_result, "uvars", None)
    if not uv:
        return None
    out: dict = {}
    for i, site in enumerate(recipe.sites):
        amp = site.params.get("amplitude")
        if amp is None:
            return None
        u = uv.get(_lmfit_name(i, site, "amplitude"))
        if u is None:
            return None
        ref = float(amp.value)
        if abs(float(u.nominal_value) - ref) > 1e-9 * max(1.0, abs(ref)):
            return None
        out[i] = u
    return out


@dataclass
class FitResult:
    recipe: Recipe
    lmfit_result: lmfit.minimizer.MinimizerResult
    #: the data axis sorted ascending; ``y_exp``, ``y_fit`` and every
    #: ``per_site`` curve are on these points, whatever order the caller's
    #: axis was in (a Bruker axis is descending)
    x_ppm: np.ndarray
    y_exp: np.ndarray
    y_fit: np.ndarray
    per_site: list[np.ndarray]
    rmsd: float
    frozen_sites: list[str] = None
    #: user-facing names (s0.sigma_Cq_MHz, ...) of parameters that finished
    #: the fit pinned at a min/max bound -- usually a sign that a constraint
    #: or starting model is fighting the data
    at_bounds: list[str] = None
    #: user-facing names of free parameters the model did not respond to at
    #: the solution (see ``_inert_parameters``): held for the covariance pass,
    #: so they carry no stderr and every other stderr is conditional on them.
    #: Empty when the covariance came out of the first pass.
    inert_params: list[str] = None
    #: None when the fit ended at a minimum as far as it can tell; otherwise
    #: why not (the same text as the recipe note, after
    #: NOT_CONVERGED_NOTE_PREFIX). Never set on a fit the user stopped.
    not_converged: str | None = None
    #: the residual's autocorrelation on the fitted points
    #: (noisecorr.ResidualCorrelation: lag1, f, n_eff); None below 3 points
    residual_correlation: object = None
    #: the noise correlation predicted from TopSpin's processing
    #: (noisecorr.ProcessingNoise), when the data allow it and the fit
    #: computed error bars
    processing_noise: object = None
    #: the factor every standard error was multiplied by
    #: (recipe.stderr_correction); None = the covariance errors as they are
    stderr_factor: float | None = None
    #: the fit step: the residual was evaluated on every k-th point
    fit_every: int = 1

    @property
    def converged(self) -> bool:
        return self.not_converged is None

    def noise_lines(self) -> list[str]:
        """Calm report lines on noise correlation: the residual's lag-1
        autocorrelation, the processing prediction, the error factor."""
        out = []
        if self.fit_every > 1:
            out.append(f"fitted every {self.fit_every}th point of the window")
        if self.residual_correlation is not None:
            out.append(self.residual_correlation.text())
        if self.processing_noise is not None:
            out.append(self.processing_noise.text(self.fit_every))
        if self.stderr_factor is not None:
            src = getattr(self.recipe, "stderr_correction", "") or ""
            out.append(f"standard errors ×{self.stderr_factor:.2f} for correlated "
                       f"noise ({src}); covariance errors = these ÷ "
                       f"{self.stderr_factor:.2f}")
        return out

    @property
    def report(self) -> str:
        return lmfit.fit_report(self.lmfit_result)


#: the recipe note fit() writes (and prunes before rewriting) when free
#: parameters had no effect on the model and were held for the error estimate
INERT_NOTE_PREFIX = "parameters with no effect on the model"

#: how many times the covariance pass may hold what it found and try again
COVARIANCE_ROUNDS = 3

#: how many times the first pass may be started again from a lower point
#: the covariance pass found (see fit())
CONVERGENCE_RESTARTS = 2

#: hold free parameters without effect (see _inert_parameters) in the first
#: pass too, not only for the error estimate. False restores 0.16.1.
HOLD_INERT_IN_FIRST_PASS = True

#: A first pass that stopped on scipy's step test (status 3) while one
#: Gauss-Newton step from its end point still predicts at least this
#: fraction of chi2 as a decrease, over the free parameters not on a bound,
#: stopped on a slope (see _predicted_decrease and fit()). Measured
#: (0.17, m2o_gn_predicted.py): the 11B example started at s0.eta = 0.1
#: stops with 0.51 predicted and a second pass lowers chi2 by 8.7 %; at the
#: minima of both shipped examples the prediction is 6e-9 to 1.4e-5, and at
#: the end of 20 Monte-Carlo trials of the 27Al example at most 6.1e-3.
STALL_PREDICTED_DECREASE = 1e-2
#: ... and below it, down to this, the prediction cannot tell a stall from a
#: minimum when a parameter sits on a bound. Measured (0.17, 2026-12-10,
#: paper/measurements/audit20/fix/ci_b11_580_*.py): the 11B example ends a
#: pass at chi2 5.798e11 'converged' with 8.3e-3 predicted, and refits from
#: nudges of 0.01 ppm, or STALL_KICK, reach 5.372e11 (-7 %; the eta 0.1
#: start of tests/test_fit_stall.py stopped there on macOS); its minimum B
#: ends passes at 3.7e-3 to 6.1e-3 (1.1e-2 with the bound steps allowed
#: inward), the 27Al minima at 6.7e-5 and 3.9e-4 with nothing on a bound. A
#: pass ending in this band gets the stall kick once (no restart, no
#: continuation, no "not converged" verdict). A first version asked for a
#: parameter on a bound as well; on the hosted macOS runner the eta 0.1
#: start still ended at 5.79e11 'converged' (CI run 48740746924), so the
#: band alone decides. Lowered from 1e-3 to 1e-4 (Sami Soudani, 2026-12-11):
#: the hosted macOS end of CI runs 48830752687 and 48840860020 (5.790717e11,
#: 7 % above minimum B) predicts 2.2e-4, minimum B itself 1.8e-5
#: (paper/measurements/audit20/fix/ci_macos_568_pred.log). Cost, measured
#: on 9 perturbed eta 0.1 starts of the 11B example (grey1e4_cost_*.log):
#: the same ends to 7 digits, 17.5 % more evaluations per fit (15 129 ->
#: 17 781), and a refit of a converged fit 70-100 -> 400-1 100 evaluations
#: when its end falls in the band; the 27Al example is unchanged (76).
STALL_GREY_DECREASE = 1e-4
#: ... and the grey kick's end replaces the pass's only when it is lower by
#: more than this fraction. On the 11B minimum B fits end within 0.07 % of
#: each other (5.3711e11 to 5.3750e11 from six starts, m2k_b11_starts.py),
#: and keeping kicks that gained 0.02-0.04 % there made a refit of a fit go
#: lower again (tests/test_fit_inert.py and test_fit_stall.py fixed-point
#: checks on macOS and Linux, CI run 48740746924); the stalls the kick is
#: for gain 7 % (5.79e11 to 5.37e11) to 14 %.
STALL_GREY_GAIN = 1e-3

#: how many times a stalled first pass goes on with the step test off, and
#: for how many Jacobians' worth of evaluations at most each time (the 11B
#: example from s0.eta = 0.1 needs ~17: 271 evaluations, 15 free parameters)
FIRST_PASS_CONTINUATIONS = 2
CONTINUATION_JACOBIANS = 20

#: scipy statuses that end a least_squares pass as "converged" on its own
#: tests (1 gtol, 2 ftol, 3 xtol, 4 ftol and xtol). Any of them can leave a
#: slope (see STALL_PREDICTED_DECREASE). Measured (0.17, 2026-12-09,
#: paper/measurements/scripts/m2q_b11_stall_probe.py): the 11B example with
#: eta <= 0.4, started at s0.eta = 0.1, restarted from the covariance pass's
#: lower point and stopped with status 4 and 37 % predicted at chi2 7.13e11,
#: reported as converged; refits from nudges of 0.01 ppm on one position
#: reach 6.12e11 (-14 %). Status 3 alone was tested before.
CONVERGED_STATUSES = (1, 2, 3, 4)

#: A first pass still stalled after the continuations and the covariance
#: pass is started again from its end point moved by this fraction of each
#: free value not on a bound (max(|v|, 1e-3)), once in each direction; the
#: lower end is kept only if it lowers chi2. The trust region cannot leave
#: such a point (the 11B case above: the continuation ends on ftol at the
#: same chi2 with 55 % still predicted), while any small displacement does:
#: measured from that end point, fractions 1e-3 / 3e-3 / 1e-2 / 3e-2 of both
#: signs all end 6.2-14 % lower (eta_bound/kick_sizes.log). Fits that end at a
#: minimum never reach this step (predicted 9e-5 to 4e-3 at the minima of
#: the same probe).
STALL_KICK = 3e-3
STALL_KICKS = 1
#: a stall whose kicked fits realise less than this fraction of the
#: predicted decrease is not reported as one (the prediction is refuted).
#: Measured (0.17, 2026-12-10, paper/measurements/audit20/fix/
#: grey_eta02_probe.log): at the 11B example's minimum B a pass ended with
#: 9 % predicted while refits from +-0.01 ppm position nudges reached at
#: most 0.017 % lower (ratio 0.002); at the real stalls the kicks realise
#: 6.2 to 14 % against 37 to 55 % predicted (STALL_KICK above; 0.11 at the
#: least), and 7 % against 0.83 % at the 5.80e11 point (STALL_GREY_DECREASE).
#: 0.02 sits a factor 5 or more from both. Kicked fits that all end HIGHER
#: than the point refute it as well: it is lower than where any nearby
#: start ends.
STALL_REFUTED = 0.02

#: The covariance pass (Levenberg-Marquardt from the first pass's end) gets
#: at most this many Jacobians' worth of evaluations; lmfit's own limit is
#: 2000 x (free + 1). Where the first pass stalled, the pass is the descent
#: itself and can creep: measured on the 11B example (eta <= 0.8) started at
#: s0.eta = 0.1, one pass took 15 711 evaluations and 473 s to go from chi2
#: 7.24e11 to 5.57e11, and in another process a pass ran to lmfit's limit
#: (34 000, 27 min) from the shipped start; the passes that end at a minimum
#: took 24 to 317 (paper/measurements/scripts/m2u_b11_call_log.py). A pass
#: cut here hands its point to the restart (least_squares) like any lower
#: point it finds.
COVARIANCE_JACOBIANS = 50



#: a residual whose norm is at most this fraction of the data's is at the
#: rounding level (noise-free synthetic data; the kernels are float32, 1e-7
#: relative), where a relative prediction means nothing: on an exact
#: Gaussian (tests/test_fit_threshold.py) the first pass ends at chi2 3e-19
#: with 72 % "predicted". Real spectra stay far above it (S/N < 1e6).
RESIDUAL_FLOOR = 1e-6


def _predicted_decrease(res, skip=(), floor: float = 0.0) -> float | None:
    """Fraction of chi2 one Gauss-Newton step from the end point of a
    least_squares pass predicts it can still remove, from the Jacobian and
    residual scipy returns there (no new evaluation): |J dx|^2 / |f|^2 with
    dx = lstsq(J, -f), over the free parameters not in ``skip`` (those on a
    bound, whose step would leave it). ~0 at a minimum, 0 when |f|^2 <= ``floor``; None when the result
    carries no Jacobian (another method, an aborted pass).

    A parameter of ``skip`` stays in when chi2 falls by moving it into its
    range (J^T f < 0 at its lower bound, > 0 at its upper one, read from
    ``res.params``): the bound does not hold it, and leaving it out hides
    the slope. Measured on the hosted macOS runner (CI 48792348695): the
    11B example started at eta 0.1 ended 'converged' at chi2 5.7908e11
    with s0.eta_fwhm at 0.99929 (bound 1) and the slope inward; skipped,
    the prediction was 2.4e-4 (no kick); kept, 3.4e-2, a stall, and both
    kicks of a replay from that exact point reached 5.38e11 and 5.44e11
    (paper/measurements/audit20/fix/ci_macos_579_pred.log, _kick.log).

    scipy's trf stops when a trial step, rejected or not, is shorter than
    xtol * |x| on the RAW parameter vector, and |x| is the amplitudes
    (1e6-1e7 counts on real data): once a few rejected steps on a
    grid-simulated model have shrunk the trust region to ~0.1 count, it
    "converges" on a slope. The Jacobian it returns still shows the slope."""
    jac, fun = getattr(res, "jac", None), getattr(res, "fun", None)
    names = list(getattr(res, "var_names", None) or [])
    if jac is None or fun is None or not names:
        return None
    try:
        J = np.asarray(jac, dtype=float)
        f = np.asarray(fun, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if J.ndim != 2 or J.shape != (f.size, len(names)):
        return None
    skip = set(skip)
    ps = getattr(res, "params", None)
    if skip and ps is not None and np.all(np.isfinite(J)) and np.all(np.isfinite(f)):
        g = J.T @ f                      # half the gradient of chi2
        held = set()
        for n in skip:
            if n not in names or n not in ps:
                held.add(n)
                continue
            q, gk = ps[n], g[names.index(n)]
            at_min = abs(q.value - q.min) <= abs(q.value - q.max)
            if (gk >= 0.0) if at_min else (gk <= 0.0):
                held.add(n)
        skip = held
    keep = [k for k, n in enumerate(names) if n not in skip]
    ff = float(f @ f)
    if not keep or ff <= max(floor, 0.0):
        return 0.0
    Jc = J[:, keep]
    if not (np.all(np.isfinite(Jc)) and np.all(np.isfinite(f))):
        return None
    dx = np.linalg.lstsq(Jc, -f, rcond=None)[0]
    return float(np.sum((Jc @ dx) ** 2) / ff)


def _inert_parameters(residual, params: lmfit.Parameters,
                      diff_step: float | None) -> list[str]:
    """Names of the free parameters of ``params`` whose finite-difference
    step leaves the residual exactly unchanged, in both directions.

    Such a parameter has a zero Jacobian column: the covariance matrix is
    singular and the fit returns no error for ANY parameter. It happens when
    a width is below the resolution of the simulation -- a line broadening
    narrower than the point spacing, or a distribution width narrower than
    the step of the (Cq, eta) kernel grid. Measured on the shipped 11B
    example (0.16.1): four of 19 free parameters, unchanged model for
    relative steps from 1e-4 to 5e-2.

    The step is the solver's own (``diff_step`` relative to the value for
    simulated models, scipy's sqrt(eps) * max(1, |x|) for analytic ones), so
    "inert" means exactly "the solver sees no derivative". A step that would
    leave the bounds is clipped; a parameter that cannot move either way is
    not reported here (the at-bound rule owns it). ``residual`` is evaluated
    twice per free parameter and once at the solution.
    """
    free = [n for n, p in params.items() if p.vary and not p.expr]
    if not free:
        return []
    probe = params.copy()
    base = np.asarray(residual(probe), dtype=float).copy()
    inert: list[str] = []
    for name in free:
        p = probe[name]
        x0 = float(p.value)
        if diff_step is None:
            h = float(np.sqrt(np.finfo(float).eps)) * max(1.0, abs(x0))
        else:
            h = diff_step * abs(x0)
            if h == 0.0:
                h = diff_step
        moved = False
        changed = False
        for trial in (x0 + h, x0 - h):
            trial = min(max(trial, p.min), p.max)
            if trial == x0:
                continue
            moved = True
            p.value = trial
            probe.update_constraints()
            if not np.array_equal(np.asarray(residual(probe), dtype=float), base):
                changed = True
                break
        p.value = x0
        probe.update_constraints()
        if moved and not changed:
            inert.append(name)
    # leave the residual's own bookkeeping (last evaluated point) at the solution
    residual(probe)
    return inert


def _make_params(recipe: Recipe) -> lmfit.Parameters:
    params = lmfit.Parameters()
    # pass 1: every parameter exists as a plain value, so that pass-2
    # expressions can reference any of them regardless of site order
    for i, site in enumerate(recipe.sites):
        for pname, p in site.params.items():
            # fall back to the MODEL's physical bounds when the recipe omits them,
            # so e.g. a width can never be fitted negative even if an old recipe
            # saved it with min=None (a released width otherwise blows up).
            # paramstatus owns the rule so every table resolves the same bound
            pmin, pmax = effective_bounds(site.model, pname, p)
            # bounds are meaningless for a FIXED parameter (lmfit never moves
            # it) but lmfit's own Parameter still validates min != max
            # unconditionally -- widen to unbounded rather than crash on a
            # degenerate recipe bound like min=max=0 (the "exclude this
            # component" signature batch fit writes onto a locked amplitude,
            # or simply an old recipe with an accidental min==max)
            if not p.vary:
                pmin, pmax = None, None
            params.add(
                _lmfit_name(i, site, pname),
                value=p.value,
                vary=p.vary,
                min=pmin if pmin is not None else -np.inf,
                max=pmax if pmax is not None else np.inf,
            )
    # pass 2: attach constraint expressions
    for i, site in enumerate(recipe.sites):
        for pname, p in site.params.items():
            if p.expr:
                name = _lmfit_name(i, site, pname)
                try:
                    params[name].expr = translate_expr(p.expr, recipe)
                    # evaluate now so a broken expression fails loudly here,
                    # not deep inside the minimizer
                    params.update_constraints()
                except ConstraintError:
                    raise
                except Exception as exc:
                    raise ConstraintError(
                        f"constraint {p.expr!r} on s{i}.{pname} is invalid: {exc}"
                    ) from exc
    return params


def _apply_params(recipe: Recipe, params: lmfit.Parameters) -> None:
    for i, site in enumerate(recipe.sites):
        for pname in site.params:
            lp = params[_lmfit_name(i, site, pname)]
            site.params[pname].value = float(lp.value)
            site.params[pname].stderr = (
                float(lp.stderr) if lp.stderr is not None else None)


def _model(recipe: Recipe, params: lmfit.Parameters, ctx,
           cancellable: bool = False) -> tuple[np.ndarray, list[np.ndarray]]:
    """Render every site on ``ctx``. With ``cancellable`` the registered stop
    hook (engine.kernel_build_feedback) is consulted between site renders,
    so a Stop pressed during a long residual evaluation is honoured within
    one render rather than one full evaluation (six wide Czjzek sites)."""
    _apply_params(recipe, params)
    per_site = []
    for s in recipe.sites:
        if cancellable:
            check_cancel("between site renders")
        per_site.append(simulate_site(s, ctx))
    return np.sum(per_site, axis=0), per_site


#: the recipe note fit() writes (and prunes before rewriting) when the
#: standard errors were multiplied by the noise-correlation inflation
STDERR_NOTE_PREFIX = "standard errors multiplied by"


def _fit_step(recipe: Recipe, fit_every=None) -> int:
    """The fit step k (every k-th point): the argument, else the recipe's
    ``fit_every``; at least 1."""
    k = fit_every if fit_every is not None else getattr(recipe, "fit_every", 1)
    try:
        return max(1, int(k or 1))
    except (TypeError, ValueError):
        return 1


def fit_points(recipe: Recipe, exp_ppm: np.ndarray,
               window_ppm: tuple[float, float] | None = None,
               fit_every: int | None = None) -> tuple[np.ndarray, float, float]:
    """``(mask, hi, lo)``: the points of ``exp_ppm`` the residual of a fit is
    evaluated on, and the window's ends. The window is ``window_ppm``, else
    the recipe's, else the whole axis; the recipe's ``fit_zones`` (dmfit's
    Zones), when set, replace it by the union of the regions. With a fit
    step k > 1 (``fit_every``, else ``recipe.fit_every``) every k-th of those
    points is kept, counted in ppm order from the lowest. The χ² profile's
    degrees of freedom and its comparison χ² use the same points."""
    exp_ppm = np.asarray(exp_ppm, float)
    zones = [z for z in (recipe.fit_zones or []) if z and len(z) == 2]
    if zones:
        # dmfit-style Zones: residual evaluated on the union of the regions
        sel = np.zeros(exp_ppm.shape, dtype=bool)
        for zhi, zlo in zones:
            sel |= (exp_ppm >= min(zhi, zlo)) & (exp_ppm <= max(zhi, zlo))
        hi = max(max(z) for z in zones)
        lo = min(min(z) for z in zones)
    else:
        window = window_ppm or recipe.fit_window_ppm
        if window is None:
            window = (float(np.max(exp_ppm)), float(np.min(exp_ppm)))
        hi, lo = max(window), min(window)
        sel = (exp_ppm >= lo) & (exp_ppm <= hi)
    step = _fit_step(recipe, fit_every)
    if step > 1:
        idx = np.flatnonzero(sel)
        idx = idx[np.argsort(exp_ppm[idx], kind="stable")][::step]
        sel = np.zeros(exp_ppm.shape, dtype=bool)
        sel[idx] = True
    return sel, hi, lo


def _scale_errors(result, factor: float) -> None:
    """Multiply every standard error of an lmfit result by ``factor`` and its
    covariance by factor², and rebuild the correlated values the population
    errors are propagated with, so every table reads the same errors. The
    correlations are unchanged (a common factor cancels)."""
    for p in result.params.values():
        if p.stderr is not None:
            p.stderr = float(p.stderr) * factor
    covar = getattr(result, "covar", None)
    if covar is not None:
        result.covar = np.asarray(covar, float) * factor ** 2
        if getattr(result, "uvars", None):
            try:
                result.uvars = result.params.create_uvars(covar=result.covar)
            except Exception:                            # noqa: BLE001
                result.uvars = None


def _noise_record(recipe: Recipe, exp_ppm, sel, resid_w, xw, step: int,
                  correction: str, predict: bool):
    """The noise-correlation facts of a fit: the residual's autocorrelation
    on the fitted points (ppm order, split at gaps), the processing
    prediction (only when ``predict``), the error factor to apply and why.
    Returns ``(ResidualCorrelation|None, ProcessingNoise|None, reason,
    factor|None, note|None)``."""
    from larmor import noisecorr

    order_w = np.argsort(xw, kind="stable")
    rank = np.empty(exp_ppm.size, int)
    rank[np.argsort(exp_ppm, kind="stable")] = np.arange(exp_ppm.size)
    ranks = rank[sel][order_w]
    rc = noisecorr.residual_correlation(
        np.asarray(resid_w, float)[order_w], noisecorr.segments_of(ranks, step))
    pn, why = None, ""
    if predict or correction == "processing":
        try:
            pn, why = noisecorr.predict_for_recipe(recipe, exp_ppm)
        except Exception as exc:                         # noqa: BLE001
            pn, why = None, f"processing not readable ({exc})"
    factor, note = None, None
    if correction == "processing":
        factor = pn.inflation(step) if pn is not None else None
        if factor is not None:
            # one factor for every parameter: exact for lines much broader
            # than the noise correlation; for a line about as narrow as the
            # window's broadening the true inflation is 0.40-0.62 of it
            # (audit20 08#6, exact sandwich in 08-uncertainties/verify/
            # v04_noise_sandwich.log), so the note says so
            note = (f"{STDERR_NOTE_PREFIX} {factor:.2f} for noise correlation "
                    f"predicted from the processing (fit step {step}); the "
                    "covariance errors are this divided by the factor; for a "
                    "line not much broader than the window's line broadening "
                    "the factor overstates its errors (up to about 2.5 times)")
        else:
            note = ("correlation-corrected errors (processing) not available: "
                    + (why or "no prediction") + "; the errors are the covariance ones")
    elif correction == "residual":
        factor = rc.f if rc is not None else None
        if factor is not None:
            note = (f"{STDERR_NOTE_PREFIX} {factor:.2f} for the residual's "
                    f"autocorrelation, summed over {rc.max_lag} lags to its "
                    f"first zero (fit step {step}); the residual also holds "
                    "model misfit, which the factor includes")
            if rc.cut:
                note += ("; the autocorrelation was still positive at the "
                         "last lag summed (a quarter of the fitted points), "
                         "so the factor may be too small")
        else:
            note = ("correlation-corrected errors (residual) not available: the "
                    "residual autocorrelation is not positive; the errors are the "
                    "covariance ones")
    return rc, pn, why, factor, note


def fit(recipe: Recipe, exp_ppm: np.ndarray, exp_amp: np.ndarray,
        window_ppm: tuple[float, float] | None = None,
        kernel=None, iter_cb=None, tol=None, frame_cb=None,
        frame_every: int = 10, compute_errorbars: bool = True,
        follow_stalls: bool = True, fit_every: int | None = None,
        stderr_correction: str | None = None) -> FitResult:
    """Refine `recipe` against (exp_ppm, exp_amp). Modifies recipe in place.

    `kernel` is accepted for backward compatibility and ignored; kernels are
    cached process-wide and resolved automatically. `tol` is the completion
    threshold (% change in the residual stdev, see ``ftol_from_pct``).
    `frame_cb(x_ppm, y_model, iteration)`, if given, is called each iteration with
    the current full model curve — for a live fit animation.

    `compute_errorbars`: when the primary least_squares pass can't get a valid
    covariance (an ill-conditioned Jacobian — a parameter at/near a bound, or
    degenerate with another free one), the default (True) reruns the WHOLE
    optimization a second time with a different algorithm to try to rescue
    error bars. That is a good tradeoff for one interactive fit but doubles the
    cost of every caller that never reads the resulting stderr anyway (batch
    fit's initial pass, each Monte-Carlo trial, each chi-square-profile scan
    point) — pass False there.

    `follow_stalls`: a first pass that stopped on scipy's step test with a
    slope left (see ``_predicted_decrease``) goes on with that test off and
    goes through the covariance pass as well (True, the default). False
    skips both, so the fit takes exactly the path it took before 0.17, and
    only reports the stall (``FitResult.not_converged``): for callers that
    run many fits from scattered starts and keep the best (Auto fit), which
    finish the winner themselves.

    `fit_every` (default: ``recipe.fit_every``, 1): evaluate the residual on
    every k-th point of the window only (``fit_points``). `stderr_correction`
    (default: ``recipe.stderr_correction``, ""): "processing" or "residual"
    multiplies every standard error (and the covariance) by the
    noise-correlation inflation f of ``larmor.noisecorr``, says so in a
    recipe note and in ``FitResult.stderr_factor``; "" leaves the covariance
    errors as they are. Every fit records the residual's autocorrelation
    (``FitResult.residual_correlation``, ``recipe.fit_noise``); with
    ``compute_errorbars`` it also records the processing prediction.
    """
    from larmor import noisecorr

    exp_ppm = np.asarray(exp_ppm, float)
    exp_amp = np.asarray(exp_amp, float)
    step = _fit_step(recipe, fit_every)
    correction = str((stderr_correction if stderr_correction is not None
                      else getattr(recipe, "stderr_correction", "")) or "").strip().lower()
    if correction not in noisecorr.STDERR_SOURCES:
        raise ValueError(f"stderr_correction {correction!r}: use one of "
                         + ", ".join(repr(s) for s in noisecorr.STDERR_SOURCES))
    sel, hi, lo = fit_points(recipe, exp_ppm, window_ppm, step)
    xw, yw = exp_ppm[sel], exp_amp[sel]
    # chi2 at or below this is the rounding level (see RESIDUAL_FLOOR)
    _floor = float(RESIDUAL_FLOOR ** 2 * np.dot(yw, yw))

    # a full-grid context is always needed for the RETURNED model curve (so the
    # displayed fit still spans the whole experiment, not just the fit window
    # -- unchanged from before). Models that tolerate it (engine.
    # grid_restrictable -- pointwise formulas, or ones that simulate on their
    # OWN independent grid like the Czjzek kernel family) also get a SEPARATE
    # context restricted to the window + a generous margin, used ONLY during
    # optimisation -- so every one of the thousands of Jacobian-probe
    # evaluations simulates a fraction of the points instead of the whole
    # spectrum. Models excluded from the allowlist (quad_ct/quad_first/
    # quad_csa/csa_*) keep simulating on the full grid exactly as before.
    ctx_full = make_context(recipe, exp_ppm=exp_ppm)
    if grid_restrictable(recipe):
        margin = site_width_margin(recipe.sites)
        sel_pad = (exp_ppm >= lo - margin) & (exp_ppm <= hi + margin)
        # same simulation windows (kernel, single-site grid) as ctx_full: the
        # solver must minimise the curve the fit returns (finding 06#2)
        ctx = dataclasses.replace(
            make_context(recipe, exp_ppm=exp_ppm[sel_pad]),
            window_ppm=(float(np.min(exp_ppm)), float(np.max(exp_ppm))))
    else:
        ctx = ctx_full

    params = _make_params(recipe)
    # the amplitudes' lmfit names: their at-bound test is relative to the
    # largest amplitude (paramstatus.INTENSITY_PARAMS, findings 08#8 / 09#6)
    amp_names = {_lmfit_name(i, s, a) for i, s in enumerate(recipe.sites)
                 for a in INTENSITY_PARAMS if a in s.params}

    #: the amplitudes the optimizer starts from (after the pre-scale below)
    _amp_start: list[float] = []

    def _amp_scale(ps) -> float | None:
        vals = [abs(float(ps[n].value)) for n in amp_names
                if n in ps and np.isfinite(ps[n].value)]
        vals += _amp_start
        return max(vals) if vals else None

    # A site whose center lies outside the fit window is unconstrained by the
    # data (its parameters would wander and make the covariance singular), so
    # freeze it. Expression-linked parameters follow their master and stay.
    frozen: list[str] = []
    for i, site in enumerate(recipe.sites):
        center = site.params.get("isotropic_chemical_shift_ppm")
        if center is None:
            continue          # spans the window (e.g. a background spectrum)
        pos = center.value
        if not (lo <= pos <= hi):
            for pname, p in site.params.items():
                if not p.expr:
                    params[_lmfit_name(i, site, pname)].vary = False
            if not site.params["amplitude"].expr:
                params[_lmfit_name(i, site, "amplitude")].value = 0.0
            frozen.append(site.label or f"site-{i}")

    # analytic global amplitude pre-scale so the optimizer starts on-scale
    y0, _ = _model(recipe, params, ctx)
    y0w = np.interp(xw, ctx.x_ppm, y0)
    denom = float(y0w @ y0w)
    if denom > 0:
        scale = float(yw @ y0w) / denom
        free_amps = [params[_lmfit_name(i, site, "amplitude")] for i, site in enumerate(recipe.sites)
                     if params[_lmfit_name(i, site, "amplitude")].vary]
        # a start that overlaps the data only where they are negative (lines
        # at the window's edges after a baseline step) gives a negative factor:
        # every amplitude with a lower bound of 0 would start clipped to 0, the
        # model would be zero with a zero gradient, and the fit would stop at
        # once, "converged" on nothing (robustness runs of 2026-12-17, 27Al
        # example: factor -0.0098 and -0.0014, all amplitudes 1e-10, RMSD 0.35).
        # Such a factor is not applied: the fit starts from the amplitudes given.
        if scale <= 0 and any(a.value * scale < a.min for a in free_amps):
            scale = 1.0
        for amp in free_amps:
            amp.value *= scale
    # the starting amplitudes (on the data's scale) also set the scale of the
    # amplitudes' at-bound test: when EVERY amplitude collapses to ~0, the
    # largest one left is ~0 too and nothing would be "at a bound" (robustness
    # runs of 2026-12-17, 27Al example from far starts: all three amplitudes at
    # 1e-10, RMSD 0.35, reported converged with no parameter at a bound)
    _amp_start.extend(abs(float(params[n].value)) for n in amp_names
                      if n in params and np.isfinite(params[n].value))

    # A Stop / Cancel from the app arrives through the cancel hook the worker
    # registered (engine.kernel_build_feedback) AND through iter_cb. The hook
    # is checked between site renders and between kernel chunks; when it
    # fires inside an evaluation the evaluation is abandoned, the previous
    # residual is handed back and the callback aborts the minimiser -- and
    # the LAST COMPLETE parameter set is restored afterwards, so "Stop
    # (keep)" keeps an evaluated point, never the half-evaluated trial one
    # (whose kernel may not even exist yet).
    _stop = {"hit": False, "last_resid": None, "last_good": None}

    def residual(p):
        try:
            y, _ = _model(recipe, p, ctx, cancellable=True)
        except KernelBuildCancelled:
            _stop["hit"] = True
            prev = _stop["last_resid"]
            return prev if prev is not None else np.zeros_like(yw)
        out = np.interp(xw, ctx.x_ppm, y) - yw
        _stop["last_resid"] = out
        _stop["last_good"] = {n: q.value for n, q in p.items() if q.vary}
        return out

    _fs = {"n": 0}

    def _main_cb(p, it, resid, *a, **k):
        if _stop["hit"]:
            return True                      # abort: the evaluation was cancelled
        # emit the live model curve only every `frame_every` iterations (and the
        # first couple) — computing/redrawing every iteration would slow the fit;
        # the FINAL model is always drawn by the caller when the fit finishes
        _fs["n"] += 1
        if frame_cb is not None and (_fs["n"] <= 2
                                     or _fs["n"] % max(1, frame_every) == 0):
            try:
                # the full-grid context, not the (possibly window-restricted)
                # fit context -- already throttled to every frame_every-th
                # iteration, so the extra width costs nothing noticeable, and
                # the animated curve's span then matches the final result's
                ym, _ = _model(recipe, p, ctx_full)
                frame_cb(np.asarray(ctx_full.x_ppm, float), np.asarray(ym, float),
                         _fs["n"])
            except Exception:
                pass
        return iter_cb(p, it, resid, *a, **k) if iter_cb is not None else None

    _ds = diff_step_for(recipe)
    _step_kws = {} if _ds is None else {"diff_step": _ds}
    _cb = (_main_cb if (frame_cb or iter_cb or cancel_registered())
           else None)

    def _first_pass(start: lmfit.Parameters):
        """least_squares from `start` (copied, never modified); returns the
        result and the free parameters held because the model ignores them."""
        p = start.copy()
        with warnings.catch_warnings():
            res, held = _first_pass_quiet(p)
        if _stop["hit"] and _stop["last_good"]:
            # back to the last point that was fully evaluated (see _stop above)
            for name, val in _stop["last_good"].items():
                res.params[name].value = val
            res.params.update_constraints()
        return res, held

    def _first_pass_quiet(params):
        # lmfit computes a covariance-based stderr for every free parameter
        # INSIDE minimize() itself, unconditionally -- with several
        # correlated/near-degenerate parameters (routine for overlapping
        # quadrupolar sites, and the norm rather than the exception once a
        # χ² profile or Monte-Carlo pass has most parameters FIXED at each
        # point) that covariance is frequently not positive-definite, and
        # lmfit sqrt()s its diagonal regardless, printing a RuntimeWarning
        # per ill-conditioned parameter. Harmless (this fit's own use of
        # that stderr is a NaN either way, and neither the caller nor
        # compute_errorbars ever reads it when it isn't wanted) but at
        # hundreds-to-thousands of fits per error-analysis run, purely
        # noisy -- silence just these two known-benign warnings (the stderr
        # sqrt, and the correlation divide that follows it for the same
        # ill-conditioned covariance), narrowly scoped to this call so an
        # unrelated RuntimeWarning elsewhere still surfaces.
        warnings.filterwarnings("ignore", message="invalid value encountered in sqrt",
                                category=RuntimeWarning)
        warnings.filterwarnings("ignore",
                                message="invalid value encountered in scalar divide",
                                category=RuntimeWarning)
        # A free parameter the model does not respond to stalls the first
        # pass as well as the error estimate: measured on the shipped 11B
        # example (0.16.1), the Monte-Carlo refits, which are this pass alone,
        # left the line positions at their start in 196 of 200 trials while
        # six such widths were free, and reached the full fit's answer in
        # every trial once they were held. Hold them for this pass; at the
        # new point, release them and fit again with any that now matter.
        pre_inert: list[str] = []
        if HOLD_INERT_IN_FIRST_PASS:
            try:
                pre_inert = _inert_parameters(residual, params, _ds)
            except KernelBuildCancelled:
                pre_inert = []
        for n in pre_inert:
            params[n].vary = False
        result = lmfit.minimize(residual, params, method="least_squares",
                                iter_cb=_cb, **_step_kws, **_tol_kws(tol),
                                **_scale_kws())
        if pre_inert and not _stop["hit"]:
            released = result.params.copy()
            for n in pre_inert:
                released[n].vary = True
            try:
                still = _inert_parameters(residual, released, _ds)
            except KernelBuildCancelled:
                still = list(pre_inert)
            woke = [n for n in pre_inert if n not in still]
            if woke and not _stop["hit"]:
                for n in still:
                    released[n].vary = False
                result = lmfit.minimize(residual, released, method="least_squares",
                                        iter_cb=_cb, **_step_kws, **_tol_kws(tol),
                                        **_scale_kws())
            pre_inert = list(still)
        # A pass that stopped on scipy's step test with a slope left (see
        # _predicted_decrease) goes on from where it stopped with that test
        # off: ftol and gtol, both about the residual, end it. Only such a
        # pass: the 27Al example stops on the step test too, at its minimum,
        # and keeps its 23 evaluations. Measured on the 11B example started
        # at s0.eta = 0.1 (0.17): stopped at chi2 7.38e11 with 0.51
        # predicted; with the test off from the start it reaches 6.64e11,
        # the eta ~ 0 minimum the starts 0 and 0.05 reach.
        # ... at most CONTINUATION_JACOBIANS Jacobians' worth of evaluations
        # each time: on a noisy model the pass can creep on for thousands
        # (measured on Auto fit starts of the 27Al example: ~6800 each). A
        # pass cut there ends with an ordinary pass from its last point, so
        # that the result carries a status and a Jacobian again.
        for _cont in range(FIRST_PASS_CONTINUATIONS if follow_stalls else 0):
            if _stop["hit"] or getattr(result, "status", None) not in CONVERGED_STATUSES:
                break
            _sc = _amp_scale(result.params)
            skip = [n for n, q in result.params.items()
                    if q.vary and bound_side(q.value, q.min, q.max,
                                             scale=_sc if n in amp_names else None) is not None]
            pred = _predicted_decrease(result, skip, _floor)
            if pred is None or pred < STALL_PREDICTED_DECREASE:
                break
            n_free = sum(1 for q in result.params.values() if q.vary and not q.expr)
            with warnings.catch_warnings():
                # with the step test off, scipy's trust-region radius can
                # shrink to 0 before ftol is met: its own divide/overflow
                # warnings, harmless (the step is rejected and the pass ends)
                warnings.filterwarnings("ignore", category=RuntimeWarning,
                                        module=r"scipy\.optimize\._lsq")
                more = lmfit.minimize(residual, result.params.copy(),
                                      method="least_squares", iter_cb=_cb,
                                      **_step_kws, **_tol_kws(tol),
                                      **_scale_kws(), xtol=None,
                                      max_nfev=CONTINUATION_JACOBIANS * (n_free + 1))
            if _stop["hit"]:
                break
            if getattr(more, "aborted", False):          # the evaluation cap
                more = lmfit.minimize(residual, more.params.copy(),
                                      method="least_squares", iter_cb=_cb,
                                      **_step_kws, **_tol_kws(tol), **_scale_kws())
                if _stop["hit"] or getattr(more, "aborted", False):
                    break
            if not (more.chisqr < (1.0 - 1e-6) * result.chisqr):
                break
            result = more
        return result, pre_inert

    result, pre_inert = _first_pass(params)

    def _at_bounds(res) -> list[str]:
        names = []
        scale = _amp_scale(res.params)
        for n, p in res.params.items():
            if not p.vary:
                continue
            # paramstatus.bound_side: 1e-3 of max(1, |value|), or of the largest
            # amplitude for an amplitude; the one rule the tables' ‡ marker
            # shares (lmfit's ±inf bounds never match)
            if bound_side(p.value, p.min, p.max,
                          scale=scale if n in amp_names else None) is not None:
                names.append(n)
        return names

    # The covariance pass (Levenberg-Marquardt) is itself an optimisation.
    # When it ends lower than the first pass, the first pass had not
    # converged, and LM's bound transformation (zero gradient at a bound)
    # cannot be trusted to finish the job: a parameter it walks onto a bound
    # stays there. Measured on the shipped 11B example (0.17, 2953b3b): the
    # pass lowered chi2 by 6.2 % and left s0.eta and s0.eta_fwhm on their
    # bounds; least_squares started again from that point went down to
    # RMSD 0.003151 from 0.003502, and the chi2 profiles of the fit were
    # jagged because some profile refits escaped to that lower point and
    # others did not. So start the first pass again from the lowest point,
    # with the user's free parameters free again, and take the errors
    # there; CONVERGENCE_RESTARTS times at most. "Lower" is the round
    # loop's own test below: chi2 down by more than 1 part in 1e6.
    not_converged: str | None = None
    _kicks_done = 0
    # the grey band's kick (STALL_GREY_DECREASE) is counted apart and uses
    # no restart: spent on a point that merely might be a stall, it must not
    # leave a later stall untested. Each `continue` below uses one restart
    # or the grey kick, so the loop always has an iteration left to judge
    # the point it moved to.
    _grey_kicks_done = 0
    _restarts_used = 0
    for _ in range(CONVERGENCE_RESTARTS + STALL_KICKS + 1):
        first_chisqr = getattr(result, "chisqr", None)
        # lmfit ends a pass at its evaluation limit by aborting it (no status)
        first_capped = bool(getattr(result, "aborted", False))
        lowest = None
        checked = False
        at_bounds_internal = _at_bounds(result)
        # a first pass that stopped on the step test with a slope left (see
        # STALL_PREDICTED_DECREASE) goes through the covariance pass below
        # as well: it is the check that finds the lower point, and the
        # restart follows it. Measured on the 11B example started at
        # s0.eta = 0.1 (0.17): least_squares returned errors with nothing on
        # a bound at chi2 7.38e11, the three line positions unmoved from
        # their start (relative change < 1e-7), and nothing said so.
        predicted = None
        if getattr(result, "status", None) in CONVERGED_STATUSES and not _stop["hit"]:
            predicted = _predicted_decrease(result, at_bounds_internal, _floor)
        stalled = predicted is not None and predicted >= STALL_PREDICTED_DECREASE
        grey = (not stalled and predicted is not None
                and predicted >= STALL_GREY_DECREASE)
        # held in the first pass: they were not fitted, whatever the error pass does
        inert_internal: list[str] = list(pre_inert)
        # an interrupted fit gets no error-bar rescue: the retry is a whole
        # second optimisation, and the point it would start from is the one the
        # user just stopped at
        # ... and also when it did, but with a parameter on a bound: that error
        # was taken with the parameter free at a one-sided minimum, which the
        # rounds below never accept from their own pass either. Measured on the
        # shipped 11B example (2619545): least_squares returned errors with
        # s0.eta_fwhm at its bound 1 (+-1.24, correlation 0.9988 with s0.eta)
        # while the at-bound note said it had been held.
        if (compute_errorbars
                and (not result.errorbars or at_bounds_internal
                     or (stalled and follow_stalls))
                and not _stop["hit"]):
            checked = True
            # covariance didn't come out of least_squares; Levenberg-Marquardt from
            # the solution usually recovers it
            amp_names = [_lmfit_name(i, s, "amplitude")
                         for i, s in enumerate(recipe.sites)]
            # MINPACK probes its Jacobian with a relative step of sqrt(epsfcn) --
            # lmfit's default 1e-10 is a 1e-5 step, pure grid noise on a
            # kernel-simulated model (the reason the primary pass uses
            # SIMULATED_DIFF_STEP). Measured on the 27Al example, czjzek_corr
            # with five linked sidebands: the rescue dithered the amplitude by
            # +-35 (1.2e-5 relative) for 22 000 evaluations (maxfev) -- ten
            # minutes after the actual fit had converged in seconds. The same
            # step as the primary pass (epsfcn = diff_step^2) lets it converge.
            # ... and the SAME completion tolerances as the primary pass: MINPACK's
            # own 1e-7 is unreachable on a grid-quantised residual, so it too ran
            # to maxfev (270 s on the same case after the step fix alone).
            _retry_kws = {} if _ds is None else {"epsfcn": _ds ** 2}
            best = result
            held_bounds = list(at_bounds_internal)
            best_held: list[str] = []
            held_inert: list[str] = []
            # One round was the whole rescue until 0.16.1. A round that returns no
            # covariance but a lower residual has moved to a new point, where other
            # parameters may sit on a bound or have stopped mattering: diagnose
            # again from there, COVARIANCE_ROUNDS times at most. Measured on the
            # shipped 11B example: round 1 holds four widths below the resolution
            # of the simulation and walks to a lower residual with an asymmetry
            # parameter on its bound; round 2 holds that too and returns the errors.
            for _round in range(COVARIANCE_ROUNDS):
                retry_params = best.params.copy()
                # parameters pinned at a bound have a one-sided derivative that
                # breaks the covariance -- hold them and report errors conditional
                # on that
                for n in _at_bounds(best):
                    if n not in held_bounds:
                        held_bounds.append(n)
                for n in held_bounds:
                    retry_params[n].vary = False
                # a site whose amplitude collapsed to ~zero leaves its remaining
                # parameters without any influence on the residual: pin the whole
                # site for the covariance pass
                amp_scale = max((abs(retry_params[n].value) for n in amp_names),
                                default=1.0)
                for i, site in enumerate(recipe.sites):
                    if abs(retry_params[amp_names[i]].value) <= 1e-6 * amp_scale:
                        for pname in site.params:
                            retry_params[_lmfit_name(i, site, pname)].vary = False
                # a free parameter the model does not respond to at the solver's
                # own step has a zero Jacobian column: the covariance is singular
                # and NO parameter gets an error. Hold those too, and say which
                # (see _inert_parameters).
                for n in held_inert:
                    retry_params[n].vary = False
                new_inert = _inert_parameters(residual, retry_params, _ds)
                if _stop["hit"]:
                    break
                for n in new_inert:
                    retry_params[n].vary = False
                    held_inert.append(n)
                if not any(p.vary for p in retry_params.values()):
                    break
                n_retry = sum(1 for q in retry_params.values() if q.vary and not q.expr)
                # the lowest point the pass evaluates: lmfit ends a pass cut at
                # its evaluation limit on the LAST point it evaluated, which
                # can be a Jacobian probe or a rejected trial step (measured on
                # the hosted Linux runner: chi2 282 at the cut, 12.7 where the
                # pass started; on this machine the last point was lower)
                seen: dict = {"c": None, "v": None}

                def _track(p, it, resid, *a, **k):
                    c = float(np.sum(np.square(resid)))
                    if np.isfinite(c) and (seen["c"] is None or c < seen["c"]):
                        seen["c"], seen["v"] = c, {n: q.value for n, q in p.items()}
                    return iter_cb(p, it, resid, *a, **k) if iter_cb is not None else None

                retry = lmfit.minimize(residual, retry_params, method="leastsq",
                                       iter_cb=_track, **_retry_kws, **_tol_kws(tol),
                                       max_nfev=COVARIANCE_JACOBIANS * (n_retry + 1))
                if _stop["hit"]:
                    break
                # a pass cut at COVARIANCE_JACOBIANS (aborted, the user's Stop
                # is handled above) hands the lowest point it evaluated to the
                # restart below, if it is lower
                if getattr(retry, "aborted", False) and seen["v"] is not None:
                    for n, v in seen["v"].items():
                        if n in retry.params:
                            retry.params[n].value = v
                    retry.chisqr = seen["c"]
                rc = getattr(retry, "chisqr", None)
                if rc is not None and (lowest is None or rc < lowest.chisqr):
                    lowest = retry
                if retry.errorbars:
                    best, best_held = retry, list(held_bounds)
                    # the covariance pass is itself an optimisation and may end
                    # with a parameter on a bound: its error, and its
                    # correlations with the others, were then computed with it
                    # free at a one-sided minimum. Hold it and take the
                    # covariance again from there (next round). Measured on the
                    # shipped 11B example (0.17): the pass walked s0.eta_fwhm to
                    # its bound 1, where it came out +-10.1 with correlations of
                    # 0.96 inflating the errors of its site.
                    if not [n for n in _at_bounds(retry) if n not in held_bounds]:
                        break
                    continue
                # a round after one that returned errors only replaces it with
                # errors of its own
                if best.errorbars:
                    break
                # an aborted pass (a Stop through iter_cb) carries no chisqr
                rc, bc = getattr(retry, "chisqr", None), getattr(best, "chisqr", None)
                if (getattr(retry, "aborted", False) or rc is None or bc is None
                        or not (rc < (1.0 - 1e-6) * bc)):
                    break
                best = retry
            if best.errorbars and not _stop["hit"]:
                result = best
                # held for the pass that gave the errors, and any it left on a
                # bound after the last round
                at_bounds_internal = list(dict.fromkeys(best_held + _at_bounds(best)))
                inert_internal = list(dict.fromkeys(inert_internal + held_inert))
            # otherwise no covariance came out: the first pass stands, as before,
            # and nothing was held for an error estimate that does not exist
        if (lowest is not None and first_chisqr is not None and not _stop["hit"]
                and _restarts_used < CONVERGENCE_RESTARTS
                and lowest.chisqr < (1.0 - 1e-6) * first_chisqr):
            restart_from = params.copy()
            for n, q in lowest.params.items():
                if not restart_from[n].expr:
                    restart_from[n].value = q.value
            restart_from.update_constraints()
            result, pre_inert = _first_pass(restart_from)
            _restarts_used += 1
            continue
        # still stalled with no lower point to restart from: move the end
        # point a little each way and fit again (STALL_KICK); keep the lower
        # end only if it lowers chi2, then go round again (stall test,
        # error pass, restart) from there
        def _kick():
            """The lower of the two kicked first passes, or None (a Stop)."""
            best_kick = None
            for sign in (-1.0, 1.0):
                kicked = params.copy()
                for n, q in result.params.items():
                    if n not in kicked or kicked[n].expr:
                        continue
                    v = q.value
                    if kicked[n].vary and bound_side(
                            v, q.min, q.max,
                            scale=_amp_scale(result.params) if n in amp_names else None) is None:
                        v = min(max(v + sign * STALL_KICK * max(abs(v), 1e-3), q.min), q.max)
                    kicked[n].value = v
                kicked.update_constraints()
                cand = _first_pass(kicked)
                if _stop["hit"]:
                    return None
                if best_kick is None or cand[0].chisqr < best_kick[0].chisqr:
                    best_kick = cand
            return best_kick

        def _refuted(best_kick) -> bool:
            """A stall whose predicted decrease the kicked fits do not come
            near (less than STALL_REFUTED of it): the Gauss-Newton step was
            wrong about this point, as on a grid-quantised valley floor."""
            end_c = getattr(result, "chisqr", None)
            if best_kick is None or not end_c or not predicted:
                return False
            realised = 1.0 - best_kick[0].chisqr / end_c
            return realised < STALL_REFUTED * predicted

        refuted = False
        can_kick = follow_stalls and not _stop["hit"]
        if (can_kick and stalled and _kicks_done < STALL_KICKS
                and _restarts_used < CONVERGENCE_RESTARTS):
            _kicks_done += 1
            best_kick = _kick()
            refuted = _refuted(best_kick)
            if (not refuted and best_kick is not None and not _stop["hit"]
                    and best_kick[0].chisqr < (1.0 - 1e-6) * result.chisqr):
                result, pre_inert = best_kick
                _restarts_used += 1
                continue
        elif can_kick and grey and _grey_kicks_done < STALL_KICKS:
            _grey_kicks_done += 1
            best_kick = _kick()
            if (best_kick is not None and not _stop["hit"]
                    and best_kick[0].chisqr < (1.0 - STALL_GREY_GAIN) * result.chisqr):
                result, pre_inert = best_kick
                continue
        elif can_kick and stalled and STALL_KICKS > 0:
            # a stall left with no kick or restart to spend: kick it once as
            # a check only, so the verdict below is not the prediction alone
            # (STALL_KICKS = 0 turns kicks off altogether)
            refuted = _refuted(_kick())
        # leaving: did the fit end at a minimum, as far as it can tell?
        if not _stop["hit"]:
            end_chisqr = getattr(result, "chisqr", None)
            if (lowest is not None and end_chisqr is not None
                    and lowest.chisqr < (1.0 - 1e-6) * end_chisqr):
                not_converged = (
                    f"the error pass found a chi2 {1 - lowest.chisqr / end_chisqr:.1%} "
                    f"lower after {CONVERGENCE_RESTARTS} restarts of the fit; "
                    "fit again from here")
            elif stalled and not refuted:
                # also after the error pass and the kick found nothing lower:
                # a slope is still predicted, so do not call it a minimum
                not_converged = (
                    f"the solver stopped on its step size with a chi2 decrease of "
                    f"about {predicted:.0%} still predicted; fit again from here")
            elif first_capped and not checked:
                not_converged = ("the solver reached its limit on the number of "
                                 "evaluations; fit again from here")
        break
    _apply_params(recipe, result.params)

    # user-facing names, e.g. "s0.sigma_Cq_MHz"
    key_to_name = {}
    for i, site in enumerate(recipe.sites):
        for pname in site.params:
            key_to_name[_lmfit_name(i, site, pname)] = f"s{i}.{pname}"
    at_bounds = [key_to_name.get(n, n) for n in at_bounds_internal]
    inert = [key_to_name.get(n, n) for n in inert_internal]

    # the returned curve always spans the FULL experimental axis, whether or
    # not the optimisation itself ran on a restricted grid
    y_fit, per_site = _model(recipe, result.params, ctx_full)
    y_fit_w = np.interp(xw, ctx_full.x_ppm, y_fit)
    # noise correlation: the residual's autocorrelation on the fitted points,
    # the processing prediction (interactive fits only: Monte-Carlo trials
    # and profile points pass compute_errorbars=False and read neither), and
    # the error factor when the recipe asks for corrected errors
    has_errors = bool(compute_errorbars and getattr(result, "errorbars", False)
                      and not _stop["hit"])
    rc, pn, pn_why, stderr_factor, stderr_note = _noise_record(
        recipe, exp_ppm, sel, yw - y_fit_w, xw, step,
        correction if has_errors else "", predict=compute_errorbars)
    if stderr_factor is not None:
        _scale_errors(result, stderr_factor)
        _apply_params(recipe, result.params)
    # (after the last _model / _apply_params call, which rewrite every stderr)
    # lmfit writes stderr 0 on a parameter held for the covariance pass; for
    # one that was held because the model ignores it, "+- 0" would read as
    # "known exactly": it has no error estimate at all
    for i, site in enumerate(recipe.sites):
        for pname in site.params:
            if _lmfit_name(i, site, pname) in inert_internal:
                site.params[pname].stderr = None
    rmsd = float(np.sqrt(np.mean((y_fit_w - yw) ** 2)) / (yw.max() or 1.0))

    recipe.fit_window_ppm = (hi, lo)
    recipe.fit_rmsd = rmsd
    recipe.fit_noise = {
        "fit_every": int(step),
        "residual": rc.to_dict() if rc is not None else None,
        "processing": (pn.to_dict(step) if pn is not None
                       else ({"unavailable": pn_why} if compute_errorbars else None)),
        "stderr_correction": correction,
        "stderr_factor": None if stderr_factor is None else float(stderr_factor),
    }
    recipe.notes = [n for n in recipe.notes
                    if not (n.startswith(STDERR_NOTE_PREFIX)
                            or n.startswith("correlation-corrected errors"))]
    if stderr_note and has_errors:
        recipe.notes.append(stderr_note)
    # the software that produced THIS fit -- every fitting path (workbench
    # worker, batch, sequential, batch report, CLI, autofit) funnels here
    recipe.software = software_stamp()
    if frozen:
        note = f"sites frozen (center outside fit window {hi}..{lo} ppm): " + ", ".join(frozen)
        if note not in recipe.notes:
            recipe.notes.append(note)
    # the at-bound note describes THIS fit: drop the previous fit's (a refit
    # that no longer pins clears it, one that pins differently replaces it)
    recipe.notes = [n for n in recipe.notes if not n.startswith(AT_BOUND_NOTE_PREFIX)]
    if at_bounds:
        note = (AT_BOUND_NOTE_PREFIX + " (check constraints/starting "
                "model; uncertainties are conditional on them): " + ", ".join(at_bounds))
        if note not in recipe.notes:
            recipe.notes.append(note)
    # same rule for the no-effect note: it describes THIS fit only
    recipe.notes = [n for n in recipe.notes if not n.startswith(INERT_NOTE_PREFIX)]
    # a site whose centre ended outside the window has no effect because the
    # data no longer see it, not because of the simulation's resolution
    # (robustness runs of 2026-12-17: from far starts two of the three 27Al
    # sites ended at 500.6 and -1712 ppm and the note gave the resolution)
    gone = {i for i, site in enumerate(recipe.sites)
            if "isotropic_chemical_shift_ppm" in site.params
            and not (lo <= site.params["isotropic_chemical_shift_ppm"].value <= hi)}
    inert_gone = [n for n in inert if n.split(".")[0] in {f"s{i}" for i in gone}]
    inert_res = [n for n in inert if n not in inert_gone]
    if inert_res:
        recipe.notes.append(
            INERT_NOTE_PREFIX + " (below the resolution of the simulation: held "
            "for the error estimate, no uncertainty of their own; the other "
            "uncertainties are conditional on them): " + ", ".join(inert_res))
    if inert_gone:
        recipe.notes.append(
            INERT_NOTE_PREFIX + f" (their site's centre ended outside the fit window "
            f"{hi}..{lo} ppm, where the data no longer constrain it: held for the "
            "error estimate, no uncertainty of their own): " + ", ".join(inert_gone))
    recipe.notes = [n for n in recipe.notes if not n.startswith(NOT_CONVERGED_NOTE_PREFIX)]
    if not_converged:
        recipe.notes.append(NOT_CONVERGED_NOTE_PREFIX + ": " + not_converged)
    # the data on the same points as x_ppm / y_fit: the context axis is the
    # data axis sorted ascending (engine.make_context, the same argsort), so a
    # descending input would otherwise come back mirrored against x_ppm
    y_exp = np.asarray(exp_amp)[np.argsort(np.asarray(exp_ppm, float))]
    return FitResult(recipe=recipe, lmfit_result=result, x_ppm=ctx_full.x_ppm,
                     y_exp=y_exp, y_fit=y_fit, per_site=per_site, rmsd=rmsd,
                     frozen_sites=frozen, at_bounds=at_bounds,
                     inert_params=inert, not_converged=not_converged,
                     residual_correlation=rc, processing_noise=pn,
                     stderr_factor=stderr_factor, fit_every=int(step))
