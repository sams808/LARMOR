"""Quantification: per-site integrals and relative populations.

This is dmfit's results table -- the thing that actually gets published for a
glass: each site's integrated intensity as a percentage of the total, with an
uncertainty.

Error model: for a fixed lineshape, a site's integral is proportional to its
amplitude parameter, so the fractional error on the integral is taken from the
fractional error on the amplitude (first-order approximation; shape-parameter
covariance is neglected and this is stated in the output).
"""
from __future__ import annotations

import json
import weakref

import numpy as np

from larmor import families
from larmor.engine import make_context, simulate_site
from larmor.recipe import Recipe

#: points per narrowest declared line width (FWHM) of the integration axis
INTEGRATION_POINTS_PER_FWHM = 20
#: ceiling on the integration axis (the step grows past it)
INTEGRATION_MAX_POINTS = 1 << 18

#: share (%) of a line's simulated area outside the integration window above
#: which the fit-health strip flags the line (its population is biased low)
TAIL_LIMIT_PCT = 2.0
#: share of every line's area the widened window keeps (0.25 % per side), so
#: the widened window leaves at most 0.5 % outside and the chip clears
TAIL_COVERAGE = 0.995
#: the two data-backed background models engine.simulate_site special-cases;
#: a background has no tail notion
_NO_TAIL_MODELS = frozenset({"spectrum", "function"})


def _cumulative_area(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(x ascending, cumulative trapezoid of |y| from the low end)."""
    order = np.argsort(x)
    xs = np.asarray(x, float)[order]
    a = np.abs(np.asarray(y, float))[order]
    if a.size < 2:
        return xs, np.zeros_like(xs)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(xs))])
    return xs, cum


def _tail_outside_pct(y: np.ndarray, x: np.ndarray, lo: float, hi: float):
    """Share (%) of |y|'s area outside [lo, hi], with the window edges
    interpolated on the cumulative area (exact to the grid, not to the
    nearest grid point); None when the line has no area."""
    xs, cum = _cumulative_area(y, x)
    full = float(cum[-1]) if cum.size else 0.0
    if full <= 0:
        return None
    inside = (float(np.interp(min(hi, xs[-1]), xs, cum))
              - float(np.interp(max(lo, xs[0]), xs, cum)))
    return float(np.clip(100.0 * (1.0 - inside / full), 0.0, 100.0))


def integration_axis(recipe: Recipe, window_ppm=None) -> np.ndarray:
    """The axis lines are simulated on to be integrated: it covers the
    recipe's default axis, the window and every line's position +- the
    engine's width margin, at a step of at most the narrowest declared width
    over INTEGRATION_POINTS_PER_FWHM (and no coarser than the default axis).

    Until 0.17 the lines were integrated on the default axis alone (-300 ..
    300 ppm on 2048 points, or the 0.56 ppm Czjzek kernel axis), whatever the
    data: a 0.2 ppm line was mis-integrated by tens of percent and a line
    beyond 300 ppm counted 0 % (paper/measurements/audit20, findings 06#1,
    07#0, 14#1, 15#0)."""
    from larmor.engine import _WIDTH_PARAM_NAMES, site_width_margin

    base = np.asarray(make_context(recipe).x_ppm, float)
    lo, hi = float(base.min()), float(base.max())
    if window_ppm:
        lo, hi = min(lo, min(window_ppm)), max(hi, max(window_ppm))
    margin = site_width_margin(recipe.sites)
    widths = []
    for site in recipe.sites:
        p = site.params.get("isotropic_chemical_shift_ppm")
        if p is not None:
            lo, hi = min(lo, p.value - margin), max(hi, p.value + margin)
        for wn in _WIDTH_PARAM_NAMES:
            if wn in site.params and abs(float(site.params[wn].value)) > 0:
                widths.append(abs(float(site.params[wn].value)))
    step = float(np.median(np.abs(np.diff(base)))) if base.size > 1 else 1.0
    if widths:
        step = min(step, min(widths) / INTEGRATION_POINTS_PER_FWHM)
    n = int(np.ceil((hi - lo) / max(step, 1e-9))) + 1
    n = int(min(max(n, 2), INTEGRATION_MAX_POINTS))
    return np.linspace(lo, hi, n)


def _integrate(recipe: Recipe, window_ppm):
    """Simulate every site and integrate it over the window: ``(ctx, hi, lo,
    [y per site], integrals)`` -- the one loop quantify() and
    site_integrals() share, so the Report and the Monte-Carlo worker
    integrate identically."""
    window = window_ppm or recipe.fit_window_ppm or None
    ctx = make_context(recipe, exp_ppm=integration_axis(recipe, window))
    if not window:
        base = make_context(recipe).x_ppm
        window = (float(np.max(base)), float(np.min(base)))
    hi, lo = max(window), min(window)
    sel = (ctx.x_ppm >= lo) & (ctx.x_ppm <= hi)
    ys = [simulate_site(site, ctx) for site in recipe.sites]
    integrals = np.asarray([float(np.trapezoid(y[sel], ctx.x_ppm[sel]))
                            for y in ys], float)
    return ctx, hi, lo, ys, integrals


def site_integrals(recipe: Recipe, window_ppm: tuple[float, float] | None = None
                   ) -> tuple[np.ndarray, tuple[float, float]]:
    """Per-site window integrals (signed, same trapezoid as quantify()) and
    the ``(hi, lo)`` window actually integrated -- what a Monte-Carlo trial
    records so family sums can be re-integrated per trial (larmor.families).
    """
    _ctx, hi, lo, _ys, integrals = _integrate(recipe, window_ppm)
    return integrals, (hi, lo)


#: relative step of the central differences of integral_uvars, in units of
#: each parameter's standard error (1e-3 sigma: far inside the region where
#: the integral is linear in the parameter, far above the float noise of a
#: simulated lineshape)
DERIV_STEP_SIGMA = 1e-3

#: integral_uvars results per fit result (weakly held) and per recipe state:
#: the Report re-quantifies after a family tag edit or on F6 with the same
#: fit and the same values (1.7 s on the shipped 11B example, 0.03 s 27Al)
_IU_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _iu_key(recipe: Recipe, window_ppm) -> str:
    d = recipe.to_dict()
    for site in d.get("sites", []):
        site.pop("label", None)
        site.pop("family", None)
    return json.dumps([d, list(window_ppm) if window_ppm else None],
                      sort_keys=True, default=str)


def integral_uvars(recipe: Recipe, lmfit_result, window_ppm=None) -> dict | None:
    """``{site index: ufloat window integral}`` correlated through the fit's
    FULL covariance: first-order propagation I = I(theta) over every free
    parameter theta of ``lmfit_result`` (positions, widths, Czjzek or C_Q
    widths, amplitudes), with dI/dtheta by central differences of
    site_integrals and C_I = G C G^T. An integral is height x shape, so the
    shape parameters' covariance matters as much as the amplitudes' when
    lines overlap (finding 08#1: overlapped populations were 2.8x too small
    or 4.7x too large with the amplitudes alone, independent).

    None when the fit left no covariance, or when any fitted value differs
    from the recipe's (edited since the fit: a stale covariance is not
    quoted; the callers fall back to the flagged independent basis)."""
    try:
        key = _iu_key(recipe, window_ppm)
        hit = _IU_CACHE.get(lmfit_result, {}).get(key, _MISS)
    except TypeError:                     # not weak-referenceable / hashable
        key, hit = None, _MISS
    if hit is not _MISS:
        return hit
    out = _integral_uvars(recipe, lmfit_result, window_ppm)
    if key is not None:
        _IU_CACHE.setdefault(lmfit_result, {})[key] = out
    return out


_MISS = object()


def _integral_uvars(recipe: Recipe, lmfit_result, window_ppm) -> dict | None:
    from uncertainties import correlated_values

    from larmor import fit as fitmod

    cov = getattr(lmfit_result, "covar", None)
    names = list(getattr(lmfit_result, "var_names", None) or [])
    params = getattr(lmfit_result, "params", None)
    if cov is None or not names or params is None:
        return None
    cov = np.asarray(cov, float)
    if cov.shape != (len(names), len(names)) or not np.all(np.isfinite(cov)):
        return None
    where = {fitmod._lmfit_name(i, s, pn): (i, pn)
             for i, s in enumerate(recipe.sites) for pn in s.params}
    for n, p in params.items():                 # stale covariance check
        if n not in where:
            return None
        i, pn = where[n]
        ref = float(recipe.sites[i].params[pn].value)
        if abs(float(p.value) - ref) > 1e-9 * max(1.0, abs(ref)):
            return None
    work = Recipe.from_dict(recipe.to_dict())
    # ONE axis, the best fit's, for every perturbed point: integration_axis
    # follows the positions and widths, and a +-h pair integrated on two
    # different grids differentiates the grid, not the line
    ctx, hi, lo, _ys, I0 = _integrate(work, window_ppm)
    sel = (ctx.x_ppm >= lo) & (ctx.x_ppm <= hi)
    xs = ctx.x_ppm[sel]
    names_of = [[fitmod._lmfit_name(i, s, pn) for pn in s.params]
                for i, s in enumerate(work.sites)]

    def _ints(ps) -> np.ndarray:
        # only the sites whose values moved are simulated again (a parameter
        # moves its own site, and those linked to it through an expression)
        out = np.array(I0, float)
        for i, site in enumerate(work.sites):
            if any(float(ps[m].value) != float(params[m].value) for m in names_of[i]):
                for pn, m in zip(site.params, names_of[i]):
                    site.params[pn].value = float(ps[m].value)
                out[i] = float(np.trapezoid(simulate_site(site, ctx)[sel], xs))
                for pn, m in zip(site.params, names_of[i]):
                    site.params[pn].value = float(params[m].value)
        return out

    G = np.zeros((len(I0), len(names)))
    for k, n in enumerate(names):
        sd = float(np.sqrt(cov[k, k]))
        v0 = float(params[n].value)
        h = DERIV_STEP_SIGMA * sd if sd > 0 else 1e-6 * max(1.0, abs(v0))
        ends = []
        for sign in (1.0, -1.0):
            ps = params.copy()
            ps[n].value = v0 + sign * h        # lmfit clips at a bound
            ps.update_constraints()            # linked parameters follow
            ends.append((float(ps[n].value), _ints(ps)))
        (vp, Ip), (vm, Im) = ends
        if vp != vm:
            G[:, k] = (Ip - Im) / (vp - vm)
    C_I = G @ cov @ G.T
    C_I = 0.5 * (C_I + C_I.T)
    try:
        vals = correlated_values([float(v) for v in I0], C_I)
    except Exception:          # a covariance numerically not positive semi-definite
        return None
    return dict(enumerate(vals))


def _same_window(a, b) -> bool:
    """Two (hi, lo) windows agree to 1e-6 of their span (float view ranges)."""
    if a is None or b is None or len(a) != 2 or len(b) != 2:
        return False
    tol = 1e-6 * max(1.0, abs(float(b[0]) - float(b[1])))
    return (abs(max(a) - max(b)) <= tol) and (abs(min(a) - min(b)) <= tol)


def fraction_err_pct(integrals, errs, i: int) -> float | None:
    """The 1σ error, in percentage points, of site ``i``'s population
    f_i = I_i / Σ I, with the site integrals treated as independent (the
    per-site basis: integral_err comes from each amplitude's own stderr).

    The normalisation is part of the derivative: ∂f_i/∂I_i = (T − I_i)/T²
    and ∂f_i/∂I_j = −I_i/T² for j ≠ i, so the error is
    √( ((T−I_i)/T² σ_i)² + Σ_{j≠i} (I_i/T² σ_j)² ) × 100. A SINGLE line is
    100 % by definition and its error is exactly 0 -- the previous
    σ_i / T shortcut reported 100 ± 18 % for one line, the error of the
    integral dressed up as the error of a share that cannot vary. None when
    site i's own error is unknown (a fixed or unfitted amplitude)."""
    ints = [abs(float(v)) for v in integrals]
    T = sum(ints) or 1.0
    if i >= len(ints) or errs[i] is None:
        return None
    if len(ints) == 1:
        return 0.0
    var = 0.0
    for j, (I_j, s_j) in enumerate(zip(ints, errs)):
        if s_j is None:
            continue                         # an unfitted line: no spread from it
        d = (T - ints[i]) / T ** 2 if j == i else -ints[i] / T ** 2
        var += (d * float(s_j)) ** 2
    return 100.0 * float(np.sqrt(var))


def quantify(recipe: Recipe, window_ppm: tuple[float, float] | None = None,
             *, uvars: dict | None = None, mc=None, lmfit_result=None) -> dict:
    """Integrate every site over the window. Returns a JSON-friendly table.

    Each row also carries ``tail_outside_pct``: the share of the line's
    simulated |area| that lies outside the window, measured on the
    simulation axis (``axis_ppm``) — a lower bound when the line extends
    beyond that axis; None for the background models.

    Sites carrying a ``family`` tag are additionally summed into families
    with the named ratios of the nucleus (``families`` / ``ratios`` /
    ``untagged`` / ``family_basis`` / ``family_note``, see larmor.families).
    ``lmfit_result`` (the MinimizerResult of the fit that produced these
    values) propagates the site rows' integral and population errors AND the
    family sums over the fit's full covariance (integral_uvars); without it,
    or when that covariance is stale, the rows use each amplitude's own
    error with the lines independent. ``uvars`` (``fit.amplitude_uvars``,
    the amplitude covariance only) selects the older covariance basis of
    the family block; ``mc`` (a ``MonteCarloResult`` carrying
    ``site_integrals`` over THIS window) the Monte-Carlo basis; otherwise
    the family block is flagged ``independent``. The per-site rows depend
    only on ``lmfit_result``, not on the family basis. An untagged recipe
    adds empty lists.
    """
    ctx, hi, lo, ys, integrals = _integrate(recipe, window_ppm)

    rows = []
    for i, site in enumerate(recipe.sites):
        y = ys[i]
        integral = float(integrals[i])
        tail = (None if site.model in _NO_TAIL_MODELS
                else _tail_outside_pct(y, ctx.x_ppm, lo, hi))
        amp = site.params["amplitude"]
        # an ill-conditioned covariance (e.g. an amplitude at/near a bound, or
        # degenerate with another free parameter) makes lmfit report stderr as
        # NaN rather than None -- and NaN is truthy, so a plain "if amp.stderr"
        # would let it through as if it were a real error. Require it finite.
        amp_err = amp.stderr if (amp.stderr is not None
                                 and np.isfinite(amp.stderr)) else None
        rel_err = (amp_err / amp.value) if (amp_err and amp.value) else None
        pos = site.params["isotropic_chemical_shift_ppm"]
        pos_err = (pos.stderr if (pos.stderr is not None
                                  and np.isfinite(pos.stderr)) else None)
        rows.append({
            "site": f"s{i}",
            "label": site.label or site.model,
            "model": site.model,
            "position_ppm": pos.value,
            "position_err": pos_err,
            "integral": integral,
            "integral_err": abs(integral) * rel_err if rel_err is not None else None,
            "tail_outside_pct": tail,
        })

    total = sum(abs(r["integral"]) for r in rows) or 1.0
    errs = [r["integral_err"] for r in rows]
    Iu = (integral_uvars(recipe, lmfit_result, window_ppm)
          if lmfit_result is not None else None)
    for i, r in enumerate(rows):
        r["fraction_pct"] = 100.0 * abs(r["integral"]) / total
        r["fraction_err_pct"] = fraction_err_pct(
            [abs(q["integral"]) for q in rows], errs, i)
    if Iu is not None:
        # the fit's full covariance: integral errors with the shape
        # parameters, population errors with every correlation (08#1)
        # |I| as sign x I (abs() of a ufloat is deprecated in uncertainties)
        Au = [(1.0 if rows[j]["integral"] >= 0 else -1.0) * Iu[j]
              for j in range(len(rows))]
        Tu = sum(Au)
        for i, r in enumerate(rows):
            sd = float(Iu[i].std_dev)
            if sd == 0.0 and r["integral_err"] is None:
                continue                # nothing free moves this line
            r["integral_err"] = sd
            r["fraction_err_pct"] = (0.0 if len(rows) == 1 else
                                     float((100.0 * Au[i] / Tu).std_dev))

    # ---- family sums and named ratios (only when a line is tagged)
    samples = None
    fam_note_extra = ""
    if mc is not None:
        mc_ints = getattr(mc, "site_integrals", None)
        mc_win = getattr(mc, "window_ppm", None)
        if mc_ints is not None and _same_window(mc_win, (hi, lo)):
            samples = mc_ints
        elif mc_ints is not None and mc_win is not None:
            fam_note_extra = (f"Monte-Carlo integrals not used: they cover "
                              f"{max(mc_win):g}..{min(mc_win):g} ppm, the "
                              f"table {hi:g}..{lo:g} ppm")
    if Iu is not None:
        # integrals as their own "amplitudes": k_i = |I_i| / I_i = sign
        fam = families.summarize(
            integrals, list(integrals),
            [getattr(s, "family", "") for s in recipe.sites], recipe.nucleus,
            sigma=[r["integral_err"] for r in rows], uvars=Iu, samples=samples,
            uvars_kind="integral")
    else:
        fam = families.summarize(
            integrals, [s.params["amplitude"].value for s in recipe.sites],
            [getattr(s, "family", "") for s in recipe.sites], recipe.nucleus,
            sigma=[r["integral_err"] for r in rows], uvars=uvars, samples=samples)
    fam_note = fam["note"]
    if fam_note_extra and fam["families"]:
        fam_note = fam_note_extra + ("; " + fam_note if fam_note else "")

    return {
        "window_ppm": [hi, lo],
        "axis_ppm": [float(ctx.x_ppm.max()), float(ctx.x_ppm.min())],
        "rows": rows,
        "note": ("fraction errors are first-order over the fit's full "
                 "covariance (amplitudes and lineshape parameters)"
                 if Iu is not None else
                 "fraction errors are first-order with the lines independent "
                 "(each amplitude's own error; no covariance)")
                + "; tail_outside_pct is a lower bound measured on the "
                  "simulation axis",
        "families": fam["families"],
        "ratios": fam["ratios"],
        "untagged": fam["untagged"],
        "family_basis": fam["basis"],
        # what the covariance basis covered: the fit's full covariance
        # (integral_uvars) or the amplitudes' alone (uvars)
        "covariance_scope": ("full" if Iu is not None else "amplitudes")
                            if fam["basis"] == "covariance" else None,
        "family_note": fam_note,
    }


def window_containing_tails(recipe: Recipe, coverage: float = TAIL_COVERAGE,
                            exp_ppm=None) -> tuple[float, float, dict]:
    """The narrowest (hi, lo) ppm window holding ``coverage`` of every
    non-background line's |area| (the two tails split the remainder equally),
    from the cumulative area of each line on the simulation axis. With
    ``exp_ppm`` the window is clipped to the acquired axis and the third
    element names, per line, the share (%) clipped away ({label: pct}).
    """
    ctx = make_context(recipe, exp_ppm=integration_axis(
        recipe, (float(np.max(exp_ppm)), float(np.min(exp_ppm)))
        if exp_ppm is not None and len(exp_ppm) else None))
    x = None
    q_lo, q_hi = (1.0 - coverage) / 2.0, 1.0 - (1.0 - coverage) / 2.0
    highs, lows, cums = [], [], []
    for site in recipe.sites:
        if site.model in _NO_TAIL_MODELS:
            continue
        x, cum = _cumulative_area(simulate_site(site, ctx), ctx.x_ppm)
        if cum.size < 2 or cum[-1] <= 0:
            continue
        cum = cum / cum[-1]
        lows.append(float(np.interp(q_lo, cum, x)))
        highs.append(float(np.interp(q_hi, cum, x)))
        cums.append((site.label or site.model, cum))
    if not highs:
        return float(ctx.x_ppm.max()), float(ctx.x_ppm.min()), {}
    hi, lo = max(highs), min(lows)
    clipped: dict = {}
    if exp_ppm is not None and len(exp_ppm):
        e = np.asarray(exp_ppm, float)
        ehi, elo = float(e.max()), float(e.min())
        if hi > ehi or lo < elo:
            hi, lo = min(hi, ehi), max(lo, elo)
            for label, cum in cums:
                inside = (float(np.interp(hi, x, cum))
                          - float(np.interp(lo, x, cum)))
                pct = 100.0 * max(0.0, 1.0 - inside)
                if pct > 0.01:
                    clipped[label] = pct
    return hi, lo, clipped
