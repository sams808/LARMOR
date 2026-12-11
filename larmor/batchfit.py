"""Batch fit: one shared model fitted to many 1D spectra at once.

The everyday case is a whole sample series measured the same way: you want ONE
set of lineshape/position parameters that describes every spectrum, with only
the **amplitudes** free per spectrum (relative populations change, the sites do
not). The loaded recipe's shape is treated as the answer and held fixed at that
value for every spectrum, which is what makes this robust — not a joint
optimisation: nothing here is ever tied *across* spectra (every varying
parameter is fit fully independently per spectrum), so each spectrum is fit on
its own via ``larmor.fit.fit`` rather than as one combined multi-spectrum
problem — same result, far less work (no re-simulating every other spectrum to
test a change that can only affect one, and no O(spectra x parameters)
bookkeeping on every evaluation).

An optional second stage **releases** chosen parameters: they come off the
shared tie and are allowed to drift by a small ±fraction around the shared value,
independently per spectrum (a "relaxation" — e.g. let δ_iso wander ±5 % while
widths stay locked).

Also home to the long-table CSV writers (``write_shared_csv`` /
``write_error_csv`` over ``SHARED_HEADER`` / ``ERROR_HEADER``) used by the
batch dialog, the CLI and :mod:`larmor.io.bundle`.

1D only. Qt-free and testable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from larmor import fit as fitmod
from larmor import paramstatus
from larmor.families import GROUP_PARAMS
from larmor.recipe import Recipe


def is_zeroed_out(amp) -> bool:
    """True for a site's amplitude explicitly locked at exactly zero — the
    "Exclude component" signature the batch-fit dialog writes onto a
    spectrum's starting recipe before fitting (site doesn't belong in THIS
    spectrum's model at all, e.g. a Bi-contact line for a Bi-free glass).
    Distinguished from a site that simply happens to fit to ~0 amplitude
    (which stays ``vary=True``, min=0 as usual) by requiring the box itself
    is the point value: ``vary=False`` AND ``value == min == max == 0``."""
    return bool(amp is not None and not amp.vary and amp.value == 0.0
                and amp.min == 0.0 and amp.max == 0.0)


def free_amplitudes(recipes: list[Recipe]) -> None:
    """Make every site's amplitude free and allow it to reach zero, in place.

    A batch fit refines amplitudes per spectrum, so a recipe that *locked* an
    amplitude (``vary=False``) or bounded it above zero (``min>0``) must be
    overridden — otherwise a component can neither adapt per spectrum nor vanish
    where it is absent. Linked amplitudes (``expr``) are left alone (they follow
    their master). A site explicitly excluded for this spectrum (see
    ``is_zeroed_out``) is left locked at exactly zero instead — it isn't
    "an amplitude that fit near zero", it's "not part of this spectrum"."""
    for r in recipes:
        for s in r.sites:
            amp = s.params.get("amplitude")
            if amp is None or getattr(amp, "expr", None):
                continue
            if is_zeroed_out(amp):
                continue
            amp.vary = True
            if amp.min is None or amp.min > 0:
                amp.min = 0.0


def all_but_amplitude(recipes: list[Recipe]) -> tuple[str, ...]:
    """Every parameter name present in the model except amplitude (the default
    shared set: identical shapes/positions, free amplitudes)."""
    names: set[str] = set()
    for r in recipes:
        for s in r.sites:
            names.update(s.params.keys())
    names.discard("amplitude")
    return tuple(sorted(names))


@dataclass
class BatchFitResult:
    recipes: list[Recipe]                 # per-spectrum fitted recipes (final)
    labels: list[str]
    rmsd: list[float]
    per_dataset: list[dict]               # {"x", "y_fit"} per spectrum
    shared: tuple[str, ...]               # parameters still shared at the end
    released: tuple[str, ...]             # parameters loosened per spectrum
    release_frac: float = 0.0
    lmfit_result: object = None
    warnings: list[str] = field(default_factory=list)
    # error analysis (filled by batch_error_analysis; covariance is the default
    # from the fit itself). error_detail maps a method name -> per-spectrum
    # {(site, param): ParamError}.
    error_method: str = "covariance"
    error_detail: dict = field(default_factory=dict)

    @property
    def summary(self) -> str:
        rel = (f" · released {', '.join(self.released)} (±{self.release_frac:.0%})"
               if self.released else "")
        return (f"batch fit: {len(self.recipes)} spectra, "
                f"{len(self.shared)} shared parameters{rel} · "
                f"mean RMSD {np.mean(self.rmsd):.4f}")


def _relax_bounds(value: float, frac: float, cur_min, cur_max):
    """A small ±frac window around `value`, clipped to any physical bounds."""
    d = abs(value) * frac
    if d < 1e-12:
        d = frac                       # value ≈ 0 → treat frac as an absolute floor
    lo, hi = value - d, value + d
    if cur_min is not None:
        lo = max(lo, cur_min)
    if cur_max is not None:
        hi = min(hi, cur_max)
    return lo, hi


def _unfit_result(rec: Recipe, ppm: np.ndarray, amp: np.ndarray, window):
    """rmsd + model curve for a recipe AS GIVEN, no optimisation -- used for
    spectra a Stop request reaches before their turn to be fit."""
    from larmor import engine

    x_ppm, total, _ = engine.simulate(rec, exp_ppm=ppm)
    if window:
        hi, lo = max(window), min(window)
        sel = (ppm >= lo) & (ppm <= hi)
    else:
        sel = np.ones(ppm.shape, dtype=bool)
    yw = amp[sel]
    mw = np.interp(ppm[sel], x_ppm, total)
    rmsd = float(np.sqrt(np.mean((mw - yw) ** 2)) / (yw.max() or 1.0))
    return rmsd, x_ppm, total


def batch_fit(entries: list[tuple], *, share: tuple[str, ...] | None = None,
              release: tuple[str, ...] = (), release_frac: float = 0.1,
              iter_cb=None, tol=None, should_stop=None) -> BatchFitResult:
    """Apply one recipe to several 1D spectra, fitting **only the amplitudes**
    (per spectrum), unless parameters are explicitly released.

    ``entries`` is a list of ``(recipe, ppm, amp, window)`` — every recipe carries
    the same model. The loaded recipe is treated as the answer for lineshape: every
    parameter is **held fixed at its recipe value except the amplitude**, which is
    always free per spectrum (and may reach zero). Parameters named in ``release``
    are additionally freed and fit **per spectrum**, allowed to drift by
    ±``release_frac`` around their recipe value. (``share`` is accepted for
    backward compatibility and ignored.)

    Each spectrum is fit **independently** (a plain ``larmor.fit.fit`` call per
    spectrum), not as one combined joint optimisation: with ``share=()`` nothing
    is ever tied across spectra (this was already true before this became
    literal — every parameter that varies here is either fully independent per
    spectrum, or fixed), so a single N-spectrum x M-parameter joint problem was
    solving something that decomposes exactly into N independent, much smaller
    problems, at a real cost — every joint-Jacobian evaluation re-simulated
    every OTHER spectrum too, and re-did O(N x M) parameter bookkeeping, to
    test a change that could only affect one spectrum's own residual.
    ``should_stop()``, if given, is checked between spectra; a spectrum the
    loop reaches after it turns true is reported with its CURRENT (unfit)
    values rather than skipped, so every entry always gets a result.
    """
    if len(entries) < 2:
        raise ValueError("batch fit needs at least two spectra")
    recipes = [e[0] for e in entries]
    released = tuple(release)

    # amplitudes: always free per spectrum, allowed to reach zero (a line can be
    # absent in some spectra) — overriding any recipe lock/positive lower bound
    free_amplitudes(recipes)
    # every OTHER parameter is FIXED at the recipe value, except those the user
    # released (which are fit per spectrum within ±release_frac of the recipe value)
    for r in recipes:
        for s in r.sites:
            excluded_site = is_zeroed_out(s.params.get("amplitude"))
            for pn, p in s.params.items():
                if pn == "amplitude" or getattr(p, "expr", None):
                    continue                     # amplitude free; links follow master
                if excluded_site:
                    # a site excluded for THIS spectrum contributes nothing
                    # (amplitude locked at 0) — its position/width/etc. have no
                    # effect on the residual, so releasing them only hands the
                    # optimiser dead-gradient columns: pure waste at best, and
                    # at worst noise that degrades the real fit's convergence.
                    p.vary = False
                    continue
                if pn in released:
                    p.vary = True
                    p.min, p.max = _relax_bounds(float(p.value), release_frac,
                                                 p.min, p.max)
                else:
                    p.vary = False               # held at the recipe value

    labels, rmsds, per_dataset = [], [], []
    stopped = False
    for k, (rec, ppm, amp, window) in enumerate(entries):
        ppm = np.asarray(ppm, float); amp = np.asarray(amp, float)
        if should_stop is not None and should_stop():
            stopped = True
        if stopped:
            rmsd, x_ppm, total = _unfit_result(rec, ppm, amp, window)
        else:
            # compute_errorbars=False: batch fit has its own dedicated Error
            # calculation menu (covariance snapshot / Monte-Carlo / chi-square
            # profile), run as an explicit later step -- the covariance stderr
            # from this pass is never read, so it isn't worth ever doubling
            # any one spectrum's fit just to rescue error bars nothing will use.
            fr = fitmod.fit(rec, ppm, amp, window_ppm=window, tol=tol,
                            iter_cb=iter_cb, compute_errorbars=False)
            rmsd, x_ppm, total = fr.rmsd, fr.x_ppm, fr.y_fit
            if should_stop is not None and should_stop():
                stopped = True     # this spectrum's own fit was itself aborted
        labels.append(rec.sample or f"spectrum {k + 1}")
        rmsds.append(rmsd)
        per_dataset.append({"x": x_ppm, "y_fit": total})

    fixed = tuple(p for p in all_but_amplitude(recipes) if p not in released)
    return BatchFitResult(
        recipes=recipes, labels=labels, rmsd=rmsds,
        per_dataset=per_dataset, shared=fixed, released=released,
        release_frac=release_frac if released else 0.0)


# --------------------------------------------------------------------------
# Per-spectrum error analysis. The covariance stderr comes free with the fit;
# a stronger estimate (Monte-Carlo parametric bootstrap, or a χ² profile — the
# same tools as the single-fit dialogs, in larmor.autofit) can be computed on
# top and exported. Each method's result is stored per spectrum so the user can
# switch which one they export without losing the others.

@dataclass
class ParamError:
    site: int
    param: str
    label: str                            # "s0.amplitude"
    value: float
    stderr: float | None
    ci68: tuple = (None, None)            # (lo, hi) from a χ² profile, else Nones
    pct: float | None = None              # |stderr / value| * 100


def _free_params(rec: Recipe):
    """(site, param) of every free, non-linked parameter of a fitted recipe —
    for a batch these are the amplitudes plus any released shape parameters."""
    return [(i, pn) for i, s in enumerate(rec.sites)
            for pn, p in s.params.items()
            if p.vary and not getattr(p, "expr", None)]


def _family_errors(rec: Recipe, *, uvars=None, mc=None, lmfit_result=None) -> dict:
    """``{(-1, 'family:NAME'): ParamError, (-1, 'ratio:NAME'): ParamError}``
    for one fitted spectrum -- the family populations and defined ratios of
    ``larmor.quantify`` with their PROPAGATED error: the amplitude
    covariance (``uvars`` from fit.amplitude_uvars) or the spread of the
    per-trial sums (``mc``). Empty when neither basis came out (the tables
    then fall back to the flagged independent estimate), so a stored entry
    is always an exact propagated number. Site -1 and a 'kind:name' param
    round-trip through the existing per-spectrum JSON unchanged."""
    from larmor.quantify import quantify

    try:
        q = quantify(rec, uvars=uvars, mc=mc, lmfit_result=lmfit_result)
    except Exception:
        return {}
    if q.get("family_basis") not in ("covariance", "montecarlo"):
        return {}
    out: dict = {}
    for fam in q.get("families") or []:
        name, v, se = fam["family"], fam["fraction_pct"], fam["fraction_err_pct"]
        pct = abs(se / v) * 100.0 if (se is not None and v) else None
        out[(-1, f"family:{name}")] = ParamError(
            -1, f"family:{name}", f"family.{name}", float(v), se, (None, None), pct)
    for rt in q.get("ratios") or []:
        if not rt.get("defined") or rt.get("value") is None:
            continue
        name, v, se = rt["name"], rt["value"], rt["err"]
        pct = abs(se / v) * 100.0 if (se is not None and v) else None
        out[(-1, f"ratio:{name}")] = ParamError(
            -1, f"ratio:{name}", f"ratio.{name}", float(v), se, (None, None), pct)
    return out


def _snapshot_covariance(result: BatchFitResult) -> list[dict]:
    """Capture the least-squares covariance stderr currently on the recipes,
    so it survives a later Monte-Carlo/profile pass overwriting Param.stderr.

    An ill-conditioned covariance (a parameter at/near a bound, or degenerate
    with another free one) makes lmfit report stderr as NaN rather than None —
    and NaN is truthy, so a plain ``if se`` would treat it as a real error.
    Normalize to None so "no error available" is unambiguous downstream."""
    out = []
    for rec in result.recipes:
        d = {}
        for i, pn in _free_params(rec):
            p = rec.sites[i].params[pn]
            se = p.stderr if (p.stderr is not None and np.isfinite(p.stderr)) else None
            pct = abs(se / p.value) * 100.0 if (se and p.value) else None
            d[(i, pn)] = ParamError(i, pn, f"s{i}.{pn}", float(p.value), se,
                                    (None, None), pct)
        out.append(d)
    return out


def batch_error_analysis(result: BatchFitResult, data: list[tuple], *,
                         method: str = "montecarlo", n_trials: int = 200,
                         seed: int = 0, n_points: int = 15, span: float = 3.0,
                         progress=None, should_stop=None,
                         parallel: bool = False,
                         max_workers: int | None = None) -> BatchFitResult:
    """Estimate per-spectrum parameter errors on a finished batch fit.

    ``data`` is ``[(ppm, amp, window), ...]`` aligned with ``result.recipes``.
    ``method``:

    * ``"covariance"`` — the least-squares covariance stderr. batch_fit's
      initial pass uses compute_errorbars=False for speed (see its
      docstring), which means Param.stderr is often None for every parameter
      of any spectrum whose covariance came out ill-conditioned (a very
      plausible outcome for a many-site, several-released-parameter fit) —
      so this REFITS each spectrum once more with compute_errorbars=True,
      starting from its already-converged values (normally fast: a couple of
      confirming iterations, plus the errorbar-rescue retry only where it's
      actually needed), rather than silently reporting nothing.
    * ``"montecarlo"`` — parametric bootstrap: refit ``n_trials`` synthetic
      noisy copies per spectrum (``autofit.monte_carlo_errors``). Captures
      correlations and non-linearity.
    * ``"profile"`` — χ² profile per free parameter: scan it, refit the rest,
      read a real 1σ interval off the χ² curve (``autofit.error_profile``).

    The chosen method's error is written back into each recipe's ``Param.stderr``
    (so saved fits carry it) and stored in ``result.error_detail[method]``.
    ``progress(k, n, j, tot)`` = spectrum k of n, sub-step j of tot.

    ``parallel=True`` runs every trial/scan-point across a process pool
    (larmor.parallel) instead of one at a time -- for "montecarlo" that's
    n_trials refits, for "profile" it's n_points refits, PER free parameter,
    PER spectrum, so this is where the real time in a many-spectrum, many-
    released-parameter batch goes. ONE pool is created up front and reused
    for every spectrum/parameter in this call (not a fresh pool per
    ``autofit`` call), since process-pool startup itself has real cost and
    this can easily make hundreds of those calls. Off by default so existing
    callers (incl. every test) see unchanged behaviour; the batch-fit dialog
    opts in explicitly.
    """
    from larmor import autofit

    method = {"mc": "montecarlo", "monte-carlo": "montecarlo",
              "errors": "profile", "error": "profile",
              "chi2": "profile"}.get(method.lower(), method.lower())

    if method == "covariance":
        n = len(result.recipes)
        fam_rows: list[dict] = []
        for k, rec in enumerate(result.recipes):
            if should_stop is not None and should_stop():
                break
            fam: dict = {}
            if k < len(data):
                ppm, amp, window = data[k]
                try:
                    fr = fitmod.fit(rec, np.asarray(ppm, float), np.asarray(amp, float),
                                    window_ppm=window, compute_errorbars=True)
                    # family sums / ratios over the fit's full covariance (N3)
                    fam = _family_errors(
                        rec, uvars=fitmod.amplitude_uvars(fr.lmfit_result, rec),
                        lmfit_result=fr.lmfit_result)
                except Exception:
                    pass                     # keep whatever stderr it already had
            fam_rows.append(fam)
            if progress:
                progress(k + 1, n, 0, 1)
        result.error_detail["covariance"] = _snapshot_covariance(result)
        for k, fam in enumerate(fam_rows):
            if fam and k < len(result.error_detail["covariance"]):
                result.error_detail["covariance"][k].update(fam)
        result.error_method = "covariance"
        return result

    # preserve the covariance errors before any overwrite, so it stays exportable
    if "covariance" not in result.error_detail:
        result.error_detail["covariance"] = _snapshot_covariance(result)

    pool = None
    if parallel:
        from larmor.parallel import shared_pool
        pool = shared_pool(max_workers)

    try:
        n = len(result.recipes)
        detail: list[dict] = []
        for k, rec in enumerate(result.recipes):
            if should_stop is not None and should_stop():
                break
            ppm, amp, window = data[k]
            rows: dict = {}
            if method == "montecarlo":
                def pcb(j, tot, _k=k):
                    if progress:
                        progress(_k, n, j, tot)
                mc = autofit.monte_carlo_errors(
                    rec, ppm, amp, window_ppm=window, n_trials=n_trials, seed=seed,
                    progress=pcb, should_stop=should_stop,
                    parallel=parallel, max_workers=max_workers, executor=pool)
                for mp in mc.params:
                    rec.sites[mp.site].params[mp.param].stderr = mp.std
                    rows[(mp.site, mp.param)] = ParamError(
                        mp.site, mp.param, mp.label, mp.best, mp.std, (None, None),
                        mp.pct)
                # family sums / ratios from the per-trial integrals (N3)
                rows.update(_family_errors(rec, mc=mc))
            elif method == "profile":
                free = _free_params(rec)
                for j, (i, pn) in enumerate(free):
                    if should_stop is not None and should_stop():
                        break
                    if progress:
                        progress(k, n, j, len(free))
                    try:
                        ep = autofit.error_profile(
                            rec, ppm, amp, window_ppm=window, site=i, param=pn,
                            n_points=n_points, span=span, should_stop=should_stop,
                            parallel=parallel, max_workers=max_workers, executor=pool)
                    except Exception:
                        continue
                    lo, hi = ep.ci68
                    se = (hi - lo) / 2.0 if (lo is not None and hi is not None) else None
                    rec.sites[i].params[pn].stderr = se
                    pct = abs(se / ep.best_value) * 100.0 if se and ep.best_value else None
                    rows[(i, pn)] = ParamError(i, pn, f"s{i}.{pn}", ep.best_value,
                                               se, ep.ci68, pct)
            else:
                raise ValueError(f"unknown error method: {method!r}")
            detail.append(rows)
            if progress:
                progress(k + 1, n, 0, 1)
    finally:
        pass        # the SHARED pool outlives this run (larmor.parallel)

    result.error_detail[method] = detail
    result.error_method = method
    return result


def _status_fields(model: str, pn: str, p, scale: float | None = None) -> dict:
    """The five status columns of a table row, from the SAME Param the value
    comes from: ``vary`` (False on every shared row -- batch_fit holds them),
    the recipe bounds (a released parameter carries its ±frac window) and
    ``at_bound`` = 'min' / 'max' / '' by the fit's own rule (paramstatus)."""
    return {"vary": p.vary, "min": p.min, "max": p.max, "expr": p.expr or "",
            "at_bound": paramstatus.param_status(model, pn, p, scale).side}


_NO_STATUS = {"vary": None, "min": None, "max": None, "expr": "", "at_bound": ""}


def error_table(result: BatchFitResult, method: str | None = None) -> list[dict]:
    """Per-parameter rows for a CSV export carrying the selected error method.

    Shared (held) parameters appear once with no error; the per-spectrum free
    parameters (amplitudes + released) carry value, stderr, %-error, and — for a
    χ² profile — the 1σ interval, using ``method``'s stored errors (falling back
    to the covariance stderr currently on the recipes)."""
    method = (method or result.error_method or "covariance")
    detail = result.error_detail.get(method)
    if detail is None:
        detail = (_snapshot_covariance(result) if method == "covariance"
                  else [{} for _ in result.recipes])

    rows: list[dict] = []
    master = result.recipes[0]
    for i, site in enumerate(master.sites):        # shared / held params, once
        for pn, p in site.params.items():
            if pn in result.shared:
                rows.append({"scope": "shared", "site": f"s{i}",
                             "label": site.label or site.model, "param": pn,
                             "value": p.value, "stderr": None, "sigma_pct": None,
                             "ci68_lo": None, "ci68_hi": None,
                             "error_method": method, "model": site.model,
                             "source_path": "", "index": None,
                             **_status_fields(site.model, pn, p,
                                              paramstatus.amplitude_scale(master))})
    for k, rec in enumerate(result.recipes):       # per-spectrum free params
        d = detail[k] if k < len(detail) else {}
        for i, site in enumerate(rec.sites):
            if is_zeroed_out(site.params.get("amplitude")):
                continue    # "Exclude component" -- not part of this spectrum
            for pn, p in site.params.items():
                if pn == "amplitude" or pn in result.released:
                    pe = d.get((i, pn))
                    stderr = pe.stderr if pe else p.stderr
                    lo, hi = pe.ci68 if (pe and pe.ci68) else (None, None)
                    pct = (pe.pct if pe else
                           (abs(stderr / p.value) * 100.0
                            if stderr and p.value else None))
                    rows.append({"scope": result.labels[k], "site": f"s{i}",
                                 "label": site.label or site.model, "param": pn,
                                 "value": p.value, "stderr": stderr,
                                 "sigma_pct": pct, "ci68_lo": lo, "ci68_hi": hi,
                                 "error_method": method, "model": site.model,
                                 "source_path": rec.source_path or "",
                                 "index": k, **_status_fields(
                                     site.model, pn, p, paramstatus.amplitude_scale(rec))})
        rows.extend(_population_rows(rec, result.labels[k], method,
                                     {i: d.get((i, "amplitude")) for i in range(len(rec.sites))},
                                     index=k, detail=d))
    return rows


def _population_rows(rec: Recipe, scope: str, method: str | None,
                     amp_errors: dict | None = None,
                     index: int | None = None,
                     detail: dict | None = None) -> list[dict]:
    """Integrated population % rows (one per site) for a single fitted
    recipe, via ``larmor.quantify`` -- the same integral-over-the-window
    computation the Report tool (F6) and Batch fit report use. Excluded
    (zero-locked) sites are skipped, same as their other rows. When
    ``amp_errors`` maps site index -> a ParamError from a specific error
    method, the population error reported matches THAT method rather than
    whatever stderr happens to already be on the recipe, so it's consistent
    with the rest of an error_table export. ``index`` is the spectrum's
    position in the batch, carried on every row because labels
    (``rec.sample``) may collide and the on-screen table keys its rows by
    position. Never raises: a model missing a
    param quantify() needs (e.g. an external "spectrum" background site)
    just means no population rows for this spectrum, not a failed export.

    Sites tagged with a ``family`` (N3) add one ``family_pct`` row per
    family (site id ``f<j>``, label = the family) and one ``ratio`` row per
    defined named ratio (``r<j>``, label = the ratio name) in the SAME
    schema; their stderr is the exact propagated value stored by
    batch_error_analysis in ``detail`` (``(-1, 'family:NAME')`` /
    ``(-1, 'ratio:NAME')``) when present, else quantify's own (flagged
    independent) estimate. A family whose every member is excluded in this
    spectrum is omitted, like the excluded sites."""
    from copy import deepcopy
    from larmor.quantify import quantify

    try:
        rec_q = deepcopy(rec) if amp_errors else rec
        if amp_errors:
            for i, site in enumerate(rec_q.sites):
                pe = amp_errors.get(i)
                if pe is not None and getattr(pe, "stderr", None) is not None:
                    amp = site.params.get("amplitude")
                    if amp is not None:
                        amp.stderr = pe.stderr
        q = quantify(rec_q)
    except Exception:
        return []

    rows = []
    for row in q["rows"]:
        i = int(row["site"][1:])
        if i >= len(rec.sites) or is_zeroed_out(rec.sites[i].params.get("amplitude")):
            continue
        site = rec.sites[i]
        entry = {"scope": scope, "site": row["site"],
                "label": site.label or site.model, "param": "population_pct",
                "value": row["fraction_pct"], "stderr": row["fraction_err_pct"],
                "model": site.model, "source_path": rec.source_path or "",
                "index": index, **_NO_STATUS}
        if method is not None:      # error_table's richer schema
            entry.update(sigma_pct=None, ci68_lo=None, ci68_hi=None,
                        error_method=method)
        rows.append(entry)

    detail = detail or {}

    def _group_row(site_id: str, label: str, param: str, value, pe, fallback) -> dict:
        # ``basis``: which propagation the stderr is -- the stored error
        # run's method, else quantify's own (flagged) basis. Not a CSV
        # column (the writers pick their header fields); the wide table's
        # tooltip reads it.
        entry = {"scope": scope, "site": site_id, "label": label, "param": param,
                 "value": value,
                 "stderr": pe.stderr if pe is not None else fallback,
                 "basis": (method if pe is not None else q.get("family_basis", "")),
                 "model": "", "source_path": rec.source_path or "", "index": index,
                 **_NO_STATUS}
        if method is not None:
            entry.update(sigma_pct=None, ci68_lo=None, ci68_hi=None,
                         error_method=method)
        return entry

    for j, fam in enumerate(q.get("families") or []):
        members = [i for i in (fam.get("sites") or []) if i < len(rec.sites)]
        if not members or all(is_zeroed_out(rec.sites[i].params.get("amplitude"))
                              for i in members):
            continue                # every member excluded here: no cell
        rows.append(_group_row(f"f{j}", fam["family"], "family_pct",
                               fam["fraction_pct"],
                               detail.get((-1, f"family:{fam['family']}")),
                               fam.get("fraction_err_pct")))
    for j, rt in enumerate(q.get("ratios") or []):
        if not rt.get("defined") or rt.get("value") is None:
            continue
        rows.append(_group_row(f"r{j}", rt["name"], "ratio", rt["value"],
                               detail.get((-1, f"ratio:{rt['name']}")),
                               rt.get("err")))
    return rows


def shared_table(result: BatchFitResult) -> list[dict]:
    """The fitted values for a report: shared parameters (once, from the master)
    and the per-spectrum amplitudes + any released parameters. Each per-
    spectrum row carries its recipe's source_path (and model) -- the Plotting
    studio's batch-grid figure reads these to find the associated spectrum/fit
    directly from the CSV, without needing "Save individual fits…" too."""
    rows = []
    master = result.recipes[0]
    for i, site in enumerate(master.sites):
        for pn, p in site.params.items():
            if pn in result.shared:
                rows.append({"scope": "shared", "site": f"s{i}",
                             "label": site.label or site.model, "param": pn,
                             "value": p.value, "stderr": p.stderr,
                             "model": site.model, "source_path": "",
                             "index": None, **_status_fields(
                                 site.model, pn, p, paramstatus.amplitude_scale(master))})
    for k, rec in enumerate(result.recipes):
        for i, site in enumerate(rec.sites):
            if is_zeroed_out(site.params.get("amplitude")):
                continue    # "Exclude component" -- not part of this spectrum
            for pn, p in site.params.items():
                if pn == "amplitude" or pn in result.released:
                    rows.append({"scope": result.labels[k], "site": f"s{i}",
                                 "label": site.label or site.model, "param": pn,
                                 "value": p.value, "stderr": p.stderr,
                                 "model": site.model,
                                 "source_path": rec.source_path or "",
                                 "index": k, **_status_fields(
                                     site.model, pn, p, paramstatus.amplitude_scale(rec))})
        rows.extend(_population_rows(rec, result.labels[k], None, index=k))
    return rows


# ---------------------------------------------------------------- CSV writers
# The long-table CSV files the dialog's Save table… / Export CSV…, the CLI's
# batch_table.csv / seq_table.csv and io/bundle all write -- one header list
# and one writer per table, so a column added here reaches every export.
SHARED_HEADER = ["scope", "site", "label", "param", "value", "stderr",
                 "model", "source_path", *paramstatus.CSV_COLUMNS]
ERROR_HEADER = ["scope", "site", "label", "param", "value", "stderr",
                "error_method", "sigma_pct", "ci68_lo", "ci68_hi",
                "model", "source_path", *paramstatus.CSV_COLUMNS]


def write_shared_csv(result: BatchFitResult, path) -> str:
    """``shared_table(result)`` as CSV with SHARED_HEADER (value ``.6g``,
    stderr ``.4g`` or blank). model + source_path let the Plotting studio's
    batch-grid figure find each row's spectrum/fit straight from this CSV,
    even without "Save individual fits…" too; the trailing status columns
    (``paramstatus.csv_fields``) say which values were held (shared rows:
    vary False) and which released value stopped at the edge of its window
    (``at_bound`` min / max). Returns the path written."""
    import csv

    rows = shared_table(result)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(SHARED_HEADER)
        for r in rows:
            w.writerow([r["scope"], r["site"], r["label"], r["param"],
                        f"{r['value']:.6g}",
                        "" if r["stderr"] is None else f"{r['stderr']:.4g}",
                        r.get("model", ""), r.get("source_path", ""),
                        *paramstatus.csv_fields(r)])
    return str(path)


def write_error_csv(result: BatchFitResult, path, method: str | None = None) -> str:
    """``error_table(result, method)`` as CSV with ERROR_HEADER (None / NaN
    cells blank; sigma_pct ``.3g``, the rest ``.6g``). Returns the path
    written."""
    import csv

    def num(v, fmt=".6g"):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return ""
        return format(v, fmt)

    rows = error_table(result, method=method)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(ERROR_HEADER)
        for r in rows:
            w.writerow([r["scope"], r["site"], r["label"], r["param"],
                        num(r["value"]), num(r["stderr"]), r["error_method"],
                        num(r["sigma_pct"], ".3g"),
                        num(r["ci68_lo"]), num(r["ci68_hi"]),
                        r.get("model", ""), r.get("source_path", ""),
                        *paramstatus.csv_fields(r)])
    return str(path)


def pivot_by_spectrum(rows: list[dict], n_spectra: int
                      ) -> tuple[list[tuple[int, str, str]], dict[tuple[int, tuple], dict]]:
    """Pivot the long ``shared_table``/``error_table`` rows into one row per
    spectrum -- the wide view the batch-fit dialog's results table shows, so
    screen and CSV are built from the SAME rows and cannot disagree.

    Returns ``(columns, cells)``. ``columns`` is the ordered list of
    ``(site_index, site_label, param)`` triples, in first-seen order (amplitude,
    released parameters, then population %) and stably grouped by site index,
    so a site excluded from the first spectrum still lands next to its
    siblings. ``cells`` maps ``(spectrum_index, column) -> row``; a spectrum
    whose site is excluded simply has no cell for that column (blank on
    screen, not 0). Shared rows (``index`` None) never become columns -- they
    are identical for every spectrum and stay in the status line / the CSV's
    shared section. Family rows (site ``f<j>``, param ``family_pct``) and
    ratio rows (``r<j>``, ``ratio``) come AFTER every site column, families
    before ratios -- their index is the family/ratio position, not a site.
    Pure Python, Qt-free."""
    columns: list[tuple[int, str, str]] = []
    seen: set[tuple[int, str, str]] = set()
    cells: dict[tuple[int, tuple], dict] = {}
    for row in rows:
        k = row.get("index")
        if not isinstance(k, int) or not 0 <= k < n_spectra:
            continue
        m = re.fullmatch(r"([sfr])(\d+)", str(row.get("site", "")))
        if m is None:
            continue
        site_idx = int(m.group(2))
        col = (site_idx, row["label"], row["param"])
        if col not in seen:
            seen.add(col)
            columns.append(col)
        cells[(k, col)] = row
    # stable: first-seen order within a site; the group columns trail
    rank = {"family_pct": 1, "ratio": 2}
    columns.sort(key=lambda c: (rank.get(c[2], 0) if c[2] in GROUP_PARAMS else 0,
                                c[0]))
    return columns, cells


# --------------------------------------------------------------------------
# Session persistence (project bundles, larmor.project). A finished result is
# stored as plain JSON -- recipes, labels, RMSDs, shared / released, error
# method and detail; the per-spectrum model curves are recomputed on reopen
# (result_curves) and the lmfit result is not kept. Results are re-paired with
# the reloaded spectra by recipe.source_path (align_result), so a spectrum whose
# file moved or vanished drops out with a note instead of shifting every other
# row onto the wrong spectrum.

def _param_error_to_dict(pe: ParamError) -> dict:
    def num(v):
        return None if v is None else float(v)
    lo, hi = pe.ci68 if pe.ci68 else (None, None)
    return {"site": int(pe.site), "param": str(pe.param), "label": str(pe.label),
            "value": num(pe.value), "stderr": num(pe.stderr),
            "ci68": [num(lo), num(hi)], "pct": num(pe.pct)}


def result_to_dict(result: BatchFitResult) -> dict:
    """A JSON-able record of a batch result. ``per_dataset`` (model curves)
    and ``lmfit_result`` are deliberately left out -- see result_curves."""
    detail: dict = {}
    for method, per_spec in (result.error_detail or {}).items():
        detail[str(method)] = [{pe.label: _param_error_to_dict(pe)
                                for pe in (d or {}).values()} for d in per_spec]
    return {"recipes": [r.to_dict() for r in result.recipes],
            "labels": [str(x) for x in result.labels],
            "rmsd": [float(x) for x in result.rmsd],
            "shared": list(result.shared), "released": list(result.released),
            "release_frac": float(result.release_frac or 0.0),
            "warnings": list(result.warnings),
            "error_method": str(result.error_method or "covariance"),
            "error_detail": detail}


def result_from_dict(d: dict) -> BatchFitResult:
    """The inverse of result_to_dict: recipes through Recipe.from_dict (so
    recipe-schema migrations apply), error detail back to ``{(site, param):
    ParamError}`` per spectrum, no curves, no lmfit result."""
    recipes = [Recipe.from_dict(r) for r in d.get("recipes") or []]
    detail: dict = {}
    for method, per_spec in (d.get("error_detail") or {}).items():
        rows = []
        for spec_d in per_spec or []:
            row: dict = {}
            for _label, pd in (spec_d or {}).items():
                site, param = int(pd["site"]), str(pd["param"])
                ci = pd.get("ci68") or (None, None)
                pe = ParamError(site, param,
                                str(pd.get("label") or f"s{site}.{param}"),
                                pd.get("value"), pd.get("stderr"),
                                (ci[0], ci[1]), pd.get("pct"))
                row[(site, param)] = pe
            rows.append(row)
        detail[str(method)] = rows
    return BatchFitResult(
        recipes=recipes, labels=[str(x) for x in d.get("labels") or []],
        rmsd=[float(x) for x in d.get("rmsd") or []], per_dataset=[],
        shared=tuple(d.get("shared") or ()), released=tuple(d.get("released") or ()),
        release_frac=float(d.get("release_frac") or 0.0), lmfit_result=None,
        warnings=list(d.get("warnings") or []),
        error_method=str(d.get("error_method") or "covariance"),
        error_detail=detail)


def align_result(result: BatchFitResult, paths: list[str]
                 ) -> tuple[BatchFitResult, list[str]]:
    """Subset and reorder a result to ``paths`` (the spectra that actually
    loaded), pairing by ``recipe.source_path`` (set per spectrum by the batch
    dialog's _entries). Returns the aligned result and the source paths whose
    results found no spectrum (dropped)."""
    slots: dict[str, list[int]] = {}
    for k, rec in enumerate(result.recipes):
        slots.setdefault(rec.source_path or "", []).append(k)
    keep: list[int] = []
    for p in paths:
        idx = slots.get(str(p))
        if idx:
            keep.append(idx.pop(0))
    kept = set(keep)
    dropped = [rec.source_path or "" for k, rec in enumerate(result.recipes)
               if k not in kept]

    def pick(seq, fill=None):
        return [seq[k] if k < len(seq) else fill for k in keep]

    curves = (pick(result.per_dataset)
              if len(result.per_dataset) == len(result.recipes) else [])
    sub = BatchFitResult(
        recipes=pick(result.recipes), labels=pick(result.labels, ""),
        rmsd=pick(result.rmsd, float("nan")), per_dataset=curves,
        shared=tuple(result.shared), released=tuple(result.released),
        release_frac=result.release_frac, lmfit_result=None,
        warnings=list(result.warnings), error_method=result.error_method,
        error_detail={m: pick(det, {}) for m, det in
                      (result.error_detail or {}).items()})
    return sub, dropped


def result_curves(result: BatchFitResult, ppm_list: list) -> list[dict]:
    """Recompute ``per_dataset`` ({"x", "y_fit"} per spectrum) for a restored
    result on the given ppm axes -- the same engine.simulate call the batch
    dialog makes for its component curves. A spectrum whose model cannot be
    simulated gets empty arrays (drawn as nothing), never a shifted row."""
    from larmor import engine

    out = []
    for rec, ppm in zip(result.recipes, ppm_list):
        try:
            x, total, _ = engine.simulate(rec, exp_ppm=np.asarray(ppm, float))
            out.append({"x": np.asarray(x, float), "y_fit": np.asarray(total, float)})
        except Exception:
            out.append({"x": np.array([]), "y_fit": np.array([])})
    return out
