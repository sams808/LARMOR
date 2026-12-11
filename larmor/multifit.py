"""Multi-dataset fitting: one physical model, several spectra.

The flagship use case is the multi-field 1D fit: the same sites measured at
two or more B0 fields. Quadrupolar widths scale as 1/B0 while chemical-shift
dispersion is constant in ppm, so a simultaneous fit lifts the Cq/delta_iso
degeneracy that a single field cannot resolve. The same machinery accepts any
list of (recipe, data) pairs -- an MQMAS projection alongside a 1D, spectra of
a composition series with shared widths, etc.

Sharing model: dataset 0 is the master. For every parameter name in `share`,
dataset k>0's parameter is expression-linked to dataset 0's (full error
propagation, exactly like intra-recipe links).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import lmfit

from larmor import models as model_registry
from larmor.engine import make_context, simulate_site
from larmor.fit import ConstraintError, _EXPR_REF
from larmor.recipe import Recipe

#: parameter names it makes physical sense to share across fields (all
#: field-independent for one sample at one temperature -- including the
#: exchange rate and populations of a two-site exchange line)
DEFAULT_SHARE = ("isotropic_chemical_shift_ppm", "sigma_Cq_MHz", "Cq_MHz",
                 "eta", "eta_q", "eps", "zeta_ppm", "eta_cs", "shift_fwhm_ppm",
                 "czjzek_d", "shift_slope_ppm_per_MHz", "split_ppm", "pop_a",
                 "k_ex_hz")

#: distribution widths an MQMAS map and a 1D MAS spectrum need not share: the
#: multiple-quantum excitation and conversion favour small C_Q, and the 2D
#: kernel has no such efficiency, so the map sees a narrower or shifted part of
#: each distribution than the 1D. Measured on the shipped pCABS2-4 27Al data
#: (3QMAS 3620 + 1D 3616, three Czjzek sites): shared, these widths put the 1D
#: RMSD at 3.4x its own fit's (0.0211 against 0.0062); per dataset, with equal
#: weights, both datasets end within 1 % of their single fits, and the AlO6
#: sigma_Cq is 0.14 MHz in the map against 1.73 MHz in the 1D
#: (paper/measurements/scripts/cofit_weighting_help.py, 2026-12-08).
MQMAS_UNSHARED = ("sigma_Cq_MHz", "eps", "shift_fwhm_ppm")
#: the default share of a co-fit that mixes 1D spectra and 2D (MQMAS) maps
MQMAS_1D_SHARE = tuple(p for p in DEFAULT_SHARE if p not in MQMAS_UNSHARED)
#: how datasets are weighted against each other (see fit_cofit)
WEIGHTINGS = ("max", "equal")


def default_share(kinds) -> tuple[str, ...]:
    """The default shared parameters for datasets of these kinds ("1d"/"2d"):
    MQMAS_1D_SHARE when 1D and 2D are mixed, DEFAULT_SHARE otherwise."""
    kinds = set(kinds)
    return MQMAS_1D_SHARE if {"1d", "2d"} <= kinds else DEFAULT_SHARE


@dataclass
class MultiFitResult:
    recipes: list[Recipe]
    lmfit_result: lmfit.minimizer.MinimizerResult
    rmsd: list[float]
    per_dataset: list[dict]          # {"x":..., "y_fit":..., "per_site":...}
    share: tuple[str, ...] = ()      # the parameter names that were tied
    weighting: str = "max"           # see fit_cofit
    #: residual points per dataset: a 1D's window points; for a 2D map the kernel points
    #: on the measured map at the final F1 reference (sum of twod.data_weight, a float)
    points: list[float] | None = None
    #: free parameters the model does not respond to, held for the fit and
    #: the error pass (fit._inert_parameters); they carry no error
    held_inert: tuple[str, ...] = ()
    #: residual standard deviation of each dataset at the solution, in the
    #: scaled units the fit minimised (the error bars use one per dataset)
    sigma: list[float] | None = None

    @property
    def report(self) -> str:
        return lmfit.fit_report(self.lmfit_result)


def _key(site, pname):
    return model_registry.get(site.model).key_of(pname)


def _pname(k: int, i: int, site, pname: str) -> str:
    return f"d{k}_s{i}_{_key(site, pname)}"


def fit_multi(entries: list[tuple[Recipe, np.ndarray, np.ndarray]],
              share: tuple[str, ...] = DEFAULT_SHARE,
              windows: list[tuple[float, float] | None] | None = None,
              weighting: str = "max",
              ) -> MultiFitResult:
    """Simultaneously fit several 1D (recipe, ppm, amp) datasets.

    Backward-compatible wrapper around :func:`fit_cofit`.
    """
    conv = [(r, (np.asarray(ppm), np.asarray(amp))) for r, ppm, amp in entries]
    return fit_cofit(conv, share=share, windows=windows, weighting=weighting)


def _prepare_1d(rec: Recipe, ppm, amp, window):
    ctx = make_context(rec, exp_ppm=ppm)
    # no window given: the recipe's own, as fit.fit does. Until 0.17 the CLI
    # and both desktop co-fits passed none, and a 1D was co-fitted over the
    # whole spectrum, baseline and sidebands included (finding 17#1)
    window = window or getattr(rec, "fit_window_ppm", None)
    zones = [z for z in (rec.fit_zones or []) if z and len(z) == 2]
    if zones:
        sel = np.zeros(ppm.shape, bool)
        for zhi, zlo in zones:
            sel |= (ppm >= min(zhi, zlo)) & (ppm <= max(zhi, zlo))
    elif window:
        hi, lo = max(window), min(window)
        sel = (ppm >= lo) & (ppm <= hi)
    else:
        sel = np.ones(ppm.shape, bool)
    exp = amp[sel]
    return {"kind": "1d", "r": rec, "ppm": ppm, "ctx": ctx, "sel": sel,
            "exp": exp, "w": 1.0 / (np.abs(exp).max() or 1.0)}


def _prepare_2d(rec: Recipe, data2d, method: str):
    from scipy.interpolate import RegularGridInterpolator

    from larmor import twod

    d = data2d.normalized()
    kernel = twod._kernel_for(rec, d, method)      # δ1-isotropic F1 kernel
    interp = RegularGridInterpolator((d.f1_ppm, d.f2_ppm), d.z,
                                     bounds_error=False, fill_value=0.0)
    G1, G2 = np.meshgrid(kernel.f1_ppm, kernel.f2_ppm, indexing="ij")

    def sample_exp(b):                             # experiment at (f1_iso + β)
        pts = np.stack([(G1 + b).ravel(), G2.ravel()], axis=-1)
        return interp(pts).reshape(kernel.shape)

    def weight(b):                                 # twod.data_weight: 0 off the data
        return twod.data_weight(d, G1 + b, G2)

    z0 = sample_exp(0.0)
    return {"kind": "2d", "r": rec, "kernel": kernel, "sample_exp": sample_exp,
            "weight": weight, "z_exp": z0, "w": 1.0 / (np.abs(z0).max() or 1.0)}


def fit_cofit(entries: list[tuple], share: tuple[str, ...] | None = None,
              windows: list | None = None, method: str = "3QMAS",
              iter_cb=None, tol=None, compute_errorbars: bool = True,
              weighting: str = "max",
              ) -> MultiFitResult:
    """Co-fit a mix of 1D and 2D (MQMAS) datasets with shared physical model.

    Each entry is ``(recipe, spec)`` where ``spec`` is a ``(ppm, amp)`` pair for
    a 1D dataset or a :class:`larmor.twod.Data2D` for a 2D one. Site j of every
    recipe is the same physical site; parameters in ``share`` are tied to
    dataset 0, so e.g. an MQMAS 2D and a 1D MAS spectrum of the same sample are
    fit together with a common Cq/eta/delta while amplitudes stay independent.

    ``share=None`` takes :func:`default_share` of the datasets' kinds: when 1D
    and 2D are mixed, the distribution widths (MQMAS_UNSHARED) stay per
    dataset. ``weighting``: ``"max"`` divides each dataset's residual by its
    largest |experiment| value, so a dataset weighs in proportion to its number
    of residual points (an MQMAS map's measured points usually outnumber a 1D
    window about 20 to 1); ``"equal"`` also divides by the square root of that
    number, so every dataset contributes its mean square residual and none
    dominates by point count.
    """
    from larmor import twod

    if len(entries) < 2:
        raise ValueError("co-fit needs at least two datasets")
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {weighting!r}")
    if share is None:
        share = default_share("2d" if hasattr(spec, "z") else "1d" for _, spec in entries)
    share = tuple(share)
    recipes = [rec for rec, _ in entries]
    n_sites = len(recipes[0].sites)
    for r in recipes[1:]:
        if len(r.sites) != n_sites:
            raise ValueError("all recipes must have the same number of sites")
        for j in range(n_sites):
            if r.sites[j].model != recipes[0].sites[j].model:
                raise ValueError(
                    f"site {j} model differs between datasets "
                    f"({r.sites[j].model} vs {recipes[0].sites[j].model})")

    prep = []
    for k, (rec, spec) in enumerate(entries):
        win = windows[k] if windows and k < len(windows) else None
        if hasattr(spec, "z"):                       # a Data2D
            prep.append(_prepare_2d(rec, spec, method))
        else:
            ppm, amp = spec
            prep.append(_prepare_1d(rec, np.asarray(ppm, float),
                                    np.asarray(amp, float), win))
    # residual points per dataset: a 1D's window, a 2D's kernel points that fall on the
    # measured map (the sum of twod.data_weight: the kernel's F1 window is padded past the
    # map, and those points carry no residual). The 2D count depends on the F1 reference
    # beta, so for "equal" it is re-evaluated at every beta (scale_2d). Before 0.17 the 2D
    # count was the whole kernel grid, which with the weighting of commit 35f8c14 gave a 2D
    # map about 0.75 of an equal weight (pCABS2-4 3620: 18432 kernel points, 13870 on the
    # map); found by the chi2 bookkeeping of paper/measurements/scripts/m8_cofit.py.
    for e in prep:
        e["equal"] = weighting == "equal"
        if e["equal"] and e["kind"] == "1d":
            e["w"] /= np.sqrt(max(int(e["sel"].sum()), 1))

    def scale_2d(e, b):
        """(data weight, residual scale) of a 2D dataset at F1 reference ``b``."""
        w = e["weight"](b)
        sc = e["w"]
        if e["equal"]:
            sc = sc / np.sqrt(max(float(w.sum()), 1e-12))
        return w, sc

    # ---------------- parameters
    # bounds: the recipe's, else the model's physical ones from the registry,
    # exactly as fit._make_params (until 0.17 a null bound was unbounded here:
    # amplitudes went negative, eta below 0; findings 09#10, 17#11)
    from larmor.paramstatus import effective_bounds

    params = lmfit.Parameters()
    for k, e in enumerate(prep):
        for i, site in enumerate(e["r"].sites):
            for pname, p in site.params.items():
                lo, hi = effective_bounds(site.model, pname, p)
                params.add(_pname(k, i, site, pname), value=p.value, vary=p.vary,
                           min=lo if lo is not None else -np.inf,
                           max=hi if hi is not None else np.inf)
    # each 2D (MQMAS) dataset gets its own isotropic-axis (F1) reference offset β
    # (the kernel is δ1-isotropic; a Bruker F1 axis differs only by β). Coarse
    # search for the β that best overlaps model and experiment at the start.
    for k, e in enumerate(prep):
        if e["kind"] != "2d":
            continue
        vary_ref = getattr(e["r"], "mqmas_f1_ref_vary", True)
        if vary_ref:
            m0, _ = twod.simulate_2d(e["r"], e["kernel"]); m0f = m0.ravel()
            m0n = float(np.sqrt((m0f * m0f).sum())) or 1.0
            best = (-1.0, 0.0)
            for b in np.linspace(-60.0, 60.0, 121):
                ev = e["sample_exp"](b).ravel()
                den = np.sqrt((ev * ev).sum()) * m0n
                corr = float((ev * m0f).sum()) / den if den > 0 else 0.0
                if corr > best[0]:
                    best = (corr, float(b))
            init = best[1]
        else:
            init = float(getattr(e["r"], "mqmas_f1_ref_ppm", 0.0))
        params.add(f"mqmas_f1_ref_{k}", value=init, min=-80.0, max=80.0,
                   vary=vary_ref)
    for k, e in enumerate(prep):
        for i, site in enumerate(e["r"].sites):
            for pname, p in site.params.items():
                if p.expr:
                    trans = _EXPR_REF.sub(
                        lambda m: _pname(k, int(m.group(1)),
                                         e["r"].sites[int(m.group(1))],
                                         m.group(2)), p.expr)
                    params[_pname(k, i, site, pname)].expr = trans
    for k, e in enumerate(prep):
        if k == 0:
            continue
        for i, site in enumerate(e["r"].sites):
            for pname in site.params:
                if pname in share and not site.params[pname].expr:
                    params[_pname(k, i, site, pname)].expr = \
                        _pname(0, i, recipes[0].sites[i], pname)
    try:
        params.update_constraints()
    except Exception as exc:
        raise ConstraintError(f"invalid co-fit constraints: {exc}") from exc

    def apply_params(p):
        for k, e in enumerate(prep):
            for i, site in enumerate(e["r"].sites):
                for pname in site.params:
                    lp = p[_pname(k, i, site, pname)]
                    site.params[pname].value = float(lp.value)
                    site.params[pname].stderr = (float(lp.stderr)
                                                 if lp.stderr is not None else None)
            if e["kind"] == "2d" and f"mqmas_f1_ref_{k}" in p:
                e["r"].mqmas_f1_ref_ppm = float(p[f"mqmas_f1_ref_{k}"].value)

    def resid_vec(e):
        r = e["r"]
        if e["kind"] == "1d":
            total = np.sum([simulate_site(s, e["ctx"]) for s in r.sites], axis=0)
            model = np.interp(e["ppm"][e["sel"]], e["ctx"].x_ppm, total)
            return (model - e["exp"]) * e["w"]
        total, _ = twod.simulate_2d(r, e["kernel"])
        exp = e["sample_exp"](r.mqmas_f1_ref_ppm)    # experiment at (f1_iso + β)
        w, sc = scale_2d(e, r.mqmas_f1_ref_ppm)
        return (np.sqrt(w) * (total - exp)).ravel() * sc

    def residual(p):
        apply_params(p)
        return np.concatenate([resid_vec(e) for e in prep])

    # per-dataset amplitude pre-scale: a 1D (raw counts) and a normalised 2D map
    # start at wildly different magnitudes, so put every dataset's model on the
    # scale of its experiment before optimising (only free, non-tied amplitudes)
    apply_params(params)
    for k, e in enumerate(prep):
        if e["kind"] == "1d":
            model = np.sum([simulate_site(s, e["ctx"]) for s in e["r"].sites],
                           axis=0)
            model = np.interp(e["ppm"][e["sel"]], e["ctx"].x_ppm, model)
            exp = e["exp"]
        else:
            model, _ = twod.simulate_2d(e["r"], e["kernel"])
            b = getattr(e["r"], "mqmas_f1_ref_ppm", 0.0)
            sw = np.sqrt(e["weight"](b)).ravel()
            exp = e["sample_exp"](b).ravel() * sw
            model = model.ravel() * sw
        den = float(model @ model)
        sc = float(exp @ model) / den if den > 0 else 1.0
        if not (0 < sc < 1e12):
            continue
        for i, site in enumerate(e["r"].sites):
            nm = _pname(k, i, site, "amplitude")
            if nm in params and params[nm].vary and not params[nm].expr:
                params[nm].value = float(params[nm].value) * sc

    from larmor.fit import _inert_parameters, _scale_kws, _tol_kws, diff_step_for
    # The same solver settings as the single fit (larmor.fit.fit), for the
    # same reasons: a finite-difference step the kernel grid can resolve for
    # every simulated lineshape, and a trust region scaled by the Jacobian.
    # Without them this fit stopped on a slope: two fields of one 27Al
    # quad_ct site started at C_Q 4.0 MHz / 50.5 ppm (truth 5.2 / 55.0)
    # returned C_Q 4.000 -- never moved -- at RMSD 0.106, and whether the
    # start of tests/test_satrec_multifit.py reached the minimum depended on
    # the processor (0.16.1, first hosted Windows run: 4.05 MHz).
    steps = [diff_step_for(e["r"]) for e in prep]
    _ds = max((s for s in steps if s is not None), default=None)
    _step_kws = {} if _ds is None else {"diff_step": _ds}
    _retry_kws = {} if _ds is None else {"epsfcn": _ds ** 2}
    with warnings.catch_warnings():
        # same known-benign covariance warning as larmor.fit._make_params'
        # own lmfit.minimize call -- see that module's comment for why
        warnings.filterwarnings("ignore", message="invalid value encountered in sqrt",
                                category=RuntimeWarning)
        warnings.filterwarnings("ignore",
                                message="invalid value encountered in scalar divide",
                                category=RuntimeWarning)
        # a free parameter without effect (a width below the kernel step, the
        # position of a site switched off) has a zero Jacobian column: no
        # parameter of any dataset got an error (finding 01#3). Held, as in
        # fit.fit, and released again if it matters at the solution.
        inert = _inert_parameters(residual, params, _ds)
        for n in inert:
            params[n].vary = False
        result = lmfit.minimize(residual, params, method="least_squares",
                                iter_cb=iter_cb, **_step_kws, **_tol_kws(tol),
                                **_scale_kws())
        if inert:
            released = result.params.copy()
            for n in inert:
                released[n].vary = True
            still = _inert_parameters(residual, released, _ds)
            if len(still) < len(inert):
                for n in still:
                    released[n].vary = False
                result = lmfit.minimize(residual, released, method="least_squares",
                                        iter_cb=iter_cb, **_step_kws,
                                        **_tol_kws(tol), **_scale_kws())
            inert = list(still)
        if compute_errorbars and not result.errorbars:
            retry = lmfit.minimize(residual, result.params.copy(),
                                   method="leastsq", iter_cb=iter_cb,
                                   **_retry_kws, **_tol_kws(tol))
            if retry.errorbars:
                result = retry
    sigma = None
    if compute_errorbars:
        sigma = _per_dataset_errors(result, prep, resid_vec, apply_params, _ds)
    apply_params(result.params)

    rmsds, per_dataset, points = [], [], []
    for e in prep:
        r = e["r"]
        norm = np.abs(e["z_exp"] if e["kind"] == "2d" else e["exp"]).max() or 1.0
        if e["kind"] == "2d":   # mean over the points with an experiment value
            w, sc = scale_2d(e, r.mqmas_f1_ref_ppm)
            rv = resid_vec(e) / (sc or 1.0)          # sqrt(weight) * (model - experiment)
            wsum = float(w.sum()) or 1.0
            rmsds.append(float(np.sqrt((rv ** 2).sum() / wsum)) / norm)
            points.append(wsum)
        else:
            rv = resid_vec(e) / (e["w"] or 1.0)      # model - experiment
            rmsds.append(float(np.sqrt(np.mean(rv ** 2)) / norm))
            points.append(int(e["sel"].sum()))
        r.fit_rmsd = rmsds[-1]
        if e["kind"] == "1d":
            total = np.sum([simulate_site(s, e["ctx"]) for s in r.sites], axis=0)
            per_dataset.append({"kind": "1d", "x": e["ctx"].x_ppm,
                                "y_fit": total})
        else:
            total, per = twod.simulate_2d(r, e["kernel"])
            per_dataset.append({"kind": "2d", "f2": e["kernel"].f2_ppm,
                                "f1": e["kernel"].f1_ppm + r.mqmas_f1_ref_ppm,
                                "z_fit": total, "per_site": per})
    return MultiFitResult(recipes=recipes, lmfit_result=result, rmsd=rmsds,
                          per_dataset=per_dataset, share=share,
                          weighting=weighting, points=points,
                          held_inert=tuple(inert), sigma=sigma)


def _per_dataset_errors(result, prep, resid_vec, apply_params, ds) -> list | None:
    """Standard errors with one residual variance per dataset.

    lmfit scales (J'J)^-1 by ONE reduced chi-square of the concatenated
    residual; when the datasets' scaled residuals do not share a variance
    (different S/N, a 1D window next to a 2D map) the errors of the quiet
    dataset's parameters come out too large and those of the noisy one too
    small (8.5x and 0.33x in the audit's Monte Carlo; findings 08#5, 17#4).
    The covariance of the estimator actually used is the sandwich
    A^-1 B A^-1, A = sum_k J_k'J_k, B = sum_k s_k^2 J_k'J_k, with s_k^2 the
    residual variance of dataset k at the solution over its own points (a 2D
    map's points are the sum of its data weight, not the whole kernel grid:
    finding 17#12). The Jacobian is the solver's own forward difference.
    Writes stderr (and correlations) into ``result.params``; returns the s_k,
    or None when the matrix is singular (lmfit's errors are kept)."""
    names = [n for n, p in result.params.items() if p.vary and not p.expr]
    if not names:
        return None
    base = result.params.copy()
    apply_params(base)
    r0 = [np.asarray(resid_vec(e), float).copy() for e in prep]
    npts = []
    for e in prep:
        if e["kind"] == "1d":
            npts.append(float(e["sel"].sum()))
        else:
            npts.append(float(e["weight"](e["r"].mqmas_f1_ref_ppm).sum()))
    jac = [np.zeros((r.size, len(names))) for r in r0]
    steps = []
    for j, n in enumerate(names):
        probe = base.copy()
        p = probe[n]
        x0 = float(p.value)
        if ds:
            h = ds * abs(x0) or ds
        else:
            h = float(np.sqrt(np.finfo(float).eps)) * max(1.0, abs(x0))
        x1 = x0 + h if x0 + h <= p.max else x0 - h
        if x1 < p.min or x1 == x0:
            apply_params(base)
            return None
        p.value = x1
        probe.update_constraints()
        apply_params(probe)
        for k, e in enumerate(prep):
            jac[k][:, j] = (np.asarray(resid_vec(e), float) - r0[k]) / (x1 - x0)
        steps.append(x1 - x0)
    apply_params(base)
    n_all = float(sum(npts)) or 1.0
    npar = len(names)
    a = sum(jk.T @ jk for jk in jac)
    b = np.zeros_like(a)
    sig = []
    for jk, rk, nk in zip(jac, r0, npts):
        dof = max(nk - npar * nk / n_all, 1.0)
        s2 = float((rk ** 2).sum()) / dof
        sig.append(float(np.sqrt(s2)))
        b += s2 * (jk.T @ jk)
    try:
        if not np.isfinite(a).all() or np.linalg.cond(a) > 1e14:
            return None
        ainv = np.linalg.inv(a)
    except np.linalg.LinAlgError:
        return None
    cov = ainv @ b @ ainv
    d = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    for j, n in enumerate(names):
        result.params[n].stderr = float(d[j])
        result.params[n].correl = {
            m: float(cov[j, i] / (d[j] * d[i])) for i, m in enumerate(names)
            if i != j and d[i] > 0 and d[j] > 0}
    # constrained parameters (shared, or an expression): linear propagation
    for n, p in result.params.items():
        if not p.expr:
            continue
        g = np.zeros(npar)
        for j, m in enumerate(names):
            probe = base.copy()
            probe[m].value = float(probe[m].value) + steps[j]
            probe.update_constraints()
            g[j] = (float(probe[n].value) - float(base[n].value)) / steps[j]
        result.params[n].stderr = float(np.sqrt(max(g @ cov @ g, 0.0)))
    result.covar = cov
    result.errorbars = True
    return sig
