"""χ² surface over a pair of fitted parameters.

Scanning two parameters on a grid (holding the rest at their fitted values) and
mapping the residual sum-of-squares shows *which* parameters the data actually
determines: a round basin = well-determined, a long diagonal valley = the pair
trades off (degenerate), exactly what the correlation number quantifies. Qt-free
and testable.

The map is the fit's own objective: parameters linked to a scanned one by an
expression follow it (the fit's lmfit parameters, constraints evaluated), and
the sum runs over the points the fit used (``fit.fit_points``: the window,
the recipe's fit zones, the fit step). Until 0.17 it set the two values on
the recipe alone and summed over the whole window: with a link
s1.amplitude = 0.5 s0.amplitude the map read 0.67 of the linked chi2 at
+-10 % of s0.amplitude, and with zones leaving out an unmodelled peak its
minimum was 70 times the fit's chi2 (audit20 08#9,
paper/measurements/audit20/08-uncertainties/verify/v08_small_checks.log).
"""
from __future__ import annotations

import numpy as np

from larmor import engine
from larmor.recipe import Recipe


def varying_params(recipe: dict) -> list[tuple]:
    """(site_index, param_name, label) for every non-fixed, non-linked, non-gl
    parameter — the candidates for a χ² map axis."""
    out = []
    for i, s in enumerate(recipe.get("sites", [])):
        for pn, p in s.get("params", {}).items():
            if pn == "gl":
                continue
            if isinstance(p, dict) and (p.get("vary") is False or p.get("expr")):
                continue
            out.append((i, pn, f"s{i} {s.get('label') or s.get('model')}: {pn}"))
    return out


def chi2_surface(recipe: dict, exp_ppm, exp_amp, window,
                 axis_a: tuple, axis_b: tuple, span: float = 0.25, n: int = 15):
    """χ²(a, b) on an n×n grid around the fitted values of the two parameters.

    ``axis_a``/``axis_b`` are ``(site_index, param_name)``. Returns
    ``(A, B, Z, (a0, b0))`` with Z[ib, ia] = Σ residual² at (A[ia], B[ib])."""
    from larmor import fit as fitmod

    rec = Recipe.from_dict(recipe) if isinstance(recipe, dict) else recipe
    exp_ppm = np.asarray(exp_ppm, float)
    exp_amp = np.asarray(exp_amp, float)
    sel, _hi, _lo = fitmod.fit_points(rec, exp_ppm, tuple(window) if window else None)
    xw, yw = exp_ppm[sel], exp_amp[sel]

    params = fitmod._make_params(rec)
    na = fitmod._lmfit_name(axis_a[0], rec.sites[axis_a[0]], axis_a[1])
    nb = fitmod._lmfit_name(axis_b[0], rec.sites[axis_b[0]], axis_b[1])
    # the grid spans +-span of the value whatever the bounds (as before);
    # lmfit would clip a scanned value to them
    for name in (na, nb):
        params[name].min, params[name].max = -np.inf, np.inf
    a0, b0 = float(params[na].value), float(params[nb].value)
    saved = [[float(p.value) for p in s.params.values()] for s in rec.sites]

    def put(av, bv):
        params[na].value, params[nb].value = av, bv
        params.update_constraints()
        # values only: the recipe's stored errors stay as they are
        for i, site in enumerate(rec.sites):
            for pname, p in site.params.items():
                p.value = float(params[fitmod._lmfit_name(i, site, pname)].value)

    da = abs(a0) * span or span
    db = abs(b0) * span or span
    A = np.linspace(a0 - da, a0 + da, n)
    B = np.linspace(b0 - db, b0 + db, n)
    Z = np.zeros((n, n))
    try:
        for ib, bv in enumerate(B):
            for ia, av in enumerate(A):
                put(av, bv)
                x, y, _ = engine.simulate(rec, exp_ppm=exp_ppm)
                yi = np.interp(xw, x, y)
                Z[ib, ia] = float(np.sum((yi - yw) ** 2))
    finally:
        for site, vals in zip(rec.sites, saved):
            for p, v in zip(site.params.values(), vals):
                p.value = v
    return A, B, Z, (a0, b0)
