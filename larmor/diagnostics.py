"""Residual diagnostics: is a fit's residual *white noise*, or is there
unmodelled structure the RMSD is hiding?

A small RMSD can still come from a systematically wrong model — the residual then
shows long runs of the same sign (a Wald–Wolfowitz *runs test* catches this) and
positive lag-1 autocorrelation. Flagging that tells the human "add/adjust a line"
even when the fit looks numerically fine. Qt-free and testable.
"""
from __future__ import annotations

import math

import numpy as np


def runs_test(residual, rho1: float = 0.0, spread: float = 1.0) -> dict:
    """Wald–Wolfowitz runs test on the sign of the (median-centred) residual.

    Returns z (standard normal; strongly negative → too few runs → structure),
    the two-sided p-value, the run count and a ``structured`` flag.

    With ``rho1`` (the lag-1 correlation the noise itself has) the expected
    number of runs is the one of correlated Gaussian noise: neighbours change
    sign with probability 1/2 − arcsin(ρ₁)/π, and ``spread`` (the noise's
    error inflation f) widens the standard deviation of the count. With the
    defaults it is the classical white-noise test.
    """
    r = np.asarray(residual, float)
    r = r[np.isfinite(r)]
    signs = np.sign(r - np.median(r))
    signs = signs[signs != 0]
    n = signs.size
    if n < 12:
        return {"z": 0.0, "p": 1.0, "runs": 0, "n": n, "structured": False}
    n_pos = int(np.sum(signs > 0))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return {"z": 0.0, "p": 1.0, "runs": 1, "n": n, "structured": True}
    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    if rho1 or spread != 1.0:
        p_change = 0.5 - math.asin(max(-1.0, min(1.0, float(rho1)))) / math.pi
        exp = 1.0 + (n - 1) * p_change
        var = (n - 1) * p_change * (1.0 - p_change) * float(spread) ** 2
    else:
        exp = 1.0 + 2.0 * n_pos * n_neg / n
        var = (2.0 * n_pos * n_neg * (2.0 * n_pos * n_neg - n)) / (n * n * (n - 1))
    if var <= 0:
        return {"z": 0.0, "p": 1.0, "runs": runs, "n": n, "structured": False}
    z = (runs - exp) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"z": z, "p": p, "runs": runs, "n": n, "structured": abs(z) > 3.0}


def lag1_autocorr(residual) -> float:
    """Lag-1 autocorrelation of the residual (≈1 = smoothly structured, 0 = white)."""
    r = np.asarray(residual, float)
    r = r[np.isfinite(r)]
    if r.size < 3:
        return 0.0
    r = r - r.mean()
    denom = float(np.sum(r * r))
    if denom <= 0:
        return 0.0
    return float(np.sum(r[1:] * r[:-1]) / denom)


def residual_structure(residual, noise: dict | None = None) -> dict:
    """Combine the runs test and lag-1 autocorrelation into a single verdict.

    Without ``noise`` both tests assume white noise: structured when the runs
    test gives |z| > 3 or the lag-1 autocorrelation exceeds 0.4. Processed
    noise fails that by itself: a zero fill of 3 or more times, or any
    window, puts ρ₁ above 0.4 (0.41 for ×3, 0.64 for ×4, 0.95 for EM 100 Hz
    on the ²⁷Al example's processing), and every correct fit was flagged
    (audit20 08#7). ``noise`` is the correlation the processing predicts:
    ``{"step": k, "rho1": ρ₁ at that step, "f": inflation at that step}``.
    The tests then run on every k-th point of the residual (k from the
    processing, where its points are nearly independent) against that
    noise: the runs test with the correlated expectation (``runs_test``),
    and the lag-1 test on the part of ρ₁ the noise does not explain,
    (ρ₁ − ρ₁,noise)/(1 − ρ₁,noise) > 0.4; for white noise both are the
    tests above. On perfect-model fits this flags 0–1 of 40 for white noise,
    zero fill ×2–×4 and EM 20–100 Hz (the white-noise rule: 40 of 40 from ×3
    on), and a missing line of 6 % of the main one in 31 of 40 at zero fill
    ×4, 21 at EM 20 Hz ×4, 9 at EM 100 Hz ×5 (36 for white noise)
    (paper/measurements/audit20/fix/m1g/m1g_proto.log). ``lag1`` in the
    result is the whole residual's, as before."""
    ac = lag1_autocorr(residual)
    step, rho_n, f_n = 1, 0.0, 1.0
    if noise:
        try:
            step = max(1, int(noise.get("step") or 1))
            rho_n = float(noise.get("rho1") or 0.0)
            f_n = float(noise.get("f") or 1.0)
            if not (math.isfinite(rho_n) and math.isfinite(f_n)) or rho_n >= 1.0 or f_n <= 0:
                raise ValueError
        except (TypeError, ValueError):
            noise, step, rho_n, f_n = None, 1, 0.0, 1.0
    r = np.asarray(residual, float)[::step]
    rt = runs_test(r, rho_n, f_n) if noise else runs_test(r)
    ac_k = lag1_autocorr(r) if step > 1 else ac
    excess = (ac_k - rho_n) / (1.0 - rho_n)
    structured = bool(rt["structured"] or excess > 0.4)
    msg = ""
    if structured:
        why = []
        if rt["structured"]:
            why.append(f"runs test z={rt['z']:.1f}")
        if excess > 0.4:
            why.append(f"lag-1 autocorr {ac_k:.2f}"
                       + (f" where the noise has {rho_n:.2f}" if noise else ""))
        where = ""
        if noise:
            where = ("; judged against the noise correlation of the processing"
                     + (f", on every {step}th point" if step > 1 else ""))
        msg = ("residual is structured (" + ", ".join(why) + where +
               ") — the model may be missing a component or a lineshape is wrong")
    return {"structured": structured, "message": msg,
            "runs_z": rt["z"], "lag1": ac,
            "noise_step": step if noise else None,
            "noise_lag1": rho_n if noise else None}
