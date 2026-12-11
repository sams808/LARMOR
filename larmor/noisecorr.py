"""Correlated noise in processed spectra, and what it does to the error bars.

Every error estimate LARMOR reports -- the covariance standard error, the χ²
profile and the white-noise Monte Carlo -- assumes that neighbouring points
carry independent noise. A processed spectrum does not: TopSpin transforms
only the first n = TDeff/2 complex FID points, multiplied by the window
w_j, zero-filled to SI. For complex white noise ε_j the real spectrum
S_m = Re Σ_j w_j ε_j e^{-2πijm/SI} has (Wiener-Khinchin for windowed white
noise)

    ρ(k) = Re[Σ_j w_j² e^{-2πikj/SI}] / Σ_j w_j²,

a lobe about SI/n points wide (the zero-fill factor), smoothed by the line
broadening. Least squares with noise covariance s²R has the parameter
covariance s²(JᵀJ)⁻¹JᵀRJ(JᵀJ)⁻¹ (the sandwich), while the reported one is
s²(JᵀJ)⁻¹. When the Jacobian columns vary slowly over the correlation length
JᵀRJ ≈ (Σ_k ρ_k) JᵀJ, so every standard error is too small by

    f = √(Σ_k ρ_k) = √(1 + 2 Σ_{k≥1} ρ_k),      N_eff = N / f².

Measured (coverage study of 2026-12-08, the shipped ²⁷Al example 3616: 400
complex points, EM 100 Hz, zero-filled ×5.12): the predicted ρ(1) 0.888
against 0.889 on signal-free baseline, the predicted inflation 2.5 against
a measured scatter/width of 2.45-2.76 over 500 synthetic fits; fitting every
5th point brought it to 1.11-1.26 at a 2 % cost in true error.

This module:

* ``residual_correlation`` -- the lag-1 autocorrelation of a fit residual
  and f summed to the first lag where its autocorrelation is no longer
  positive (the residual also holds model misfit, so it reads more
  correlated than the noise; it is a diagnostic);
* ``predict_for_recipe`` / ``predict_for_expno`` / ``ProcessingNoise`` --
  ρ(k), f and the suggested fit step k = round(SI / n) from acqus + procs,
  with no fit and no baseline region;
* ``correlated_noise`` -- Gaussian noise with a given autocorrelation, for
  the Monte Carlo.

Qt-free. Reads parameter files only; nothing is written.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: lags summed when a caller fixes the count (``residual_correlation(...,
#: max_lag=K)``) and shown for a record without one. Up to 0.16 every
#: residual factor used K = 10, which caps f at √21 = 4.58 and reads low as
#: soon as the noise ACF is wider than a few points: 0.45-0.91 of the exact f
#: on noise made by the processing model, EM 20-300 Hz (audit20 08#4;
#: paper/measurements/audit20/fix/m1e/m1e_proto.log).
DEFAULT_MAX_LAG = 10

#: Without a fixed count, the residual ACF is summed over lags 1..K-1 with K
#: its first lag at or below 0 (the "initial positive" part of the lobe), up
#: to RESIDUAL_MAX_LAG_FRACTION of the longest run of fitted points. On noise
#: made by the processing model (no misfit) the median of f is 0.87-1.07 of
#: the exact f, 10th-90th percentile 0.73-1.19, white noise to EM 100 Hz at
#: 3 Hz per point, where 10 lags gave 0.45 (m1e_proto.log). Beyond a quarter
#: of the run the sample ACF is mostly noise and the mean removed per run
#: biases it down; a sum that reaches the limit is flagged (``cut``).
RESIDUAL_MAX_LAG_FRACTION = 0.25
# The suggested fit step (ProcessingNoise.suggested_step): the largest step whose
# predicted precision cost stays at or below STEP_COST_LIMIT (1 % more error)
# and whose fitted points are not anti-correlated (f >= STEP_MIN_F). Chosen,
# not measured: 1 % is under the scatter of any error estimate; the predicted
# cost matches the exact sandwich within 0.01 (audit20/fix/m1d/m1d_proto.log).
STEP_COST_LIMIT = 1.01
STEP_MIN_F = 0.95

#: stderr_correction values of a recipe (``Recipe.stderr_correction``):
#: "" leaves the covariance errors as they are (the default)
STDERR_SOURCES = ("", "processing", "residual")

#: TopSpin WDW codes whose window LARMOR reproduces (larmor.processing ops)
_WDW_CODES = {0: "none", 1: "EM", 2: "GM", 3: "SINE", 4: "QSINE", 9: "TRAF"}

#: recipe processing ops applied to the spectrum that leave the noise
#: correlation of the processed points as TopSpin left it (a baseline, a
#: phase, a referencing shift, a scale, a cut); any other op, or a recipe
#: reprocessed from the raw FID, has no TopSpin prediction
_NEUTRAL_OPS = frozenset({
    "baseline", "iterbaseline", "pybaseline", "flat_baseline", "subtract_avg",
    "twopoint_bg", "phase", "autophase", "sr", "extract", "scale", "offset",
    "normalize", "real", "wurst_correct",
})


# ------------------------------------------------------------------ helpers
def acf(segments, max_lag: int) -> np.ndarray:
    """Sample autocorrelation ρ(0..max_lag) pooled over ``segments`` (each a
    1D array of consecutive points, mean removed per segment):
    ρ(k) = Σ e_i e_{i+k} / Σ e_i², summed over all segments. A single array
    may be passed for ``segments``."""
    if isinstance(segments, np.ndarray) and segments.ndim == 1:
        segments = [segments]
    num = np.zeros(int(max_lag) + 1)
    den = 0.0
    for e in segments:
        e = np.asarray(e, float)
        e = e[np.isfinite(e)]
        if e.size < 2:
            continue
        e = e - e.mean()
        n = e.size
        for k in range(min(int(max_lag), n - 1) + 1):
            num[k] += float(np.dot(e[:n - k], e[k:]))
        den += float(np.dot(e, e))
    if den <= 0:
        out = np.zeros(int(max_lag) + 1)
        out[0] = 1.0
        return out
    return num / den


def inflation(rho, max_lag: int = DEFAULT_MAX_LAG) -> float | None:
    """f = √(1 + 2 Σ_{k=1..max_lag} ρ_k); None when the sum is not positive
    (strongly anti-correlated, which processing does not produce)."""
    r = np.asarray(rho, float)
    s = 1.0 + 2.0 * float(np.sum(r[1:int(max_lag) + 1]))
    if not math.isfinite(s) or s <= 0:
        return None
    return math.sqrt(s)


def segments_of(index_sorted: np.ndarray, step: int = 1) -> list[np.ndarray]:
    """Split sorted point indices into runs of consecutive fitted points (a
    gap larger than ``step`` starts a new run): the residual of a fit over
    several zones is not one continuous trace."""
    idx = np.asarray(index_sorted, int)
    if idx.size == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > max(1, int(step))) + 1
    return np.split(np.arange(idx.size), cut)


# --------------------------------------------------------- the fit residual
@dataclass
class ResidualCorrelation:
    """Autocorrelation of a fit residual on the fitted points (in ppm order)."""

    n: int                       # fitted points
    lag1: float                  # ρ(1)
    f: float | None              # √(1 + 2 Σ_{k=1..max_lag} ρ_k)
    max_lag: int                 # lags summed
    rho: np.ndarray = field(default_factory=lambda: np.empty(0))
    cut: bool = False            # the sum reached its limit still positive

    @property
    def n_eff(self) -> float | None:
        """Effective number of independent points, N / f²."""
        return None if not self.f else self.n / self.f ** 2

    def text(self) -> str:
        """One calm sentence for a report."""
        t = f"residual lag-1 autocorrelation {self.lag1:.2f}"
        if self.f is not None and self.f > 1.05:
            t += (f": neighbouring points are not independent (about "
                  f"{self.f ** 2:.0f} points per independent one, "
                  f"N_eff ≈ {self.n_eff:.0f} of {self.n}); the standard "
                  f"errors assume independent points")
        return t

    def to_dict(self) -> dict:
        return {"n": int(self.n), "lag1": float(self.lag1),
                "f": None if self.f is None else float(self.f),
                "n_eff": None if self.n_eff is None else float(self.n_eff),
                "max_lag": int(self.max_lag), "cut": bool(self.cut)}


def residual_correlation(residual, segments: list | None = None,
                         max_lag: int | None = None) -> ResidualCorrelation | None:
    """The residual's ρ(1) and f. ``residual`` in axis order; ``segments``
    (lists of positions into it, see ``segments_of``) when it is made of
    separate runs. None for fewer than 3 points.

    ``max_lag`` None (the default): f sums ρ over the lags before the first
    one at or below 0, at most ``RESIDUAL_MAX_LAG_FRACTION`` of the longest
    run (``cut`` when the limit is reached first); ``rho`` keeps those lags
    only. An integer sums exactly that many lags."""
    r = np.asarray(residual, float)
    if r.size < 3:
        return None
    segs = [r[s] for s in segments] if segments else [r]
    cut = False
    if max_lag is None:
        longest = max((len(s) for s in segs), default=r.size)
        cap = max(1, int(longest * RESIDUAL_MAX_LAG_FRACTION))
        rho = acf(segs, cap)
        nonpos = np.flatnonzero(rho[1:] <= 0.0)
        if nonpos.size:
            k = int(nonpos[0])
        else:
            k, cut = cap, True
        lag1 = float(rho[1])
        rho = rho[:k + 1]
    else:
        k = int(max_lag)
        rho = acf(segs, k)
        lag1 = float(rho[1])
    return ResidualCorrelation(n=int(r.size), lag1=lag1,
                               f=inflation(rho, k), max_lag=int(k),
                               rho=rho, cut=cut)


# ------------------------------------------------- prediction from processing
def window_weights(wdw: str, n: int, sw_hz: float, lb_hz: float = 0.0,
                   gb: float = 0.0, ssb: float = 0.0) -> np.ndarray:
    """The TopSpin window over the ``n`` complex points transformed, through
    LARMOR's own implementations of the windows (larmor.processing ops on a
    unit FID). Raises ValueError for a window LARMOR does not reproduce."""
    from larmor import processing as proc

    s = proc.Spectrum1D(x_ppm=None, y=np.ones(int(n), complex), sfo1_MHz=1.0,
                        sw_Hz=float(sw_hz), domain="time")
    w = str(wdw or "none").upper()
    if w in ("NONE", "NO", "0", ""):
        return np.ones(int(n))
    if w == "EM":
        proc.op_em(s, lb_hz=float(lb_hz or 0.0))
    elif w == "GM":
        proc.op_gm(s, lb_hz=float(lb_hz or 0.0), gb=float(gb or 0.0))
    elif w in ("SINE", "QSINE"):
        proc.op_sine(s, ssb=float(ssb or 0.0), power=2 if w == "QSINE" else 1)
    elif w == "TRAF":
        proc.op_traf(s, lb_hz=float(lb_hz or 0.0))
    else:
        raise ValueError(f"window {wdw} is not one LARMOR reproduces")
    return np.asarray(s.y.real, float)


@dataclass
class ProcessingNoise:
    """The noise correlation TopSpin's processing puts into a 1r spectrum."""

    td: int                      # acqus TD (real + imaginary points)
    tdeff: int                   # procs TDeff (0 = all of TD)
    n_complex: int               # complex FID points transformed
    si: int                      # procs SI (real spectrum points)
    sw_hz: float                 # spectral width of the spectrum (procs SW_p)
    wdw: str
    lb_hz: float
    gb: float
    ssb: float
    fcor: float                  # procs FCOR: the first FID point's factor
    source: str = ""             # where the parameters were read
    weights: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)

    @property
    def zero_fill(self) -> float:
        """SI / n: spectrum points per independent point before the window."""
        return self.si / self.n_complex

    @property
    def suggested_step(self) -> int:
        """The largest k up to round(SI / n) that loses less than
        ``STEP_COST_LIMIT`` of precision (``precision_cost``) and leaves the
        fitted points no negative correlation (f ≥ ``STEP_MIN_F``). k = 5 for
        the ²⁷Al example (SI/n = 5.12); without a window the real spectrum
        holds 2n independent values, so k = SI/(2n) (2 for SI = 4n), where
        round(SI/n) would drop half of them (audit 08#3: ×1.41 on every error)."""
        kmax = max(1, int(round(self.zero_fill)))
        best = 1
        for k in range(2, kmax + 1):
            f, c = self.inflation(k), self.precision_cost(k)
            if f is not None and c is not None and f >= STEP_MIN_F \
                    and c <= STEP_COST_LIMIT:
                best = k
        return best

    def precision_cost(self, step: int) -> float | None:
        """Predicted error of a fit of every ``step``-th point over that of
        every point, √(step · f(step)² / f(1)²): the number of independent
        values left, N / f², goes down by that ratio. Same smooth-Jacobian
        limit as ``inflation``; against the exact sandwich it is within 0.01
        of the true ratio for broad lines (no window ×2, ×4; EM 20 Hz ×8;
        EM 100 Hz ×5; paper/measurements/audit20/fix/m1d/m1d_proto.log)."""
        f1, fk = self.inflation(1), self.inflation(step)
        if not f1 or not fk:
            return None
        return math.sqrt(max(1, int(step)) * fk * fk / (f1 * f1))

    def _w2(self) -> np.ndarray:
        w = np.asarray(self.weights, float).copy()
        if w.size:
            w[0] *= self.fcor
        return w * w

    def acf_period(self) -> np.ndarray:
        """ρ(k) for every lag of one period, k = 0..SI-1 (one FFT)."""
        w2 = self._w2()
        z = np.zeros(self.si)
        z[:w2.size] = w2
        return np.real(np.fft.fft(z)) / float(np.sum(w2))

    def acf(self, max_lag: int, step: int = 1) -> np.ndarray:
        """ρ at lags 0, step, 2·step, … (max_lag + 1 values): the correlation
        of the points a fit of every ``step``-th point sees."""
        r = self.acf_period()
        lags = np.arange(int(max_lag) + 1) * max(1, int(step))
        return r[lags % self.si]

    def floor(self, step: int = 1) -> float:
        """The constant part of ρ at the lags a fit of every ``step``-th
        point sees: their mean over the middle half of the period. It comes
        from the first FID point, which adds the same value to every spectral
        point (½·w₀²/Σw² for an exponential window at step 1; measured 0.0032
        for the ²⁷Al example); a fitted line does not see it. Taken on the
        sampled lags, not on every lag: without a window ρ is exactly 0 at
        every multiple of SI/n (the Dirichlet zeros), so the floor of every
        lag, 1/(2n), subtracted there gave f = 0.71 for points that are
        independent (audit 08#3)."""
        step = max(1, int(step))
        r = self.acf_period()
        rs = r[(np.arange(max(1, self.si // step)) * step) % self.si]
        a, b = rs.size // 4, max(rs.size // 4 + 1, (3 * rs.size) // 4)
        return float(np.mean(rs[a:b]))

    def lag1(self, step: int = 1) -> float:
        return float(self.acf(1, step)[1])

    def inflation(self, step: int = 1) -> float | None:
        """f for a fit of every ``step``-th point: √ of Σ_m (ρ(m·step) − floor)
        over one period of lags, i.e. the whole correlation lobe without the
        constant part (see ``floor``). With step 1 and an exponential window
        this is √(SI·w₀² / (2 Σ w_j²)) (2.64 for the ²⁷Al example; the exact
        sandwich with the fit's Jacobian gives 2.47-2.58 there)."""
        step = max(1, int(step))
        r = self.acf_period() - self.floor(step)
        m = np.arange(1, self.si // (2 * step) + 1)
        s = float(r[0] + 2.0 * np.sum(r[(m * step) % self.si]))
        if not math.isfinite(s) or s <= 0:
            return None
        return math.sqrt(s)

    def text(self, step: int = 1) -> str:
        win = self.wdw if self.wdw in ("none", "") else (
            f"{self.wdw} {self.lb_hz:g} Hz" if self.wdw in ("EM", "TRAF")
            else self.wdw)
        f = self.inflation(step)
        t = (f"processing: {self.n_complex} of {self.td // 2} complex points, "
             f"zero-filled ×{self.zero_fill:.2f} to SI {self.si}, window {win}: "
             f"predicted noise lag-1 autocorrelation {self.lag1(step):.2f}")
        if step > 1:
            t += f" on every {step}th point"
        if f is not None:
            t += f", error inflation ×{f:.2f}"
        if step == 1 and self.suggested_step > 1:
            t += f"; fitting every {self.suggested_step}th point would remove most of it"
        return t

    def to_dict(self, step: int = 1) -> dict:
        f = self.inflation(step)
        return {"td": int(self.td), "tdeff": int(self.tdeff),
                "n_complex": int(self.n_complex), "si": int(self.si),
                "sw_hz": float(self.sw_hz), "wdw": self.wdw,
                "lb_hz": float(self.lb_hz), "gb": float(self.gb),
                "ssb": float(self.ssb), "fcor": float(self.fcor),
                "zero_fill": float(self.zero_fill),
                "suggested_step": int(self.suggested_step), "step": int(step),
                "lag1": self.lag1(step), "f": None if f is None else float(f),
                "source": self.source}


def predict(td: int, si: int, sw_hz: float, wdw="EM", lb_hz: float = 0.0,
            gb: float = 0.0, ssb: float = 0.0, tdeff: int = 0,
            fcor: float = 1.0, source: str = "") -> ProcessingNoise:
    """ProcessingNoise from the parameter values. ``wdw`` is a TopSpin name
    (EM, GM, SINE, QSINE, TRAF, none) or WDW code. Raises ValueError with
    the reason when the processing cannot be predicted."""
    if isinstance(wdw, (int, np.integer)) or (isinstance(wdw, str) and wdw.isdigit()):
        code = int(wdw)
        if code not in _WDW_CODES:
            raise ValueError(f"window WDW={code} is not one LARMOR reproduces")
        wdw = _WDW_CODES[code]
    td, si, tdeff = int(td or 0), int(si or 0), int(tdeff or 0)
    if td < 4 or si < 4 or not sw_hz or sw_hz <= 0:
        raise ValueError("TD, SI or the spectral width is not recorded")
    used = tdeff if 0 < tdeff < td else td
    n = used // 2
    if n < 2:
        raise ValueError("fewer than two complex FID points were transformed")
    if si < n:
        raise ValueError(f"SI {si} is below the {n} complex points transformed "
                         "(the FID was truncated by SI, not zero-filled)")
    w = window_weights(str(wdw), n, sw_hz, lb_hz, gb, ssb)
    if not np.any(w != 0):
        raise ValueError("the window is zero everywhere")
    return ProcessingNoise(td=td, tdeff=tdeff, n_complex=n, si=si,
                           sw_hz=float(sw_hz), wdw=str(wdw),
                           lb_hz=float(lb_hz or 0.0), gb=float(gb or 0.0),
                           ssb=float(ssb or 0.0),
                           fcor=1.0 if fcor is None else float(fcor),
                           source=source, weights=w)


def _num(d: dict, key: str, default=None):
    try:
        v = d.get(key, default)
        return default if v is None else float(v)
    except (TypeError, ValueError):
        return default


def predict_for_expno(path, procno: int | None = None) -> ProcessingNoise:
    """Read acqus and pdata/<procno>/procs of a Bruker EXPNO (or any path
    ``bruker.resolve`` accepts) and predict. Raises ValueError with the
    reason when it cannot."""
    from larmor.io import bruker
    from larmor.referencing import _jcamp

    p = Path(str(path))
    try:
        ref = bruker.resolve(p)
        expno, ref_procno = Path(ref.expno), int(ref.procno or 1)
    except (ValueError, FileNotFoundError, OSError, NotADirectoryError):
        if not bruker.is_expno(p):
            raise ValueError(f"not a Bruker dataset: {p}") from None
        expno, ref_procno = p, 1
    procno = int(procno or ref_procno)
    acqus = _jcamp(expno / "acqus")
    procs = _jcamp(expno / "pdata" / str(procno) / "procs")
    if not acqus or not procs:
        raise ValueError("acqus or procs not readable")
    if not (expno / "pdata" / str(procno) / "1r").is_file():
        raise ValueError("no processed 1r spectrum")
    td = int(_num(acqus, "TD", 0))
    if str(acqus.get("AQ_mod", "")).strip() in ("0",):
        raise ValueError("real (qf) acquisition: the complex-noise model does not apply")
    sw = _num(procs, "SW_p") or _num(acqus, "SW_h")
    wcode = int(_num(procs, "WDW", 0) or 0)
    return predict(td=td, si=int(_num(procs, "SI", 0)), sw_hz=sw, wdw=wcode,
                   lb_hz=_num(procs, "LB", 0.0), gb=_num(procs, "GB", 0.0),
                   ssb=_num(procs, "SSB", 0.0),
                   tdeff=int(_num(procs, "TDeff", 0) or 0),
                   fcor=_num(procs, "FCOR", 1.0),
                   source=str(expno / "pdata" / str(procno)))


def _from_block(block: dict) -> ProcessingNoise:
    """From a recipe's stored acquisition block (larmor.acquisition): the
    same parameters, without FCOR (taken as 1) and with SW_h for SW_p."""
    if not str(block.get("data_file") or "").endswith("1r"):
        raise ValueError("the recipe's source is not a processed 1r spectrum")
    return predict(td=int(block.get("td") or 0), si=int(block.get("si") or 0),
                   sw_hz=block.get("sw_Hz") or 0.0, wdw=block.get("wdw") or "none",
                   lb_hz=block.get("lb_hz") or 0.0, gb=block.get("gb") or 0.0,
                   ssb=block.get("ssb") or 0.0, tdeff=int(block.get("tdeff") or 0),
                   fcor=1.0, source="the recipe's acquisition block")


def predict_for_recipe(recipe, exp_ppm=None) -> tuple[ProcessingNoise | None, str]:
    """``(prediction, "")`` for a recipe whose data are TopSpin's processed 1r
    with readable acqus/procs, else ``(None, reason)``. ``recipe`` is a
    Recipe or a recipe dict. With ``exp_ppm`` the data's point spacing must
    match SW/SI (1 %), so the lags of the prediction are the data's own."""
    d = recipe if isinstance(recipe, dict) else recipe.to_dict()
    if d.get("processing_from_raw"):
        return None, ("the spectrum was processed by LARMOR from the raw FID; "
                      "the prediction reads TopSpin's processing parameters")
    ops = [str(o.get("op")) for o in (d.get("processing") or []) if isinstance(o, dict)]
    bad = [o for o in ops if o not in _NEUTRAL_OPS]
    if bad:
        return None, (f"the processing step '{bad[0]}' changes the noise "
                      "correlation; no prediction")
    kind = str(d.get("source_kind") or "")
    src = str(d.get("source_path") or "")
    pn, reason = None, ""
    if kind == "bruker" and src and Path(src).exists():
        try:
            pn = predict_for_expno(src, (d.get("acquisition") or {}).get("procno"))
        except ValueError as exc:
            reason = str(exc)
    if pn is None and d.get("acquisition"):
        try:
            pn = _from_block(d["acquisition"])
        except ValueError as exc:
            reason = reason or str(exc)
    if pn is None:
        return None, reason or "not a Bruker processed spectrum (no acqus/procs)"
    if exp_ppm is not None:
        x = np.asarray(exp_ppm, float)
        sf = float(d.get("larmor_frequency_MHz") or 0.0)
        if x.size > 2 and sf > 0:
            step_hz = float(np.median(np.abs(np.diff(x)))) * sf
            want = pn.sw_hz / pn.si
            if not (abs(step_hz - want) <= 0.01 * want):
                return None, (f"the data's point spacing ({step_hz:.4g} Hz) is not "
                              f"SW/SI ({want:.4g} Hz) of the processing")
    return pn, ""


# ---------------------------------------------------------------- synthesis
def correlated_noise(rng: np.random.Generator, n: int, sigma: float, rho,
                     period: bool = False) -> np.ndarray:
    """``n`` points of stationary Gaussian noise with standard deviation
    ``sigma`` and autocorrelation ``rho`` (ρ(0) = 1, ρ(1), …), by circulant
    embedding: on a circle of M points with first row c, eigenvalues
    λ = FFT(c) ≥ 0, x = Re FFT(√(λ/M)·(z₁ + i z₂)) has Cov(x_j, x_{j+l}) = c_l.

    ``period=True``: ``rho`` is one full period of a circulant ACF (as
    ``ProcessingNoise.acf_period`` returns, M = its length ≥ n), whose
    eigenvalues are w² ≥ 0 -- the draw is then exactly the processing model.
    Otherwise ``rho`` is truncated (zero beyond its last lag) and embedded
    in M = 2^⌈log₂ 2n⌉ points; negative eigenvalues of that embedding are
    set to zero and the variance renormalised."""
    n = int(n)
    r = np.asarray(rho, float)
    if period:
        c = r.copy()
        if c.size < n:
            raise ValueError("the ACF period is shorter than the noise wanted")
    else:
        L = min(r.size, n)
        m = 1 << int(math.ceil(math.log2(max(2 * n, 2))))
        c = np.zeros(m)
        c[:L] = r[:L]
        if L > 1:
            c[m - L + 1:] = r[1:L][::-1]
    lam = np.real(np.fft.fft(c))
    lam = np.clip(lam, 0.0, None)
    M = c.size
    tot = float(np.sum(lam)) / M
    if tot <= 0:
        return rng.normal(0.0, sigma, size=n)
    z = rng.normal(size=M) + 1j * rng.normal(size=M)
    x = np.real(np.fft.fft(np.sqrt(lam / M) * z))[:n]
    return float(sigma) * x / math.sqrt(tot)
