"""Spectral processing: a small, ordered pipeline of operations.

Operations act on a Spectrum1D (complex or real) and are described as JSON
dicts so a processing chain can be stored in a recipe and replayed:

    [{"op": "em", "lb_hz": 100},
     {"op": "zf", "factor": 2},
     {"op": "ft"},
     {"op": "autophase"},
     {"op": "phase", "p0": 12.0, "p1": 0.0},
     {"op": "baseline", "order": 3}]

Time-domain ops (em, zf, ft) apply from a raw fid OR after an `ift` step,
so a chain may start in the frequency domain (`[hilbert, ift, em, ft]`
re-apodizes a TopSpin-processed 1r); frequency-domain ops (phase, autophase,
baseline) work on any spectrum. `chain_start_domain` says which kind of input
a recorded chain needs; TIME_DOMAIN_OPS lists the ops that refuse
frequency-domain data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Spectrum1D:
    x_ppm: np.ndarray | None      # None while still in the time domain
    y: np.ndarray                 # complex during processing, real at the end
    sfo1_MHz: float
    sw_Hz: float
    domain: str = "freq"          # "time" | "freq"
    whole_echo: bool = False      # set by swap_echo; magnitude is then usual
    #: after swap_echo: how many samples, from index 0, are at t >= 0 (the
    #: rest, at the end of the array, are the echo's left half, t < 0)
    echo_npos: int | None = None
    #: the frequency axis parked by op_ift so op_ft can restore it exactly
    #: (a processed spectrum has no SW of its own; see op_ift / op_ft)
    x_ppm_hold: np.ndarray | None = None


# --------------------------------------------------------------------------

def from_bruker_fid(expno_path: str) -> Spectrum1D:
    """Load a raw Bruker fid (read-only) ready for time-domain processing."""
    import nmrglue as ng

    dic, fid = ng.bruker.read(str(expno_path))
    from larmor.io.bruker import remove_digital_filter
    fid = remove_digital_filter(dic, fid)
    acqus = dic["acqus"]
    return Spectrum1D(x_ppm=None, y=fid.astype(complex),
                      sfo1_MHz=float(acqus["SFO1"]),
                      sw_Hz=float(acqus["SW_h"]), domain="time")


def from_processed(x_ppm: np.ndarray, y: np.ndarray, sfo1_MHz: float,
                   sw_Hz: float = 0.0) -> Spectrum1D:
    return Spectrum1D(x_ppm=np.asarray(x_ppm, float),
                      y=np.asarray(y).astype(complex),
                      sfo1_MHz=sfo1_MHz, sw_Hz=sw_Hz, domain="freq")


# --------------------------------------------------------------------------

def _taxis(s: Spectrum1D) -> np.ndarray:
    return np.arange(s.y.size) / s.sw_Hz


def _window_t(s: Spectrum1D) -> np.ndarray:
    """|t| of every point for a window function. For a whole echo (after
    swap_echo) the points at the end of the array are NEGATIVE times: a window
    must decay away from the echo top on both sides, in the circular sense,
    or it multiplies the echo's left half by its own tail. Until 0.17 every
    window but echo_apodize ignored this."""
    n = s.y.size
    if not s.whole_echo:
        return np.arange(n) / s.sw_Hz
    k = np.arange(n)
    npos = n // 2 if s.echo_npos is None else int(np.clip(s.echo_npos, 1, n))
    return np.where(k < npos, k, n - k) / s.sw_Hz


def time_axis_s(s: Spectrum1D) -> np.ndarray:
    """Acquisition time of every point of a time-domain Spectrum1D, in s
    (t = k / SW). Public name of the abscissa every window function uses."""
    return _taxis(s)


def _need_time(s: Spectrum1D, name: str):
    if s.domain != "time":
        raise ValueError(f"{name} needs time-domain data (load the raw fid)")


def op_em(s: Spectrum1D, lb_hz: float = 0.0) -> Spectrum1D:
    """TopSpin EM: exponential line broadening, w(t) = exp(-pi*LB*t)."""
    _need_time(s, "em")
    s.y = s.y * np.exp(-np.pi * lb_hz * _window_t(s))
    return s


def op_gm(s: Spectrum1D, lb_hz: float = -10.0, gb: float = 0.1) -> Spectrum1D:
    """TopSpin GM (Lorentz-to-Gauss): w(t) = exp(-a*t - b*t^2),
    a = pi*LB (LB is negative), b = -a / (2*GB*AQ)."""
    _need_time(s, "gm")
    t = _window_t(s)
    aq = t.max() if t.max() > 0 else 1.0
    a = np.pi * lb_hz
    b = -a / (2.0 * max(gb, 1e-6) * aq)
    s.y = s.y * np.exp(-a * t - b * t * t)
    return s


def op_sine(s: Spectrum1D, ssb: float = 2.0, power: int = 1) -> Spectrum1D:
    """TopSpin SINE/QSINE bell. ssb >= 2 shifts the start phase by pi/ssb
    (2 = cosine bell); ssb 0/1 = pure sine bell. power 2 = QSINE."""
    _need_time(s, "sine")
    t = _window_t(s)
    aq = t.max() if t.max() > 0 else 1.0
    phi = np.pi / ssb if ssb >= 2 else 0.0
    w = np.sin(phi + (np.pi - phi) * (t / aq))
    s.y = s.y * (w ** max(1, int(power)))
    return s


def op_traf(s: Spectrum1D, lb_hz: float = 10.0) -> Spectrum1D:
    """Traficante-Ziessow window: resolution enhancement preserving S/N."""
    _need_time(s, "traf")
    t = _window_t(s)
    aq = t.max() if t.max() > 0 else 1.0
    tau = 1.0 / (np.pi * max(lb_hz, 1e-6))
    E = np.exp(-t / tau)
    F = np.exp(-(aq - t) / tau)
    s.y = s.y * (E / (E * E + F * F))
    return s


def op_tdeff(s: Spectrum1D, points: int) -> Spectrum1D:
    """TopSpin TDeff: use only the first `points` of the fid."""
    _need_time(s, "tdeff")
    if 0 < points < s.y.size:
        s.y = s.y[:points].copy()
    return s


def op_shift_fid(s: Spectrum1D, points: int = 0) -> Spectrum1D:
    """Left-shift the fid (drop leading points, e.g. before an echo top)."""
    _need_time(s, "shift_fid")
    if points > 0:
        s.y = s.y[points:].copy()
    elif points < 0:
        s.y = np.pad(s.y, (-points, 0))
    return s


def op_fcor(s: Spectrum1D, factor: float = 0.5) -> Spectrum1D:
    """TopSpin FCOR: scale the first fid point (0.5 removes the DC ridge)."""
    _need_time(s, "fcor")
    # never write into the caller's array: fourier.ft1d wraps a fid with
    # np.asarray (no copy for complex input), so an in-place s.y[0] *= f halved
    # the Open-FID dialog's instrument data again on EVERY preview -- the
    # spectrum drifted by a DC step per control change and no longer matched
    # the chain that claimed to have produced it
    y = np.array(s.y, dtype=complex, copy=True)
    y[0] = y[0] * factor
    s.y = y
    return s


def op_zf(s: Spectrum1D, factor: int = 2, si: int = 0) -> Spectrum1D:
    """Zero-fill: either by a power-of-two factor, or to an absolute SI."""
    _need_time(s, "zf")
    if si and si > s.y.size:
        n = int(si)
    else:
        n = int(2 ** np.ceil(np.log2(s.y.size * max(1, int(factor)))))
    if s.whole_echo and n > s.y.size:
        # zeros at the largest |t|, between the positive and the negative
        # times: appended at the end they would turn the negative-time half
        # into large positive times (a 60 % dispersive line, measured)
        m = s.y.size
        npos = m // 2 if s.echo_npos is None else int(np.clip(s.echo_npos, 1, m))
        out = np.zeros(n, complex)
        out[:npos] = s.y[:npos]
        out[n - (m - npos):] = s.y[npos:]
        s.y = out
        return s
    s.y = np.pad(s.y, (0, max(0, n - s.y.size)))
    return s


def op_ft(s: Spectrum1D, offset_ppm: float = 0.0) -> Spectrum1D:
    if s.domain != "time":
        raise ValueError("data is already in the frequency domain")
    spec = np.fft.fftshift(np.fft.fft(s.y))
    n = spec.size
    # frequency axis matching fftshift(fft): ascending, so a +f Hz component
    # lands at +f (verified against real Bruker 1r data: a raw-fid FT peaks at
    # the same ppm as TopSpin's own processed spectrum, up to the SR offset).
    freq_hz = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / s.sw_Hz))
    hold = s.x_ppm_hold
    if hold is not None and hold.size == n:
        # back from an ift of a processed spectrum with the same point count:
        # the original axis is restored exactly (a ppm grid rebuilt from a
        # derived SW would be off by float noise and would lose any SR/offset
        # already applied to the axis)
        s.x_ppm = hold + offset_ppm
    elif hold is not None and hold.size:
        # zero-filled (or truncated) since the ift: fftshift puts the 0 Hz bin
        # at index n//2 on BOTH grids, so anchoring the new grid on the held
        # zero bin keeps every peak at its ppm. The mid-span value
        # 0.5*(x[0]+x[-1]) would be half a bin off for even n.
        s.x_ppm = freq_hz / s.sfo1_MHz + hold[hold.size // 2] + offset_ppm
    else:
        s.x_ppm = freq_hz / s.sfo1_MHz + offset_ppm
    s.x_ppm_hold = None
    s.y = spec
    s.domain = "freq"
    return s


#: PHASE CONVENTION (LARMOR >= 0.17, "TopSpin-identical"). A phase step
#: with angles p0, p1 (degrees) and pivot f (fraction of the axis, points in
#: ascending-ppm order, idx = i / (n - 1)) multiplies the complex spectrum by
#: exp(-i * theta), theta = p0 + p1 * (f - idx). LARMOR's complex spectrum is
#: numpy's FFT of the fid (op_ft), a Hilbert reconstruction (op_hilbert), or
#: TopSpin's 1r - i * 1i (TopSpin stores the conjugate: see
#: loader.imag_part). With f = 1.0 (the high-frequency end) p0 and p1 are
#: TopSpin's PHC0 and PHC1: TopSpin's pk computes (R + iI) exp(+i a),
#: a = PHC0 + (i - 1) PHC1 / SI from the first stored point (the high-
#: frequency end), on its conjugate data (TopSpin 4.5 Commands and
#: Parameters, pk; measured on 8 datasets in paper/measurements/
#: ssnake_compare, r >= 0.936 on 7, 1.000 on examples/pCABS2-4/3616).
#: Before 0.17 the step was exp(+i (p0 + p1 (idx - f))): p0 = -PHC0 on fid-
#: derived and Hilbert spectra, +PHC0 on 1r + 1i, and the QCPMG dialog used a
#: third combination. recipe._v1_to_v2 converts recorded steps.


def phase_angles_rad(n: int, p0: float, p1: float, pivot_frac: float) -> np.ndarray:
    """theta (radians) of every point of an ``n``-point spectrum for a phase
    step (p0, p1, pivot_frac): theta = p0 + p1 (pivot_frac - idx), idx = j/n.

    With pivot_frac 1 this is TopSpin's PHC0 + PHC1 i/SI: TopSpin's point i
    is LARMOR's point j = n - i of the same frequency, so i/SI = 1 - j/n.
    Until 0.17 idx was j/(n-1), which differs from TopSpin by PHC1/SI at the
    high-frequency end (51 degrees for PHC1 26341 on 512 points; finding 16#4
    of paper/measurements/audit20). pivot_frac 0.5 is the carrier bin."""
    idx = np.arange(n) / max(n, 1)
    return np.deg2rad(float(p0) + float(p1) * (float(pivot_frac) - idx))


def op_phase(s: Spectrum1D, p0: float = 0.0, p1: float = 0.0,
             pivot_frac: float = 0.5) -> Spectrum1D:
    """Zero- and first-order phase (degrees, TopSpin's PHC0/PHC1 sense; see
    the convention above); p1 pivots at pivot_frac (1.0 = TopSpin's)."""
    if s.domain != "freq":
        raise ValueError("phase correction needs frequency-domain data")
    s.y = s.y * np.exp(-1j * phase_angles_rad(s.y.size, p0, p1, pivot_frac))
    return s


def _wrap_deg(p0: float) -> float:
    """A zero-order phase folded into (-180, 180]."""
    p0 = (float(p0) + 180.0) % 360.0 - 180.0
    return 180.0 if p0 == -180.0 else p0


def autophase_angles(s: Spectrum1D, method: str = "scan") -> tuple[float, float]:
    """The (p0, p1) in DEGREES, p1 about the spectrum centre (``pivot_frac``
    0.5 of :func:`op_phase`), that :func:`op_autophase` applies -- so that
    an automatic phase can be written into the recipe and shown in the
    phase controls as an ordinary phase step. Does not modify ``s``.

    "scan" (default): zero order only, a fine p0 sweep maximising the
    positive real signal with a negativity penalty -- robust on wide
    solid-state lines. The same score cannot fix a first order: the summed
    real part is n Re fid[0], and a first-order twist turns both dispersive
    wings of a line positive, so a (p0, p1) search moved exactly phased
    spectra away from absorption (p1 378 degrees, area x1.44 on one
    Lorentzian; finding 16#0 of paper/measurements/audit20).
    "peaks": zero AND first order from two or more separated lines: the
    phase of each line is arg of its complex sum over a symmetric
    half-height window (the dispersion is odd about the line and cancels),
    and p0, p1 are the weighted straight line through those phases; one
    line gives p1 = 0.
    "acme": nmrglue's entropy minimisation (Chen et al. 2002); nmrglue phases
    as ``p0 + p1 * i / n`` about the first point, converted here to the
    centre-pivot form exactly.
    """
    if s.domain != "freq":
        raise ValueError("autophase needs frequency-domain data")
    y = np.asarray(s.y, complex)
    n = y.size
    if method == "acme":
        import nmrglue as ng

        _, (p0, p1) = ng.process.proc_autophase.autops(
            np.array(y, copy=True), "acme", disp=False, return_phases=True)
        # p0 + p1*i/n  ==  p0' + p1'*(i/n - 0.5)  with p1' = p1 and
        # p0' = p0 + p1/2 (phase_angles_rad's index is i/n)
        p1c = float(p1)
        # nmrglue applies exp(+i(...)): in LARMOR's exp(-i theta) form the
        # zero order changes sign and the first order keeps it
        return _wrap_deg(-(float(p0) + 0.5 * p1c)), p1c

    if method == "peaks":
        fit = _phase_from_peaks(y)
        if fit is not None:
            q0, q1 = fit
            # exp(+i(q0 + q1 (idx - 0.5))) == exp(-i(-q0 + q1 (0.5 - idx)))
            return _wrap_deg(-np.rad2deg(q0)), float(np.rad2deg(q1))
    elif method != "scan":
        raise ValueError(f"unknown autophase method {method!r} (scan, peaks, acme)")
    scale = np.abs(y).max() or 1.0

    def score(p0):
        r = (y * np.exp(1j * p0)).real / scale
        return r.sum() - 4.0 * np.abs(r[r < 0]).sum()

    phis = np.linspace(-np.pi, np.pi, 1441)
    best = phis[int(np.argmax([score(p) for p in phis]))]
    from scipy.optimize import minimize_scalar

    step = phis[1] - phis[0]
    res = minimize_scalar(lambda v: -score(v), bounds=(best - step, best + step),
                          method="bounded", options={"xatol": 1e-6})
    return _wrap_deg(-np.rad2deg(float(res.x))), 0.0


def _phase_from_peaks(y: np.ndarray) -> tuple[float, float] | None:
    """(q0, q1) radians with y * exp(i (q0 + q1 (j/n - 0.5))) in absorption
    at every separated line; None with fewer than two lines."""
    from scipy.signal import find_peaks

    a = np.abs(y)
    n = a.size
    if n < 8 or not a.max():
        return None
    idx, _ = find_peaks(a, height=0.1 * a.max(), prominence=0.1 * a.max())
    u, ph, w = [], [], []
    for i in idx:
        half = 0.5 * a[i]
        lo = i
        while lo > 0 and a[lo - 1] > half:
            lo -= 1
        hi = i
        while hi < n - 1 and a[hi + 1] > half:
            hi += 1
        h = min(i - lo, hi - i)
        if h < 1:
            continue
        z = y[i - h:i + h + 1].sum()
        # a neighbour's tail is smooth across this window but not odd about
        # it: remove the straight complex background through two points
        # symmetric about the line (its own dispersion there is odd and its
        # absorption only lowers |z|), which took a 17-degree p1 error from
        # two Lorentzians 1.2 FWHM-ratios apart down to about a degree
        d = min(3 * h, i, n - 1 - i)
        if d > h:
            z = z - (2 * h + 1) * 0.5 * (y[i - d] + y[i + d])
        u.append(i / n - 0.5)
        ph.append(-float(np.angle(z)))
        w.append(float(abs(z)))
    if len(u) < 2 or np.ptp(u) < 2.0 / n:
        return None
    o = np.argsort(u)
    u, ph, w = np.asarray(u)[o], np.unwrap(np.asarray(ph)[o]), np.asarray(w)[o]
    q1, q0 = np.polyfit(u, ph, 1, w=np.sqrt(w))
    return float(q0), float(q1)


def default_fcor(meta: dict | None) -> float:
    """The first-point factor a fid needs before the transform: 1.0 for a
    Bruker fid whose digital filter was removed (its first point is the
    filter's half-height step, already about half weight; TopSpin's FCOR acts
    on the precursor point, which is ~0), 0.5 for a fid whose first point is
    the true t = 0 sample (no group delay: analog or converted Bruker data,
    Varian). FCOR 0.5 on filtered fids put a negative baseline under the
    spectrum and took 2-20 % off the areas (finding 16#2 of
    paper/measurements/audit20)."""
    try:
        return 1.0 if float((meta or {}).get("group_delay") or 0.0) > 0 else 0.5
    except (TypeError, ValueError):
        return 0.5


def op_autophase(s: Spectrum1D, method: str = "scan") -> Spectrum1D:
    """Automatic phasing: :func:`autophase_angles` applied as a phase step
    about the spectrum centre. Kept as a recorded op for older recipes; the
    desktop resolves it into an explicit ``phase`` step before recording
    (:func:`resolve_autophase`)."""
    p0, p1 = autophase_angles(s, method)
    return op_phase(s, p0, p1, pivot_frac=0.5)


def resolve_autophase(s: Spectrum1D, ops: list, pivot_frac: float = 0.5,
                      ) -> tuple[list, list]:
    """Replace every ``{"op": "autophase"}`` in ``ops`` by the explicit
    ``phase`` step it stands for, evaluated on the spectrum as it is at
    that point of the chain, about ``pivot_frac`` (the phase controls'
    pivot). A step that directly follows a ``phase`` step about the same
    pivot is folded into it (angles add), so the chain reads like the
    controls. Returns ``(new_ops, folds)`` with one ``(p0, p1)`` per resolved
    step; ``s`` is left untouched (the chain runs on a copy). An opaque
    autophase step in the recipe is invisible to the processing panel: its
    next live tick re-emitted the widgets' phase on the raw spectrum and the
    line snapped back -- 'autophase does not stick'."""
    if not any(o.get("op") == "autophase" for o in ops):
        return list(ops), []
    import dataclasses

    def fresh():
        return dataclasses.replace(s, y=np.array(s.y, copy=True),
                                   x_ppm=(None if s.x_ppm is None
                                          else np.array(s.x_ppm, copy=True)))

    out: list[dict] = []
    folds: list[tuple[float, float]] = []
    w = fresh()
    for step in ops:
        if step.get("op") != "autophase":
            out.append(dict(step))
            w = apply(w, [step])
            continue
        p0c, p1c = autophase_angles(w, step.get("method", "scan"))
        # centre-pivot -> the controls' pivot:  p0 + p1*(0.5-idx)
        #   = [p0 + p1*(0.5-f)] + p1*(f-idx)
        p0 = _wrap_deg(p0c + p1c * (0.5 - float(pivot_frac)))
        p1 = p1c
        j = _phase_slot(out, float(pivot_frac))
        if j is not None and out[j].get("op") == "phase":
            out[j]["p0"] = _wrap_deg(float(out[j].get("p0", 0.0)) + p0)
            out[j]["p1"] = float(out[j].get("p1", 0.0)) + p1
        else:
            new = {"op": "phase", "p0": p0, "p1": p1,
                   "pivot_frac": float(pivot_frac)}
            if j is None:
                out.append(new)
            else:
                out.insert(j, new)
        folds.append((p0, p1))
        # the phase now sits where the controls keep it (possibly ahead of a
        # baseline the angles were measured after); re-run the chain so a
        # later autophase sees exactly what the recorded chain produces
        w = apply(fresh(), out)
    return out, folds


#: frequency-domain steps a resolved phase may move ahead of: they act on
#: the real part and the processing panel always emits its phase BEFORE the
#: steps it merely carries, so putting the phase there keeps the recorded
#: chain equal to what the panel's next live tick re-emits
_PHASE_FOLD_THROUGH = frozenset({
    "baseline", "iterbaseline", "pybaseline", "flat_baseline", "twopoint_bg",
    "subtract_avg", "scale", "offset", "normalize", "sr",
})


def _phase_slot(out: list, pivot_frac: float):
    """Where a resolved autophase belongs in ``out``: the index of the last
    ``phase`` step about the same pivot when only fold-through steps follow
    it (the angles are ADDED there), else the index just after the last step
    that is not a fold-through one (a new phase step is INSERTED there),
    else None (append). The processing panel can show one phase step and
    emits it right after the transform / Hilbert block; a chain recorded in
    any other order is re-emitted differently on the next slider nudge."""
    i = len(out) - 1
    while i >= 0 and out[i].get("op") in _PHASE_FOLD_THROUGH:
        i -= 1
    if i < 0:
        return 0 if out else None
    if (out[i].get("op") == "phase"
            and float(out[i].get("pivot_frac", 0.5)) == float(pivot_frac)):
        return i
    return i + 1 if i + 1 < len(out) else None


def op_baseline(s: Spectrum1D, order: int = 3, k_clip: float = 1.5,
                iterations: int = 10) -> Spectrum1D:
    """Polynomial baseline by iterative asymmetric clipping.

    Fit a polynomial to all points, discard points sticking up more than
    k_clip*sigma above it (i.e. the peaks), refit, repeat until stable --
    the standard automatic baseline used by most NMR software.
    """
    if s.domain != "freq":
        raise ValueError("baseline correction needs frequency-domain data")
    y = s.y.real
    t = np.linspace(-1.0, 1.0, y.size)          # conditioned abscissa
    mask = np.ones(y.size, dtype=bool)
    base = np.zeros_like(y)
    for _ in range(iterations):
        coeffs = np.polynomial.polynomial.polyfit(t[mask], y[mask], order)
        base = np.polynomial.polynomial.polyval(t, coeffs)
        r = y - base
        sigma = r[mask].std() or 1.0
        new_mask = (r < k_clip * sigma) & (r > -4.0 * sigma)
        if new_mask.sum() < (order + 1) * 3 or (new_mask == mask).all():
            break
        mask = new_mask
    s.y = (y - base) + 1j * s.y.imag
    return s


def op_iterbaseline(s: Spectrum1D, dead_time_pts: int = 0,
                    smoothness: float = 1.0, threshold_factor: float = 1.0,
                    max_iter: int = 60) -> Spectrum1D:
    """Iterative baseline correction for dead-time-truncated spectra.

    Adaptation of Yon, Fayon, Massiot & Sarou-Kanian, Solid State Nucl. Magn.
    Reson. 110, 101699 (2020) (github.com/maximeYon/Baseline_Corrector): an
    iterative histogram-thresholded smoothing baseline, optionally restricted to
    broad (dead-time) components in the time domain. Use it when a polynomial
    baseline fails on a rolling baseline from receiver dead time. Set
    `dead_time_pts` ~ 2*DE/DW to enable the time-domain restriction.
    """
    if s.domain != "freq":
        raise ValueError("baseline correction needs frequency-domain data")
    from larmor.baseline import iterative_baseline

    res = iterative_baseline(
        s.y.real, x=s.x_ppm, dead_time_pts=int(dead_time_pts),
        smoothness=float(smoothness), threshold_factor=float(threshold_factor),
        max_iter=int(max_iter))
    s.y = res.corrected + 1j * s.y.imag
    return s


def op_pybaseline(s: Spectrum1D, method: str = "arpls", **params) -> Spectrum1D:
    """Baseline correction by a pybaselines algorithm (Erb 2022).

    ``method`` is a key of ``larmor.pybaseline.METHODS`` (arpls, asls,
    airpls, iarpls, drpls, aspls, modpoly, imodpoly, penalized_poly, snip,
    rolling_ball, mor, mormol) and ``params`` its parameters exactly as the
    dialog recorded them -- ``larmor.pybaseline.compute`` validates both and
    fills the length-scaled defaults for any left out. The baseline is
    subtracted from the real part and the imaginary part is kept, like
    op_baseline, so a later phase step still works.
    """
    if s.domain != "freq":
        raise ValueError("baseline correction needs frequency-domain data")
    from larmor.pybaseline import compute

    base = compute(s.x_ppm, s.y.real, method, **params)
    s.y = (s.y.real - base) + 1j * s.y.imag
    return s


def op_flat_baseline(s: Spectrum1D, edge_frac: float = 0.05) -> Spectrum1D:
    """Flat baseline: subtract the median of the two spectrum edges (a quick
    DC-offset correction when the baseline is genuinely flat, not rolling).
    `edge_frac` of the points at each end are pooled for the median."""
    if s.domain != "freq":
        raise ValueError("baseline correction needs frequency-domain data")
    y = s.y.real
    n = max(3, int(y.size * edge_frac))
    level = float(np.median(np.concatenate([y[:n], y[-n:]])))
    s.y = (y - level) + 1j * s.y.imag
    return s


def op_lp(s: Spectrum1D, n_predict: int = 0, n_coeff: int = 16,
          mode: str = "forward", n_replace: int = 0) -> Spectrum1D:
    """Linear prediction (Burg-style autoregression on the analytic fid).

    mode "forward": extend the fid by `n_predict` points -- recovers
        resolution lost to truncation (ssNake lpsvd / TopSpin LPfr).
    mode "backward": rebuild the FIRST `n_replace` points -- repairs
        receiver dead-time distortion (the usual cause of a rolling
        baseline that no polynomial can fix).
    """
    _need_time(s, "lp")
    y = s.y
    if y.size <= n_coeff * 2:
        raise ValueError("fid too short for the requested LP order")

    def ar_coeffs(sig: np.ndarray, order: int) -> np.ndarray:
        # least-squares AR: sig[n] = sum_k a[k] * sig[n-1-k]
        rows = sig.size - order
        A = np.empty((rows, order), dtype=complex)
        for k in range(order):
            A[:, k] = sig[order - 1 - k: order - 1 - k + rows]
        b = sig[order:order + rows]
        a, *_ = np.linalg.lstsq(A, b, rcond=None)
        return a

    if mode == "forward":
        if n_predict <= 0:
            return s
        a = ar_coeffs(y, n_coeff)
        out = list(y)
        for _ in range(n_predict):
            nxt = np.dot(a, np.array(out[-1:-n_coeff - 1:-1]))
            out.append(nxt)
        s.y = np.array(out)
        return s

    if mode == "backward":
        if n_replace <= 0:
            return s
        # predict forward on the time-reversed GOOD part: that extrapolates
        # backwards in real time, into the dead-time-corrupted first points
        good = y[n_replace:]
        if good.size <= n_coeff * 2:
            raise ValueError("not enough good points left for backward LP")
        rev = good[::-1]
        a = ar_coeffs(rev, n_coeff)
        out = list(rev)
        for _ in range(n_replace):
            out.append(np.dot(a, np.array(out[-1:-n_coeff - 1:-1])))
        rebuilt_head = np.array(out[-n_replace:])[::-1]
        s.y = np.concatenate([rebuilt_head, good])
        return s

    raise ValueError(f"unknown lp mode {mode!r} (forward|backward)")


def op_swap_echo(s: Spectrum1D, point: int) -> Spectrum1D:
    """Rotate the fid so the echo top becomes the first point (ssNake
    swapEcho) -- the standard whole-echo preparation."""
    _need_time(s, "swap_echo")
    p = int(point)
    if not (0 < p < s.y.size):
        raise ValueError("echo top must be inside the fid")
    s.y = np.concatenate([s.y[p:], s.y[:p]])
    s.whole_echo = True
    s.echo_npos = s.y.size - p
    return s


def op_echo_apodize(s: Spectrum1D, lb_hz: float = 0.0) -> Spectrum1D:
    """Symmetric apodization about the echo top for whole-echo data: the
    window decays away from BOTH ends (ssNake wholeEcho)."""
    _need_time(s, "echo_apodize")
    # circular |t| about the echo top (index 0): point n-1 is one dwell
    # BEFORE the top, so it carries the weight of point 1. Before 0.17 it
    # carried the weight of point 0 (min(t, t[::-1])), one point off.
    was = s.whole_echo
    s.whole_echo = True
    t_sym = _window_t(s)
    s.whole_echo = was
    s.y = s.y * np.exp(-np.pi * lb_hz * t_sym)
    return s


def op_sr(s: Spectrum1D, sr_hz: float = 0.0) -> Spectrum1D:
    """TopSpin SR (spectral reference): shift the ppm axis by SR/SFO1."""
    if s.domain != "freq":
        raise ValueError("sr applies to the frequency domain")
    if s.sfo1_MHz:
        s.x_ppm = s.x_ppm + sr_hz / s.sfo1_MHz
    return s


def op_magnitude(s: Spectrum1D) -> Spectrum1D:
    """Magnitude spectrum (phase-insensitive)."""
    if s.domain != "freq":
        raise ValueError("magnitude applies to the frequency domain")
    s.y = np.abs(s.y) + 0j
    return s


def op_hilbert(s: Spectrum1D) -> Spectrum1D:
    """Rebuild the imaginary part from a real-only spectrum (e.g. TopSpin 1r)
    so that phase correction becomes possible (ssNake's Hilbert)."""
    if s.domain != "freq":
        raise ValueError("hilbert applies to the frequency domain")
    from scipy.signal import hilbert as _hilbert

    real = s.y.real
    # a DC offset (uncorrected first fid point) has no dispersive partner and
    # corrupts the reconstruction: remove it from H, keep it in the real part
    dc = float(np.median(np.concatenate([real[:real.size // 20 or 1],
                                         real[-(real.size // 20 or 1):]])))
    analytic = _hilbert(real - dc)
    s.y = (analytic.conj() + dc)   # real preserved, imag = -H(real - dc)
    return s


def op_extract(s: Spectrum1D, hi_ppm: float, lo_ppm: float) -> Spectrum1D:
    """Keep only a ppm region (ssNake extract)."""
    if s.domain != "freq":
        raise ValueError("extract applies to the frequency domain")
    sel = (s.x_ppm >= min(hi_ppm, lo_ppm)) & (s.x_ppm <= max(hi_ppm, lo_ppm))
    if sel.sum() < 2:
        raise ValueError("extract region contains no data")
    s.x_ppm, s.y = s.x_ppm[sel], s.y[sel]
    # the spectral width is that of the region now: a later ift (and any
    # window applied in the time domain after it) must use the dwell time of
    # these points, not of the spectrum they were cut from. Until 0.17 the old
    # width stayed, so a 1 Hz line broadening after extract + ift was applied
    # as (old SW / new SW) Hz.
    if s.sw_Hz > 0:
        s.sw_Hz = _axis_sw_hz(s)
    return s


def _axis_sw_hz(s: Spectrum1D) -> float:
    """Spectral width implied by the ppm axis: point spacing x points x SF, the
    same rule op_ift uses for a spectrum that carries none (0.0 without a
    Larmor frequency, which makes op_ift derive it or refuse)."""
    x = np.asarray(s.x_ppm, float)
    if x.size < 2 or not s.sfo1_MHz > 0:
        return 0.0
    return abs(float(x[-1]) - float(x[0])) / (x.size - 1) * x.size * s.sfo1_MHz


def wurst_profile(ppm: "np.ndarray", sfo1_MHz: float, centre_ppm: float,
                  sweep_kHz: float, n: float = 80.0,
                  floor: float = 0.10) -> "np.ndarray":
    """Amplitude weighting a WURST-N sweep imprints across its band.

    A linear chirp visits each frequency at one moment of the pulse, so the
    frequency-domain weighting IS the pulse's amplitude envelope read at
    that moment: WURST-N has A(t) = 1 - |cos(pi t / tau_p)|^N, t in
    [0, tau_p], which maps to W(nu) = 1 - |cos(pi f)|^N with f the
    fractional position of nu across the sweep. Outside the sweep, and
    wherever W falls below ``floor`` (relative), the returned profile is
    clamped to ``floor`` -- dividing by less would amplify noise, not signal.
    For large N (WURST-80 is typical) the profile is near-flat over ~90 % of
    the band and only the outer edges are corrected.
    """
    x = np.asarray(ppm, float)
    if sfo1_MHz <= 0 or sweep_kHz <= 0:
        return np.ones_like(x)
    half_ppm = (sweep_kHz * 1e3 / 2.0) / sfo1_MHz
    f = (x - (centre_ppm - half_ppm)) / (2.0 * half_ppm)   # 0..1 across sweep
    w = 1.0 - np.abs(np.cos(np.pi * np.clip(f, 0.0, 1.0))) ** float(n)
    w[(f < 0.0) | (f > 1.0)] = 0.0
    floor = float(np.clip(floor, 1e-3, 1.0))
    return np.maximum(w, floor)


def op_wurst_correct(s: Spectrum1D, centre_ppm: float, sweep_kHz: float,
                     n: float = 80.0, floor: float = 0.10) -> Spectrum1D:
    """Divide out the WURST/chirp excitation profile (see wurst_profile), so
    intensities across a swept-excitation wideline pattern (WCPMG and
    friends) are comparable and quantification means something. LARMOR
    already fits the QUADRATIC PHASE such a sweep imprints (autophase p2);
    this is the amplitude half of the same physics. Frequency domain only."""
    if s.domain != "freq" or s.x_ppm is None:
        raise ValueError("wurst_correct applies to a frequency-domain "
                         "spectrum")
    w = wurst_profile(s.x_ppm, s.sfo1_MHz, centre_ppm, sweep_kHz,
                      n=n, floor=floor)
    s.y = s.y / w
    return s


def op_scale(s: Spectrum1D, factor: float = 1.0) -> Spectrum1D:
    s.y = s.y * factor
    return s


def op_twopoint_bg(s: Spectrum1D, x1: float, y1: float, x2: float, y2: float
                   ) -> Spectrum1D:
    """Subtract the straight line through two user-picked points — a flat or
    tilted 2-point linear background, extrapolated across the whole spectrum
    (dmfit-style; the manual pick tool in the app and the batch dialog)."""
    if s.domain != "freq" or s.x_ppm is None:
        raise ValueError("2-point background needs frequency-domain data")
    if abs(x2 - x1) < 1e-12:
        raise ValueError("the two background points must be at different positions")
    m = (y2 - y1) / (x2 - x1)
    base = m * (s.x_ppm - x1) + y1
    s.y = s.y - base
    return s


def op_subtract_avg(s: Spectrum1D, hi_ppm: float | None = None,
                    lo_ppm: float | None = None) -> Spectrum1D:
    """Subtract the mean of a (signal-free) region — a DC/offset correction
    (ssNake 'Subtract Averages'). Defaults to the outer 10% edges."""
    if s.domain != "freq":
        raise ValueError("subtract-averages applies to the frequency domain")
    if hi_ppm is not None and lo_ppm is not None:
        sel = (s.x_ppm >= min(hi_ppm, lo_ppm)) & (s.x_ppm <= max(hi_ppm, lo_ppm))
    else:
        e = max(3, s.y.size // 10)
        sel = np.zeros(s.y.size, bool); sel[:e] = True; sel[-e:] = True
    s.y = s.y - np.mean(s.y[sel].real)
    return s


def op_scale_sw(s: Spectrum1D, factor: float = 1.0) -> Spectrum1D:
    """Scale the spectral width / ppm axis about its centre (ssNake 'Scale SW')
    — a stretch used to correct a mis-set SW or overlay mismatched axes."""
    if s.domain != "freq" or s.x_ppm is None:
        raise ValueError("scale-SW applies to a frequency-domain spectrum")
    c = 0.5 * (float(s.x_ppm[0]) + float(s.x_ppm[-1]))
    s.x_ppm = c + (s.x_ppm - c) * factor
    if s.sw_Hz > 0:                       # the width scales with the axis
        s.sw_Hz = s.sw_Hz * abs(factor)
    return s


def op_ift(s: Spectrum1D) -> Spectrum1D:
    """Inverse Fourier transform back to the time domain (ssNake Toggle
    Time/Frequency) so you can re-apodize / reprocess.

    Works on a processed spectrum too (TopSpin 1r, CSV): a descending axis is
    reversed first (ifftshift assumes the ascending grid op_ft produces), the
    spectral width is derived from the axis when the spectrum carries none
    (`sw_Hz = dx * n * sfo1`, which needs the Larmor frequency), and the axis
    is parked in `x_ppm_hold` so the next op_ft restores it exactly instead
    of rebuilding a grid about 0 ppm. A real-only spectrum should go through
    `hilbert` first: its ift is two-sided (hermitian), and a one-sided window
    on it gives a dispersive line.
    """
    if s.domain != "freq":
        raise ValueError("inverse FT needs frequency-domain data")
    y = np.asarray(s.y, complex)
    x = None if s.x_ppm is None else np.asarray(s.x_ppm, float)
    if x is not None and x.size > 1 and x[-1] < x[0]:
        x, y = x[::-1].copy(), y[::-1]
    if not s.sw_Hz > 0:
        if x is None or x.size < 2:
            raise ValueError("inverse FT needs a spectral width or a ppm axis")
        if not s.sfo1_MHz > 0:
            raise ValueError(
                "inverse FT of a processed spectrum needs the Larmor frequency "
                "— set it in Process ▸ Experiment parameters")
        n = x.size
        dx = abs(float(x[-1]) - float(x[0])) / max(n - 1, 1)
        s.sw_Hz = dx * n * s.sfo1_MHz
    s.x_ppm_hold = None if x is None else x.copy()
    s.y = np.fft.ifft(np.fft.ifftshift(y))          # inverse of fftshift(fft)
    s.x_ppm = None
    s.domain = "time"
    return s


def op_real(s: Spectrum1D) -> Spectrum1D:
    s.y = s.y.real + 0j
    return s


def op_imag(s: Spectrum1D) -> Spectrum1D:
    s.y = s.y.imag + 0j
    return s


def op_conj(s: Spectrum1D) -> Spectrum1D:
    """Complex conjugate — reverses the spectral sense (ssNake)."""
    s.y = np.conj(s.y)
    return s


def op_offset(s: Spectrum1D, value: float = 0.0) -> Spectrum1D:
    s.y = s.y + value
    return s


def op_normalize(s: Spectrum1D, hi_ppm: float | None = None,
                 lo_ppm: float | None = None) -> Spectrum1D:
    """Peak-normalize to 1, optionally inside a window (NMRVEW norm_0_to_1)."""
    if s.domain != "freq":
        raise ValueError("normalize applies to the frequency domain")
    if hi_ppm is not None and lo_ppm is not None:
        sel = (s.x_ppm >= min(hi_ppm, lo_ppm)) & (s.x_ppm <= max(hi_ppm, lo_ppm))
    else:
        sel = np.ones(s.y.shape, bool)
    peak = np.abs(s.y[sel].real).max() or 1.0
    s.y = s.y / peak
    return s


def combine(a: Spectrum1D, b: Spectrum1D, op: str = "subtract",
            scale: float = 1.0) -> Spectrum1D:
    """Spectra algebra on a common axis (dmfit Dual / background removal).

    b is interpolated onto a's ppm axis, so the two need not share a grid.
    """
    if a.domain != "freq" or b.domain != "freq":
        raise ValueError("algebra needs two frequency-domain spectra")
    bi = np.interp(a.x_ppm, b.x_ppm, b.y.real, left=0.0, right=0.0) + \
        1j * np.interp(a.x_ppm, b.x_ppm, b.y.imag, left=0.0, right=0.0)
    bi = bi * scale
    if op == "subtract":
        y = a.y - bi
    elif op == "add":
        y = a.y + bi
    elif op == "multiply":
        y = a.y * bi
    elif op == "divide":
        y = np.divide(a.y, bi, out=np.zeros_like(a.y), where=np.abs(bi) > 1e-12)
    else:
        raise ValueError(f"unknown algebra op {op!r}")
    return Spectrum1D(x_ppm=a.x_ppm.copy(), y=y, sfo1_MHz=a.sfo1_MHz,
                      sw_Hz=a.sw_Hz, domain="freq")


def align(a: Spectrum1D, b: Spectrum1D, hi_ppm: float | None = None,
          lo_ppm: float | None = None) -> float:
    """ppm shift TO APPLY TO b so it lands on a (ssNake align).

    Cross-correlation of the real parts. Apply the result with
    op_sr(b, shift * b.sfo1_MHz), or add it to b.x_ppm.
    """
    x = a.x_ppm
    ya = a.y.real
    yb = np.interp(x, b.x_ppm, b.y.real, left=0.0, right=0.0)
    if hi_ppm is not None and lo_ppm is not None:
        sel = (x >= min(hi_ppm, lo_ppm)) & (x <= max(hi_ppm, lo_ppm))
        x, ya, yb = x[sel], ya[sel], yb[sel]
    ya = ya - ya.mean()
    yb = yb - yb.mean()
    corr = np.correlate(ya, yb, mode="full")
    # lag maximizing sum(ya[n] * yb[n - lag]) is (peak_a - peak_b) in points,
    # which is exactly the displacement b must undergo to reach a
    lag = int(np.argmax(corr)) - (len(yb) - 1)
    dppm = float(np.mean(np.diff(x)))
    return lag * dppm


def pick_peaks(x_ppm: np.ndarray, y: np.ndarray, threshold_frac: float = 0.05,
               min_sep_ppm: float = 0.0) -> list[dict]:
    """Peak picking with parabolic sub-point interpolation.

    Returns [{"ppm":…, "height":…, "fwhm_ppm":…}] sorted by descending height
    -- directly usable to seed one line per peak.
    """
    y = np.asarray(y, float)
    order = np.argsort(x_ppm)
    x, yy = np.asarray(x_ppm)[order], y[order]
    thr = threshold_frac * float(np.abs(yy).max() or 1.0)
    peaks = []
    for i in range(1, len(yy) - 1):
        if yy[i] < thr or not (yy[i] >= yy[i - 1] and yy[i] >= yy[i + 1]):
            continue
        # parabolic vertex through the three points
        d = yy[i - 1] - 2 * yy[i] + yy[i + 1]
        delta = 0.5 * (yy[i - 1] - yy[i + 1]) / d if d else 0.0
        dx = float(np.mean(np.diff(x)))
        ppm = float(x[i] + delta * dx)
        height = float(yy[i] - 0.25 * (yy[i - 1] - yy[i + 1]) * delta)
        # local FWHM by walking down to half height
        half = height / 2.0
        li = i
        while li > 0 and yy[li] > half:
            li -= 1
        ri = i
        while ri < len(yy) - 1 and yy[ri] > half:
            ri += 1
        peaks.append({"ppm": ppm, "height": height,
                      "fwhm_ppm": float(abs(x[ri] - x[li])) or abs(dx)})
    peaks.sort(key=lambda p: -p["height"])
    if min_sep_ppm > 0:
        kept: list[dict] = []
        for p in peaks:
            if all(abs(p["ppm"] - q["ppm"]) >= min_sep_ppm for q in kept):
                kept.append(p)
        peaks = kept
    return peaks


OPS = {
    # time domain
    "em": op_em,
    "gm": op_gm,
    "sine": op_sine,
    "traf": op_traf,
    "tdeff": op_tdeff,
    "shift_fid": op_shift_fid,
    "fcor": op_fcor,
    "zf": op_zf,
    "lp": op_lp,
    "swap_echo": op_swap_echo,
    "echo_apodize": op_echo_apodize,
    "ft": op_ft,
    # frequency domain
    "phase": op_phase,
    "wurst_correct": op_wurst_correct,
    "autophase": op_autophase,
    "baseline": op_baseline,
    "iterbaseline": op_iterbaseline,
    "pybaseline": op_pybaseline,
    "flat_baseline": op_flat_baseline,
    "twopoint_bg": op_twopoint_bg,
    "sr": op_sr,
    "magnitude": op_magnitude,
    "hilbert": op_hilbert,
    "extract": op_extract,
    "scale": op_scale,
    "offset": op_offset,
    "normalize": op_normalize,
    "subtract_avg": op_subtract_avg,
    "scale_sw": op_scale_sw,
    "ift": op_ift,
    "real": op_real,
    "imag": op_imag,
    "conj": op_conj,
}

#: the ops that refuse frequency-domain input: every op guarded by _need_time,
#: plus ft itself. The single truth for "this chain needs a time-domain start"
#: (loader.apply_processing, the desktop's processing panel). Must stay a
#: subset of OPS -- pinned by tests/test_processing_ops.py.
TIME_DOMAIN_OPS = frozenset({
    "em", "gm", "sine", "traf", "tdeff", "shift_fid", "fcor", "zf", "lp",
    "swap_echo", "echo_apodize", "ft",
})

#: ops that work in either domain and therefore say nothing about where a
#: chain starts
DOMAIN_AGNOSTIC_OPS = frozenset({"scale", "offset", "real", "imag", "conj"})

#: display channels of a complex spectrum or fid (see channel_view)
CHANNELS = ("real", "imag", "magnitude")


def chain_start_domain(ops: list[dict] | None) -> str:
    """Which input a recorded chain needs: "time" (a raw fid) or "freq".

    Walks the chain in order; the first op that restricts the domain decides
    -- a time-domain op (TIME_DOMAIN_OPS) means the raw fid, any other
    registered, non-agnostic op (ift, hilbert, phase, baseline, ...) means a
    processed spectrum, so `[hilbert, ift, em, ft]` replays from the processed
    arrays while `[em, ft]` needs the fid. Empty or all-agnostic: "freq".
    """
    for step in ops or []:
        name = step.get("op")
        if name in TIME_DOMAIN_OPS:
            return "time"
        if name in OPS and name not in DOMAIN_AGNOSTIC_OPS:
            return "freq"
    return "freq"


def channel_view(y: np.ndarray, channel: str) -> np.ndarray:
    """One real-valued display channel of complex data: "real", "imag" or
    "magnitude" (|y|). A projection for display -- unlike op_real / op_imag /
    op_magnitude it changes nothing in the pipeline."""
    y = np.asarray(y)
    if channel == "real":
        return np.real(y).astype(float, copy=False)
    if channel == "imag":
        return np.imag(y).astype(float, copy=False)
    if channel == "magnitude":
        return np.abs(y).astype(float, copy=False)
    raise ValueError(f"unknown display channel {channel!r} (valid: {CHANNELS})")


def apply(s: Spectrum1D, ops: list[dict]) -> Spectrum1D:
    """Apply an ordered list of {"op": name, ...kwargs} steps."""
    for step in ops:
        step = dict(step)
        name = step.pop("op")
        if name not in OPS:
            raise ValueError(f"unknown processing op {name!r} "
                             f"(valid: {sorted(OPS)})")
        s = OPS[name](s, **step)
    return s
