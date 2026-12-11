"""Quadrupolar models: Czjzek distributions and discrete second-order CT sites.

All share the same physics engine (mrsimulator BlochDecayCTSpectrum):
  - czjzek reweights a precomputed (Cq, eta) kernel -- fast in fits
  - czjzek_d: the same kernel with Czjzek's dimensionality d as a parameter
    (d = 5 == czjzek == Le Caer & Brand's Gaussian Isotropic Model; dmfit
    CzSimple's <d>)
  - czjzek_corr: d = 5 weights, each C_Q group translated by a linear
    (delta_iso, C_Q) correlation about the mean C_Q (slope 0 == czjzek)
  - ext_czjzek / amorphous: other reweightings of the same kernel
  - quad_ct etc. simulate one site on demand with an LRU cache -- exact in Cq/eta
"""
from __future__ import annotations

import numpy as np

from larmor.models.base import (Model, ParamDef, SimContext, register,
                                 site_data_window)
#: upper bound offered for a discrete Cq. 40 MHz was arbitrary and too low
#: for the heavy quadrupolar halides this program is used on -- a real 81Br
#: glass needs ~34 MHz, so the old ceiling sat right on top of the answer.
CQ_MAX_MHZ = 120.0

from larmor.models.analytic import FWHM_TO_SIGMA


def _clamp_fwhm(x: np.ndarray, fwhm_ppm: float) -> float:
    """A Gaussian broadening is never wider than the axis it is applied on.

    The optimiser's trial steps are not physical: scipy's trust-region
    (least_squares "trf") opens its first radius at the largest parameter
    magnitude -- the AMPLITUDE, ~3e6 on a Bruker spectrum -- so the first
    step can move a width by that much. Measured on the 27Al example with a
    czjzek_corr line and five linked sideband copies: the second residual
    evaluation asked for dCS = 3.15e6 ppm, a 2.4-million-point Gaussian on a
    2560-point axis, and gaussian_filter1d (cost ~ npts x 8 sigma) ran for
    more than 40 minutes on ONE evaluation -- the "long to compute" report,
    and why Stop could not get a word in. A broadening wider than the axis
    is already a flat smear that _finish renormalises to a plateau; clamping
    it to the axis span leaves that outcome and every physical width (a
    fraction of the span) untouched, and bounds one evaluation to
    ~4 npts^2 operations (~20 ms at 2560 points)."""
    if x.size < 2:
        return fwhm_ppm
    return min(float(fwhm_ppm), abs(float(x[-1]) - float(x[0])))


def _gauss_blur(y: np.ndarray, sigma_pts: float) -> np.ndarray:
    """Gaussian convolution with zero-padded edges, the same kernel as
    scipy.ndimage.gaussian_filter1d(mode="constant", truncate=4) (agreement
    1e-15 measured); through an FFT when the kernel is wide, where the direct
    filter costs 58 ms on 32768 points at sigma 500 against 2 ms."""
    from scipy.ndimage import gaussian_filter1d   # deferred: startup cost
    if sigma_pts <= 20.0:
        return gaussian_filter1d(y, sigma_pts, mode="constant")
    from scipy.signal import fftconvolve
    r = int(4.0 * sigma_pts + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_pts) ** 2)
    out = fftconvolve(y, k / k.sum(), mode="full")[r:r + y.size]
    return out


def _broaden_shift(x: np.ndarray, y: np.ndarray, pos_ppm: float,
                   fwhm_ppm: float) -> np.ndarray:
    """Translate a delta_iso=0 lineshape to pos ON ITS OWN GRID and apply
    Gaussian broadening. Only right when the grid holds both the pattern and
    the translated pattern; the renders use _broaden + _at_points instead."""
    y = np.interp(x - pos_ppm, x, y, left=0.0, right=0.0)
    return _broaden(x, y, fwhm_ppm)


def _broaden(x: np.ndarray, y: np.ndarray, fwhm_ppm: float) -> np.ndarray:
    """Gaussian broadening of ``y`` sampled on the uniform axis ``x``."""
    dppm = abs(x[1] - x[0])
    sigma_pts = _clamp_fwhm(x, fwhm_ppm) * FWHM_TO_SIGMA / dppm
    if sigma_pts > 0.05:
        y = _gauss_blur(y, sigma_pts)
    return y


def _at_points(xs: np.ndarray, y: np.ndarray, pos_ppm: float, amplitude: float,
               x_out: np.ndarray) -> np.ndarray:
    """A delta_iso = 0 pattern ``y`` (on the ascending grid ``xs``) placed at
    ``pos_ppm``, scaled to peak height ``amplitude`` and evaluated at
    ``x_out``: y(x_out - pos), one linear interpolation, zero beyond the grid.
    Translating on the simulation grid first and interpolating onto x_out
    afterwards (until 0.17) needed a grid that held the DATA as well as the
    pattern; a grid centred on 0 ppm (models.base.site_sim_half_width) does not
    hold data far from 0 ppm."""
    peak = float(np.max(y)) if np.size(y) else 0.0
    out = np.interp(np.asarray(x_out, float) - float(pos_ppm), xs, y,
                    left=0.0, right=0.0)
    return amplitude * (out / peak) if peak > 0 else out


def _czjzek_fwhm(v: dict) -> float:
    """Total 1D Gaussian broadening: the isotropic-shift distribution (dmfit's
    dCS) and the round point broadening (dmfit's wid) both blur the single MAS
    dimension, so they add in quadrature.  In 2D they differ (diagonal vs
    round) -- see larmor.twod.simulate_site_2d."""
    cs = float(v.get("shift_fwhm_ppm", 0.0))
    line = float(v.get("line_fwhm_ppm", 0.0))
    return float(np.hypot(cs, line)) if line > 0.0 else cs


def _lorentz_convolve(y: np.ndarray, fwhm_pts: float) -> np.ndarray:
    """Convolve with a normalised Lorentzian of the given FWHM (in points).

    ``np.convolve(a, v, mode="same")`` returns length ``max(len(a), len(v))``,
    NOT ``len(a)`` -- if the kernel `k` (sized off `fwhm_pts`, unbounded) ever
    comes out longer than `y`, the result silently grows past `y`'s length,
    which breaks every caller's assumption that broadening preserves the
    array length (crashing downstream, e.g. `_render_amorphous`'s final
    `np.interp(ctx.x_ppm, kernel.x_ppm, y, ...)` with "fp and xp are not of
    the same length"). Real trigger: an lmfit errorbar-rescue retry step can
    push a poorly-determined FWHM parameter far outside typical values while
    probing the Jacobian -- caught fitting real 11B glass data (LARMOR
    validation pass, 2026-08). Clamp the kernel to never exceed `y`'s length;
    a Lorentzian that wide relative to the data is already a bad fit the
    optimiser should reject via the residual, not something worth crashing
    over."""
    hwhm = fwhm_pts / 2.0
    if hwhm <= 0.0 or y.size == 0:
        return y
    half = int(np.ceil(hwhm * 20.0))
    half = min(half, max(0, (y.size - 1) // 2))
    t = np.arange(-half, half + 1)
    k = 1.0 / (1.0 + (t / hwhm) ** 2)
    k /= k.sum()
    return np.convolve(y, k, mode="same")


def _broaden_shift_pv(x: np.ndarray, y: np.ndarray, pos_ppm: float,
                      gauss_fwhm_ppm: float, lor_fwhm_ppm: float,
                      gl: float) -> np.ndarray:
    """Translate to pos, then apply a Gaussian (shift distribution) and a
    pseudo-Voigt line broadening.  `gl` is dmfit's Gaus/Lor mix: gl=1 makes the
    `lor_fwhm` broadening Gaussian, gl=0 makes it Lorentzian (the Amorphous
    default).  The Gaussian shift distribution and the Gaussian part of the line
    add in quadrature; the Lorentzian part is convolved separately."""
    y = np.interp(x - pos_ppm, x, y, left=0.0, right=0.0)
    dppm = abs(x[1] - x[0])
    gl = float(np.clip(gl, 0.0, 1.0))
    lor_fwhm_ppm = max(lor_fwhm_ppm, 0.0)          # negative lb (dmfit resolution
    #                                                enhancement) is not a convolution
    g_fwhm = _clamp_fwhm(x, float(np.hypot(max(gauss_fwhm_ppm, 0.0),
                                           gl * lor_fwhm_ppm)))
    sigma_pts = g_fwhm * FWHM_TO_SIGMA / dppm
    if sigma_pts > 0.05:
        y = _gauss_blur(y, sigma_pts)
    l_fwhm = (1.0 - gl) * lor_fwhm_ppm
    if l_fwhm > 0.5 * dppm:
        y = _lorentz_convolve(y, l_fwhm / dppm)
    return y


def _gaussian_weight(grid: np.ndarray, mean: float, fwhm: float) -> np.ndarray:
    """Weights of a Gaussian(mean, fwhm) sampled on `grid`.  When the FWHM is
    below one grid step the distribution is a delta: put the weight on the two
    grid points bracketing `mean` (linear interpolation) so an off-grid mean is
    still placed accurately."""
    grid = np.asarray(grid, float)
    step = float(grid[1] - grid[0]) if grid.size > 1 else 1.0
    w = np.zeros_like(grid)
    if fwhm is None or fwhm < step:                # delta -> nearest-two interp
        mean = float(np.clip(mean, grid[0], grid[-1]))
        j = int(np.clip(np.searchsorted(grid, mean) - 1, 0, grid.size - 2))
        frac = (mean - grid[j]) / (grid[j + 1] - grid[j]) if grid.size > 1 else 0.0
        w[j] = 1.0 - frac
        w[j + 1] += frac
        return w
    sig = fwhm * FWHM_TO_SIGMA
    w = np.exp(-0.5 * ((grid - mean) / sig) ** 2)
    return w


# --------------------------------------------------------------------------
# Czjzek distribution (kernel-reweighting; kernel built once in larmor.engine)

#: how far, in units of the stored sigma, the (Cq, eta) kernel grid must reach
#: for a Czjzek family model. The stored sigma is mrsimulator's, whose
#: distribution has sigma_Cz = 2 sigma: the |Cq| marginal peaks at 3.73 sigma
#: and 21.3 % of the d = 5 mass lies beyond 5 sigma (4.5e-5 beyond 10 sigma).
#: The old 5-sigma request dropped -- and renormalised away -- a fifth of the
#: distribution whenever 5 sigma sat just under a ladder step. Shared by
#: czjzek, czjzek_d and czjzek_corr so the three ask for ONE cached kernel and
#: their identities (d = 5, slope = 0) hold exactly.
CZJZEK_KERNEL_HEADROOM = 10.0


def _kernel_for(ctx: SimContext, needed_cq_MHz: float,
                floor_MHz: float | None = None):
    """The cached (Cq, eta) CT basis covering ``ctx`` up to ``needed_cq_MHz``
    (quantised to engine.CQ_MAX_LADDER), at the engine's resolution rules.
    ``floor_MHz`` is the smallest grid ceiling (STANDARD_CQ_FLOOR_MHZ by
    default)."""
    from larmor import engine

    sw, ref = engine.kernel_window(site_data_window(ctx), ctx.larmor_MHz)
    # the ladder steps below 25 MHz belong to the narrow path, and to
    # ext_czjzek (its C_Q spread can be far below one 25 MHz node step);
    # the Czjzek family's full-window kernel keeps its historical 25 MHz floor
    floor = STANDARD_CQ_FLOOR_MHZ if floor_MHz is None else float(floor_MHz)
    cq_max = engine.kernel_cq_max(max(float(needed_cq_MHz), floor))
    return engine.build_kernel(
        ctx.nucleus, ctx.larmor_MHz, ctx.spin_rate_Hz, sw_Hz=sw,
        npts=min(engine.kernel_npts(sw), 16384),
        ref_offset_ppm=ref, cq_max_MHz=cq_max,
        n_cq=max(engine.KERNEL_SETTINGS["n_cq"],
                 int(engine.KERNEL_SETTINGS["n_cq"] * cq_max / 25.0)),
        n_eta=int(engine.KERNEL_SETTINGS["n_eta"]))


#: smallest C_Q ceiling of the full-window kernel (_kernel_for)
STANDARD_CQ_FLOOR_MHZ = 25.0

# --------------------------------------------------------------------------
# Narrow Czjzek lines (C_Q ceiling <= NARROW_CQ_MAX_MHZ)
#
# The full-window kernel spans the whole spectrum on KERNEL_SETTINGS["npts"]
# points (0.46 ppm per point for 11B at 160 MHz, 0.56 for 27Al at 130 MHz)
# and mrsimulator bins every frequency to the NEAREST point. A line whose
# quadrupolar width is a fraction of a point (dmfit CQ of a few hundred kHz)
# therefore sits wherever the grid puts it: up to half a point off, and its
# dCS Gaussian is then sampled 2-4 times per FWHM. Measured against a direct
# ensemble (paper/measurements/smallcq): 2-18 % RMSD, centroids off by up to
# 0.26 ppm, FWHM 5-34 % too large for sigma <= 0.5 MHz and dCS 1-5 ppm.
#
# For these widths the bare (delta_iso = 0, unbroadened) pattern is
# simulated on its own NARROW window around 0 ppm at NARROW_NPTS points,
# with 0 Hz on a grid point, and the dCS Gaussian is applied on an auxiliary
# grid of sigma/20 before the line is evaluated at the requested points --
# no kernel-axis sampling is left in the result. The narrow window drops
# spinning sidebands; when the weighted line would lose more than
# NARROW_MAX_LOST of its intensity that way, the full-window path is used.

#: largest C_Q ceiling (engine.CQ_MAX_LADDER step) rendered on the narrow path
NARROW_CQ_MAX_MHZ = 10.0
#: points of the narrow kernel
NARROW_NPTS = 4096
#: largest fraction of the line's intensity the narrow window may drop
#: (sidebands); above it the full-window kernel is used
NARROW_MAX_LOST = 1e-3
#: auxiliary-grid step of the Gaussian broadening, in Gaussian sigmas. At
#: 1/20 the linear deposit and the final linear interpolation each cost
#: <= 0.03 % of the peak (h^2/8 of the curvature).
_PLACE_STEP_SIGMAS = 0.05
_PLACE_MAX_POINTS = 200_000
#: half-widths of padding around a Lorentzian convolved in _place: the
#: periodic FFT wraps the tails beyond it back in, at about (2/PAD)^2 of the
#: peak (1e-4 at 200), and the line is zero beyond the padded grid, where a
#: Lorentzian is below (1/PAD)^2 of its peak
_PLACE_LOR_PAD = 200.0


def _narrow_window_ppm(nucleus: str, larmor_MHz: float, spin_rate_Hz: float,
                       cq_max_MHz: float) -> tuple[float, float]:
    """(lo, hi) ppm covering the CT pattern of every (C_Q <= cq_max, eta)
    system: multiples of the largest second-order isotropic shift (eta = 1),
    wider for a static pattern."""
    from mrsimulator.spin_system.isotope import Isotope

    i = float(Isotope(symbol=nucleus).spin)
    f = (i * (i + 1.0) - 0.75) / (i ** 2 * (2.0 * i - 1.0) ** 2)
    q = 0.075 * (cq_max_MHz / larmor_MHz) ** 2 * f * (4.0 / 3.0) * 1e6
    if spin_rate_Hz > 0:
        return -5.0 * q - 0.5, 3.0 * q + 0.5
    return -12.0 * q - 0.5, 8.0 * q + 0.5


def _narrow_kernel(ctx: SimContext, needed_cq_MHz: float):
    """The narrow kernel for ``needed_cq_MHz``, or None when the ladder step
    is above NARROW_CQ_MAX_MHZ."""
    from larmor import engine

    cq_max = engine.kernel_cq_max(float(needed_cq_MHz))
    if cq_max > NARROW_CQ_MAX_MHZ or ctx.larmor_MHz <= 0:
        return None
    lo, hi = _narrow_window_ppm(ctx.nucleus, ctx.larmor_MHz, ctx.spin_rate_Hz, cq_max)
    sw = (hi - lo) * ctx.larmor_MHz
    step = sw / NARROW_NPTS
    # 0 Hz (the kernel's delta_iso) exactly on a grid point: a near-delta
    # row lands on it instead of half a point away
    ref_hz = round(0.5 * (lo + hi) * ctx.larmor_MHz / step) * step
    return engine.build_kernel(
        ctx.nucleus, ctx.larmor_MHz, ctx.spin_rate_Hz, sw_Hz=sw,
        npts=NARROW_NPTS, ref_offset_ppm=ref_hz / ctx.larmor_MHz,
        cq_max_MHz=cq_max, n_cq=int(engine.KERNEL_SETTINGS["n_cq"]),
        n_eta=int(engine.KERNEL_SETTINGS["n_eta"]))


def _narrow_lost(kernel, w: np.ndarray) -> float:
    """Fraction of the w-weighted line outside the narrow window. Every
    (C_Q, eta) system carries the same total intensity, so a row's sum
    relative to the fullest row is the part that landed in the window."""
    frac = kernel.__dict__.get("_row_frac")
    if frac is None:
        s = np.asarray(kernel.K, float).sum(axis=1)
        frac = kernel.__dict__["_row_frac"] = s / s.max()
    return float(1.0 - (w @ frac) / w.sum())


def _place(src_ppm: np.ndarray, src_w: np.ndarray, fwhm_ppm: float,
           x_out: np.ndarray, min_sigma_ppm: float,
           lor_fwhm_ppm: float = 0.0) -> np.ndarray:
    """sum_i w_i * Gaussian(x - src_i), FWHM ``fwhm_ppm``, evaluated at
    ``x_out`` and divided by its own (continuous) maximum. A positive
    ``lor_fwhm_ppm`` also convolves with a Lorentzian of that FWHM, exactly:
    its Fourier transform exp(-pi FWHM |f|) multiplies the gridded line, on a
    grid padded by _PLACE_LOR_PAD half-widths, so no tail is truncated and
    renormalised and a Lorentzian narrower than any axis point still acts."""
    from scipy.ndimage import gaussian_filter1d   # deferred: startup cost

    keep = src_w > 1e-12 * src_w.max()
    p, w = np.asarray(src_ppm, float)[keep], np.asarray(src_w, float)[keep]
    sg = max(float(fwhm_ppm) * FWHM_TO_SIGMA, float(min_sigma_ppm))
    lor = max(float(lor_fwhm_ppm), 0.0)
    pad = 6.0 * sg + _PLACE_LOR_PAD * 0.5 * lor
    lo, hi = p.min() - pad, p.max() + pad
    h = max(_PLACE_STEP_SIGMAS * sg, (hi - lo) / _PLACE_MAX_POINTS)
    # the grid is anchored at multiples of h: its phase must not depend on
    # which sources were passed, or czjzek and czjzek_corr at slope 0 (the
    # same line, deposited row by row) would differ by the grid's own
    # discretisation (~2e-4 of the peak, measured)
    lo = np.floor(lo / h) * h
    n = int(np.ceil((hi - lo) / h)) + 2
    t = (p - lo) / h                               # linear deposit: area and
    i0 = np.floor(t).astype(int)                   # centroid kept exactly
    fr = t - i0
    acc = (np.bincount(i0, w * (1.0 - fr), minlength=n)
           + np.bincount(i0 + 1, w * fr, minlength=n))[:n]
    y = gaussian_filter1d(acc, sg / h, mode="constant", truncate=6.0)
    if lor > 0.0:
        f = np.fft.rfftfreq(n, h)                  # cycles per ppm
        y = np.fft.irfft(np.fft.rfft(y) * np.exp(-np.pi * lor * f), n)
    k = int(np.argmax(y))
    peak = y[k]
    if 0 < k < n - 1:                              # parabola through the top
        a, b, c = y[k - 1], y[k], y[k + 1]
        den = a - 2.0 * b + c
        if den < 0:
            peak = b - 0.125 * (a - c) ** 2 / den
    if peak <= 0:
        return np.zeros(np.shape(x_out))
    grid = lo + h * np.arange(n)
    return np.interp(x_out, grid, y, left=0.0, right=0.0) / peak


def _narrow_fwhm(v: dict, ctx: SimContext) -> float:
    return _clamp_fwhm(np.asarray(ctx.x_ppm, float), _czjzek_fwhm(v))


#: per-kernel memo of the (sigma[, d])-dependent reweighting, the part of a
#: Czjzek-family render that does NOT depend on position or amplitude. A
#: fit with linked spinning-sideband copies renders the same shape five or
#: six times per residual evaluation at different positions; the copies now
#: share one w @ K (czjzek, czjzek_d) or one eta-summed basis (czjzek_corr)
#: per evaluation instead of each redoing the 880 x npts multiply. The memo
#: lives on the kernel object (it dies with it; no id() reuse hazard) and
#: holds the last few entries -- a Jacobian probe alternates a handful of
#: parameter sets. Results are bit-identical: the cached array IS the array
#: the uncached render would have computed.
_REWEIGHT_MEMO_SIZE = 8


def _reweight(kernel, key: tuple, compute):
    """``compute()`` memoised on ``kernel`` under ``key``."""
    memo = kernel.__dict__.get("_reweight_memo")
    if memo is None:
        memo = kernel.__dict__["_reweight_memo"] = {}
    hit = memo.get(key)
    if hit is None:
        hit = compute()
        if len(memo) >= _REWEIGHT_MEMO_SIZE:
            memo.pop(next(iter(memo)))           # oldest insertion
        memo[key] = hit
    return hit


def _render_narrow(v: dict, ctx: SimContext, nk, w: np.ndarray, key: tuple,
                   shifts_ppm: np.ndarray | None = None):
    """A Czjzek-family line from the narrow kernel ``nk`` with row weights
    ``w`` (eta-major, the kernel order); ``shifts_ppm`` (one per C_Q node)
    translates each C_Q group (czjzek_corr). None when the narrow window
    would drop more than NARROW_MAX_LOST of the line."""
    if _narrow_lost(nk, w) > NARROW_MAX_LOST:
        return None
    xk = np.asarray(nk.x_ppm, float)
    pos = float(v["isotropic_chemical_shift_ppm"])
    dxk = float(xk[1] - xk[0])
    if shifts_ppm is None:
        y = _reweight(nk, key, lambda: w @ np.asarray(nk.K, float))
        src, sw = xk + pos, y
    else:
        n_eta, n_cq = nk.eta_grid.size, nk.cq_grid_MHz.size
        Y = _reweight(nk, key, lambda: np.einsum(
            "eq,eqx->qx", w.reshape(n_eta, n_cq),
            np.asarray(nk.K, float).reshape(n_eta, n_cq, -1)))
        wq = w.reshape(n_eta, n_cq).sum(axis=0)
        rows = np.flatnonzero(wq >= 1e-6 * wq.max())
        src = (xk[None, :] + pos + np.asarray(shifts_ppm)[rows, None]).ravel()
        sw = Y[rows].ravel()
    return v["amplitude"] * _place(src, sw, _narrow_fwhm(v, ctx), ctx.x_ppm, dxk)


def _render_czjzek(v: dict, ctx: SimContext) -> np.ndarray:
    sigma = float(v["sigma_Cq_MHz"])
    nk = _narrow_kernel(ctx, CZJZEK_KERNEL_HEADROOM * sigma)
    if nk is not None:
        out = _render_narrow(v, ctx, nk, nk.weights(sigma), ("czjzek", sigma))
        if out is not None:
            return out
    kernel = _kernel_for(
        ctx, CZJZEK_KERNEL_HEADROOM * float(v.get("sigma_Cq_MHz", 2.0)))
    sigma = float(v["sigma_Cq_MHz"])
    y = _reweight(kernel, ("czjzek", sigma),
                  lambda: kernel.weights(sigma) @ kernel.K)
    y = _broaden(kernel.x_ppm, y, _czjzek_fwhm(v))
    return _at_points(kernel.x_ppm, y, v["isotropic_chemical_shift_ppm"],
                      v["amplitude"], ctx.x_ppm)


register(Model(
    name="czjzek",
    label="Czjzek (quad. distribution)",
    description="Czjzek distribution of quadrupolar tensors for disordered "
                "materials (dmfit's CzSimple). sigma is HALF of dmfit's sCZ_CQ.",
    needs_quadrupolar=True,
    params=(
        ParamDef("isotropic_chemical_shift_ppm", "pos", 0.0, "ppm",
                 "isotropic chemical shift"),
        # max: the kernel's Cq ladder tops out at 400 MHz and the render
        # requests 10*sigma of headroom (CZJZEK_KERNEL_HEADROOM: 21 % of the
        # mass lies beyond 5 sigma), so sigma beyond 40 MHz cannot be
        # represented -- it saturated into a plain Gaussian that LOOKED
        # converged. At the bound the fit's at-bounds diagnosis fires
        # instead. (The largest published glass sigmas are ~20 MHz.)
        ParamDef("sigma_Cq_MHz", "sigma", 2.0, "MHz",
                 "Czjzek width parameter (mrsimulator sigma; sigma_Cz = "
                 "dmfit sCZ_CQ = 2 sigma; mode of |Cq| = 3.7 sigma)",
                 min=0.05, max=40.0),
        ParamDef("shift_fwhm_ppm", "dCS", 10.0, "ppm",
                 "isotropic-shift distribution FWHM (dmfit dCS; diagonal in 2D)",
                 min=0.1),
        ParamDef("line_fwhm_ppm", "line", 0.0, "ppm",
                 "round point/line broadening (dmfit wid; isotropic in 2D) -- "
                 "held at 0 unless freed, like dmfit's greyed Lb",
                 min=0.0, vary=False, default_fixed=True),
        ParamDef("amplitude", "amp", 1.0, "", "peak height", min=0.0),
    ),
    render=_render_czjzek,
))


# --------------------------------------------------------------------------
# extended Czjzek: perturbation of a dominant tensor (same kernel grid)

#
# Definition (Le Caer, Bureau & Massiot, J. Phys.: Condens. Matter 22, 065402
# (2010), the reference of mrsimulator's ExtCzjzekDistribution docstring):
#     S_T = S(0) + rho S_C(sigma = 1),   rho = ||S(0)|| eps / sqrt(30),
# S(0) the dominant traceless EFG tensor (here in its principal frame,
# Haeberlen components (xx, yy, zz) = (-C_Q (1 + eta)/2, C_Q (eta - 1)/2, C_Q)),
# S_C the Czjzek (Gaussian isotropic) random tensor of five independent
# Gaussians U1..U5 of unit variance,
#     [[sqrt3 U5 - U1, sqrt3 U4, sqrt3 U2],
#      [sqrt3 U4, -sqrt3 U5 - U1, sqrt3 U3],
#      [sqrt3 U2, sqrt3 U3, 2 U1]],
# whose E||S_C||^2 = 30, so E||rho S_C||^2 = eps^2 ||S(0)||^2 and
# <C_Q^2 (1 + eta^2/3)> = C0^2 (1 + eta0^2/3)(1 + eps^2) (||S||^2 =
# (3/2) C_Q^2 (1 + eta^2/3)). S_C is rotation-invariant, so S(0) may be taken
# in its own principal frame. The (C_Q, eta) of each S_T follow the
# Haeberlen convention: |zz| >= |xx| >= |yy|, eta = (yy - xx)/zz in [0, 1].
#
# Until 0.17 the weights came from mrsimulator 1.0.0's
# ExtCzjzekDistribution(...).pdf, which (a) histograms 400 000 draws of the
# unseeded global generator on every call, so two renders of the same
# parameters differed (0.05-0.2 % of the peak) and a fit's finite-difference
# derivative was sampling noise; (b) returns SIGNED C_Q while the kernel grid
# starts at 0.05 MHz, so the negative third of the ensemble (eps 1) was
# dropped and the centre of gravity sat 4-6 % too far from delta_iso;
# (c) builds the dominant tensor only when eta != 0, so at eta = 0 eps did
# nothing and the line jumped by 27 % / 60 % of its peak (eps 0.3 / 1)
# between eta 0 and 1e-4. Measured in paper/measurements/smallcq_models.
#
# The ensemble below is drawn from that definition with a FIXED set of
# perturbations (scrambled Sobol points, fixed seed, mapped to Gaussians):
# the same U's for every parameter set, so the weights are a continuous,
# deterministic function of (C0, eta0, eps) and a finite-difference step sees
# the change of the line, not new random numbers. Each |C_Q| and eta is
# deposited on the two bracketing kernel nodes of each axis linearly in C_Q^2
# and eta^2, which keeps <C_Q^2 (1 + eta^2/3)> -- the CT centre of gravity --
# exactly that of the drawn ensemble.

#: number of perturbation draws, 2^m scrambled Sobol points. Sampling error
#: of the rendered line (RMSD in % of its peak against 2^20 draws, 38 11B
#: cases C0 0.2-5 MHz, eps 0.1-1, dCS 1 and 3 ppm, 20 kHz MAS): 2^16 draws
#: up to 0.16 % (C0 5 MHz, eps 1, dCS 1 ppm), 2^18 draws at most 0.030 %,
#: below the 0.05 % to which the independent reference itself converges
#: (paper/measurements/smallcq_models). 2^18 draws cost about 60 ms per new
#: parameter set (closed-form eigenvalues below; eigvalsh took 190 ms).
EXT_CZJZEK_LOG2_DRAWS = 18
#: seed of the Sobol scrambling. Any fixed value: changing it moves the line
#: by the sampling error quoted above.
EXT_CZJZEK_SEED = 20261209


_EXT_UNIT_CACHE: dict = {}


def _ext_unit_perturbations(log2_n: int, seed: int) -> np.ndarray:
    """The six independent components (xx, yy, zz, xy, xz, yz), shape (6, n),
    of the Czjzek tensors S_C(sigma = 1) of the fixed draws."""
    key = (int(log2_n), int(seed))
    t = _EXT_UNIT_CACHE.get(key)
    if t is None:
        from scipy.special import ndtri
        from scipy.stats import qmc

        u = qmc.Sobol(d=5, scramble=True, seed=int(seed)).random_base2(int(log2_n))
        g = ndtri(np.clip(u, 1e-12, 1.0 - 1e-12)).T      # (5, n), N(0, 1)
        s3 = np.sqrt(3.0)
        t = np.stack([s3 * g[4] - g[0], -s3 * g[4] - g[0], 2.0 * g[0],
                      s3 * g[3], s3 * g[1], s3 * g[2]])
        t.setflags(write=False)
        _EXT_UNIT_CACHE.clear()
        _EXT_UNIT_CACHE[key] = t
    return t


_EXT_SAMPLE_MEMO: dict = {}
_EXT_SAMPLE_MEMO_SIZE = 8


def ext_czjzek_samples(cq_MHz: float, eta: float, eps: float,
                       log2_n: int | None = None,
                       seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(|C_Q| in MHz, eta) of the extended-Czjzek ensemble around the dominant
    tensor (cq_MHz, eta) with perturbation fraction eps (definition above).
    Deterministic: the same arguments return the same arrays."""
    log2_n = EXT_CZJZEK_LOG2_DRAWS if log2_n is None else int(log2_n)
    seed = EXT_CZJZEK_SEED if seed is None else int(seed)
    key = (float(cq_MHz), float(eta), float(eps), log2_n, seed)
    hit = _EXT_SAMPLE_MEMO.get(key)
    if hit is not None:
        return hit
    u = _ext_unit_perturbations(log2_n, seed)
    c0, e0 = abs(float(cq_MHz)), float(np.clip(eta, 0.0, 1.0))
    d0 = np.array([-0.5 * c0 * (1.0 + e0), 0.5 * c0 * (e0 - 1.0), c0])
    rho = max(float(eps), 0.0) * float(np.linalg.norm(d0)) / np.sqrt(30.0)
    a, b, c = (rho * u[0] + d0[0], rho * u[1] + d0[1], rho * u[2] + d0[2])
    d, e, f = rho * u[3], rho * u[4], rho * u[5]
    # eigenvalues of the traceless symmetric S_T in closed form (the
    # trigonometric solution of the characteristic cubic): l1 >= l2 >= l3.
    # Agrees with numpy.linalg.eigvalsh to 4e-14 (2^18 draws), 5x faster.
    p = np.sqrt((a * a + b * b + c * c + 2.0 * (d * d + e * e + f * f)) / 6.0)
    det = a * (b * c - f * f) - d * (d * c - f * e) + e * (d * f - b * e)
    ps = np.where(p > 0.0, p, 1.0)
    phi = np.arccos(np.clip(det / (2.0 * ps ** 3), -1.0, 1.0)) / 3.0
    l1 = 2.0 * p * np.cos(phi)
    l3 = 2.0 * p * np.cos(phi + 2.0 * np.pi / 3.0)
    l2 = -l1 - l3
    # Haeberlen: zz the eigenvalue of largest magnitude; the other two have
    # the opposite sign (traceless), and eta = (|larger| - |smaller|)/|zz|
    top = l1 >= -l3
    cq = np.where(top, l1, -l3)
    safe = np.where(cq > 0.0, cq, 1.0)
    et = np.where(top, l2 - l3, l1 - l2) / safe
    out = (cq, np.clip(np.where(cq > 0.0, et, 0.0), 0.0, 1.0))
    for arr in out:
        arr.setflags(write=False)
    if len(_EXT_SAMPLE_MEMO) >= _EXT_SAMPLE_MEMO_SIZE:
        _EXT_SAMPLE_MEMO.pop(next(iter(_EXT_SAMPLE_MEMO)))
    _EXT_SAMPLE_MEMO[key] = out
    return out


def _deposit_squared(grid: np.ndarray, x: np.ndarray):
    """Lower node index and fraction on the upper node for values x on an
    ascending grid, linear in the squares (so sum w g^2 = x^2 inside the
    grid); values outside go to the end node."""
    g2 = np.asarray(grid, float) ** 2
    x2 = np.asarray(x, float) ** 2
    j = np.clip(np.searchsorted(g2, x2, side="right") - 1, 0, g2.size - 2)
    fr = np.clip((x2 - g2[j]) / (g2[j + 1] - g2[j]), 0.0, 1.0)
    return j, fr


def ext_czjzek_weights(cq_grid_MHz: np.ndarray, eta_grid: np.ndarray,
                       cq_MHz: float, eta: float, eps: float) -> np.ndarray:
    """Weights of the extended-Czjzek ensemble on a (C_Q, eta) kernel grid,
    eta-major (np.meshgrid(cq_grid, eta_grid, indexing="xy").ravel()), summing
    to 1. Every draw lands on the four nodes around it, bilinearly in
    (C_Q^2, eta^2): inside the grid the weights' <C_Q^2 (1 + eta^2/3)> equals
    the ensemble's."""
    cq, et = ext_czjzek_samples(cq_MHz, eta, eps)
    n_cq, n_eta = int(np.size(cq_grid_MHz)), int(np.size(eta_grid))
    jq, fq = _deposit_squared(cq_grid_MHz, cq)
    je, fe = _deposit_squared(eta_grid, et)
    idx = je * n_cq + jq
    w = (np.bincount(idx, (1 - fe) * (1 - fq), minlength=n_eta * n_cq)
         + np.bincount(idx + 1, (1 - fe) * fq, minlength=n_eta * n_cq)
         + np.bincount(idx + n_cq, fe * (1 - fq), minlength=n_eta * n_cq)
         + np.bincount(idx + n_cq + 1, fe * fq, minlength=n_eta * n_cq))
    return w / w.sum()


def _render_ext_czjzek(v: dict, ctx: SimContext) -> np.ndarray:
    cq0, eta0, eps = float(v["Cq_MHz"]), float(v["eta"]), float(v["eps"])
    cq, _ = ext_czjzek_samples(cq0, eta0, eps)
    need = float(cq.max())                     # every draw inside the grid
    key = ("ext_czjzek", cq0, eta0, eps, EXT_CZJZEK_LOG2_DRAWS, EXT_CZJZEK_SEED)
    nk = _narrow_kernel(ctx, need)
    if nk is not None:
        w = ext_czjzek_weights(nk.cq_grid_MHz, nk.eta_grid, cq0, eta0, eps)
        out = _render_narrow(v, ctx, nk, w, key)
        if out is not None:
            return out
    kernel = _kernel_for(ctx, need, floor_MHz=0.0)
    y = _reweight(kernel, key, lambda: ext_czjzek_weights(
        kernel.cq_grid_MHz, kernel.eta_grid, cq0, eta0, eps) @ kernel.K)
    # placed off-grid like the amorphous full-window line (no second
    # interpolation onto the context axis)
    xk = np.asarray(kernel.x_ppm, float)
    return v["amplitude"] * _place(
        xk + float(v["isotropic_chemical_shift_ppm"]), y, _narrow_fwhm(v, ctx),
        np.asarray(ctx.x_ppm, float), float(xk[1] - xk[0]))


register(Model(
    name="ext_czjzek",
    label="ext. Czjzek",
    description="Extended Czjzek: random perturbation (eps) around a dominant "
                "quadrupolar tensor -- partially ordered environments.",
    needs_quadrupolar=True,
    params=(
        ParamDef("isotropic_chemical_shift_ppm", "pos", 0.0, "ppm",
                 "isotropic chemical shift"),
        ParamDef("Cq_MHz", "cq", 5.0, "MHz", "dominant quadrupolar coupling",
                 min=0.05, max=CQ_MAX_MHZ),
        ParamDef("eta", "eta", 0.2, "", "dominant asymmetry", min=0.0, max=1.0),
        ParamDef("eps", "eps", 0.3, "", "perturbation fraction",
                 min=0.01, max=3.0),
        ParamDef("shift_fwhm_ppm", "dCS", 5.0, "ppm",
                 "isotropic-shift distribution FWHM (dmfit dCS; diagonal in 2D)",
                 min=0.1),
        ParamDef("line_fwhm_ppm", "line", 0.0, "ppm",
                 "round point/line broadening (dmfit wid; isotropic in 2D) -- "
                 "held at 0 unless freed, like dmfit's greyed Lb",
                 min=0.0, vary=False, default_fixed=True),
        ParamDef("amplitude", "amp", 1.0, "", "peak height", min=0.0),
    ),
    render=_render_ext_czjzek,
))


# --------------------------------------------------------------------------
# Czjzek, general d: Czjzek's dimensionality as a parameter (dmfit CzSimple <d>)
#
# Le Caer & Brand's Gaussian Isotropic Model (five i.i.d. Gaussian components
# of the traceless symmetric EFG tensor) IS the d = 5 Czjzek distribution that
# mrsimulator's CzjzekDistribution implements, so a separate "GIM" model would
# be byte-identical to `czjzek`; their extended GIM is `ext_czjzek`. What
# mrsimulator does not offer is Czjzek's exponent d - 1 as a free parameter,
# which dmfit exposes as CzSimple's <d> box. This model adds it on the shared
# kernel through czjzek_dist.czjzek_weights, which reproduces
# CzjzekKernel.weights at d = 5 -- so czjzek_d at d = 5 renders exactly as
# czjzek on the same cached kernel. The parameter is named czjzek_d (not d):
# the `function` model already owns a parameter literally called d, and
# table columns, labels and multi-field sharing are keyed by parameter name.

def _render_czjzek_d(v: dict, ctx: SimContext) -> np.ndarray:
    from larmor import czjzek_dist

    sigma = float(v.get("sigma_Cq_MHz", 2.0))
    d = float(v.get("czjzek_d", 5.0))
    nk = _narrow_kernel(ctx, CZJZEK_KERNEL_HEADROOM * sigma)
    if nk is not None:
        w = czjzek_dist.czjzek_weights(sigma, d, nk.cq_grid_MHz, nk.eta_grid)
        out = _render_narrow(v, ctx, nk, np.asarray(w, float), ("czjzek_d", sigma, d))
        if out is not None:
            return out
    kernel = _kernel_for(ctx, CZJZEK_KERNEL_HEADROOM * sigma)

    def _basis():
        w = czjzek_dist.czjzek_weights(sigma, d, kernel.cq_grid_MHz,
                                       kernel.eta_grid)
        return w @ kernel.K

    y = _reweight(kernel, ("czjzek_d", sigma, d), _basis)
    y = _broaden(kernel.x_ppm, y, _czjzek_fwhm(v))
    return _at_points(kernel.x_ppm, y, v["isotropic_chemical_shift_ppm"],
                      v["amplitude"], ctx.x_ppm)


register(Model(
    name="czjzek_d",
    label="Czjzek, general d  (GIM at d = 5)",
    description="Czjzek distribution with Czjzek's dimensionality d as a "
                "parameter (dmfit CzSimple <d>). d = 5 is the fully isotropic "
                "Gaussian Isotropic Model == the plain czjzek model; d < 5 is "
                "an empirical, more constrained family.",
    needs_quadrupolar=True,
    params=(
        ParamDef("isotropic_chemical_shift_ppm", "pos", 0.0, "ppm",
                 "isotropic chemical shift"),
        ParamDef("sigma_Cq_MHz", "sigma", 2.0, "MHz",
                 "Czjzek width parameter (mrsimulator sigma; sigma_Cz = "
                 "dmfit sCZ_CQ = 2 sigma)",
                 min=0.05, max=40.0),
        ParamDef("czjzek_d", "d", 5.0, "",
                 "Czjzek dimensionality d (5 = GIM/standard Czjzek; set 3-4 "
                 "before freeing it)", min=1.0, max=5.0, vary=False),
        ParamDef("shift_fwhm_ppm", "dCS", 10.0, "ppm",
                 "isotropic-shift distribution FWHM (dmfit dCS)", min=0.1),
        ParamDef("line_fwhm_ppm", "line", 0.0, "ppm",
                 "round point/line broadening (dmfit wid) -- held at 0 unless "
                 "freed, like dmfit's greyed Lb",
                 min=0.0, vary=False, default_fixed=True),
        ParamDef("amplitude", "amp", 1.0, "", "peak height", min=0.0),
    ),
    render=_render_czjzek_d,
))


# --------------------------------------------------------------------------
# Czjzek + correlated isotropic shift: delta_iso = pos + slope (C_Q - <C_Q>)
#
# Real glasses correlate the isotropic shift with the quadrupolar coupling
# (17O, 23Na, 27Al MQMAS: Vermillion 1998, Clark 2004, Vasconcelos 2013). The
# kernel rows are eta-major, so one eta-summed subspectrum per C_Q group is
# formed (80 rows on the 25 MHz step, not 880), each translated by the
# correlated shift and summed; the residual dCS and line broadening follow.

def _shift_sum(x: np.ndarray, Y: np.ndarray, shifts: np.ndarray,
               weights: np.ndarray | None = None, tol: float = 1e-6
               ) -> np.ndarray:
    """Sum the rows of ``Y`` (each sampled on the ascending axis ``x``) after
    translating row q by ``shifts[q]`` along x -- linear interpolation, zero
    outside the axis, the primitive _broaden_shift uses. When ``weights`` is
    given, rows below ``tol`` times the largest weight are skipped (they
    carry no visible intensity)."""
    x = np.asarray(x, float)
    Y = np.asarray(Y, float)
    shifts = np.asarray(shifts, float)
    keep = np.ones(Y.shape[0], dtype=bool)
    if weights is not None:
        weights = np.asarray(weights, float)
        keep = weights >= tol * (weights.max() if weights.size else 0.0)
    # a per-row np.interp loop: a vectorised searchsorted + fancy-indexing
    # version reproduced it bit for bit but ran 6x SLOWER (31 vs 4.7 ms for
    # 80 rows x 2048 points), so the plain loop stays
    out = np.zeros(x.shape[0])
    for q in np.flatnonzero(keep):
        out += np.interp(x - shifts[q], x, Y[q], left=0.0, right=0.0)
    return out


def _render_czjzek_corr(v: dict, ctx: SimContext) -> np.ndarray:
    sigma = float(v.get("sigma_Cq_MHz", 2.0))
    nk = _narrow_kernel(ctx, CZJZEK_KERNEL_HEADROOM * sigma)
    if nk is not None:
        w = nk.weights(sigma)
        n_eta, n_cq = nk.eta_grid.size, nk.cq_grid_MHz.size
        wq = w.reshape(n_eta, n_cq).sum(axis=0)
        slope = float(v.get("shift_slope_ppm_per_MHz", 0.0))
        shifts = slope * (nk.cq_grid_MHz - float(wq @ nk.cq_grid_MHz))
        out = _render_narrow(v, ctx, nk, w, ("czjzek_corr", sigma), shifts_ppm=shifts)
        if out is not None:
            return out
    kernel = _kernel_for(ctx, CZJZEK_KERNEL_HEADROOM * sigma)
    n_eta, n_cq = kernel.eta_grid.size, kernel.cq_grid_MHz.size

    def _basis():
        # kernel rows follow np.meshgrid(cq, eta, indexing='xy').ravel():
        # eta-major. One eta-summed subspectrum per C_Q: the shift
        # correlates with C_Q only.
        W = kernel.weights(sigma).reshape(n_eta, n_cq)
        Y = np.einsum("eq,eqx->qx", W, kernel.K.reshape(n_eta, n_cq, -1))
        wq = W.sum(axis=0)
        return Y, wq, float(wq @ kernel.cq_grid_MHz)

    Y, wq, cq_mean = _reweight(kernel, ("czjzek_corr", sigma), _basis)
    pos = float(v["isotropic_chemical_shift_ppm"])
    slope = float(v.get("shift_slope_ppm_per_MHz", 0.0))
    # pivot at <C_Q>: pos stays the ensemble-MEAN shift for any slope and the
    # centre of gravity is slope-invariant (sum_q wq (C_Q - <C_Q>) = 0), so
    # pos and slope are decorrelated in the fit
    shifts = slope * (kernel.cq_grid_MHz - cq_mean)
    y = _shift_sum(kernel.x_ppm, Y, shifts, weights=wq)
    y = _broaden(kernel.x_ppm, y, _czjzek_fwhm(v))
    return _at_points(kernel.x_ppm, y, pos, v["amplitude"], ctx.x_ppm)


register(Model(
    name="czjzek_corr",
    label="Czjzek + δiso–C_Q correlation",
    description="Czjzek (d = 5) distribution whose isotropic shift depends "
                "linearly on C_Q about the ensemble mean: δiso = pos + "
                "slope·(C_Q − ⟨C_Q⟩), plus a residual Gaussian shift "
                "distribution dCS. slope = 0 is the plain Czjzek model.",
    needs_quadrupolar=True,
    params=(
        ParamDef("isotropic_chemical_shift_ppm", "pos", 0.0, "ppm",
                 "ensemble-mean isotropic chemical shift"),
        ParamDef("sigma_Cq_MHz", "sigma", 2.0, "MHz",
                 "Czjzek width parameter (mrsimulator sigma; sigma_Cz = "
                 "dmfit sCZ_CQ = 2 sigma)",
                 min=0.05, max=40.0),
        ParamDef("shift_slope_ppm_per_MHz", "slope", 0.0, "ppm/MHz",
                 "dδiso/dC_Q about the mean C_Q (0 = plain Czjzek)",
                 min=-50.0, max=50.0),
        ParamDef("shift_fwhm_ppm", "dCS", 5.0, "ppm",
                 "residual shift-distribution FWHM at fixed C_Q", min=0.1),
        ParamDef("line_fwhm_ppm", "line", 0.0, "ppm",
                 "round point/line broadening (dmfit wid) -- held at 0 unless "
                 "freed, like dmfit's greyed Lb",
                 min=0.0, vary=False, default_fixed=True),
        ParamDef("amplitude", "amp", 1.0, "", "peak height", min=0.0),
    ),
    render=_render_czjzek_corr,
))


# --------------------------------------------------------------------------
# Amorphous: independent Gaussian distributions of Cq and eta (dmfit "Amorphous")
#
# Unlike Czjzek (a coupled d=5 distribution whose |Cq| mode is 2*sigma and which
# always includes Cq -> 0), the Amorphous model spreads a *non-zero mean* Cq and
# eta by INDEPENDENT Gaussians.  That is the right statistics for a well-defined
# quadrupolar site with modest disorder -- e.g. trigonal BO3 boron in borate /
# borosilicate glasses (11B Cq ~ 2.5-2.7 MHz, eta ~ 0.1-0.2), which Czjzek fits
# poorly.  We reuse the validated (Cq, eta) CT kernel (larmor.engine.build_kernel)
# on a finer Cq grid and reweight it by Gaussian(Cq) x Gaussian(eta).

#: finer kernel for the (narrow) Amorphous Cq distribution; cached per process
AMORPH_CQ_MAX = 6.0
AMORPH_N_CQ = 120
AMORPH_N_ETA = 11


def _amorphous_weights(kernel, cq_MHz: float, eta: float,
                       cq_fwhm_MHz: float, eta_fwhm: float) -> np.ndarray:
    """Row weights for kernel.K: independent Gaussians on the Cq and eta grids,
    ordered to match np.meshgrid(cq_grid, eta_grid, indexing='xy').ravel()."""
    wq = _gaussian_weight(kernel.cq_grid_MHz, cq_MHz, cq_fwhm_MHz)
    we = _gaussian_weight(kernel.eta_grid, eta, eta_fwhm)
    W = np.outer(we, wq)                    # (n_eta, n_cq) == meshgrid xy layout
    w = W.ravel()
    s = w.sum()
    return w / s if s > 0 else w


#: C_Q headroom of the amorphous narrow kernel, in Gaussian sigmas of the
#: C_Q distribution above its mean (_gaussian_weight cuts the tail at the
#: kernel's ceiling; 4 sigma leaves 3e-5 of the weight out)
AMORPH_NARROW_SIGMAS = 4.0


def _render_amorphous_narrow(v: dict, ctx: SimContext):
    """The amorphous line from the narrow kernel (the off-grid path of the
    Czjzek family, see _narrow_kernel), or None when the line needs the
    full-window kernel (C_Q beyond NARROW_CQ_MAX_MHZ, or sidebands carrying
    more than NARROW_MAX_LOST of it).

    Before 0.17 the amorphous line was built on the full-window kernel axis
    (150 kHz over 2048 points: 0.457 ppm per point for 11B at 160.46 MHz)
    and shifted by linear interpolation, the defect the Czjzek render had
    before b7b66a9; and its Lorentzian lb was skipped below half a kernel
    point (0.228 ppm there) and truncated at +-20 half-widths above it.
    Measured against mrsimulator (paper/measurements/smallcq_models): 11B
    C_Q 0.125 MHz, dCS 1 ppm, 11 % RMSD and the peak 0.21 ppm off; 27Al
    C_Q 0.125-0.275 MHz 17-19 %; the shipped 11B example's two free lb
    (0.138 and 0.074 ppm) did nothing."""
    cq = float(v["Cq_MHz"])
    dcq = max(float(v.get("Cq_fwhm_MHz", 0.0)), 0.0)
    nk = _narrow_kernel(ctx, cq + AMORPH_NARROW_SIGMAS * dcq * FWHM_TO_SIGMA)
    if nk is None:
        return None
    eta = float(v.get("eta", 0.0))
    deta = max(float(v.get("eta_fwhm", 0.0)), 0.0)
    w = _amorphous_weights(nk, cq, eta, dcq, deta)
    if _narrow_lost(nk, w) > NARROW_MAX_LOST:
        return None
    y = _reweight(nk, ("amorphous", cq, eta, dcq, deta),
                  lambda: w @ np.asarray(nk.K, float))
    return _amorphous_place(v, ctx, nk, y)


def _amorphous_place(v: dict, ctx: SimContext, kernel, y: np.ndarray):
    """The weighted kernel line ``y`` moved to the site's shift, broadened by
    the dCS Gaussian and the pseudo-Voigt lb, and evaluated at the context
    points off-grid (_place): no second interpolation, and the Lorentzian
    part acts at any width."""
    xk = np.asarray(kernel.x_ppm, float)
    x = np.asarray(ctx.x_ppm, float)
    gl = float(np.clip(v.get("gl", 0.0), 0.0, 1.0))
    lb = max(float(v.get("line_fwhm_ppm", 0.0)), 0.0)   # negative lb (dmfit
    #                        resolution enhancement) is not a convolution
    g_fwhm = _clamp_fwhm(x, float(np.hypot(
        max(float(v.get("shift_fwhm_ppm", 0.0)), 0.0), gl * lb)))
    l_fwhm = _clamp_fwhm(x, (1.0 - gl) * lb)
    return v["amplitude"] * _place(
        xk + float(v["isotropic_chemical_shift_ppm"]), y, g_fwhm, x,
        float(xk[1] - xk[0]), lor_fwhm_ppm=l_fwhm)


def _render_amorphous(v: dict, ctx: SimContext) -> np.ndarray:
    from larmor import engine

    out = _render_amorphous_narrow(v, ctx)
    if out is not None:
        return out
    sw, ref = engine.kernel_window(site_data_window(ctx), ctx.larmor_MHz)
    kernel = engine.build_kernel(
        ctx.nucleus, ctx.larmor_MHz, ctx.spin_rate_Hz, sw_Hz=sw,
        npts=min(engine.kernel_npts(sw), 16384),
        ref_offset_ppm=ref,
        cq_max_MHz=AMORPH_CQ_MAX, n_cq=AMORPH_N_CQ, n_eta=AMORPH_N_ETA)
    w = _amorphous_weights(kernel, v["Cq_MHz"], v.get("eta", 0.0),
                           v.get("Cq_fwhm_MHz", 0.0), v.get("eta_fwhm", 0.0))
    return _amorphous_place(v, ctx, kernel, w @ kernel.K)


register(Model(
    name="amorphous",
    label="Amorphous (Gaussian Cq/eta dist.)",
    description="dmfit's 'Amorphous': a second-order quadrupolar CT lineshape "
                "with INDEPENDENT Gaussian distributions of Cq and eta, a "
                "chemical-shift distribution (dCS) and a pseudo-Voigt line "
                "broadening (lb/gl). For BO3 in 11B and other well-defined "
                "quadrupolar sites with modest disorder (unlike Czjzek).",
    needs_quadrupolar=True,
    params=(
        ParamDef("isotropic_chemical_shift_ppm", "pos", 15.0, "ppm",
                 "isotropic chemical shift (dmfit pos)"),
        ParamDef("Cq_MHz", "cq", 2.6, "MHz",
                 "mean quadrupolar coupling (dmfit CQ/1000; nuQ = 3Cq/[2I(2I-1)])",
                 min=0.05, max=AMORPH_CQ_MAX),
        ParamDef("eta", "eta", 0.1, "", "mean quadrupolar asymmetry (dmfit etaQ)",
                 min=0.0, max=1.0),
        ParamDef("Cq_fwhm_MHz", "dcq", 0.3, "MHz",
                 "Gaussian FWHM of the Cq distribution (dmfit FWHM_CQ/1000)",
                 min=0.0, max=3.0),
        ParamDef("eta_fwhm", "deta", 0.0, "",
                 "Gaussian FWHM of the eta distribution (dmfit FWHM_etaQ)",
                 min=0.0, max=1.0),
        ParamDef("shift_fwhm_ppm", "dCS", 3.0, "ppm",
                 "isotropic-shift distribution FWHM (dmfit dCS, Gaussian)",
                 min=0.0),
        ParamDef("line_fwhm_ppm", "lb", 0.5, "ppm",
                 "line broadening (dmfit lb; Lorentzian when gl=0) -- held "
                 "unless freed, like dmfit's greyed Lb",
                 min=0.0, vary=False, default_fixed=True),
        ParamDef("gl", "gl", 0.0, "",
                 "Gaus/Lor mix of the line broadening (1=Gaussian, 0=Lorentzian)",
                 min=0.0, max=1.0, vary=False),
        ParamDef("amplitude", "amp", 1.0, "", "peak height", min=0.0),
    ),
    render=_render_amorphous,
))


# --------------------------------------------------------------------------
# discrete second-order quadrupolar CT lineshape (crystalline sites)

def _render_quad_ct(v: dict, ctx: SimContext) -> np.ndarray:
    from larmor.models._singlesite import render_single_site

    return render_single_site(v, ctx, cq_key="Cq_MHz", eta_q_key="eta",
                              ct_only=True,
                              n_ssb=ct_n_ssb(ctx.nucleus, ctx.larmor_MHz,
                                             ctx.spin_rate_Hz, float(v["Cq_MHz"])))


register(Model(
    name="quad_ct",
    label="Quad CT (2nd order)",
    description="Second-order quadrupolar central-transition lineshape for a "
                "single crystalline site (MAS or static via spin rate).",
    needs_quadrupolar=True,
    params=(
        ParamDef("isotropic_chemical_shift_ppm", "pos", 0.0, "ppm",
                 "isotropic chemical shift"),
        ParamDef("Cq_MHz", "cq", 3.0, "MHz", "quadrupolar coupling constant",
                 min=0.01, max=CQ_MAX_MHZ),
        ParamDef("eta", "eta", 0.2, "", "quadrupolar asymmetry", min=0.0, max=1.0),
        ParamDef("shift_fwhm_ppm", "fwhm", 2.0, "ppm", "Gaussian broadening",
                 min=0.05),
        ParamDef("amplitude", "amp", 1.0, "", "peak height", min=0.0),
    ),
    render=_render_quad_ct,
))


# --------------------------------------------------------------------------
# first-order quadrupolar: full satellite manifold with spinning sidebands

#: Largest share of the sideband half-span (n_ssb / 2 x spin rate) the outer
#: satellite may reach in _n_ssb_satellites. Measured against the analytic
#: whole-manifold centre of gravity (paper/measurements, 2026-12-09; 27Al and
#: 23Na, eta 0, 64 sidebands): |error| <= 0.006 ppm up to 0.75, then -0.04 ppm
#: at 0.85, -0.17 at 0.90 and -0.57 (27Al) / -1.59 ppm (23Na) at 0.95.
SSB_REACH_FRACTION = 0.7


#: sideband counts of central-transition simulations (ct_n_ssb)
CT_SSB_FLOOR = 16
CT_SSB_CEILING = 512


def ct_static_half_extent_Hz(nucleus: str, larmor_MHz: float, cq_MHz: float) -> float:
    """Largest distance (Hz) of the STATIC second-order central-transition
    pattern from delta_iso, for any eta: 12 q, q being the eta = 1 isotropic
    shift scale of _narrow_window_ppm (whose static window -12 q .. 8 q holds
    every pattern)."""
    from mrsimulator.spin_system.isotope import Isotope

    i = float(Isotope(symbol=nucleus).spin)
    if i < 1.0 or larmor_MHz <= 0:
        return 0.0
    f = (i * (i + 1.0) - 0.75) / (i ** 2 * (2.0 * i - 1.0) ** 2)
    q_ppm = 0.075 * (abs(cq_MHz) / larmor_MHz) ** 2 * f * (4.0 / 3.0) * 1e6
    return 12.0 * q_ppm * larmor_MHz


def ct_n_ssb(nucleus: str, larmor_MHz: float, spin_rate_Hz: float,
             cq_MHz: float, zeta_ppm: float = 0.0,
             floor: int = CT_SSB_FLOOR, ceiling: int = CT_SSB_CEILING) -> int:
    """Sidebands a central-transition simulation needs: the instantaneous
    frequency sweeps the static pattern (second-order quadrupolar extent plus
    |zeta| of a shielding tensor) once per rotor period, and that excursion
    must stay within SSB_REACH_FRACTION of the half-span the sidebands cover
    (the rule of _n_ssb_satellites); a power of two, at least ``floor``.

    Until 0.17 the Czjzek-family kernel used 4 sidebands, quad_ct 8 and quad_csa
    16, whatever the breadth and the spin rate. Four Fourier samples per rotor
    period cannot carry the second-order frequency, whose harmonics reach
    4 nu_r: kernel rows missed the analytic CT centre of gravity by 1.3 to 34 ppm
    (27Al C_Q 7.5-10 MHz, 23Na 3.8-5 MHz, 10-14 kHz) and a Czjzek fit of exact
    data returned delta_iso 0.1-0.5 ppm low, dCS 2-18 % high, sigma 1-4 % low
    (paper/measurements/audit20, findings 01#0 and 04#2)."""
    if not spin_rate_Hz or spin_rate_Hz <= 0:
        return int(floor)
    half = (ct_static_half_extent_Hz(nucleus, larmor_MHz, cq_MHz)
            + abs(float(zeta_ppm)) * float(larmor_MHz))
    need = int(np.ceil(2.0 * half / (SSB_REACH_FRACTION * spin_rate_Hz))) + 2
    n = 1 << int(np.ceil(np.log2(max(need, int(floor)))))
    return int(min(max(n, int(floor)), int(ceiling)))


def _n_ssb_satellites(cq_MHz: float, eta: float, ctx: SimContext,
                      floor: int = 64, ceiling: int = 1024) -> int:
    """Sidebands the full satellite manifold needs: the outer satellite
    reaches 3 C_Q / (4 I) (1 + eta) from the centre to first order, and that
    reach must stay within SSB_REACH_FRACTION of the half-span the sidebands
    cover; the count is rounded up to a power of two.
    The fixed 64 of LARMOR <= 0.16.1 stays the minimum; below it the manifold
    was truncated at slow spinning (27Al, C_Q 0.5 MHz, 4 kHz: centre of
    gravity -4.46 ppm with 64 sidebands, -0.09 ppm with 256). Sizing to the
    bare reach (no margin) left 27Al, C_Q 1 MHz, 10 kHz at 208.5 MHz with 64
    sidebands and its centre of gravity 0.43 ppm below the analytic value."""
    from mrsimulator.spin_system.isotope import Isotope

    if not ctx.spin_rate_Hz or ctx.spin_rate_Hz <= 0:
        return floor
    spin = float(Isotope(symbol=ctx.nucleus).spin)
    if spin < 1.0:
        return floor
    half = 3.0 * abs(cq_MHz) * 1e6 / (4.0 * spin) * (1.0 + abs(eta))
    need = int(np.ceil(2.0 * half / (SSB_REACH_FRACTION * ctx.spin_rate_Hz))) + 2
    n = 1 << int(np.ceil(np.log2(max(need, floor))))
    return int(min(max(n, floor), ceiling))


def _render_quad_first(v: dict, ctx: SimContext) -> np.ndarray:
    from larmor.models._singlesite import render_single_site

    return render_single_site(v, ctx, cq_key="Cq_MHz", eta_q_key="eta",
                              ct_only=False,
                              n_ssb=_n_ssb_satellites(v["Cq_MHz"], v.get("eta", 0.0), ctx))


register(Model(
    name="quad_first",
    label="Quad 1st order (satellites)",
    description="Full quadrupolar pattern including satellite transitions and "
                "their spinning-sideband manifold (dmfit's 'quad 1st order').",
    needs_quadrupolar=True,
    params=(
        ParamDef("isotropic_chemical_shift_ppm", "pos", 0.0, "ppm",
                 "isotropic chemical shift"),
        ParamDef("Cq_MHz", "cq", 1.0, "MHz", "quadrupolar coupling constant",
                 min=0.001, max=CQ_MAX_MHZ),
        ParamDef("eta", "eta", 0.1, "", "quadrupolar asymmetry", min=0.0, max=1.0),
        ParamDef("shift_fwhm_ppm", "fwhm", 1.0, "ppm", "Gaussian broadening",
                 min=0.05),
        ParamDef("amplitude", "amp", 1.0, "", "peak height", min=0.0),
    ),
    render=_render_quad_first,
))


# --------------------------------------------------------------------------
# combined second-order quad CT + CSA on the same site

def _render_quad_csa(v: dict, ctx: SimContext) -> np.ndarray:
    from larmor.models._singlesite import render_single_site

    return render_single_site(v, ctx, cq_key="Cq_MHz", eta_q_key="eta_q",
                              zeta_key="zeta_ppm", eta_cs_key="eta_cs",
                              ct_only=True,
                              n_ssb=ct_n_ssb(ctx.nucleus, ctx.larmor_MHz,
                                             ctx.spin_rate_Hz, float(v["Cq_MHz"]),
                                             zeta_ppm=float(v["zeta_ppm"])))


register(Model(
    name="quad_csa",
    label="Quad CT + CSA",
    description="Central transition with BOTH second-order quadrupolar and "
                "shielding-anisotropy interactions on the same site.",
    needs_quadrupolar=True,
    params=(
        ParamDef("isotropic_chemical_shift_ppm", "pos", 0.0, "ppm",
                 "isotropic chemical shift"),
        ParamDef("Cq_MHz", "cq", 3.0, "MHz", "quadrupolar coupling constant",
                 min=0.01, max=CQ_MAX_MHZ),
        ParamDef("eta_q", "etaq", 0.2, "", "quadrupolar asymmetry",
                 min=0.0, max=1.0),
        ParamDef("zeta_ppm", "zeta", 50.0, "ppm", "shielding anisotropy",
                 min=-1000.0, max=1000.0),
        ParamDef("eta_cs", "etacs", 0.3, "", "shielding asymmetry",
                 min=0.0, max=1.0),
        ParamDef("shift_fwhm_ppm", "fwhm", 2.0, "ppm", "Gaussian broadening",
                 min=0.05),
        ParamDef("amplitude", "amp", 1.0, "", "peak height", min=0.0),
    ),
    render=_render_quad_csa,
))
