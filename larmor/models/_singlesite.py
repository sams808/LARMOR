"""Shared on-demand single-site simulator with an LRU cache.

quad_ct, quad_first, csa_mas and quad_csa all reduce to: simulate ONE site at
delta_iso = 0 on a window, cache by rounded parameters, then translate /
broaden / scale. Only the Site tensors and the method differ.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=512)
def simulate_single_site(nucleus: str, larmor_khz: int, mas_hz: int,
                         cq_khz: int, eta_q_milli: int,
                         zeta_cppm: int, eta_cs_milli: int,
                         ct_only: bool, n_ssb: int,
                         x0: float, x1: float, npts: int) -> tuple:
    """Returns (x_ppm, y) for one site at delta_iso = 0, as read-only arrays
    (shared by the cache: copy before changing them).

    cq_khz = 0 disables the quadrupolar tensor; zeta_cppm = 0 disables the
    shielding tensor (zeta is in centi-ppm for a hashable integer key).
    """
    from mrsimulator import Simulator, Site, SpinSystem
    from mrsimulator.method.lib import BlochDecayCTSpectrum, BlochDecaySpectrum
    from mrsimulator.method import SpectralDimension
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.spin_system.tensors import SymmetricTensor

    larmor_MHz = larmor_khz / 1000.0
    B0 = larmor_MHz / abs(Isotope(symbol=nucleus).gyromagnetic_ratio)
    kwargs: dict = {"isotope": nucleus, "isotropic_chemical_shift": 0.0}
    if cq_khz:
        kwargs["quadrupolar"] = SymmetricTensor(
            Cq=cq_khz * 1e3, eta=eta_q_milli / 1000.0)
    if zeta_cppm:
        kwargs["shielding_symmetric"] = SymmetricTensor(
            zeta=zeta_cppm / 100.0, eta=eta_cs_milli / 1000.0)
    site = Site(**kwargs)

    sw = abs(x1 - x0) * larmor_MHz
    dim = dict(count=npts, spectral_width=sw,
               reference_offset=(x0 + x1) / 2.0 * larmor_MHz)
    spin = float(Isotope(symbol=nucleus).spin)
    weights = None
    if ct_only or not cq_khz or spin < 1.0:
        method_cls = BlochDecayCTSpectrum if ct_only else BlochDecaySpectrum
        methods = [method_cls(
            channels=[nucleus], magnetic_flux_density=B0, rotor_frequency=mas_hz,
            spectral_dimensions=[SpectralDimension(**dim)])]
    else:
        # Every single-quantum transition, one method each, so that each can
        # carry its own intensity (see transition_weights). mrsimulator's
        # BlochDecaySpectrum gives all of them the same weight.
        from mrsimulator.method import Method, SpectralEvent

        methods, weights = [], []
        for d, w in transition_weights(spin):
            methods.append(Method(
                channels=[nucleus], magnetic_flux_density=B0,
                rotor_frequency=mas_hz,
                spectral_dimensions=[SpectralDimension(
                    **dim, events=[SpectralEvent(transition_queries=[
                        {"ch1": {"P": [-1], "D": [d]}}])])]))
            weights.append(w)
    sim = Simulator(spin_systems=[SpinSystem(sites=[site])], methods=methods)
    sim.config.number_of_sidebands = n_ssb
    sim.run()
    y = None
    for k, m in enumerate(sim.methods):
        ds = m.simulation
        yk = np.asarray(ds.y[0].components[0].real, dtype=float)
        if weights is not None:
            yk = weights[k] * yk
        y = yk if y is None else y + yk
    from larmor.convert import mrsim_axis_ppm
    x = mrsim_axis_ppm(sim.methods[0].simulation.x[0], larmor_MHz)
    order = np.argsort(x)
    xo = np.array(np.asarray(x, float)[order]); yo = np.array(y[order], float)
    xo.flags.writeable = False; yo.flags.writeable = False
    return xo, yo


def transition_weights(spin: float) -> list[tuple[float, float]]:
    """``[(D, weight), ...]`` for the single-quantum transitions m -> m - 1 of
    a spin ``spin``, D = (m - 1)^2 - m^2 = 1 - 2m being mrsimulator's
    satellite-symmetry label of that transition (0 for the central one).

    The weight is the transition probability of a short non-selective pulse,
    |<m - 1|I_x|m>|^2 proportional to I(I + 1) - m(m - 1), divided by the
    central transition's: 3:4:3 for I = 3/2 (central share 0.400), 5:8:9:8:5
    for I = 5/2 (9/35 = 0.257). Until 0.17 LARMOR's full patterns weighted
    every transition equally (central share 1/3 and 1/5).
    """
    two_i = int(round(2 * spin))
    out = []
    ref = spin * (spin + 1.0) - 0.5 * (0.5 - 1.0)
    for k in range(two_i):
        m = spin - k                       # m_i from I down to -I + 1
        w = spin * (spin + 1.0) - m * (m - 1.0)
        out.append((1.0 - 2.0 * m, w / ref))
    return out


def _corners(value: float, quantum: float, hi: float | None = None) -> list[tuple[int, float]]:
    """The cache keys around ``value`` (in units of ``quantum``) and their
    linear-interpolation weights: [(floor, 1 - f), (floor + 1, f)], or one key
    when ``value`` sits on a key or the next key would pass ``hi``."""
    u = value / quantum
    lo = int(np.floor(u))
    f = u - lo
    if f < 1e-9 or (hi is not None and (lo + 1) * quantum > hi + 1e-12):
        return [(lo, 1.0)]
    return [(lo, 1.0 - f), (lo + 1, f)]


#: points of the cached simulation, whatever the requested axis: at least
#: SIM_POINTS_MIN, twice the axis, at most SIM_POINTS_MAX. The pattern is
#: simulated over the whole axis span and then shifted and broadened on that
#: grid, so its step must resolve the narrowest broadening, not the data's
#: spacing. Before 0.17 it was min(len(axis), 2048): on a 400 kHz 27Al axis
#: (C_Q 5 MHz, eta 0.3, 26 kHz MAS, 2 ppm Gaussian) a 1.5 ppm step put the
#: pattern 9.3 % of its maximum away from mrsimulator run directly, on 2048 and
#: on 16384 requested points alike; 16384 simulated points bring it to 0.2-0.4 %
#: (tests/test_quad_ct_wide_axis.py; found by comparison with ssNake 1.7-dev).
#: The simulation time does not depend on the point count (about 25 ms for a
#: central transition at either size, measured 2026-12-08).
SIM_POINTS_MIN = 16384
SIM_POINTS_MAX = 32768


def sim_points(n_axis: int) -> int:
    """Number of points per data span of the cached single-site simulation
    for an axis of ``n_axis`` points (see SIM_POINTS_MIN)."""
    return int(min(SIM_POINTS_MAX, max(SIM_POINTS_MIN, 2 * int(n_axis))))


def sim_grid(ctx) -> tuple[float, float, int]:
    """(x0, x1, npts) of the cached single-site simulation for ``ctx``: the
    window [-W, W] of models.base.site_sim_half_width, at the point density
    sim_points gives one data span, rounded up to an EVEN count (0 Hz then
    sits on a grid point, and mrsimulator bins an odd count half a point off;
    see engine.kernel_npts). W is rounded to the 0.01 ppm of the cache key."""
    from larmor.models.base import site_data_window, site_sim_half_width

    lo, hi = site_data_window(ctx)
    w = round(site_sim_half_width(ctx), 2)
    n = int(np.ceil(sim_points(len(ctx.x_ppm)) * 2.0 * w / max(hi - lo, 1e-6)))
    n += n % 2
    return -w, w, n


def render_single_site(v: dict, ctx, *, cq_key: str | None = None,
                       eta_q_key: str | None = None,
                       zeta_key: str | None = None,
                       eta_cs_key: str | None = None,
                       ct_only: bool = True, n_ssb: int = 16) -> np.ndarray:
    """Common render path: simulate (cached) at delta_iso = 0 on the window
    of sim_grid, shift, broaden, scale.

    The simulations are cached on integer keys (C_Q in kHz, eta in 1/1000,
    zeta in 1/100 ppm). The pattern for the exact parameters is the linear
    interpolation between the neighbouring keys of every tensor parameter, so
    the model changes continuously with each of them. Rounding to the nearest
    key instead made the model a staircase: the fit's finite-difference step
    (relative 1e-3, larmor.fit.SIMULATED_DIFF_STEP) is 5e-4 at eta = 0.5, which
    rounds back to the same key, so the Jacobian column of eta was exactly zero
    and a quad_ct eta never moved from its start (thenardite 23Na, NMRFAM 600
    MHz: eta stayed at the start value 0.5000 with no error bar,
    paper/measurements/crystalline/fit_thenardite.py, 2026-12-08).
    """
    from larmor.models.quadrupolar import _at_points, _broaden

    x0, x1, npts = sim_grid(ctx)
    axes = [
        _corners(float(v[cq_key]), 1e-3) if cq_key else [(0, 1.0)],
        _corners(float(v.get(eta_q_key, 0.0)), 1e-3, hi=1.0) if eta_q_key else [(0, 1.0)],
        _corners(float(v[zeta_key]), 1e-2) if zeta_key else [(0, 1.0)],
        _corners(float(v.get(eta_cs_key, 0.0)), 1e-3, hi=1.0) if eta_cs_key else [(0, 1.0)],
    ]
    xs, ys = None, None
    for kq, wq in axes[0]:
        for ke, we in axes[1]:
            for kz, wz in axes[2]:
                for kc, wc in axes[3]:
                    w = wq * we * wz * wc
                    if w == 0.0:
                        continue
                    x_k, y_k = simulate_single_site(
                        ctx.nucleus, int(round(ctx.larmor_MHz * 1000)),
                        int(round(ctx.spin_rate_Hz)), kq, ke, kz, kc,
                        ct_only, n_ssb, x0, x1, npts)
                    if xs is None:
                        xs, ys = x_k, w * y_k
                    else:
                        ys = ys + w * y_k
    y = _broaden(xs, ys, v["shift_fwhm_ppm"])
    return _at_points(xs, y, v["isotropic_chemical_shift_ppm"], v["amplitude"],
                      ctx.x_ppm)
