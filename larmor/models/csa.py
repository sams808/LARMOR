"""Chemical-shift-anisotropy model: spin-1/2 powder pattern with physical
spinning sidebands (replaces dmfit's ad-hoc 'ss band' lines)."""
from __future__ import annotations

import numpy as np

from larmor.models.base import Model, ParamDef, SimContext, register


def _n_ssb_for(zeta_ppm: float, ctx: SimContext, floor: int = 8,
               ceiling: int = 256) -> int:
    """Sidebands mrsimulator must carry so none is truncated: sized from the
    static span |zeta| nu0 / nu_rot (Herzfeld-Berger), rounded up to a power
    of two (the simulator's efficient sizes). A fixed 32 silently clipped the
    manifold of a slowly spun, strongly anisotropic site."""
    from larmor.herzfeld_berger import n_sidebands_needed

    need = n_sidebands_needed(zeta_ppm, ctx.larmor_MHz, ctx.spin_rate_Hz)
    if need <= 0:
        return floor
    n = 1 << int(np.ceil(np.log2(max(2 * need, floor))))
    return int(min(max(n, floor), ceiling))


def _render_csa(v: dict, ctx: SimContext) -> np.ndarray:
    from larmor.models._singlesite import render_single_site

    return render_single_site(v, ctx, zeta_key="zeta_ppm", eta_cs_key="eta",
                              ct_only=False,
                              n_ssb=_n_ssb_for(v["zeta_ppm"], ctx))


#: the zeta Gaussian of csa_czjzek is cut at +- this many standard deviations
#: (6.3e-5 of its mass lies beyond 4 sigma) and renormalised
CSA_ZETA_SIGMAS = 4.0
#: largest zeta step between nodes, in units of the pattern's resolution
#: scale max(FWHM of the broadening, spin rate in ppm). Static: every node
#: adds its own pattern edges, which must lie closer together than the
#: broadening. MAS: the sidebands stay at fixed positions and their
#: intensities change with zeta nu0 / nu_rot, i.e. on a zeta scale of the
#: spin rate in ppm. See _zeta_nodes for the measured convergence.
CSA_ZETA_STEP_RES = 0.5
#: largest zeta step between nodes, in standard deviations of the zeta
#: Gaussian
CSA_ZETA_STEP_SIGMAS = 0.5
#: most nodes per render: enough for a static line with sigma_zeta up to 50 x
#: its FWHM (8 sigma / (0.5 FWHM) = 800); beyond, the static node edges show
CSA_ZETA_MAX_NODES = 800


def _zeta_nodes(z0: float, sig: float, res_ppm: float):
    """Node zetas and weights of the csa_czjzek distribution: bin midpoints
    and exact Gaussian bin masses over z0 +- CSA_ZETA_SIGMAS sigma, the bins
    no wider than CSA_ZETA_STEP_RES x res_ppm and CSA_ZETA_STEP_SIGMAS x
    sigma.

    Measured (31P 161.98 MHz, zeta 80 ppm, eta 0.3; static, 1, 3 and 10 kHz;
    sigma_zeta 5-40 ppm; FWHM 0.5-5 ppm; 0.05 ppm axis): the line differs
    from the same render with nodes 8x closer by at most 0.048 % of its peak
    (3 kHz, sigma_zeta 20 ppm, 18 nodes), 0.04 % static, with the same number
    of maxima; with steps of 2 FWHM a static line was 0.05-0.33 % off and,
    at sigma_zeta 40 ppm, showed 8 maxima instead of 1. 16-400 nodes, one
    mrsimulator run of 0.05-1.2 s."""
    from scipy.special import ndtr

    if sig <= 0.0:
        return np.array([z0]), np.array([1.0])
    span = 2.0 * CSA_ZETA_SIGMAS * sig
    step = min(CSA_ZETA_STEP_SIGMAS * sig,
               CSA_ZETA_STEP_RES * max(float(res_ppm), 1e-9))
    n = int(min(CSA_ZETA_MAX_NODES, max(1, int(np.ceil(span / step)))))
    edges = z0 + np.linspace(-0.5 * span, 0.5 * span, n + 1)
    w = np.diff(ndtr((edges - z0) / sig))
    return 0.5 * (edges[:-1] + edges[1:]), w / w.sum()


def _resolution_ppm(fwhm_ppm: float, ctx: SimContext) -> float:
    """The zeta scale on which a csa_czjzek node pattern changes visibly:
    the broadening FWHM, or under MAS the spin rate in ppm if larger."""
    rate_ppm = (float(ctx.spin_rate_Hz) / float(ctx.larmor_MHz)
                if ctx.spin_rate_Hz > 0 and ctx.larmor_MHz > 0 else 0.0)
    return max(float(fwhm_ppm), rate_ppm)


_ENSEMBLE_MEMO: dict = {}
_ENSEMBLE_MEMO_SIZE = 16


def _zeta_ensemble(nucleus: str, larmor_MHz: float, mas_hz: float,
                   zetas: np.ndarray, weights: np.ndarray, eta: float,
                   n_ssb: int, x0: float, x1: float, npts: int):
    """(x_ppm, y): the weighted sum of spin-1/2 CSA powder patterns, one
    mrsimulator run with one spin system per node (abundance = weight, so
    every node contributes its weight in AREA), delta_iso = 0, on the same
    window and point count as render_single_site."""
    key = (nucleus, float(larmor_MHz), float(mas_hz), tuple(map(float, zetas)),
           tuple(map(float, weights)), float(eta), int(n_ssb), float(x0),
           float(x1), int(npts))
    hit = _ENSEMBLE_MEMO.get(key)
    if hit is not None:
        return hit
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method.lib import BlochDecaySpectrum
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator

    B0 = larmor_MHz / abs(Isotope(symbol=nucleus).gyromagnetic_ratio)
    zetas = np.asarray(zetas, float)
    systems = single_site_system_generator(
        isotope=nucleus, isotropic_chemical_shift=0.0,
        shielding_symmetric={"zeta": zetas, "eta": np.full(zetas.size, float(eta))},
        abundance=np.asarray(weights, float) * 100.0, rtol=0.0)
    method = BlochDecaySpectrum(
        channels=[nucleus], magnetic_flux_density=B0, rotor_frequency=mas_hz,
        spectral_dimensions=[SpectralDimension(
            count=npts, spectral_width=abs(x1 - x0) * larmor_MHz,
            reference_offset=(x0 + x1) / 2.0 * larmor_MHz)])
    sim = Simulator(spin_systems=systems, methods=[method])
    sim.config.number_of_sidebands = int(n_ssb)
    sim.run()
    ds = sim.methods[0].simulation
    coords = ds.x[0].coordinates
    x = coords.value if str(coords.unit) == "ppm" \
        else coords.to("Hz").value / larmor_MHz
    y = np.asarray(ds.y[0].components[0].real, float)
    order = np.argsort(x)
    out = (np.asarray(x, float)[order], y[order])
    for a in out:
        a.setflags(write=False)
    if len(_ENSEMBLE_MEMO) >= _ENSEMBLE_MEMO_SIZE:
        _ENSEMBLE_MEMO.pop(next(iter(_ENSEMBLE_MEMO)))
    _ENSEMBLE_MEMO[key] = out
    return out


def _render_csa_czjzek(v: dict, ctx: SimContext) -> np.ndarray:
    """Disordered CSA: the shielding-anisotropy powder pattern averaged over a
    Gaussian distribution of ζ (width σζ) — the CSA analogue of a Czjzek quad
    distribution, for glassy/amorphous shielding.

    Until 0.17 the average was five patterns at ζ0 + (-2..2) σζ, each divided
    by its own maximum before the Gaussian weights (so weighted by height,
    not area), with a fixed 16 sidebands. Against a 481-bin mrsimulator
    ensemble (paper/measurements/smallcq_models, 31P 161.98 MHz, ζ 80 ppm,
    η 0.3, FWHM 1 ppm): static σζ 20 ppm 6.2 % of the peak and five maxima
    instead of one; 3 kHz MAS σζ 40 ppm 5.5 %. Now the nodes carry exact
    Gaussian bin masses in area, are spaced finely enough for the edges of
    a static pattern (_zeta_nodes), and the sideband count is sized like
    csa_mas' (_n_ssb_for) from the largest node |ζ|."""
    from larmor.models._singlesite import sim_points
    from larmor.models.quadrupolar import _broaden_shift

    z0 = float(v["zeta_ppm"])
    sig = max(float(v.get("sigma_zeta_ppm", 20.0)), 0.0)
    fwhm = float(v["shift_fwhm_ppm"])
    zs, w = _zeta_nodes(z0, sig, _resolution_ppm(fwhm, ctx))
    x0, x1 = float(ctx.x_ppm[0]), float(ctx.x_ppm[-1])
    xs, ys = _zeta_ensemble(
        ctx.nucleus, float(ctx.larmor_MHz), float(ctx.spin_rate_Hz), zs, w,
        float(v["eta"]), _n_ssb_for(float(np.max(np.abs(zs))), ctx),
        x0, x1, sim_points(len(ctx.x_ppm)))
    y = _broaden_shift(xs, ys, v["isotropic_chemical_shift_ppm"], fwhm)
    peak = y.max()
    y = v["amplitude"] * (y / peak) if peak > 0 else y
    return np.interp(ctx.x_ppm, xs, y, left=0.0, right=0.0)


register(Model(
    name="csa_czjzek",
    label="CSA distribution (disordered)",
    description="Disordered shielding anisotropy: the CSA powder pattern averaged "
                "over a Gaussian distribution of ζ (width σζ) — the CSA analogue "
                "of the quadrupolar Czjzek, for glasses.",
    params=(
        ParamDef("isotropic_chemical_shift_ppm", "pos", 0.0, "ppm",
                 "isotropic chemical shift"),
        ParamDef("zeta_ppm", "zeta", 50.0, "ppm", "mean shielding anisotropy",
                 min=-1000.0, max=1000.0),
        ParamDef("sigma_zeta_ppm", "sz", 20.0, "ppm", "ζ distribution width",
                 min=0.0, max=500.0),
        ParamDef("eta", "eta", 0.3, "", "shielding asymmetry", min=0.0, max=1.0),
        ParamDef("shift_fwhm_ppm", "fwhm", 2.0, "ppm", "Gaussian broadening",
                 min=0.05),
        ParamDef("amplitude", "amp", 1.0, "", "peak height", min=0.0),
    ),
    render=_render_csa_czjzek,
))


register(Model(
    name="csa_mas",
    label="CSA powder (MAS/static)",
    description="Shielding-anisotropy powder pattern with physical spinning "
                "sidebands whose intensities follow Herzfeld & Berger (1980) "
                "from ζ and η (spin rate 0 = static). Replaces manual 'ss "
                "band' lines; Tools > Herzfeld–Berger sideband analysis reads "
                "ζ, η off the measured manifold to seed it.",
    params=(
        ParamDef("isotropic_chemical_shift_ppm", "pos", 0.0, "ppm",
                 "isotropic chemical shift"),
        ParamDef("zeta_ppm", "zeta", 50.0, "ppm",
                 "shielding anisotropy (Haeberlen zeta)", min=-1000.0, max=1000.0),
        ParamDef("eta", "eta", 0.3, "", "shielding asymmetry", min=0.0, max=1.0),
        ParamDef("shift_fwhm_ppm", "fwhm", 2.0, "ppm", "Gaussian broadening",
                 min=0.05),
        ParamDef("amplitude", "amp", 1.0, "", "peak height", min=0.0),
    ),
    render=_render_csa,
))
