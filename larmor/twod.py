"""2D fitting: MQMAS (and any 2D VAS method) with the same model registry.

Architecture mirrors the 1D engine exactly, one dimension up:

  * a (Cq, eta) BASIS of 2D subspectra is simulated once per
    (nucleus, field, method, window) via mrsimulator's ThreeQ_VAS / FiveQ_VAS
    and cached;
  * czjzek / ext_czjzek sites are then just REWEIGHTINGS of that basis, so a
    fit iteration costs one matrix product -- the same trick that makes the
    1D Czjzek fits fast;
  * discrete sites (quad_ct, quad_csa) are simulated at their own (Cq, eta)
    on the kernel's grid, cached on 1 kHz / 0.001 keys and interpolated
    linearly between neighbouring keys (discrete_pattern_2d).

The isotropic dimension follows mrsimulator's convention: its ThreeQ_VAS
method already applies the standard shearing/scaling affine transform, so F1
is a true isotropic axis and no manual shear factor has to be hardcoded here.
"""
from __future__ import annotations

import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .convert import mrsim_axis_ppm

_KERNEL2D_CACHE: dict[tuple, "Kernel2D"] = {}
#: exact single-site 2D patterns of discrete sites, see discrete_pattern_2d;
#: least recently used entries go first (a 96 x 192 pattern is 147 kB)
_DISCRETE2D_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
DISCRETE2D_CACHE_SIZE = 512
_CZJZEK_UNIT_CACHE: dict[tuple, tuple] = {}

METHODS = {"3QMAS": "ThreeQ_VAS", "5QMAS": "FiveQ_VAS", "ST1": "ST1_VAS"}

#: CT second-order shift (ppm) of the larger probe of qis_slope: 15 ppm keeps both
#: probes' F1 and F2 positions well inside the +-200 ppm simulation window, with
#: the smaller probe's pattern spanning several of its 0.39 ppm points.
QIS_PROBE_PPM = 15.0

#: user-tunable MQMAS kernel resolution (dmfit Computing parameters, nuQ block).
MQMAS_SETTINGS = {"n2": 192, "n1": 96, "n_cq": 40, "n_eta": 6, "cq_max_MHz": 16.0}


def clear_kernel_cache():
    _KERNEL2D_CACHE.clear()
    _DISCRETE2D_CACHE.clear()
    _CZJZEK_UNIT_CACHE.clear()


# --------------------------------------------------------------------------
@dataclass
class Data2D:
    """A processed 2D spectrum on ppm axes. F2 = direct/MAS, F1 = indirect.

    ``z`` is the real-real quadrant. When the imaginary quadrants ``ri`` (imag
    along F2), ``ir`` (imag along F1) and ``ii`` are present, phase correction
    is exact (true hypercomplex) instead of Hilbert-reconstructed.
    """

    f2_ppm: np.ndarray               # (n2,) ascending
    f1_ppm: np.ndarray               # (n1,) ascending
    z: np.ndarray                    # (n1, n2) real (rr)
    nucleus: str = ""
    larmor_MHz: float = 0.0
    spin_rate_Hz: float = 0.0
    source: str = ""
    notes: list[str] = field(default_factory=list)
    ri: np.ndarray | None = None     # imag along F2 (direct)
    ir: np.ndarray | None = None     # imag along F1 (indirect)
    ii: np.ndarray | None = None     # imag-imag

    @property
    def has_hyper(self) -> bool:
        return self.ri is not None and self.ir is not None and self.ii is not None

    def _like(self, z, ri=None, ir=None, ii=None) -> "Data2D":
        return Data2D(self.f2_ppm, self.f1_ppm, z, self.nucleus,
                      self.larmor_MHz, self.spin_rate_Hz, self.source,
                      list(self.notes), ri, ir, ii)

    def region(self, f2_range=None, f1_range=None) -> "Data2D":
        s2 = np.ones(self.f2_ppm.shape, bool)
        s1 = np.ones(self.f1_ppm.shape, bool)
        if f2_range:
            s2 = ((self.f2_ppm >= min(f2_range)) & (self.f2_ppm <= max(f2_range)))
        if f1_range:
            s1 = ((self.f1_ppm >= min(f1_range)) & (self.f1_ppm <= max(f1_range)))
        ix = np.ix_(s1, s2)
        cut = (lambda a: a[ix] if a is not None else None)
        return Data2D(f2_ppm=self.f2_ppm[s2], f1_ppm=self.f1_ppm[s1],
                      z=self.z[ix], nucleus=self.nucleus,
                      larmor_MHz=self.larmor_MHz,
                      spin_rate_Hz=self.spin_rate_Hz, source=self.source,
                      notes=list(self.notes),
                      ri=cut(self.ri), ir=cut(self.ir), ii=cut(self.ii))

    def normalized(self) -> "Data2D":
        k = np.abs(self.z).max() or 1.0
        sc = (lambda a: a / k if a is not None else None)
        return self._like(self.z / k, sc(self.ri), sc(self.ir), sc(self.ii))

    def projection(self, axis: str = "f2", mode: str = "skyline") -> np.ndarray:
        red = np.max if mode == "skyline" else np.sum
        return red(self.z, axis=0 if axis == "f2" else 1)

    def transposed(self) -> "Data2D":
        """Swap F1 and F2 (dmfit Transpose RR)."""
        t = (lambda a: a.T if a is not None else None)
        return Data2D(self.f1_ppm, self.f2_ppm, self.z.T, self.nucleus,
                      self.larmor_MHz, self.spin_rate_Hz, self.source,
                      list(self.notes),
                      ri=t(self.ir), ir=t(self.ri), ii=t(self.ii))

    def reversed_axis(self, axis: str) -> "Data2D":
        """Mirror the intensity along one axis (dmfit Reverse F1/F2)."""
        ax = 1 if axis == "f2" else 0
        flip = (lambda a: np.flip(a, ax) if a is not None else None)
        return self._like(np.flip(self.z, ax), flip(self.ri), flip(self.ir),
                          flip(self.ii))

    def shifted(self, d2: float, d1: float) -> "Data2D":
        """Relabel the axes (calibrate): F2 moves by ``d2`` ppm, F1 by ``d1``.
        The intensities (all quadrants) are shared, not copied."""
        return Data2D(self.f2_ppm + d2, self.f1_ppm + d1, self.z, self.nucleus,
                      self.larmor_MHz, self.spin_rate_Hz, self.source,
                      list(self.notes), self.ri, self.ir, self.ii)

    def symmetrized(self) -> "Data2D":
        """Symmetrize about the F1=F2 diagonal (dmfit 2D 'Symmetric'): average z
        with its transpose on a common square grid. Useful to clean MQMAS
        auto-correlation ridges."""
        from scipy.interpolate import RegularGridInterpolator

        lo = max(self.f1_ppm.min(), self.f2_ppm.min())
        hi = min(self.f1_ppm.max(), self.f2_ppm.max())
        n = max(self.z.shape)
        g = np.linspace(lo, hi, n)
        interp = RegularGridInterpolator((self.f1_ppm, self.f2_ppm), self.z,
                                         bounds_error=False, fill_value=0.0)
        G1, G2 = np.meshgrid(g, g, indexing="ij")
        zg = interp(np.stack([G1.ravel(), G2.ravel()], -1)).reshape(n, n)
        zs = 0.5 * (zg + zg.T)
        return Data2D(g, g, zs, self.nucleus, self.larmor_MHz,
                      self.spin_rate_Hz, self.source, list(self.notes) +
                      ["symmetrized about the diagonal"])

    def diagonal(self) -> tuple[np.ndarray, np.ndarray]:
        """The trace along F1 = F2 (dmfit Extract Diag). Returns (ppm, amp)."""
        from scipy.interpolate import RegularGridInterpolator

        lo = max(self.f1_ppm.min(), self.f2_ppm.min())
        hi = min(self.f1_ppm.max(), self.f2_ppm.max())
        g = np.linspace(lo, hi, max(self.z.shape))
        interp = RegularGridInterpolator((self.f1_ppm, self.f2_ppm), self.z,
                                         bounds_error=False, fill_value=0.0)
        return g, interp(np.stack([g, g], axis=-1))

    def phased(self, axis: str, p0_deg: float, p1_deg: float,
               pivot_ppm: float | None = None) -> "Data2D":
        """Zero/first-order phase along one axis, TopSpin-style.

        axis 'f2' phases the direct dimension (rows), 'f1' the indirect one
        (columns). A processed 2rr keeps only the real part, so the dispersive
        companion is reconstructed by a Hilbert transform along the axis
        (Kramers-Kronig) -- the same trick ssNake uses to re-phase an
        already-transformed spectrum. p1 pivots about ``pivot_ppm`` (default:
        the axis centre).
        """
        if p0_deg == 0.0 and p1_deg == 0.0:
            return self
        ax = 1 if axis == "f2" else 0
        coords = self.f2_ppm if axis == "f2" else self.f1_ppm
        n = self.z.shape[ax]
        if n < 2:
            return self
        piv = _pivot_index(coords, pivot_ppm)
        ramp = (np.arange(n) - piv) / max(n, 1)
        # op_phase's convention (TopSpin's PHC0 sense) on TopSpin's quadrants,
        # which hold the conjugate: phi = -theta (see phase_1d)
        phase = np.deg2rad(-p0_deg + p1_deg * ramp)
        shape = [1, 1]; shape[ax] = n
        if self.has_hyper:
            # exact hypercomplex rotation of all four quadrants
            c = np.cos(phase).reshape(tuple(shape))
            s = np.sin(phase).reshape(tuple(shape))
            rr, ri, ir, ii = self.z, self.ri, self.ir, self.ii
            if axis == "f2":
                return self._like(rr * c + ri * s, -rr * s + ri * c,
                                  ir * c + ii * s, -ir * s + ii * c)
            return self._like(rr * c + ir * s, ri * c + ii * s,
                              -rr * s + ir * c, -ri * s + ii * c)
        # fallback: reconstruct the dispersive part from the real spectrum
        from scipy.signal import hilbert

        analytic = hilbert(np.asarray(self.z, float), axis=ax)
        out = np.real(analytic * np.exp(-1j * phase).reshape(tuple(shape)))
        return self._like(out)

    def phase_line(self, axis: str, idx: int, p0_deg: float, p1_deg: float,
                   pivot_ppm: float | None = None) -> np.ndarray:
        """Phased 1D reference row/column for the live phasing preview, exact
        when the imaginary quadrant is available."""
        if axis == "f2":
            rr = self.z[idx]
            im = self.ri[idx] if self.ri is not None else None
            coords = self.f2_ppm
        else:
            rr = self.z[:, idx]
            im = self.ir[:, idx] if self.ir is not None else None
            coords = self.f1_ppm
        if im is None:
            return phase_1d(rr, coords, p0_deg, p1_deg, pivot_ppm)
        n = rr.size
        piv = _pivot_index(coords, pivot_ppm)
        ramp = (np.arange(n) - piv) / max(n, 1)
        phase = np.deg2rad(-p0_deg + p1_deg * ramp)
        return rr * np.cos(phase) + im * np.sin(phase)


def _pivot_index(coords: np.ndarray, pivot_ppm: float | None) -> int:
    n = len(coords)
    if pivot_ppm is None:
        return n // 2
    return int(np.argmin(np.abs(np.asarray(coords) - pivot_ppm)))


def phase_1d(y: np.ndarray, coords: np.ndarray, p0_deg: float, p1_deg: float,
             pivot_ppm: float | None = None) -> np.ndarray:
    """Phase one real trace exactly as :meth:`Data2D.phased` phases each line,
    so a live single-row/column preview matches the applied 2D result."""
    if p0_deg == 0.0 and p1_deg == 0.0:
        return np.asarray(y, float)
    from scipy.signal import hilbert

    y = np.asarray(y, float)
    n = y.size
    piv = _pivot_index(coords, pivot_ppm)
    ramp = (np.arange(n) - piv) / max(n, 1)
    # scipy's analytic signal y + iH(y) is in TopSpin's (conjugate) sense:
    # Re[(y + iH) exp(-i phi)] with phi = -theta is op_phase's theta on
    # y - iH (op_hilbert); before 0.17 phi was +p0 + p1*ramp
    return np.real(hilbert(y) * np.exp(-1j * np.deg2rad(-p0_deg + p1_deg * ramp)))


def read_bruker_2d(expno: str | Path, procno: int = 1) -> Data2D:
    """Read a processed Bruker 2D (2rr) via the universal reader.

    Accepts an EXPNO folder, a pdata folder, or a 2rr file path. Real
    spectroscopic 2Ds get ppm F1 axes; pseudo-2D (relaxation) datasets keep
    their arrayed F1 coordinates.
    """
    from larmor.io import bruker

    p = Path(expno)
    # allow the historical (expno, procno) call as well as a direct file path
    if p.is_dir() and (p / "pdata" / str(procno) / "2rr").exists():
        p = p / "pdata" / str(procno) / "2rr"
    data = bruker.read(p)
    if data.ndim != 2:
        raise ValueError(f"{expno} is not a 2D dataset")
    if data.domain != "freq":
        raise ValueError("this is a raw 2D FID; Fourier-transform it first "
                         "(larmor.fourier.ft2d)")
    f1_axis, f2_axis = data.axes
    h = data.hyper or {}
    d = Data2D(f2_ppm=f2_axis.values, f1_ppm=f1_axis.values, z=data.data,
               nucleus=data.nucleus, larmor_MHz=data.meta["larmor_MHz"],
               spin_rate_Hz=data.meta.get("masr_Hz") or 0.0,
               source=str(expno),
               ri=h.get("ri"), ir=h.get("ir"), ii=h.get("ii"))
    d.notes = list(data.warnings)
    if data.is_pseudo2d:
        d.notes.append(f"pseudo-2D: F1 is '{f1_axis.label}' in {f1_axis.unit}")
    return d


def shear(data: Data2D, factor: float, ref_ppm: float = 0.0) -> Data2D:
    """Manual shear: F1' = F1 + factor * (F2 - ref).

    mrsimulator's MQMAS methods already deliver a sheared isotropic axis, so
    this exists for data processed elsewhere (TopSpin without xfshear, ssNake
    workflows).
    """
    out = np.empty_like(data.z)
    for j, f2 in enumerate(data.f2_ppm):
        shift = factor * (f2 - ref_ppm)
        out[:, j] = np.interp(data.f1_ppm - shift, data.f1_ppm, data.z[:, j],
                              left=0.0, right=0.0)
    d = Data2D(data.f2_ppm, data.f1_ppm, out, data.nucleus, data.larmor_MHz,
               data.spin_rate_Hz, data.source, list(data.notes))
    d.notes.append(f"sheared by {factor:g} about {ref_ppm:g} ppm")
    return d


def replay_ops(data: Data2D, ops: list[dict]) -> Data2D:
    """Re-apply a recorded list of 2D processing operations to a freshly
    loaded map -- the contour view's op log, saved in a project bundle instead
    of the processed arrays. Each entry is ``{"op": name, ...}``:

    * ``phase``: ``axis``, ``p0``, ``p1``, ``pivot`` (ppm or None) -> :meth:`Data2D.phased`
    * ``shear``: ``factor`` (and optional ``ref_ppm``) -> :func:`shear`
    * ``transpose`` / ``rev_f2`` / ``rev_f1`` / ``symmetrize`` -> the Data2D methods
    * ``shift``: ``d2``, ``d1`` -> :meth:`Data2D.shifted` (calibrate)

    A thin dispatcher over the same pure functions the view calls live, so the
    replay is identical by construction (hypercomplex phasing included). An
    unknown op raises ``ValueError`` naming it rather than silently returning a
    map that differs from what was saved. Empty ``ops`` returns ``data``."""
    for step in ops:
        step = dict(step)
        name = step.pop("op", None)
        if name == "phase":
            data = data.phased(step.get("axis", "f2"), float(step.get("p0", 0.0)),
                               float(step.get("p1", 0.0)), step.get("pivot"))
        elif name == "shear":
            data = shear(data, float(step["factor"]),
                         float(step.get("ref_ppm", 0.0)))
        elif name == "transpose":
            data = data.transposed()
        elif name == "rev_f2":
            data = data.reversed_axis("f2")
        elif name == "rev_f1":
            data = data.reversed_axis("f1")
        elif name == "symmetrize":
            data = data.symmetrized()
        elif name == "shift":
            data = data.shifted(float(step.get("d2", 0.0)),
                                float(step.get("d1", 0.0)))
        else:
            raise ValueError(f"unknown 2D operation {name!r} in the recorded "
                             "op list")
    return data


# --------------------------------------------------------------------------
_CS_SCALE_CACHE: dict = {}


def f1_cs_scale(nucleus: str, larmor_MHz: float, method: str = "3QMAS") -> float:
    """The factor c by which an isotropic chemical shift moves the F1 (indirect)
    axis relative to F2 in mrsimulator's named MQMAS method.

    A pure-CS site at δiso lands at F2 = δiso but F1 = c·δiso — for ²⁷Al 3QMAS
    c = -17/31 ≈ -0.548, NOT +1. This is the shear/scaling convention of the
    isotropic dimension and is spin- and coherence-order dependent; measuring it
    once from a reference simulation keeps it correct for every nucleus/method.
    """
    key = (nucleus, float(larmor_MHz), method)   # exact: see build_mqmas_kernel
    if key in _CS_SCALE_CACHE:
        return _CS_SCALE_CACHE[key]
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method import lib as method_lib
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator

    B0 = larmor_MHz / abs(Isotope(symbol=nucleus).gyromagnetic_ratio)
    ref = 50.0                                   # a pure-CS probe shift (ppm)
    sw = 400.0 * larmor_MHz                       # wide window so it never clips
    systems = single_site_system_generator(
        isotope=nucleus, isotropic_chemical_shift=[ref],
        quadrupolar={"Cq": [2e4], "eta": [0.0]}, abundance=[100.0])
    m = getattr(method_lib, METHODS[method])(
        channels=[nucleus], magnetic_flux_density=B0,
        spectral_dimensions=[SpectralDimension(count=256, spectral_width=sw),
                             SpectralDimension(count=256, spectral_width=sw)])
    sim = Simulator(spin_systems=systems, methods=[m]); sim.run()
    ds = sim.methods[0].simulation
    # c is a pure number (-17/31 for I = 5/2 3QMAS, 17/8 for 3/2, -17/73 for
    # 7/2, -17/127 for 9/2). mrsimulator places the probe's F1 shift with the
    # dimension's origin offset (the nucleus reference frequency), not with the
    # Larmor frequency convert.mrsim_axis_ppm divides by, so F1 is read here in
    # Hz over that offset; Hz / Larmor carried the ratio of the two (up to
    # 0.3 % for 93Nb) into c and the QIS slope (audit20, 2026-12-10)
    f1_hz = mrsim_axis_ppm(ds.x[1], larmor_MHz) * float(larmor_MHz)
    ref_MHz = float(ds.x[1].origin_offset.to("Hz").value) * 1e-6
    z = np.asarray(ds.y[0].components[0].real, float)   # (x1, x0)
    proj = np.clip(z.sum(axis=1), 0, None)              # onto F1
    c = (float((proj * f1_hz).sum() / proj.sum() / ref_MHz / ref)
         if proj.sum() and ref_MHz > 0 else 1.0)
    _CS_SCALE_CACHE[key] = c
    return c


_QIS_SLOPE_CACHE: dict = {}


def qis_slope(nucleus: str, larmor_MHz: float, method: str = "3QMAS") -> float:
    """Slope dF1/dF2 of the quadrupolar-induced-shift (QIS) axis in the
    δ1-isotropic MQMAS plane: the direction a site moves as C_Q grows at fixed
    δiso. The chemical-shift (CS) axis is the diagonal (slope 1); the QIS axis
    slope is measured from the centres of gravity of two reference simulations, not
    assumed; it comes out at -10/17 within 0.02 % for spins 3/2, 5/2 and 7/2 and for
    3QMAS, 5QMAS and ST1 (paper/measurements, 2026-12-09). The two probe C_Q are
    sized from the analytic central-transition shift
    (convert.ct_second_order_shift_ppm), so both powder patterns span many points of
    the simulation grid and stay inside its window at any field. Fixed 1 and 6 MHz
    probes on 384 points gave -0.5820 for ²⁷Al at 130 MHz (the 1 MHz pattern,
    0.35 ppm wide, inside one 1-ppm point) and NaN for ¹¹B at 64 MHz (the 6 MHz
    probe outside the window)."""
    key = (nucleus, float(larmor_MHz), method)   # exact: see build_mqmas_kernel
    if key in _QIS_SLOPE_CACHE:
        return _QIS_SLOPE_CACHE[key]
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method import lib as method_lib
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator

    from .convert import ct_second_order_shift_ppm

    cs = f1_cs_scale(nucleus, larmor_MHz, method)
    iso = Isotope(symbol=nucleus)
    B0 = larmor_MHz / abs(iso.gyromagnetic_ratio)
    # two probe C_Q at δiso = 0: the larger puts the CT centre of gravity
    # QIS_PROBE_PPM below δiso, the smaller (half the C_Q) a quarter of that
    per_mhz2 = abs(ct_second_order_shift_ppm(1.0, float(iso.spin), larmor_MHz))
    cq_hi = float(np.sqrt(QIS_PROBE_PPM / per_mhz2))
    cqs = [0.5 * cq_hi * 1e6, cq_hi * 1e6]
    sw = 400.0 * larmor_MHz
    systems = single_site_system_generator(
        isotope=nucleus, isotropic_chemical_shift=[0.0, 0.0],
        quadrupolar={"Cq": cqs, "eta": [0.0, 0.0]}, abundance=[100.0, 100.0])
    m = getattr(method_lib, METHODS[method])(
        channels=[nucleus], magnetic_flux_density=B0,
        spectral_dimensions=[SpectralDimension(count=1024, spectral_width=sw),
                             SpectralDimension(count=1024, spectral_width=sw)])
    sim = Simulator(spin_systems=systems, methods=[m])
    sim.config.decompose_spectrum = "spin_system"; sim.run()
    ds = sim.methods[0].simulation
    a2 = mrsim_axis_ppm(ds.x[0], larmor_MHz)
    a1 = mrsim_axis_ppm(ds.x[1], larmor_MHz) / cs               # -> δ1-isotropic
    cg = []
    for dv in ds.y:
        z = np.clip(np.asarray(dv.components[0].real, float), 0, None)
        p2 = z.sum(axis=0); p1 = z.sum(axis=1)
        cg.append(((p2 * a2).sum() / p2.sum(), (p1 * a1).sum() / p1.sum()))
    (f2a, f1a), (f2b, f1b) = cg
    slope = (f1b - f1a) / (f2b - f2a) if abs(f2b - f2a) > 1e-9 else -0.5
    _QIS_SLOPE_CACHE[key] = float(slope)
    return float(slope)


@dataclass
class Kernel2D:
    f2_ppm: np.ndarray               # (n2,)
    f1_ppm: np.ndarray               # (n1,)
    K: np.ndarray                    # (ngrid, n1, n2) basis subspectra
    cq_grid_MHz: np.ndarray
    eta_grid: np.ndarray
    f1_cs_scale: float = 1.0         # δiso moves F1 by c·δiso (see f1_cs_scale())
    # what the basis was simulated for; the czjzek render needs them (a kernel
    # built without them renders czjzek sites from the basis, see
    # simulate_site_2d)
    nucleus: str = ""
    larmor_MHz: float = 0.0
    method: str = "3QMAS"
    # (f2_window, f1_window, n2, n1) of build_mqmas_kernel: discrete sites are
    # simulated on the same grid (discrete_pattern_2d); None = render them from
    # the basis (bilinear, discrete_site_weights)
    grid: tuple | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.f1_ppm.size, self.f2_ppm.size)

    def weights(self, sigma_MHz: float) -> np.ndarray:
        from mrsimulator.models import CzjzekDistribution

        res = CzjzekDistribution(sigma=sigma_MHz).pdf(
            pos=[self.cq_grid_MHz, self.eta_grid])
        amp = np.asarray(res[-1] if isinstance(res, (tuple, list)) else res)
        w = amp.ravel()
        s = w.sum()
        return w / s if s else w

    def ext_weights(self, cq_MHz: float, eta: float, eps: float) -> np.ndarray:
        """Extended-Czjzek weights on this basis: the deterministic ensemble
        of the 1D model (larmor.models.quadrupolar.ext_czjzek_weights; until
        0.17 mrsimulator's unseeded, signed-C_Q pdf, see there)."""
        from larmor.models.quadrupolar import ext_czjzek_weights

        return ext_czjzek_weights(self.cq_grid_MHz, self.eta_grid,
                                  cq_MHz, eta, eps)


def _linear_pairs(grid: np.ndarray, x: float) -> list[tuple[int, float]]:
    """(index, weight) of the two grid points bracketing x for linear
    interpolation; x outside the grid takes the end point."""
    n = len(grid)
    if n == 1:
        return [(0, 1.0)]
    x = min(max(float(x), float(grid[0])), float(grid[-1]))
    j = int(np.clip(np.searchsorted(grid, x), 1, n - 1))
    t = (x - float(grid[j - 1])) / (float(grid[j]) - float(grid[j - 1]))
    return [(j - 1, 1.0 - t), (j, t)]


def discrete_site_weights(kernel: "Kernel2D", cq_MHz: float, eta: float) -> np.ndarray:
    """Basis weights of one discrete (C_Q, η) site, bilinear between the four
    neighbouring basis patterns: the render of a kernel that does not record
    its grid (``Kernel2D.grid`` None). A blend of two patterns is not the
    pattern in between, so a fit has a local minimum in every grid cell; built
    kernels use discrete_pattern_2d instead."""
    n_cq = len(kernel.cq_grid_MHz)
    w = np.zeros(n_cq * len(kernel.eta_grid))
    for ie, we in _linear_pairs(kernel.eta_grid, eta):      # K is eta-major
        for ic, wc in _linear_pairs(kernel.cq_grid_MHz, cq_MHz):
            w[ie * n_cq + ic] += we * wc
    return w


def discrete_pattern_2d(kernel: "Kernel2D", cq_MHz: float, eta: float) -> np.ndarray:
    """The 2D pattern (n1, n2) of one discrete (C_Q, η) site at δiso = 0 on the
    kernel's grid, simulated for that site (the basis is not used).

    Patterns are cached on 1 kHz / 0.001 keys and interpolated linearly between
    the neighbouring keys, as in 1D (render_single_site), so the model changes
    smoothly with C_Q and η. Until 2026-12-09 a discrete site took the nearest
    basis pattern: C_Q and η were a staircase (0.41 MHz and 0.2 steps on the
    default grid) that the fit never left, and 2D fits returned the start C_Q
    exactly, without an error."""
    from larmor.models._singlesite import _corners

    f2_window, f1_window, n2, n1 = kernel.grid
    base = (kernel.nucleus, float(kernel.larmor_MHz), kernel.method,
            tuple(float(v) for v in f2_window), tuple(float(v) for v in f1_window),
            int(n2), int(n1))
    cq = abs(float(cq_MHz))
    corners = [(kq, wq, ke, we)
               for kq, wq in _corners(cq, 1e-3)
               for ke, we in _corners(min(max(float(eta), 0.0), 1.0), 1e-3, hi=1.0)]
    missing = [(kq, ke) for kq, _, ke, _ in corners
               if base + (kq, ke) not in _DISCRETE2D_CACHE]
    if missing:
        _, _, K, _ = _simulate_2d_basis(
            kernel.nucleus, kernel.larmor_MHz, f2_window, f1_window, n2, n1,
            kernel.method, np.array([kq * 1e-3 for kq, _ in missing]),
            np.array([ke * 1e-3 for _, ke in missing]))
        for (kq, ke), pattern in zip(missing, K):
            area = float(pattern.sum())     # unit area: batches differ in abundance
            _DISCRETE2D_CACHE[base + (kq, ke)] = pattern / area if area > 0 else pattern
    z = np.zeros(kernel.shape)
    for kq, wq, ke, we in corners:
        _DISCRETE2D_CACHE.move_to_end(base + (kq, ke))
        z = z + (wq * we) * _DISCRETE2D_CACHE[base + (kq, ke)]
    while len(_DISCRETE2D_CACHE) > DISCRETE2D_CACHE_SIZE:
        _DISCRETE2D_CACHE.popitem(last=False)
    return z


def _simulate_2d_basis(nucleus: str, larmor_MHz: float, f2_window, f1_window,
                       n2: int, n1: int, method: str, cqs_MHz: np.ndarray,
                       etas: np.ndarray):
    """mrsimulator 2D patterns of single sites (C_Q, η) at δiso = 0 on the
    window grid: (f2_ppm, f1_ppm in the δ1-isotropic convention, K with one
    (n1, n2) pattern per site, f1_cs_scale), both axes ascending."""
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method import lib as method_lib
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator

    if method not in METHODS:
        raise ValueError(f"unknown 2D method {method!r} (valid: {list(METHODS)})")
    method_cls = getattr(method_lib, METHODS[method])

    B0 = larmor_MHz / abs(Isotope(symbol=nucleus).gyromagnetic_ratio)
    n = len(cqs_MHz)
    systems = single_site_system_generator(
        isotope=nucleus, isotropic_chemical_shift=0.0,
        quadrupolar={"Cq": np.asarray(cqs_MHz, float) * 1e6,
                     "eta": np.asarray(etas, float)},
        abundance=np.full(n, 100.0 / n))
    if not isinstance(systems, list):
        systems = [systems]

    # f1_window is the desired δ1-ISOTROPIC range (CS on the diagonal, ≈ δiso).
    # mrsimulator returns its sheared F1 scaled by c (= f1_cs_scale), so simulate
    # over the native window c·(iso window) and rescale the result back to iso.
    cs = f1_cs_scale(nucleus, larmor_MHz, method)
    nat = sorted((cs * f1_window[0], cs * f1_window[1]))
    f1n_lo, f1n_hi = nat[0], nat[1]

    sw2 = abs(f2_window[0] - f2_window[1]) * larmor_MHz
    sw1 = abs(f1n_hi - f1n_lo) * larmor_MHz
    ro2 = 0.5 * (f2_window[0] + f2_window[1]) * larmor_MHz
    ro1 = 0.5 * (f1n_hi + f1n_lo) * larmor_MHz
    m = method_cls(
        channels=[nucleus], magnetic_flux_density=B0,
        spectral_dimensions=[
            SpectralDimension(count=n1, spectral_width=sw1,
                              reference_offset=ro1, label="iso"),
            SpectralDimension(count=n2, spectral_width=sw2,
                              reference_offset=ro2, label="MAS"),
        ])
    sim = Simulator(spin_systems=systems, methods=[m])
    sim.config.decompose_spectrum = "spin_system"
    sim.run()

    ds = sim.methods[0].simulation
    # mrsimulator returns x[0] = direct (MAS/F2), x[1] = indirect (iso/F1)
    f2 = mrsim_axis_ppm(ds.x[0], larmor_MHz)
    f1 = mrsim_axis_ppm(ds.x[1], larmor_MHz) / cs                       # sheared native -> δ1-isotropic
    o2, o1 = np.argsort(f2), np.argsort(f1)        # (cs < 0 flips F1 -> re-sort)
    K = np.array([np.asarray(dv.components[0].real, float)[np.ix_(o1, o2)]
                  for dv in ds.y])
    return np.asarray(f2)[o2], np.asarray(f1)[o1], K, cs


def build_mqmas_kernel(nucleus: str, larmor_MHz: float,
                       f2_window: tuple[float, float],
                       f1_window: tuple[float, float],
                       n2: int = 192, n1: int = 96,
                       method: str = "3QMAS",
                       cq_max_MHz: float = 16.0, n_cq: int = 40,
                       n_eta: int = 6) -> Kernel2D:
    """Simulate the (Cq, eta) basis of 2D subspectra once (cached).

    Grids are coarser than in 1D on purpose: a 2D basis is n_cq*n_eta*n1*n2
    floats, so 40x6 on a 96x192 window is ~35 MB -- large but workable, while
    the 1D grid (80x11) would be 8x that.

    No spin rate: mrsimulator's named 2D methods fix the rotor frequency at
    the infinite-spinning limit by design (sidebands are not modelled in
    MQMAS), and reject any other value.
    """
    # Exact values, as in engine.build_kernel: a rounded key let two maps a
    # few 1e-7 apart share the kernel built from the first one's values.
    key = (nucleus, float(larmor_MHz), tuple(float(v) for v in f2_window),
           tuple(float(v) for v in f1_window), int(n2), int(n1), method,
           float(cq_max_MHz), int(n_cq), int(n_eta))
    if key in _KERNEL2D_CACHE:
        return _KERNEL2D_CACHE[key]

    cq_grid = np.linspace(0.05, cq_max_MHz, n_cq)
    eta_grid = np.linspace(0, 1, n_eta)
    CQ, ETA = np.meshgrid(cq_grid, eta_grid, indexing="xy")   # K is eta-major
    f2, f1, K, cs = _simulate_2d_basis(nucleus, larmor_MHz, f2_window, f1_window,
                                       n2, n1, method, CQ.ravel(), ETA.ravel())
    kernel = Kernel2D(f2_ppm=f2, f1_ppm=f1,
                      K=K, cq_grid_MHz=cq_grid, eta_grid=eta_grid, f1_cs_scale=cs,
                      nucleus=nucleus, larmor_MHz=float(larmor_MHz), method=method,
                      grid=(tuple(float(v) for v in f2_window),
                            tuple(float(v) for v in f1_window), int(n2), int(n1)))
    _KERNEL2D_CACHE[key] = kernel
    return kernel


# --------------------------------------------------------------------------
def _broaden_2d(z: np.ndarray, f1_ppm: np.ndarray, f2_ppm: np.ndarray,
                fwhm_f2: float, fwhm_f1: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    d2 = abs(f2_ppm[1] - f2_ppm[0]) if f2_ppm.size > 1 else 1.0
    d1 = abs(f1_ppm[1] - f1_ppm[0]) if f1_ppm.size > 1 else 1.0
    s2 = max(fwhm_f2 * to_sigma / d2, 0.0)
    s1 = max(fwhm_f1 * to_sigma / d1, 0.0)
    if s1 < 0.05 and s2 < 0.05:
        return z
    return gaussian_filter(z, sigma=(s1, s2), mode="constant")


def simulate_site_2d(site, kernel: Kernel2D) -> np.ndarray:
    """Render one recipe site as a 2D subspectrum on the kernel grid."""
    v = {k: p.value for k, p in site.params.items()}
    model = site.model
    if model == "czjzek" and kernel.nucleus and kernel.larmor_MHz > 0:
        return _render_czjzek_2d(v, kernel)
    if model == "czjzek":
        w = kernel.weights(v["sigma_Cq_MHz"])
    elif model == "ext_czjzek":
        w = kernel.ext_weights(v["Cq_MHz"], v["eta"], v["eps"])
    elif model in ("quad_ct", "quad_csa"):
        eta = v.get("eta_q", v.get("eta", 0.0))
        if kernel.grid is not None and kernel.nucleus and kernel.larmor_MHz > 0:
            w = None
            z = discrete_pattern_2d(kernel, v["Cq_MHz"], eta)
        else:
            w = discrete_site_weights(kernel, v["Cq_MHz"], eta)
    else:
        raise ValueError(f"model {model!r} has no 2D implementation "
                         "(2D supports czjzek, ext_czjzek, quad_ct, quad_csa)")

    if w is not None:
        z = np.tensordot(w, kernel.K, axes=(0, 0))      # (n1, n2)
    pos = v["isotropic_chemical_shift_ppm"]
    # The kernel's F1 axis is the δ1-isotropic convention (rescaled at build
    # time, see build_mqmas_kernel), so a pure-CS site lies on the diagonal:
    # δiso moves F2 and F1 together (slope 1).
    if model in ("czjzek", "ext_czjzek"):
        # Glass: the isotropic-shift *distribution* (dmfit's dCS) elongates the
        # peak ALONG THE DIAGONAL (both dims move with δiso), while the round
        # point broadening (dmfit's wid) is isotropic.
        z = _shift_smear_2d(z, kernel.f2_ppm, kernel.f1_ppm, pos,
                            v.get("shift_fwhm_ppm", 0.0))
        line = v.get("line_fwhm_ppm", 0.0)
        if line > 0.05:
            z = _broaden_2d(z, kernel.f1_ppm, kernel.f2_ppm, line, line)
    else:
        z = _shift_2d(z, kernel.f2_ppm, kernel.f1_ppm, pos, pos)
        fw = v.get("shift_fwhm_ppm", 1.0)
        z = _broaden_2d(z, kernel.f1_ppm, kernel.f2_ppm, fw, fw)
    peak = z.max()
    return v["amplitude"] * (z / peak) if peak > 0 else z


def _shift_smear_2d(z: np.ndarray, f2: np.ndarray, f1: np.ndarray,
                    pos_ppm: float, cs_fwhm_ppm: float) -> np.ndarray:
    """Place at δiso = pos_ppm on the diagonal (F2 and F1 both +pos) and, if
    cs_fwhm_ppm > 0, smear the chemical-shift *distribution* along the diagonal
    — the along-CS elongation of a disordered/glassy site, distinct from the
    round point broadening. (The kernel F1 axis is the δ1-isotropic convention,
    so the CS axis is the diagonal.)"""
    if cs_fwhm_ppm <= 0.1:
        return _shift_2d(z, f2, f1, pos_ppm, pos_ppm)
    sigma = cs_fwhm_ppm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    offs = np.linspace(-2.0 * sigma, 2.0 * sigma, 5)
    w = np.exp(-0.5 * (offs / sigma) ** 2)
    w /= w.sum()
    out = np.zeros_like(z)
    for o, wi in zip(offs, w):
        d = pos_ppm + float(o)
        out += wi * _shift_2d(z, f2, f1, d, d)
    return out


def _shift_2d(z: np.ndarray, f2: np.ndarray, f1: np.ndarray,
              pos_f2: float, pos_f1: float) -> np.ndarray:
    """Translate a δiso = 0 subspectrum by pos_f2 along F2 and pos_f1 along F1."""
    if abs(pos_f2) < 1e-12 and abs(pos_f1) < 1e-12:
        return z
    out = np.empty_like(z)
    for i in range(z.shape[0]):
        out[i] = np.interp(f2 - pos_f2, f2, z[i], left=0.0, right=0.0)
    if abs(pos_f1) >= 1e-12:
        out2 = np.empty_like(out)
        for j in range(z.shape[1]):
            out2[:, j] = np.interp(f1 - pos_f1, f1, out[:, j], left=0.0, right=0.0)
        return out2
    return out


# --------------------------------------------------------------------------
# Czjzek sites in 2D
#
# The (C_Q, eta) basis above bins every crystallite to the nearest point of
# the fit grid (1.2 x 1.9 ppm on the 27Al example), samples the Czjzek pdf at
# C_Q steps of 0.41 MHz and spreads the shift distribution over 5 discrete
# offsets. Against a direct ensemble (paper/measurements/smallcq2) a czjzek
# site with sigma <= 0.4 MHz came out 11-26 % (RMSD of the peak) off, and
# 3 % at sigma 0.8 MHz.
#
# mrsimulator's 2D methods are at infinite spinning: every frequency of the
# map is second-order quadrupolar, proportional to C_Q^2 / nu0 in BOTH
# dimensions. A Czjzek pdf is a function of C_Q / sigma (eta free), so the
# whole unbroadened pattern of width sigma is ONE pattern, computed once at
# sigma0 = 1 MHz, with both axes scaled by (sigma / sigma0)^2.
#
# The render works in the coordinates a = F2 - F1 (across the diagonal) and
# b = F1 (along it). The shift distribution moves a site along the diagonal,
# so it broadens b only; the round broadening (isotropic in F1, F2) has
# variance 2 s_l^2 in a, s_l^2 in b and covariance -s_l^2. The scaled pattern
# is deposited on an (a, b) grid whose steps follow those widths (fine
# across a thin ridge, coarse along a long one), each group of pattern cells
# at its own centre of mass (cloud in cell: area and centroid kept exactly),
# smoothed by the full Gaussian in Fourier space and read at the fit grid's
# points by cubic splines: no C_Q grid, no pixel binning, no discrete
# offsets, at any sigma.

#: sigma (MHz) of the cached unit pattern; C_Q runs to 10 sigma0
_CZJZEK_SIGMA0 = 1.0
#: unit pattern: C_Q bins over 0-10 sigma0, eta nodes, points along F2
CZJZEK2D_N_CQ = 200
CZJZEK2D_N_ETA = 21
CZJZEK2D_NPTS = 1024
#: unit-pattern window in units of q, the largest second-order isotropic
#: shift at C_Q = 10 sigma0 (_second_order_q). Measured on 27Al/11B/23Na/17O,
#: 3QMAS, 5QMAS and ST1 (all identical in these units, as the C_Q^2 scaling
#: requires): F2 from -1.55 q to 0, F1 (delta1-iso) from -0.04 q to 0.48 q,
#: with 1e-5 of the intensity beyond; tests/test_twod_czjzek.py checks it.
_CZJZEK2D_F2_Q = (-1.7, 0.1)
_CZJZEK2D_F1_Q = (-0.1, 0.55)
#: (a, b) grid steps as a fraction of the Gaussian's width along each axis
#: (sqrt(2) s_l across, the conditional sqrt(s_d^2 + s_l^2 / 2) along). The
#: cloud-in-cell deposit is divided back out in Fourier space and the cubic
#: read is O(h^4): on the 27Al example's grid (sigma 0.1-2.4 MHz, dCS 1-16
#: ppm, wid 1-4 ppm) 0.2 stays within 0.05 % RMSD of 0.05 at 1/6 of the cost
#: (paper/measurements/smallcq2)
_CZJZEK2D_STEP_FRAC = 0.2
#: a pattern-cell group (deposited at its centre of mass) spans at most this
#: fraction of the grid step: its own spread is lost
_CZJZEK2D_GROUP_FRAC = 0.5
#: Gaussian reach, in standard deviations, around the fit grid
_CZJZEK2D_REACH = 7.0
_CZJZEK2D_MAX_POINTS = 16_000_000


def _second_order_q(nucleus: str, larmor_MHz: float, cq_MHz: float) -> float:
    """Largest second-order isotropic CT shift (ppm) at ``cq_MHz`` (eta 1),
    the scale engine-wide window rules use (models.quadrupolar)."""
    from mrsimulator.spin_system.isotope import Isotope

    i = float(Isotope(symbol=nucleus).spin)
    f = (i * (i + 1.0) - 0.75) / (i ** 2 * (2.0 * i - 1.0) ** 2)
    return 0.075 * (cq_MHz / larmor_MHz) ** 2 * f * (4.0 / 3.0) * 1e6


def _czjzek_unit_2d(nucleus: str, larmor_MHz: float, method: str):
    """(f1_0, f2_0, h0, U, levels): the sigma0 Czjzek ensemble (d = 5) at
    delta_iso 0, unbroadened, on a square grid of step h0 ppm (F1 in the
    delta1-iso convention of the kernel), and its cells grouped into
    2^k x 2^k blocks: levels[k] = (a, b, mass) of every non-empty block, at
    its centre of mass, a = F2 - F1 and b = F1 (ppm at sigma0)."""
    key = (nucleus, float(larmor_MHz), method)
    hit = _CZJZEK_UNIT_CACHE.get(key)
    if hit is not None:
        return hit
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method import lib as method_lib
    from mrsimulator.models import CzjzekDistribution
    from mrsimulator.spin_system.isotope import Isotope
    from mrsimulator.utils.collection import single_site_system_generator

    s0 = _CZJZEK_SIGMA0
    edges = np.linspace(0.0, 10.0 * s0, CZJZEK2D_N_CQ + 1)
    cq = 0.5 * (edges[:-1] + edges[1:])
    eta = np.linspace(0.0, 1.0, CZJZEK2D_N_ETA)
    res = CzjzekDistribution(sigma=s0).pdf(pos=[cq, eta])
    w = np.asarray(res[-1] if isinstance(res, (tuple, list)) else res).ravel()
    CQ, ETA = np.meshgrid(cq, eta, indexing="xy")
    keep = w > 1e-12 * w.max()
    systems = single_site_system_generator(
        isotope=nucleus, isotropic_chemical_shift=0.0,
        quadrupolar={"Cq": CQ.ravel()[keep] * 1e6, "eta": ETA.ravel()[keep]},
        abundance=w[keep] / w[keep].sum() * 100.0, rtol=1e-12)
    q = _second_order_q(nucleus, larmor_MHz, 10.0 * s0)
    cs = f1_cs_scale(nucleus, larmor_MHz, method)
    a2, b2 = (v * q for v in _CZJZEK2D_F2_Q)
    a1, b1 = (v * q for v in _CZJZEK2D_F1_Q)
    h = (b2 - a2) / CZJZEK2D_NPTS
    n2, n1 = CZJZEK2D_NPTS, int(np.ceil((b1 - a1) / h))
    B0 = larmor_MHz / abs(Isotope(symbol=nucleus).gyromagnetic_ratio)
    m = getattr(method_lib, METHODS[method])(
        channels=[nucleus], magnetic_flux_density=B0,
        spectral_dimensions=[
            SpectralDimension(count=n1, spectral_width=n1 * h * abs(cs) * larmor_MHz,
                              reference_offset=cs * 0.5 * (a1 + b1) * larmor_MHz, label="iso"),
            SpectralDimension(count=n2, spectral_width=n2 * h * larmor_MHz,
                              reference_offset=0.5 * (a2 + b2) * larmor_MHz, label="MAS")])
    sim = Simulator(spin_systems=systems, methods=[m])
    sim.run()
    ds = sim.methods[0].simulation
    f2 = mrsim_axis_ppm(ds.x[0], larmor_MHz)
    f1 = mrsim_axis_ppm(ds.x[1], larmor_MHz) / cs
    o2, o1 = np.argsort(f2), np.argsort(f1)
    U = np.asarray(ds.y[0].components[0].real, float)[np.ix_(o1, o2)]
    f1, f2 = f1[o1], f2[o2]
    # equal to h up to floating point (both axes are Hz / larmor_MHz)
    h0 = float(f2[1] - f2[0])
    U = np.clip(U, 0.0, None)
    G1, G2 = np.meshgrid(f1, f2, indexing="ij")
    M, MA, MB = U, U * (G2 - G1), U * G1
    levels = []
    while True:
        nz = M > 1e-15 * U.max()
        levels.append((MA[nz] / M[nz], MB[nz] / M[nz], M[nz]))
        if max(M.shape) <= 1 or len(levels) >= 14:
            break
        n1b, n2b = -(-M.shape[0] // 2), -(-M.shape[1] // 2)

        def half(X):
            P = np.zeros((2 * n1b, 2 * n2b))
            P[:X.shape[0], :X.shape[1]] = X
            return P.reshape(n1b, 2, n2b, 2).sum(axis=(1, 3))
        M, MA, MB = half(M), half(MA), half(MB)
    out = (f1, f2, h0, U, levels)
    _CZJZEK_UNIT_CACHE[key] = out
    return out


def _render_czjzek_2d(v: dict, kernel: Kernel2D) -> np.ndarray:
    """A czjzek site on the kernel's grid, from the scaled unit pattern (see
    the block comment above): amplitude x the map divided by its continuous
    maximum."""
    from scipy import fft as sfft
    from scipy.ndimage import map_coordinates

    _f1u, _f2u, h0, _U, levels = _czjzek_unit_2d(kernel.nucleus, kernel.larmor_MHz,
                                                 kernel.method)
    sigma = abs(float(v["sigma_Cq_MHz"]))
    pos = float(v["isotropic_chemical_shift_ppm"])
    to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    f1t, f2t = np.asarray(kernel.f1_ppm, float), np.asarray(kernel.f2_ppm, float)
    span = max(abs(f1t[-1] - f1t[0]), abs(f2t[-1] - f2t[0]), 1e-6)
    # widths clamped to the grid's extent (the optimiser's trial steps are not
    # physical, see models.quadrupolar._clamp_fwhm)
    sd = min(max(float(v.get("shift_fwhm_ppm", 0.0)), 0.0), span) * to_sigma
    sl = min(max(float(v.get("line_fwhm_ppm", 0.0)), 0.0), span) * to_sigma
    pix = min(abs(f1t[1] - f1t[0]) if f1t.size > 1 else span,
              abs(f2t[1] - f2t[0]) if f2t.size > 1 else span)
    floor = span / 4096.0
    # the round broadening is never narrower than one point of the fit grid
    # (a box of one point, sigma pix / sqrt(12): what binning to the grid
    # gave the basis render). Without it a narrow site is a ridge thinner than
    # a point across the diagonal, whose samples jump with sigma, and a fit
    # gets no usable derivative (as the 1D narrow path's min_sigma).
    sl = max(sl, pix / np.sqrt(12.0))
    # (a, b) Gaussian: var_a = 2 sl^2, var_b = sl^2 + sd^2, cov = -sl^2
    std_a, std_b = np.sqrt(2.0) * sl, np.sqrt(sl * sl + sd * sd)
    ha = max(_CZJZEK2D_STEP_FRAC * std_a, floor)
    hb = max(_CZJZEK2D_STEP_FRAC * np.sqrt(sd * sd + 0.5 * sl * sl), floor)
    # pattern cells grouped so that a group is small against both steps
    s = (sigma / _CZJZEK_SIGMA0) ** 2
    gfrac = _CZJZEK2D_GROUP_FRAC
    k = 0
    while (k + 1 < len(levels)
           and s * h0 * 2 ** (k + 1) * np.sqrt(2.0) <= gfrac * min(ha, hb)):
        k += 1
    a0, b0, m0 = levels[k]
    a, b = s * a0, s * b0
    # the (a, b) box the fit grid can see, and the part of the pattern in it
    ra = _CZJZEK2D_REACH * std_a + 2.0 * ha
    rb = _CZJZEK2D_REACH * std_b + 2.0 * hb
    at_lo, at_hi = f2t.min() - f1t.max(), f2t.max() - f1t.min()
    bt_lo, bt_hi = f1t.min() - pos, f1t.max() - pos
    sel = (a >= at_lo - ra) & (a <= at_hi + ra) & (b >= bt_lo - rb) & (b <= bt_hi + rb)
    if not np.any(sel):
        return np.zeros(kernel.shape)
    a, b, m = a[sel], b[sel], m0[sel]
    # grid: the points' box, padded by the reach on every side (no wrap-around
    # of the circular convolution can reach the points)
    alo = max(a.min(), at_lo - ra) - ra
    ahi = min(a.max(), at_hi + ra) + ra
    blo = max(b.min(), bt_lo - rb) - rb
    bhi = min(b.max(), bt_hi + rb) + rb
    alo, blo = np.floor(alo / ha) * ha, np.floor(blo / hb) * hb
    na = sfft.next_fast_len(int(np.ceil((ahi - alo) / ha)) + 3)
    nb = sfft.next_fast_len(int(np.ceil((bhi - blo) / hb)) + 3, True)
    if na * nb > _CZJZEK2D_MAX_POINTS:
        raise ValueError(f"czjzek 2D render: {na} x {nb} grid points (widths too far apart)")
    # cloud in cell: each mass split bilinearly over its 4 neighbours
    ta, tb = (a - alo) / ha, (b - blo) / hb
    ia, ib = np.floor(ta).astype(int), np.floor(tb).astype(int)
    fa, fb = ta - ia, tb - ib
    Z = np.zeros(na * nb)
    for da, wa in ((0, 1.0 - fa), (1, fa)):
        for db, wb in ((0, 1.0 - fb), (1, fb)):
            Z += np.bincount((ia + da) * nb + (ib + db), m * wa * wb, minlength=na * nb)
    Z = Z.reshape(na, nb)
    ka = sfft.fftfreq(na, d=ha)[:, None]
    kb = sfft.rfftfreq(nb, d=hb)[None, :]
    G = np.exp(-2.0 * np.pi ** 2 * (2.0 * sl * sl * ka * ka - 2.0 * sl * sl * ka * kb
                                     + (sl * sl + sd * sd) * kb * kb))
    # the cloud-in-cell deposit IS a convolution with a tent of one step
    # (transfer sinc^2) sampled at the nodes: divide it back out (>= 0.4 at
    # Nyquist, where the Gaussian has already gone to ~0)
    G = G / (np.sinc(ka * ha) ** 2 * np.sinc(kb * hb) ** 2)
    Z = sfft.irfft2(sfft.rfft2(Z) * G, s=(na, nb))
    i1, i2 = np.unravel_index(int(np.argmax(Z)), Z.shape)
    peak = float(Z[i1, i2])
    if peak <= 0:
        return np.zeros(kernel.shape)
    # the continuous maximum: a parabola through the top along each axis
    for p_, q_ in ((Z[i1 - 1, i2], Z[(i1 + 1) % na, i2]), (Z[i1, i2 - 1], Z[i1, (i2 + 1) % nb])):
        den = p_ - 2.0 * Z[i1, i2] + q_
        if den < 0:
            peak += -0.125 * (p_ - q_) ** 2 / den
    G1, G2 = np.meshgrid(f1t, f2t, indexing="ij")
    out = map_coordinates(Z, [(G2 - G1 - alo) / ha, (G1 - pos - blo) / hb], order=3,
                          mode="constant", cval=0.0, prefilter=True)
    return v["amplitude"] * np.clip(out, 0.0, None) / peak


def mqmas_f1_axis(kernel: Kernel2D, recipe) -> np.ndarray:
    """The kernel's δ1-isotropic F1 axis mapped to the experiment's F1 axis by
    the fitted reference offset β (Recipe.mqmas_f1_ref_ppm)."""
    b = float(getattr(recipe, "mqmas_f1_ref_ppm", 0.0))
    return np.asarray(kernel.f1_ppm) + b


def data_weight(data: "Data2D", f1_pts, f2_pts) -> np.ndarray:
    """Weight of each experiment sample taken at (f1_pts, f2_pts) for the 2D residual.

    The kernel F1 window is padded beyond the data (_kernel_for), and the fitted
    reference offset beta moves the kernel points over the data. A point outside
    the measured F1 or F2 range has no experiment value: it gets weight 0 instead
    of being compared with a zero, which pulled any line whose F1 tail reaches
    the edge of the spectrum towards zero there. Inside, the weight rises
    linearly from 0 at the first / last F1 row to 1 one F1 step further in, so
    the residual stays continuous in beta as kernel rows cross the edge. With
    the zero fill, the objective jumped at every kernel F1 step: an 11B BO4 site
    of the pCABS2-4 3QMAS map (F1 axis starting at -2.19 ppm, its F1 tail ~10 %
    of the peak there) fitted beta only to kernel-row values and ended above the
    beta = 0 fit (paper/measurements/smallcq2/bo4_beta_profile.py, 2026-12-08).
    """
    f1 = np.asarray(data.f1_ppm, float)
    f2 = np.asarray(data.f2_ppm, float)
    step = float(np.abs(np.diff(f1)).min()) if f1.size > 1 else 1.0
    f1_pts = np.asarray(f1_pts, float)
    f2_pts = np.asarray(f2_pts, float)
    w = np.clip(np.minimum(f1_pts - f1.min(), f1.max() - f1_pts) / step, 0.0, 1.0)
    tol = 1e-9 * max(1.0, float(np.abs(f2).max()))
    inside2 = (f2_pts >= f2.min() - tol) & (f2_pts <= f2.max() + tol)
    return w * inside2


def simulate_2d(recipe, kernel: Kernel2D):
    """(total, per_site) 2D model arrays on the kernel's NATIVE grid.

    The isotropic-axis affine (mqmas_f1_scale/ref) is a property of how the
    experiment's F1 was referenced, not of the model — apply it to the F1 axis
    (mqmas_f1_axis) when comparing to or displaying over the experiment.
    """
    per_site = [simulate_site_2d(s, kernel) for s in recipe.sites]
    total = (np.sum(per_site, axis=0) if per_site
             else np.zeros(kernel.shape))
    return total, per_site


# --------------------------------------------------------------------------
@dataclass
class Fit2DResult:
    recipe: object
    lmfit_result: object
    kernel: Kernel2D
    z_fit: np.ndarray
    per_site: list[np.ndarray]
    rmsd: float

    @property
    def report(self) -> str:
        import lmfit

        return lmfit.fit_report(self.lmfit_result)


def fit_2d(recipe, data: Data2D, kernel: Kernel2D | None = None,
           method: str = "3QMAS", iter_cb=None, tol=None) -> Fit2DResult:
    """Fit a recipe against a 2D dataset (MQMAS).

    Same registry, same constraints, same uncertainties as 1D -- only the
    residual is two-dimensional.
    """
    import lmfit

    from larmor.fit import _apply_params, _make_params

    data = data.normalized()
    if kernel is None:
        kernel = _kernel_for(recipe, data, method)

    # The kernel F1 axis is the δ1-isotropic convention (CS on the diagonal); an
    # experimental F1 axis differs only by a small referencing offset β, so
    # sample the experiment at (f1_iso + β) and fit β (the isotropic-axis
    # reference). δiso sets the diagonal position, so β is independent.
    from scipy.interpolate import RegularGridInterpolator

    interp = RegularGridInterpolator(
        (data.f1_ppm, data.f2_ppm), data.z, bounds_error=False, fill_value=0.0)
    G1n, G2 = np.meshgrid(kernel.f1_ppm, kernel.f2_ppm, indexing="ij")

    def sample_exp(b):
        pts = np.stack([(G1n + b).ravel(), G2.ravel()], axis=-1)
        return interp(pts).reshape(kernel.shape)

    def weight(b):                 # 0 where (f1_iso + b, f2) is outside the data
        return data_weight(data, G1n + b, G2)

    scale = float(np.abs(data.z).max()) or 1.0
    params = _make_params(recipe)
    _apply_params(recipe, params)
    vary_ref = getattr(recipe, "mqmas_f1_ref_vary", True)
    # β is the isotropic-axis (F1) referencing offset. Peaks that start far apart
    # in F1 give the local optimiser no gradient, so coarse-search β once for the
    # best model/experiment overlap at the initial params (place δiso near the
    # peaks first — δiso sets the diagonal and is anchored by F2).
    if vary_ref:
        m0, _ = simulate_2d(recipe, kernel)
        m0f = m0.ravel(); m0n = float(np.sqrt((m0f * m0f).sum())) or 1.0
        best = (-1.0, 0.0)
        for b in np.linspace(-40.0, 40.0, 81):
            e = sample_exp(b).ravel()
            den = np.sqrt((e * e).sum()) * m0n
            corr = float((e * m0f).sum()) / den if den > 0 else 0.0
            if corr > best[0]:
                best = (corr, float(b))
        b0 = best[1]
    else:
        b0 = float(getattr(recipe, "mqmas_f1_ref_ppm", 0.0))
    params.add("mqmas_f1_ref_ppm", value=b0, min=-40.0, max=40.0, vary=vary_ref)

    def residual(p):
        _apply_params(recipe, p)
        recipe.mqmas_f1_ref_ppm = float(p["mqmas_f1_ref_ppm"].value)
        total, _ = simulate_2d(recipe, kernel)
        b = recipe.mqmas_f1_ref_ppm
        return (np.sqrt(weight(b)) * (total - sample_exp(b)) / scale).ravel()

    # amplitude pre-scale so the optimizer starts on-scale
    recipe.mqmas_f1_ref_ppm = b0
    total0, _ = simulate_2d(recipe, kernel)
    if not np.any(total0):
        # Without this guard the fit "succeeds" silently: an all-zero model
        # gives an all-zero gradient, the amplitude pre-scale below zeroes
        # every amplitude, and lmfit converges instantly to a perfect-looking
        # rmsd≈0 fit of nothing (with β usually pinned at a search bound).
        # The usual cause is a kernel window cropped tightly around the DATA
        # ridge: the kernel simulates its (Cq, eta) basis at δiso = 0 and
        # translates, so the window must also contain the δiso=0 basis
        # patterns (F2 around the second-order shift δ2 < 0, F1 around the
        # small QIS offset), not just where the shifted peaks end up.
        # Found fitting real 11B 3QMAS data (validation §5.8).
        raise ValueError(
            "the model simulates to all zeros inside this kernel window — "
            "no fit is possible. Widen the kernel's f2/f1 windows: they must "
            "contain the (Cq, η) basis patterns at δiso = 0 (F2 near δ₂ ≤ 0, "
            "F1 near 0), not only the region where the shifted sites appear. "
            "Cropping to the data ridge is fine for the DATA (out-of-region "
            "experiment samples as zero), but not for the kernel.")
    e0 = sample_exp(b0)
    w0 = weight(b0)
    denom = float((w0 * total0 * total0).sum())
    if denom > 0:
        kk = float((w0 * e0 * total0).sum()) / denom
        for i, site in enumerate(recipe.sites):
            from larmor.fit import _lmfit_name

            name = _lmfit_name(i, site, "amplitude")
            if params[name].vary:
                params[name].value *= kk

    from larmor.fit import _tol_kws
    with warnings.catch_warnings():
        # same known-benign covariance warning as larmor.fit._make_params'
        # own lmfit.minimize call -- see that module's comment for why
        warnings.filterwarnings("ignore", message="invalid value encountered in sqrt",
                                category=RuntimeWarning)
        warnings.filterwarnings("ignore",
                                message="invalid value encountered in scalar divide",
                                category=RuntimeWarning)
        result = lmfit.minimize(residual, params, method="least_squares",
                                iter_cb=iter_cb, **_tol_kws(tol))
    _apply_params(recipe, result.params)
    recipe.mqmas_f1_ref_ppm = float(result.params["mqmas_f1_ref_ppm"].value)
    z_fit, per_site = simulate_2d(recipe, kernel)
    z_exp = sample_exp(recipe.mqmas_f1_ref_ppm)
    # over the kernel points that have an experiment value (data_weight)
    wf = weight(recipe.mqmas_f1_ref_ppm)
    rmsd = float(np.sqrt((wf * (z_fit - z_exp) ** 2).sum() / (wf.sum() or 1.0)) / scale)
    recipe.fit_rmsd = rmsd
    return Fit2DResult(recipe=recipe, lmfit_result=result, kernel=kernel,
                       z_fit=z_fit, per_site=per_site, rmsd=rmsd)


def _kernel_for(recipe, data: "Data2D", method: str = "3QMAS") -> Kernel2D:
    """Build (or fetch) the MQMAS kernel for a dataset. The kernel F1 grid is the
    δ1-isotropic convention; a Bruker MQMAS F1 axis is already ≈ that convention,
    so use the experiment's F1 range (padded) as the iso window — the sites'
    diagonal placements (≈ δiso) then land on-grid."""
    f2w = (float(data.f2_ppm.max()), float(data.f2_ppm.min()))
    f1lo, f1hi = float(data.f1_ppm.min()), float(data.f1_ppm.max())
    pad = 0.15 * (f1hi - f1lo)
    return build_mqmas_kernel(
        recipe.nucleus or data.nucleus,
        recipe.larmor_frequency_MHz or data.larmor_MHz,
        f2_window=f2w, f1_window=(f1hi + pad, f1lo - pad),
        method=method, n2=MQMAS_SETTINGS["n2"], n1=MQMAS_SETTINGS["n1"],
        n_cq=MQMAS_SETTINGS["n_cq"], n_eta=MQMAS_SETTINGS["n_eta"],
        cq_max_MHz=MQMAS_SETTINGS["cq_max_MHz"])
