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

#: the 0.16 MQMAS kernel resolution (dmfit Computing parameters, nuQ block).
#: Read by nothing since 0.17 -- sites render from unit patterns at the map's
#: points (_render_site_2d) -- and kept only for scripts that import it.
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
    #: the F2 transmitter (carrier) position in ppm, the pivot of a shear
    #: (TopSpin's xfshear); None when the source does not say
    f2_carrier_ppm: float | None = None

    @property
    def has_hyper(self) -> bool:
        return self.ri is not None and self.ir is not None and self.ii is not None

    def _like(self, z, ri=None, ir=None, ii=None) -> "Data2D":
        return Data2D(self.f2_ppm, self.f1_ppm, z, self.nucleus,
                      self.larmor_MHz, self.spin_rate_Hz, self.source,
                      list(self.notes), ri, ir, ii, self.f2_carrier_ppm)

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
                      ri=cut(self.ri), ir=cut(self.ir), ii=cut(self.ii),
                      f2_carrier_ppm=self.f2_carrier_ppm)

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
        car = None if self.f2_carrier_ppm is None else self.f2_carrier_ppm + d2
        return Data2D(self.f2_ppm + d2, self.f1_ppm + d1, self.z, self.nucleus,
                      self.larmor_MHz, self.spin_rate_Hz, self.source,
                      list(self.notes), self.ri, self.ir, self.ii, car)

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
                      ["symmetrized about the diagonal"],
                      f2_carrier_ppm=self.f2_carrier_ppm)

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
    # the carrier against this procno's own SF: (SFO1 - SF) / SF
    sfo, sf = float(data.meta.get("larmor_MHz") or 0.0), float(f2_axis.obs_MHz or 0.0)
    car = (sfo - sf) * 1e6 / sf if sfo > 0 and sf > 0 else None
    d = Data2D(f2_ppm=f2_axis.values, f1_ppm=f1_axis.values, z=data.data,
               nucleus=data.nucleus, larmor_MHz=data.meta["larmor_MHz"],
               spin_rate_Hz=data.meta.get("masr_Hz") or 0.0,
               source=str(expno),
               ri=h.get("ri"), ir=h.get("ir"), ii=h.get("ii"),
               f2_carrier_ppm=car)
    d.notes = list(data.warnings)
    if data.is_pseudo2d:
        d.notes.append(f"pseudo-2D: F1 is '{f1_axis.label}' in {f1_axis.unit}")
    return d


def shear(data: Data2D, factor: float, ref_ppm: float | None = None) -> Data2D:
    """Manual shear: F1' = F1 + factor * (F2 - ref).

    ``ref_ppm`` is the pivot: by default the F2 carrier (``f2_carrier_ppm``,
    recorded when the map is read or transformed), the pivot of TopSpin's
    xfshear (a shear is a t1 phase proportional to the F2 offset from the
    carrier); 0 ppm when the map does not know its carrier. Each column is
    shifted along F1 circularly and exactly (a linear phase on its Fourier
    transform along F1, i.e. band-limited interpolation): what leaves one edge
    of the F1 window comes back at the other, as in TopSpin. Until 0.17 the
    pivot was always 0 ppm (the shipped example landed factor x carrier =
    46 ppm away from TopSpin's sheared map) and the shift was a linear
    interpolation with zeros outside, which dropped 8-10 % of the signal and
    widened lines along F1 (finding 12#3).

    mrsimulator's MQMAS methods already deliver a sheared isotropic axis, so
    this exists for data processed elsewhere (TopSpin without xfshear, ssNake
    workflows).
    """
    if ref_ppm is None:
        ref_ppm = data.f2_carrier_ppm if data.f2_carrier_ppm is not None else 0.0
    ref_ppm = float(ref_ppm)
    z = np.asarray(data.z, float)
    n1 = z.shape[0]
    f1 = np.asarray(data.f1_ppm, float)
    step = (f1[-1] - f1[0]) / (n1 - 1) if n1 > 1 else 1.0
    if n1 > 1:
        # F1 shift of each column, in points: out[i] = z[i - s]
        s = factor * (np.asarray(data.f2_ppm, float) - ref_ppm) / step
        k = np.fft.rfftfreq(n1)[:, None]
        out = np.fft.irfft(np.fft.rfft(z, axis=0) * np.exp(-2j * np.pi * k * s[None, :]),
                           n=n1, axis=0)
    else:
        out = z.copy()
    d = Data2D(data.f2_ppm, data.f1_ppm, out, data.nucleus, data.larmor_MHz,
               data.spin_rate_Hz, data.source, list(data.notes),
               f2_carrier_ppm=data.f2_carrier_ppm)
    d.notes.append(f"sheared by {factor:g} about {ref_ppm:g} ppm")
    return d


def replay_ops(data: Data2D, ops: list[dict]) -> Data2D:
    """Re-apply a recorded list of 2D processing operations to a freshly
    loaded map -- the contour view's op log, saved in a project bundle instead
    of the processed arrays. Each entry is ``{"op": name, ...}``:

    * ``phase``: ``axis``, ``p0``, ``p1``, ``pivot`` (ppm or None) -> :meth:`Data2D.phased`
    * ``shear``: ``factor`` and ``ref_ppm`` -> :func:`shear` (an op recorded
      before 0.17 has no ``ref_ppm``: it was sheared about 0 ppm, and replays so)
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


def simulate_site_2d(site, kernel: Kernel2D, f1=None, f2=None) -> np.ndarray:
    """Render one recipe site as a 2D subspectrum, on the kernel's grid or at
    the points (f1 x f2) (F1 in the delta1-iso convention).

    A kernel that knows its nucleus and field renders every model from scaled
    unit patterns (_render_site_2d) at any points. A bare kernel (no nucleus:
    hand-built from a basis) renders from its (C_Q, eta) basis on its own
    grid, read at other points by linear interpolation."""
    v = {k: p.value for k, p in site.params.items()}
    model = site.model
    f1t = np.asarray(kernel.f1_ppm if f1 is None else f1, float)
    f2t = np.asarray(kernel.f2_ppm if f2 is None else f2, float)
    if kernel.nucleus and kernel.larmor_MHz > 0:
        return v["amplitude"] * _render_site_2d(model, v, kernel, f1t, f2t)
    if f1 is not None or f2 is not None:
        z = simulate_site_2d(site, kernel)
        return _interp_grid(kernel.f1_ppm, kernel.f2_ppm, z, f1t, f2t)
    if model == "czjzek":
        w = kernel.weights(v["sigma_Cq_MHz"])
    elif model == "ext_czjzek":
        w = kernel.ext_weights(v["Cq_MHz"], v["eta"], v["eps"])
    elif model in ("quad_ct", "quad_csa"):
        eta = v.get("eta_q", v.get("eta", 0.0))
        w = discrete_site_weights(kernel, v["Cq_MHz"], eta)
    else:
        raise ValueError(f"model {model!r} has no 2D implementation "
                         "(2D supports czjzek, ext_czjzek, quad_ct, quad_csa)")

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


def _interp_grid(g1, g2, z, f1, f2) -> np.ndarray:
    """z on the grid (g1 x g2) read at the points (f1 x f2), linearly, 0
    outside."""
    from scipy.interpolate import RegularGridInterpolator

    f1 = np.asarray(f1, float)
    f2 = np.asarray(f2, float)
    it = RegularGridInterpolator((np.asarray(g1, float), np.asarray(g2, float)), z,
                                 bounds_error=False, fill_value=0.0)
    G1, G2 = np.meshgrid(f1, f2, indexing="ij")
    return it(np.stack([G1.ravel(), G2.ravel()], axis=-1)).reshape(f1.size, f2.size)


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
# at its own centre of mass (a quadratic B-spline assignment: area and
# centroid kept exactly), smoothed by the full Gaussian in Fourier space --
# times the transfer of a unit cell, a box of its scaled side in F2 and F1 --
# and read at the requested points by cubic splines: no C_Q grid, no pixel
# binning, no discrete offsets, at any sigma. Discrete sites (one unit
# pattern per eta key, _site_unit_2d) and the extended-Czjzek ensemble (a
# local node grid of them, _ext_nodes_2d) go through the same render
# (_render_levels_2d), since 0.17.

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
#: assignment is divided back out in Fourier space and the cubic read is
#: O(h^4): on the 27Al example's grid (sigma 0.1-2.4 MHz, dCS 1-16 ppm, wid
#: 1-4 ppm) 0.2 stayed within 0.05 % RMSD of 0.05 at 1/6 of the cost
#: (paper/measurements/smallcq2, measured with the 0.16 bilinear assignment)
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


def _unit_window_2d(nucleus: str, larmor_MHz: float, method: str, systems,
                    q: float, win2=None, win1=None):
    """(f1, f2, h0, U): ``systems`` at delta_iso 0, unbroadened, on the unit
    window (F2 from win2[0] q to win2[1] q, F1 in the delta1-iso convention
    from win1[0] q to win1[1] q; by default the Czjzek unit's), square step
    h0 = (window F2 width) / CZJZEK2D_NPTS ppm on both axes, negative values
    clipped. mrsimulator drops what falls outside: the window must hold the
    whole pattern."""
    from mrsimulator import Simulator
    from mrsimulator.method import SpectralDimension
    from mrsimulator.method import lib as method_lib
    from mrsimulator.spin_system.isotope import Isotope

    cs = f1_cs_scale(nucleus, larmor_MHz, method)
    a2, b2 = (v * q for v in (win2 or _CZJZEK2D_F2_Q))
    a1, b1 = (v * q for v in (win1 or _CZJZEK2D_F1_Q))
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
    return f1, f2, h0, np.clip(U, 0.0, None)


def _unit_levels_2d(f1: np.ndarray, f2: np.ndarray, U: np.ndarray) -> list:
    """The cells of a unit pattern (unit total mass) grouped into 2^k x 2^k
    blocks: levels[k] = (a, b, mass) of every non-empty block at its centre
    of mass, a = F2 - F1 and b = F1 (ppm of the unit)."""
    tot = float(U.sum())
    U = U / tot if tot > 0 else U
    G1, G2 = np.meshgrid(f1, f2, indexing="ij")
    M, MA, MB = U, U * (G2 - G1), U * G1
    levels = []
    while True:
        nz = M > 1e-15 * (U.max() or 1.0)
        levels.append((MA[nz] / M[nz], MB[nz] / M[nz], M[nz]))
        if max(M.shape) <= 1 or len(levels) >= 14:
            break
        n1b, n2b = -(-M.shape[0] // 2), -(-M.shape[1] // 2)

        def half(X):
            P_ = np.zeros((2 * n1b, 2 * n2b))
            P_[:X.shape[0], :X.shape[1]] = X
            return P_.reshape(n1b, 2, n2b, 2).sum(axis=(1, 3))
        M, MA, MB = half(M), half(MA), half(MB)
    return levels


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
    from mrsimulator.models import CzjzekDistribution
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
    f1, f2, h0, U = _unit_window_2d(nucleus, larmor_MHz, method, systems, q)
    out = (f1, f2, h0, U, _unit_levels_2d(f1, f2, U))
    _CZJZEK_UNIT_CACHE[key] = out
    return out


#: C_Q (MHz) of the single-site unit pattern: at infinite spinning every
#: frequency of a 2D (MQMAS / STMAS) map is second order, proportional to
#: C_Q^2 in both dimensions, so a site at C_Q is this pattern scaled by
#: (C_Q / _SITE_UNIT_CQ0)^2. One unit per eta, on 0.001 keys.
_SITE_UNIT_CQ0 = 1.0
#: single-site unit window in units of q (_second_order_q at _SITE_UNIT_CQ0):
#: a single site reaches further than the Czjzek ensemble does in units of its
#: own q (at eta 1, F2 down to -2.19 q and F1 up to 0.59 q, 27Al 3QMAS; the
#: Czjzek window lost the tail at eta 0.37 -- centre of gravity 2.7 % short --
#: and the whole pattern at eta 1; paper/measurements/audit20/fix/
#: h13_unit_cog.log). tests/test_twod_units.py checks the centre of gravity
#: against the analytic isotropic shift for several nuclei and methods.
_SITE2D_F2_Q = (-2.4, 0.1)
_SITE2D_F1_Q = (0.2, 0.8)
_SITE_UNIT_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
SITE_UNIT_CACHE_SIZE = 256


def _site_unit_2d(nucleus: str, larmor_MHz: float, method: str,
                  eta_key: int) -> tuple:
    """(h0, levels) of one site (C_Q _SITE_UNIT_CQ0, eta = eta_key / 1000) at
    delta_iso 0 on the unit window of its own q: 1024 points across its
    pattern whatever the map, so its cells are 1/570 of the pattern's extent
    at any C_Q (25 ms per eta, cached)."""
    key = (nucleus, float(larmor_MHz), method, int(eta_key))
    hit = _SITE_UNIT_CACHE.get(key)
    if hit is not None:
        _SITE_UNIT_CACHE.move_to_end(key)
        return hit
    from mrsimulator.utils.collection import single_site_system_generator

    systems = single_site_system_generator(
        isotope=nucleus, isotropic_chemical_shift=0.0,
        quadrupolar={"Cq": np.array([_SITE_UNIT_CQ0 * 1e6]),
                     "eta": np.array([int(eta_key) * 1e-3])},
        abundance=np.array([100.0]))
    if not isinstance(systems, list):
        systems = [systems]
    q = _second_order_q(nucleus, larmor_MHz, _SITE_UNIT_CQ0)
    f1, f2, h0, U = _unit_window_2d(nucleus, larmor_MHz, method, systems, q,
                                    _SITE2D_F2_Q, _SITE2D_F1_Q)
    out = (h0, _unit_levels_2d(f1, f2, U))
    _SITE_UNIT_CACHE[key] = out
    while len(_SITE_UNIT_CACHE) > SITE_UNIT_CACHE_SIZE:
        _SITE_UNIT_CACHE.popitem(last=False)
    return out


#: ext_czjzek in 2D: the ensemble's draws deposited on a local grid of this
#: many C_Q nodes (bilinear in C_Q^2) and at most this many eta steps (on the
#: 0.001 keys of the unit patterns) across the draws' own range, so the node
#: spacing follows the distribution's width however narrow (until 0.17 the
#: weights went to the 40 x 6 basis, 0.41 MHz and 0.2 apart: a crystalline,
#: small-eps site came back as a blend of grid patterns, finding 12#0)
EXT2D_N_CQ = 24
EXT2D_N_ETA = 16
_EXT2D_NODE_MEMO: dict = {}


def _ext_nodes_2d(cq0: float, eta0: float, eps: float) -> list[tuple[int, float, float]]:
    """[(eta_key, C_Q MHz, weight)] of the extended-Czjzek ensemble on its
    local node grid (weights sum to 1)."""
    key = (float(cq0), float(eta0), float(eps))
    hit = _EXT2D_NODE_MEMO.get(key)
    if hit is not None:
        return hit
    from larmor.models.quadrupolar import _deposit_squared, ext_czjzek_samples

    cq, et = ext_czjzek_samples(cq0, eta0, eps)
    cq = np.asarray(cq, float)
    et = np.asarray(et, float)
    if cq.max() > cq.min() * (1.0 + 1e-9):
        cq_nodes = np.linspace(cq.min(), cq.max(), EXT2D_N_CQ)
        jq, fq = _deposit_squared(cq_nodes, cq)
    else:
        cq_nodes = np.array([float(cq.mean())])
        jq, fq = np.zeros(cq.size, int), np.zeros(cq.size)
    k_lo = int(np.floor(et.min() * 1000.0))
    k_hi = int(np.ceil(et.max() * 1000.0))
    step = max(1, int(np.ceil((k_hi - k_lo) / EXT2D_N_ETA)))
    keys = np.arange(k_lo, k_hi + step, step)
    keys = np.unique(np.clip(keys, 0, 1000))
    if keys.size > 1:
        je, fe = _deposit_squared(keys * 1e-3, et)
    else:
        je, fe = np.zeros(et.size, int), np.zeros(et.size)
    nq = cq_nodes.size
    W = np.zeros((keys.size + 1) * (nq + 1))
    for de, we in ((0, 1.0 - fe), (1, fe)):
        for dq, wq in ((0, 1.0 - fq), (1, fq)):
            W += np.bincount((je + de) * (nq + 1) + (jq + dq), we * wq,
                             minlength=W.size)
    W = W.reshape(keys.size + 1, nq + 1)[:keys.size, :nq]
    W = W / W.sum()
    cut = 1e-9 * W.max()
    out = [(int(keys[ie]), float(cq_nodes[iq]), float(W[ie, iq]))
           for ie in range(keys.size) for iq in range(nq) if W[ie, iq] > cut]
    if len(_EXT2D_NODE_MEMO) >= 8:
        _EXT2D_NODE_MEMO.pop(next(iter(_EXT2D_NODE_MEMO)))
    _EXT2D_NODE_MEMO[key] = out
    return out


def _spline_peak(Z: np.ndarray) -> float:
    """The maximum of the cubic spline through Z (the interpolant the render
    reads its points from), by Newton steps from the highest node. Until 0.17
    a parabola through the highest node and its neighbours: when the highest
    node changed, the estimate jumped and rescaled the whole map, which a
    finite-difference derivative read as a slope (paper/measurements/
    audit20/fix/h13_deposit_probe.log)."""
    from scipy.ndimage import map_coordinates, spline_filter

    i1, i2 = np.unravel_index(int(np.argmax(Z)), Z.shape)
    top = float(Z[i1, i2])
    if top <= 0:
        return top
    # the spline coefficients of a window around the top: the prefilter's
    # influence decays as 0.268^d, 3e-7 at the window's edge
    r = 12
    W = np.zeros((2 * r + 1, 2 * r + 1))
    s1 = slice(max(i1 - r, 0), min(i1 + r + 1, Z.shape[0]))
    s2 = slice(max(i2 - r, 0), min(i2 + r + 1, Z.shape[1]))
    W[s1.start - (i1 - r):s1.stop - (i1 - r), s2.start - (i2 - r):s2.stop - (i2 - r)] = Z[s1, s2]
    C = spline_filter(W, order=3, mode="mirror")
    e = 1e-2
    st = np.array([(0, 0), (e, 0), (-e, 0), (0, e), (0, -e), (e, e), (e, -e), (-e, e), (-e, -e)])
    x = np.array([float(r), float(r)])
    for _ in range(8):
        pts = x[None, :] + st
        f = map_coordinates(C, pts.T, order=3, mode="mirror", prefilter=False)
        g = np.array([f[1] - f[2], f[3] - f[4]]) / (2 * e)
        H = np.array([[f[1] - 2 * f[0] + f[2], (f[5] - f[6] - f[7] + f[8]) / 4],
                      [(f[5] - f[6] - f[7] + f[8]) / 4, f[3] - 2 * f[0] + f[4]]]) / (e * e)
        if not (H[0, 0] < 0 and np.linalg.det(H) > 0):
            break
        step = -np.linalg.solve(H, g)
        n = float(np.hypot(*step))
        if n > 1.0:
            step /= n
        x = np.clip(x + step, r - 2.0, r + 2.0)
        if n < 1e-9:
            break
    val = float(map_coordinates(C, x[:, None], order=3, mode="mirror", prefilter=False)[0])
    return max(val, top)


def _render_levels_2d(sources, pos: float, shift_fwhm: float, line_fwhm: float,
                      f1t, f2t) -> np.ndarray:
    """A sum of scaled unit patterns at the points (f1t x f2t), peak 1.

    ``sources``: [(levels, h0, s, w)] -- a unit's cell groups
    (_unit_levels_2d), its step (ppm), the scale of both axes and the weight.
    The site sits at delta_iso ``pos`` (both axes, F1 in the delta1-iso
    convention); ``shift_fwhm`` is the diagonal (shift-distribution) width,
    ``line_fwhm`` the round broadening (see the block comment above).

    Every unit cell is a uniform box of side s h0 in F2 and F1, as
    mrsimulator bins it: the box enters the Gaussian in Fourier space. Until
    0.17 each cell was a point, and once s h0 exceeded the smoothing (a
    Czjzek sigma of 3 MHz with line_fwhm 0 for 27Al at 130 MHz: 0.75 ppm
    cells) the map broke into a lattice of dots that a 0.1 % change of sigma
    moved by 13-40 % of its norm; fits returned sigma at its start
    (finding 08#0)."""
    from scipy import fft as sfft
    from scipy.ndimage import map_coordinates

    f1t = np.asarray(f1t, float)
    f2t = np.asarray(f2t, float)
    shape = (f1t.size, f2t.size)
    to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    span = max(abs(f1t[-1] - f1t[0]) if f1t.size > 1 else 0.0,
               abs(f2t[-1] - f2t[0]) if f2t.size > 1 else 0.0, 1e-6)
    # widths clamped to the grid's extent (the optimiser's trial steps are not
    # physical, see models.quadrupolar._clamp_fwhm)
    sd = min(max(float(shift_fwhm), 0.0), span) * to_sigma
    sl = min(max(float(line_fwhm), 0.0), span) * to_sigma
    pix = min(abs(f1t[1] - f1t[0]) if f1t.size > 1 else span,
              abs(f2t[1] - f2t[0]) if f2t.size > 1 else span)
    floor = span / 4096.0
    # the round broadening is never narrower than one point of the target
    # grid (a box of one point, sigma f = pix / sqrt(12)): a ridge thinner than
    # a point across the diagonal has samples that jump with the parameters
    # and gives a fit no usable derivative (as the 1D narrow path's
    # min_sigma). The floor is smooth: sl itself from 2f up, (4 f^2 + sl^2) /
    # (4 f) below (f at sl = 0, value and slope continuous at 2f, slope
    # sl / 2f > 0). max(sl, f) was flat below f, and a co-fit that wandered
    # there kept line_fwhm at 0.07 ppm with no derivative and no error
    # (audit20 e09); (sl^4 + f^4)^(1/4) moved every width, a 2 ppm line on a
    # 1.2 ppm grid by 0.7 % (fix/h13_line_floor_probe logs).
    f = pix / np.sqrt(12.0)
    if sl < 2.0 * f:
        sl = (4.0 * f * f + sl * sl) / (4.0 * f)
    # (a, b) Gaussian: var_a = 2 sl^2, var_b = sl^2 + sd^2, cov = -sl^2
    std_a, std_b = np.sqrt(2.0) * sl, np.sqrt(sl * sl + sd * sd)
    ha = max(_CZJZEK2D_STEP_FRAC * std_a, floor)
    hb = max(_CZJZEK2D_STEP_FRAC * np.sqrt(sd * sd + 0.5 * sl * sl), floor)
    gfrac = _CZJZEK2D_GROUP_FRAC
    A, B, M = [], [], []
    wsum = box = 0.0
    for levels, h0, s, w in sources:
        if w <= 0:
            continue
        # pattern cells grouped so that a group is small against both steps
        k = 0
        while (k + 1 < len(levels)
               and s * h0 * 2 ** (k + 1) * np.sqrt(2.0) <= gfrac * min(ha, hb)):
            k += 1
        a0, b0, m0 = levels[k]
        A.append(s * a0)
        B.append(s * b0)
        M.append(w * m0)
        wsum += w
        box += w * s * h0
    if not A or wsum <= 0:
        return np.zeros(shape)
    a, b, m = np.concatenate(A), np.concatenate(B), np.concatenate(M)
    box /= wsum
    # the (a, b) box the targets can see, and the part of the pattern in it
    ra = _CZJZEK2D_REACH * std_a + 2.0 * ha + box
    rb = _CZJZEK2D_REACH * std_b + 2.0 * hb + box
    at_lo, at_hi = f2t.min() - f1t.max(), f2t.max() - f1t.min()
    bt_lo, bt_hi = f1t.min() - pos, f1t.max() - pos
    sel = (a >= at_lo - ra) & (a <= at_hi + ra) & (b >= bt_lo - rb) & (b <= bt_hi + rb)
    if not np.any(sel):
        return np.zeros(shape)
    a, b, m = a[sel], b[sel], m[sel]
    # grid: the points' box, padded by the reach on every side (no wrap-around
    # of the circular convolution can reach the targets)
    alo = max(a.min(), at_lo - ra) - ra
    ahi = min(a.max(), at_hi + ra) + ra
    blo = max(b.min(), bt_lo - rb) - rb
    bhi = min(b.max(), bt_hi + rb) + rb
    alo, blo = np.floor(alo / ha) * ha, np.floor(blo / hb) * hb
    na = sfft.next_fast_len(int(np.ceil((ahi - alo) / ha)) + 3)
    nb = sfft.next_fast_len(int(np.ceil((bhi - blo) / hb)) + 3, True)
    if na * nb > _CZJZEK2D_MAX_POINTS:
        raise ValueError(f"2D render: {na} x {nb} grid points (widths too far apart)")
    ta, tb = (a - alo) / ha, (b - blo) / hb
    Z = np.zeros(na * nb)
    # triangular-shaped cloud: each mass over the 3 x 3 nodes around the
    # nearest one, quadratic B-spline weights. Until 0.17 cloud in cell
    # (bilinear, 4 nodes), whose aliasing, about (k h)^2 of each cell,
    # oscillates as the scaled cells cross the nodes: a ripple of ~0.1 % of
    # the map in sigma_Cq, a derivative 2-6 times its secant at small steps,
    # and chi2 minima that held fits next to their start; the quadratic
    # assignment, aliasing (k h)^3, gives the same derivative at every step
    # (paper/measurements/audit20/fix/h13_deposit_probe.log)
    ia, ib = np.rint(ta).astype(int), np.rint(tb).astype(int)
    fa, fb = ta - ia, tb - ib
    wa_ = ((-1, 0.5 * (0.5 - fa) ** 2), (0, 0.75 - fa * fa), (1, 0.5 * (0.5 + fa) ** 2))
    wb_ = ((-1, 0.5 * (0.5 - fb) ** 2), (0, 0.75 - fb * fb), (1, 0.5 * (0.5 + fb) ** 2))
    for da, wa in wa_:
        for db, wb in wb_:
            Z += np.bincount((ia + da) * nb + (ib + db), m * wa * wb, minlength=na * nb)
    Z = Z.reshape(na, nb)
    ka = sfft.fftfreq(na, d=ha)[:, None]
    kb = sfft.rfftfreq(nb, d=hb)[None, :]
    G = np.exp(-2.0 * np.pi ** 2 * (2.0 * sl * sl * ka * ka - 2.0 * sl * sl * ka * kb
                                     + (sl * sl + sd * sd) * kb * kb))
    # the deposit IS a convolution with the assignment kernel (a tent of one
    # step, transfer sinc^2; the quadratic spline, sinc^3) sampled at the
    # nodes: divide it back out (where it is small the Gaussian is ~0)
    G = G / (np.sinc(ka * ha) * np.sinc(kb * hb)) ** 3
    # the unit cell, a box of side `box` in F2 and in F1: a = F2 - F1, b = F1
    # - pos, so k_a a + k_b b = k_a F2 + (k_b - k_a) F1
    if box > 0:
        G = G * (np.sinc(box * ka) * np.sinc(box * (kb - ka)))
    Z = sfft.irfft2(sfft.rfft2(Z) * G, s=(na, nb))
    peak = _spline_peak(Z)
    if peak <= 0:
        return np.zeros(shape)
    G1, G2 = np.meshgrid(f1t, f2t, indexing="ij")
    out = map_coordinates(Z, [(G2 - G1 - alo) / ha, (G1 - pos - blo) / hb], order=3,
                          mode="constant", cval=0.0, prefilter=True)
    return np.clip(out, 0.0, None) / peak


def _render_site_2d(model: str, v: dict, kernel: "Kernel2D", f1t, f2t) -> np.ndarray:
    """A czjzek, ext_czjzek, quad_ct or quad_csa site (peak 1) at the points
    (f1t x f2t), from scaled unit patterns: no (C_Q, eta) basis, no grid
    binning, no translation by interpolation."""
    from larmor.models._singlesite import _corners

    nuc, nu0, meth = kernel.nucleus, float(kernel.larmor_MHz), kernel.method
    pos = float(v["isotropic_chemical_shift_ppm"])
    if model == "czjzek":
        _f1u, _f2u, h0, _U, levels = _czjzek_unit_2d(nuc, nu0, meth)
        s = (abs(float(v["sigma_Cq_MHz"])) / _CZJZEK_SIGMA0) ** 2
        return _render_levels_2d([(levels, h0, s, 1.0)], pos,
                                 v.get("shift_fwhm_ppm", 0.0),
                                 v.get("line_fwhm_ppm", 0.0), f1t, f2t)
    if model in ("quad_ct", "quad_csa"):
        eta = min(max(float(v.get("eta_q", v.get("eta", 0.0))), 0.0), 1.0)
        s = (abs(float(v["Cq_MHz"])) / _SITE_UNIT_CQ0) ** 2
        src = []
        for ke, we in _corners(eta, 1e-3, hi=1.0):
            h0, levels = _site_unit_2d(nuc, nu0, meth, ke)
            src.append((levels, h0, s, we))
        # shift_fwhm_ppm of a discrete site is its round broadening (F1 and F2)
        return _render_levels_2d(src, pos, 0.0, v.get("shift_fwhm_ppm", 1.0),
                                 f1t, f2t)
    if model == "ext_czjzek":
        src = []
        for ke, cq, w in _ext_nodes_2d(float(v["Cq_MHz"]), float(v["eta"]),
                                       float(v["eps"])):
            h0, levels = _site_unit_2d(nuc, nu0, meth, ke)
            src.append((levels, h0, (cq / _SITE_UNIT_CQ0) ** 2, w))
        return _render_levels_2d(src, pos, v.get("shift_fwhm_ppm", 0.0),
                                 v.get("line_fwhm_ppm", 0.0), f1t, f2t)
    raise ValueError(f"model {model!r} has no 2D implementation "
                     "(2D supports czjzek, ext_czjzek, quad_ct, quad_csa)")


def _render_czjzek_2d(v: dict, kernel: Kernel2D) -> np.ndarray:
    """A czjzek site on the kernel's grid: amplitude x the map divided by its
    continuous maximum (kept for callers of the 0.16 name)."""
    return v["amplitude"] * _render_site_2d("czjzek", v, kernel, kernel.f1_ppm,
                                            kernel.f2_ppm)


#: parameters each 2D model does not use: the 2D methods are at infinite
#: spinning with the quadrupolar interaction alone (no CSA term)
UNUSED_2D = {"quad_csa": ("zeta_ppm", "eta_cs")}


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


def simulate_2d(recipe, kernel: Kernel2D, f1=None, f2=None):
    """(total, per_site) 2D model arrays on the kernel's grid, or at the
    points (f1 x f2) (F1 in the delta1-isotropic convention).

    The isotropic-axis affine (mqmas_f1_scale/ref) is a property of how the
    experiment's F1 was referenced, not of the model — apply it to the F1 axis
    (mqmas_f1_axis) when comparing to or displaying over the experiment, or
    use :func:`model_on_data`.
    """
    shape = (np.size(kernel.f1_ppm if f1 is None else f1),
             np.size(kernel.f2_ppm if f2 is None else f2))
    per_site = [simulate_site_2d(s, kernel, f1, f2) for s in recipe.sites]
    total = (np.sum(per_site, axis=0) if per_site else np.zeros(shape))
    return total, per_site


def model_on_data(recipe, kernel: Kernel2D, f1, f2, beta: float) -> np.ndarray:
    """The 2D model at a map's own points (f1 x f2): the map's F1 is the
    delta1-isotropic F1 + beta (Recipe.mqmas_f1_ref_ppm), so the model is
    read at (f1 - beta, f2). fit_2d and the co-fit compare it with the
    experiment point for point. Until 0.17 the EXPERIMENT was interpolated
    onto a 192 x 96 kernel grid spanning the whole map: discrete sites were
    pixel averages compared with point samples (eta 0.09 low, C_Q up to 10 %
    off on the shipped 27Al map), a coarse map's interpolated copies made the
    errors 3 times too small, and the padded F1 rows put 24 % zero entries in
    the residual (findings 12#1, 12#7, 08#10)."""
    return simulate_2d(recipe, kernel, f1=np.asarray(f1, float) - float(beta),
                       f2=np.asarray(f2, float))[0]


def coarse_f1_ref(recipe, kernel: Kernel2D, f1, f2, z, lo: float, hi: float,
                  n: int) -> float:
    """The F1 reference beta in linspace(lo, hi, n) whose model, read at the
    map's points, best correlates with the map ``z``. One render on an F1
    axis extended by the search range, then a linear read per beta."""
    f1 = np.asarray(f1, float)
    f2 = np.asarray(f2, float)
    z = np.asarray(z, float)
    step = float(np.abs(np.diff(f1)).mean()) if f1.size > 1 else 1.0
    f1e = np.arange(f1.min() - hi - 2.0 * step, f1.max() - lo + 2.0 * step, step)
    me, _ = simulate_2d(recipe, kernel, f1=f1e, f2=f2)
    zn = float(np.sqrt((z * z).sum()))
    best = (-np.inf, 0.0)
    for b in np.linspace(lo, hi, n):
        tt = (f1 - b - f1e[0]) / step
        i0 = np.floor(tt).astype(int)
        fr = (tt - i0)[:, None]
        ok = (i0 >= 0) & (i0 + 1 < f1e.size)
        m = np.zeros((f1.size, f2.size))
        m[ok] = me[i0[ok]] * (1.0 - fr[ok]) + me[i0[ok] + 1] * fr[ok]
        den = float(np.sqrt((m * m).sum())) * zn
        corr = float((m * z).sum()) / den if den > 0 else -np.inf
        if corr > best[0]:
            best = (corr, float(b))
    return best[1]


#: the parameter that scales a 2D site's pattern (every frequency of it is
#: proportional to its square at infinite spinning)
_SCALE_KEY_2D = {"quad_ct": "Cq_MHz", "quad_csa": "Cq_MHz",
                 "ext_czjzek": "Cq_MHz", "czjzek": "sigma_Cq_MHz"}


def place_site_on_map(model: str, values: dict, data: "Data2D",
                      f2_click: float, f1_click: float, beta: float = 0.0,
                      method: str = "3QMAS", nucleus: str | None = None,
                      larmor_MHz: float | None = None,
                      scale_bounds: tuple[float, float] = (0.05, 40.0)) -> dict:
    """delta_iso and C_Q (sigma for a Czjzek site) that put a site's 2D ridge
    maximum on a clicked map point (f2_click, f1_click), the other parameters
    as given. Returns {"isotropic_chemical_shift_ppm": .., scale key: ..}.

    A site's pattern is p(F2 - iso, F1 - iso) scaled by s^2 (s = C_Q or
    sigma), so its maximum lies at iso + (a, b) s^2; the click fixes both
    iso and s^2 = (F2c - F1c) / (a - b), solved by a few fixed-point steps
    because the widths do not scale. A click on or above the diagonal
    (s^2 <= 0) keeps the given s and only places iso. Until 0.17 a click set
    delta_iso to the clicked F1, which leaves the ridge maximum C_Q-dependent
    ppm higher in F1 (12 ppm for a 23Na site of C_Q 3 MHz at 105.8 MHz): with
    narrow lines the start did not overlap the peak and the fit returned
    amplitude 0 (paper/measurements/audit20/fix/h13_click_seed_probe.log)."""
    key = _SCALE_KEY_2D.get(model)
    out = {"isotropic_chemical_shift_ppm": float(f1_click) - float(beta)}
    if key is None or key not in values:
        return out
    nuc = nucleus or data.nucleus
    nu0 = float(larmor_MHz or data.larmor_MHz)
    f2 = np.asarray(data.f2_ppm, float)
    f1 = np.asarray(data.f1_ppm, float) - float(beta)
    # a grid three map-spans wide (the start ridge may lie outside the map)
    span2 = float(f2.max() - f2.min()) or 10.0
    span1 = float(f1.max() - f1.min()) or 10.0
    n2 = int(min(3 * f2.size, 1500))
    n1 = int(min(3 * max(f1.size, 2), 900))
    f2e = np.linspace(f2.min() - span2, f2.max() + span2, n2)
    f1e = np.linspace(f1.min() - span1, f1.max() + span1, n1)
    kern = target_kernel(nuc, nu0, f2e, f1e, method)
    c2, c1 = float(f2_click), float(f1_click) - float(beta)
    lo, hi = scale_bounds
    s = float(values[key])
    iso = c1
    for _ in range(4):
        v = dict(values)
        v["isotropic_chemical_shift_ppm"] = iso
        v[key] = s
        m = _render_site_2d(model, v, kern, f1e, f2e)
        if not np.any(m):
            break
        j1, j2 = np.unravel_index(int(np.argmax(m)), m.shape)
        a = (f2e[j2] - iso) / (s * s)
        b = (f1e[j1] - iso) / (s * s)
        s2 = (c2 - c1) / (a - b) if a != b else -1.0
        if s2 > 0:
            s = float(np.clip(np.sqrt(s2), lo, hi))
        iso = c1 - b * s * s
    out["isotropic_chemical_shift_ppm"] = float(iso)
    out[key] = float(s)
    return out


# --------------------------------------------------------------------------
@dataclass
class Fit2DResult:
    recipe: object
    lmfit_result: object
    kernel: Kernel2D
    z_fit: np.ndarray
    per_site: list[np.ndarray]
    rmsd: float
    #: free parameters the 2D render does not use, held for the fit (UNUSED_2D)
    held: list = field(default_factory=list)
    #: free parameters that finished on a bound ("s0.sigma_Cq_MHz",
    #: "mqmas_f1_ref_ppm"), by the 1D fit's own rule (paramstatus.bound_side)
    at_bounds: list = field(default_factory=list)

    @property
    def report(self) -> str:
        import lmfit

        text = lmfit.fit_report(self.lmfit_result)
        if self.at_bounds:
            text += ("\n\nfinished at a bound (the data do not hold them inside their "
                     "range; their errors are not meaningful): " + ", ".join(self.at_bounds))
        return text


def fit_2d(recipe, data: Data2D, kernel: Kernel2D | None = None,
           method: str = "3QMAS", iter_cb=None, tol=None) -> Fit2DResult:
    """Fit a recipe against a 2D dataset (MQMAS).

    Same registry, same constraints, same solver settings and uncertainties
    as 1D (fit.fit) -- only the residual is two-dimensional: the model at
    every measured point of the map (:func:`model_on_data`), nothing
    interpolated, nothing padded.
    """
    import lmfit

    from larmor.fit import (_apply_params, _inert_parameters, _lmfit_name,
                            _make_params, _scale_kws, _tol_kws, diff_step_for)

    data = data.normalized()
    if kernel is None:
        kernel = _kernel_for(recipe, data, method)
    f1 = np.asarray(data.f1_ppm, float)
    f2 = np.asarray(data.f2_ppm, float)
    zexp = np.asarray(data.z, float)
    scale = float(np.abs(zexp).max()) or 1.0

    params = _make_params(recipe)
    _apply_params(recipe, params)
    # parameters the 2D render does not use are held: free, they have a zero
    # Jacobian column and no parameter got an error (finding 01#2: the CSA
    # of quad_csa, 9 times more evaluations)
    held = []
    for i, site in enumerate(recipe.sites):
        for pname in UNUSED_2D.get(site.model, ()):
            nm = _lmfit_name(i, site, pname)
            if nm in params and params[nm].vary and not params[nm].expr:
                params[nm].vary = False
                held.append(nm)
    vary_ref = getattr(recipe, "mqmas_f1_ref_vary", True)
    # β is the isotropic-axis (F1) referencing offset. Peaks that start far apart
    # in F1 give the local optimiser no gradient, so coarse-search β once for the
    # best model/experiment overlap at the initial params (place δiso near the
    # peaks first — δiso sets the diagonal and is anchored by F2).
    if vary_ref:
        b0 = coarse_f1_ref(recipe, kernel, f1, f2, zexp, -40.0, 40.0, 81)
    else:
        b0 = float(getattr(recipe, "mqmas_f1_ref_ppm", 0.0))
    params.add("mqmas_f1_ref_ppm", value=b0, min=-40.0, max=40.0, vary=vary_ref)

    def residual(p):
        _apply_params(recipe, p)
        recipe.mqmas_f1_ref_ppm = float(p["mqmas_f1_ref_ppm"].value)
        total = model_on_data(recipe, kernel, f1, f2, recipe.mqmas_f1_ref_ppm)
        return ((total - zexp) / scale).ravel()

    # amplitude pre-scale so the optimizer starts on-scale
    recipe.mqmas_f1_ref_ppm = b0
    total0 = model_on_data(recipe, kernel, f1, f2, b0)
    if not np.any(total0):
        # Without this guard the fit "succeeds" silently: an all-zero model
        # gives an all-zero gradient, the amplitude pre-scale below zeroes
        # every amplitude, and lmfit converges instantly to a perfect-looking
        # fit of nothing.
        raise ValueError(
            "the model is zero at every point of this map: the sites' "
            "patterns do not reach the measured F2 / F1 range. Check δiso, "
            "C_Q and the F1 reference against the map.")
    denom = float((total0 * total0).sum())
    if denom > 0:
        kk = float((zexp * total0).sum()) / denom
        # normalised overlap of the start with the map. A start that touches
        # the peaks only through Gaussian tails (about two line widths off or
        # more) gives the optimiser no usable gradient: the amplitude is
        # pre-scaled to ~0 and lmfit stops at once with amplitude 0 and
        # meaningless errors, or wanders. Measured (paper/measurements/
        # audit20/fix/h13_overlap_metric_probe.log): failing starts 4e-8 to
        # 1e-5 (a 23Na start 3 ppm off a 1 ppm-wide ridge: amplitude 6e-8,
        # errors 1e4, 6 evaluations; audit20 e08 iv), recoverable starts
        # 0.015 and above; the threshold sits between them. (3/sqrt(N), the
        # overlap of a pattern with pure noise, refused a recoverable start on
        # a 64 x 48 map.)
        zn = float(np.sqrt((zexp * zexp).sum()))
        rho = float((zexp * total0).sum()) / (np.sqrt(denom) * zn) if zn > 0 else 0.0
        if rho <= 1e-3:
            raise ValueError(
                "the sites' start patterns do not overlap the measured peaks, "
                "so the fit has nothing to follow. Place each site on its "
                "contour (a click on the ridge maximum places it there) or "
                "move δiso / C_Q toward the peak.")
        for i, site in enumerate(recipe.sites):
            name = _lmfit_name(i, site, "amplitude")
            if params[name].vary:
                params[name].value *= kk
    # the starting amplitudes also set the scale of the amplitudes' at-bound
    # test, as in fit.fit (all amplitudes collapsed: no large one left)
    amp_start = [abs(float(params[_lmfit_name(i, s, "amplitude")].value))
                 for i, s in enumerate(recipe.sites)]

    ds = diff_step_for(recipe)
    step_kws = {} if ds is None else {"diff_step": ds}
    with warnings.catch_warnings():
        # same known-benign covariance warning as larmor.fit._make_params'
        # own lmfit.minimize call -- see that module's comment for why
        warnings.filterwarnings("ignore", message="invalid value encountered in sqrt",
                                category=RuntimeWarning)
        warnings.filterwarnings("ignore",
                                message="invalid value encountered in scalar divide",
                                category=RuntimeWarning)
        # a free parameter without effect is held, as in fit.fit, and released
        # again if it matters at the solution
        inert = _inert_parameters(residual, params, ds)
        for n in inert:
            params[n].vary = False
        result = lmfit.minimize(residual, params, method="least_squares",
                                iter_cb=iter_cb, **step_kws, **_tol_kws(tol),
                                **_scale_kws())
        if inert:
            released = result.params.copy()
            for n in inert:
                released[n].vary = True
            still = _inert_parameters(residual, released, ds)
            if len(still) < len(inert):
                for n in still:
                    released[n].vary = False
                result = lmfit.minimize(residual, released, method="least_squares",
                                        iter_cb=iter_cb, **step_kws,
                                        **_tol_kws(tol), **_scale_kws())
    _apply_params(recipe, result.params)
    recipe.mqmas_f1_ref_ppm = float(result.params["mqmas_f1_ref_ppm"].value)
    # a free parameter on its bound, by the 1D fit's rule. Measured on the
    # beta-free 11B BO4 3QMAS maps (paper/measurements/smallcq2,
    # bo4_mqmas_larmor.py, 228082c): sigma_Cq ends on its 0.005 MHz floor
    # with an error of +-7 MHz on 4 of 8 maps -- beta absorbs the F1 shift
    # C_Q would cause, so the profile is flat -- and nothing said so.
    from larmor.paramstatus import bound_side
    names = {_lmfit_name(i, s, pn): f"s{i}.{pn}"
             for i, s in enumerate(recipe.sites) for pn in s.params}
    amp_names = {_lmfit_name(i, s, "amplitude") for i, s in enumerate(recipe.sites)}
    amp_scale = max([abs(q.value) for n, q in result.params.items() if n in amp_names]
                    + amp_start, default=None)
    at_bounds = [names.get(n, n) for n, q in result.params.items()
                 if q.vary and not q.expr
                 and bound_side(q.value, q.min, q.max,
                                scale=amp_scale if n in amp_names else None) is not None]
    z_fit, per_site = simulate_2d(recipe, kernel)
    z_on = model_on_data(recipe, kernel, f1, f2, recipe.mqmas_f1_ref_ppm)
    rmsd = float(np.sqrt(np.mean((z_on - zexp) ** 2)) / scale)
    recipe.fit_rmsd = rmsd
    return Fit2DResult(recipe=recipe, lmfit_result=result, kernel=kernel,
                       z_fit=z_fit, per_site=per_site, rmsd=rmsd, held=held,
                       at_bounds=at_bounds)


def target_kernel(nucleus: str, larmor_MHz: float, f2_ppm, f1_ppm,
                  method: str = "3QMAS") -> Kernel2D:
    """A kernel that is only a target grid (F2 x F1 in the delta1-iso
    convention): every 2D model renders from scaled unit patterns, so no
    (C_Q, eta) basis is built (K is empty)."""
    f2 = np.asarray(f2_ppm, float)
    f1 = np.asarray(f1_ppm, float)
    return Kernel2D(f2_ppm=f2, f1_ppm=f1, K=np.zeros((0, f1.size, f2.size), np.float32),
                    cq_grid_MHz=np.zeros(0), eta_grid=np.zeros(0),
                    f1_cs_scale=f1_cs_scale(nucleus, larmor_MHz, method),
                    nucleus=nucleus, larmor_MHz=float(larmor_MHz), method=method,
                    grid=None)


def _kernel_for(recipe, data: "Data2D", method: str = "3QMAS") -> Kernel2D:
    """The display grid of a dataset's model: the map's own F2 axis and its F1
    axis extended by 15 % on each side at the map's F1 step (the model is
    drawn at F1 + beta, mqmas_f1_axis). Fits do not use it: they read the
    model at the map's points (model_on_data)."""
    f2 = np.asarray(data.f2_ppm, float)
    f1 = np.asarray(data.f1_ppm, float)
    if f1.size > 1:
        step = (f1[-1] - f1[0]) / (f1.size - 1)
        npad = int(np.ceil(0.15 * abs(f1[-1] - f1[0]) / abs(step)))
        f1 = f1[0] + step * np.arange(-npad, f1.size + npad)
    return target_kernel(recipe.nucleus or data.nucleus,
                         recipe.larmor_frequency_MHz or data.larmor_MHz,
                         f2, f1, method)
