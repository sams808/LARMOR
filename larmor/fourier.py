"""Fourier processing for raw data, 1D and 2D, ssNake-style.

1D time-domain processing (apodize / zero-fill / FT / phase / baseline) already
lives in ``larmor.processing``. This module adds:

  * ``ft1d``   -- convenience: run a processing pipeline on a 1D FID.
  * the 2D machinery ssNake exposes and TopSpin's xfb hides: hypercomplex
    recombination of the indirect dimension according to the acquisition mode
    (States / States-TPPI / Echo-Antiecho / TPPI / QF), then an F2 then F1
    transform with independent apodization and phasing per dimension.

The indirect-dimension quadrature is the part beginners get wrong, so the mode
is explicit and defaults are taken from the Bruker FnMODE when a dataset is
read through ``larmor.io.bruker``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from larmor import processing as proc


# --------------------------------------------------------------------------
def ft1d(fid: np.ndarray, sw_Hz: float, sfo1_MHz: float,
         ops: list[dict] | None = None, offset_ppm: float = 0.0,
         ) -> tuple[np.ndarray, np.ndarray]:
    """Process one FID to a spectrum. Returns (ppm, complex spectrum).

    ops is a processing pipeline (see larmor.processing.OPS); if it contains no
    'ft' step one is appended, so passing e.g. [{"op":"em","lb_hz":100}] just
    works.
    """
    s = proc.Spectrum1D(x_ppm=None, y=np.asarray(fid, complex),
                        sfo1_MHz=sfo1_MHz, sw_Hz=sw_Hz, domain="time")
    ops = list(ops or [])
    if not any(o.get("op") == "ft" for o in ops):
        ops = ops + [{"op": "ft", "offset_ppm": offset_ppm}]
    s = proc.apply(s, ops)
    return s.x_ppm, s.y


# --------------------------------------------------------------------------
def states_recombine(ser: np.ndarray, mode: str) -> np.ndarray:
    """Recombine the indirect quadrature into a hypercomplex t1 series.

    Bruker stores the two indirect components on ALTERNATE rows. This returns a
    complex array whose real/imag along t1 are the cosine/sine-modulated data,
    ready for a complex F1 transform.

      States / States-TPPI : rows (cos, sin, cos, sin, ...) -> cos + i sin
      Echo-Antiecho        : rows (echo, antiecho) -> (echo+anti)/2, (echo-anti)/2i
      QF / undefined       : single component; nothing to recombine
    """
    mode = (mode or "QF").lower()
    if mode in ("qf", "undefined", "qseq", "", "tppi"):
        return ser
    cos, sin = quadrature_pair(ser, mode)
    # NOTE: cos + i*sin puts the t1 quadrature on the SAME imaginary unit as
    # t2's, which is not a hypercomplex transform; ft2d does not use this.
    return cos + 1j * sin


def quadrature_pair(ser: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """The cosine- and sine-modulated t1 series (each complex along t2) of a
    States, States-TPPI or Echo-Antiecho ser, rows alternating as Bruker
    stores them. States-TPPI also alternates the sign of every second t1
    increment; that is undone in :func:`ft2d`, after the F2 transform.

    Echo-antiecho: rows (A, B) with A the even rows; cos = (A + B)/2 and
    sin = (A - B)/2i, the combination LARMOR used before 0.17 (the sense of
    the F1 axis is unchanged)."""
    mode = (mode or "").lower()
    if ser.shape[0] % 2:
        raise ValueError(
            f"{mode or 'this'} acquisition stores the two t1 components on "
            f"alternate rows, but the data has an odd number of rows "
            f"({ser.shape[0]}): the last increment is incomplete")
    even, odd = ser[0::2], ser[1::2]
    if mode in ("states", "states-tppi"):
        return even, odd
    if mode == "echo-antiecho":
        return 0.5 * (even + odd), 0.5 * (even - odd) / 1j
    raise ValueError(f"no quadrature pair for acquisition mode {mode!r}")


def _apodize_axis(data: np.ndarray, sw_Hz: float, ops: list[dict],
                  axis: int) -> np.ndarray:
    """Apply time-domain apodization ops along one axis via processing.py."""
    if not ops:
        return data
    out = np.empty_like(data)
    it = np.moveaxis(data, axis, 0)
    res = np.moveaxis(out, axis, 0)
    n = it.shape[0]
    dummy = proc.Spectrum1D(x_ppm=None, y=np.zeros(n, complex),
                            sfo1_MHz=1.0, sw_Hz=sw_Hz, domain="time")
    for idx in np.ndindex(it.shape[1:]):
        dummy.y = it[(slice(None),) + idx].astype(complex)
        dummy.domain = "time"
        proc.apply(dummy, ops)
        res[(slice(None),) + idx] = dummy.y
    return out


@dataclass
class FT2DParams:
    f2_ops: list = field(default_factory=list)     # apodization on the direct dim
    f1_ops: list = field(default_factory=list)     # apodization on the indirect dim
    f2_zf: int = 1
    f1_zf: int = 1
    #: indirect quadrature mode; None = the data's FnMODE (ft2d_from_nmrdata),
    #: States for a bare ft2d call. Until 0.17 the default was "States", and
    #: the main window, which passes parameters without a mode, transformed
    #: every ser as States whatever FnMODE said (finding 12#6)
    mode: str | None = None
    #: factor on the first t1 point before the F1 transform (TopSpin's proc2s
    #: FCOR): a t1 series sampled from t1 = 0 needs it halved, or every F2
    #: column with signal carries a ridge of half its first point along F1
    #: (8-9 % of the peak on the shipped 11-increment ser; finding 12#4)
    f1_fcor: float = 0.5
    f2_p0: float = 0.0
    f2_p1: float = 0.0
    f1_p0: float = 0.0
    f1_p1: float = 0.0


def ft2d(ser: np.ndarray, sw2_Hz: float, sw1_Hz: float,
         sfo2_MHz: float, sfo1_MHz: float, params: FT2DParams | None = None,
         offset2_ppm: float = 0.0, offset1_ppm: float = 0.0,
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full 2D transform of a raw ser. Returns (f2_ppm, f1_ppm, complex Z).

    Order: recombine indirect quadrature -> apodize+ZF+FT the direct (F2)
    dimension -> apodize+ZF+FT the indirect (F1) dimension -> phase each.
    """
    p = params or FT2DParams()
    ser = np.asarray(ser, complex)
    mode = (p.mode or "States").lower()

    def f2_transform(x):
        x = _apodize_axis(x, sw2_Hz, p.f2_ops, axis=1)
        n2 = int(2 ** np.ceil(np.log2(x.shape[1] * max(1, p.f2_zf))))
        x = np.pad(x, ((0, 0), (0, n2 - x.shape[1])))
        x = np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)
        if p.f2_p0 or p.f2_p1:
            x = _phase_axis(x, p.f2_p0, p.f2_p1, axis=1)
        return x

    def f1_prepare(x, sw_Hz=sw1_Hz):
        x = np.array(x, complex)
        if x.shape[0] and p.f1_fcor != 1.0:
            x[0] *= p.f1_fcor
        x = _apodize_axis(x, sw_Hz, p.f1_ops, axis=0)
        n1 = int(2 ** np.ceil(np.log2(x.shape[0] * max(1, p.f1_zf))))
        return np.pad(x, ((0, n1 - x.shape[0]), (0, 0)))

    if mode in ("states", "states-tppi", "echo-antiecho"):
        # Hypercomplex: transform both t1 components along t2, keep the real
        # (F2-absorption) part of each, and only then make the t1 series
        # complex. Before 0.17 the two components were combined first, with
        # the t1 quadrature on t2's imaginary unit: phase-twisted lines whose
        # real part dipped to -23 % of the peak on a single synthetic line.
        cos, sin = quadrature_pair(ser, mode)
        z = f2_transform(cos).real + 1j * f2_transform(sin).real
        if mode == "states-tppi":
            # the receiver phase of every second increment is inverted
            z = z * np.where(np.arange(z.shape[0]) % 2, -1.0, 1.0)[:, None]
        z = np.fft.fftshift(np.fft.fft(f1_prepare(z), axis=0), axes=0)
        f1 = _axis_ppm(sw1_Hz, sfo1_MHz, z.shape[0], offset1_ppm)
    elif mode == "tppi":
        # One real t1 series sampled at twice the rate, the carrier at the edge
        # of the F1 window: real FT, keep the positive half, recentre. The
        # window functions see that dwell, 1 / (2 SW1) (until 0.17 1 / SW1:
        # an F1 line broadening doubled)
        z = f1_prepare(f2_transform(ser).real.astype(complex), 2.0 * sw1_Hz)
        n1 = z.shape[0]
        z = np.fft.fft(z, axis=0)[: n1 // 2]
        f1 = _axis_ppm(sw1_Hz, sfo1_MHz, z.shape[0], offset1_ppm)
    else:
        # QF / QSEQ / undefined: one complex series, as acquired
        z = f2_transform(ser)
        z = np.fft.fftshift(np.fft.fft(f1_prepare(z), axis=0), axes=0)
        f1 = _axis_ppm(sw1_Hz, sfo1_MHz, z.shape[0], offset1_ppm)
    if p.f1_p0 or p.f1_p1:
        z = _phase_axis(z, p.f1_p0, p.f1_p1, axis=0)

    f2 = _axis_ppm(sw2_Hz, sfo2_MHz, z.shape[1], offset2_ppm)
    o2, o1 = np.argsort(f2), np.argsort(f1)
    return f2[o2], f1[o1], z[np.ix_(o1, o2)]


def _phase_axis(z: np.ndarray, p0: float, p1: float, axis: int) -> np.ndarray:
    n = z.shape[axis]
    idx = np.arange(n) / max(n, 1)       # processing.phase_angles_rad's j / n
    # larmor.processing.op_phase's convention (TopSpin's sense), centre pivot
    ph = np.exp(-1j * np.deg2rad(p0 + p1 * (0.5 - idx)))
    shape = [1, 1]
    shape[axis] = n
    return z * ph.reshape(shape)


def _axis_ppm(sw_Hz: float, sfo_MHz: float, n: int,
              offset_ppm: float) -> np.ndarray:
    """Frequency axis matching fftshift(fft): ascending, so a component at
    +f Hz lands at +f. Display inverts the ppm axis separately."""
    if sfo_MHz <= 0:
        return np.arange(n, dtype=float)
    freq = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / sw_Hz))
    return freq / sfo_MHz + offset_ppm


def ft2d_from_nmrdata(data, params: FT2DParams | None = None):
    """Transform a raw 2D NMRData (from larmor.io.bruker) into a Data2D."""
    from larmor.twod import Data2D

    if data.ndim != 2 or data.domain != "time":
        raise ValueError("ft2d_from_nmrdata needs a raw 2D FID")
    f1_axis, f2_axis = data.axes
    p = params or FT2DParams()
    if p.mode is None:
        from dataclasses import replace
        p = replace(p, mode=data.meta.get("fnmode") or "States")
    if data.is_pseudo2d:
        # arrayed experiment: only the direct dimension is spectroscopic; its
        # axis carries the carrier offset like a 1D transform (carrier at
        # (SFO1 - SF) / SF, not 0 ppm)
        from larmor.qcpmg import carrier_ppm
        off_rows = float(carrier_ppm(data.meta)[0])
        rows = []
        for k in range(data.data.shape[0]):
            ppm, spec = ft1d(data.data[k], f2_axis.sw_Hz,
                             f2_axis.obs_MHz or data.meta["larmor_MHz"],
                             ops=p.f2_ops, offset_ppm=off_rows)
            rows.append(spec.real)
        z = np.array(rows)
        f1_vals = (f1_axis.values if f1_axis.values is not None
                   else np.arange(z.shape[0], dtype=float))
        return Data2D(f2_ppm=ppm, f1_ppm=f1_vals, z=z,
                      nucleus=data.nucleus, larmor_MHz=data.meta["larmor_MHz"],
                      source=data.source, f2_carrier_ppm=float(off_rows),
                      notes=["pseudo-2D: F1 kept as the arrayed axis"] +
                            list(data.warnings))
    from larmor.qcpmg import carrier_ppm
    meta = data.meta
    # carrier (transmitter) offsets in ppm against the processed reference SF,
    # the same convention TopSpin writes on the axes (procs/proc2s OFFSET)
    off2, ref2 = carrier_ppm(meta)
    off1, ref1 = carrier_ppm({
        "larmor_MHz": meta.get("f1_larmor_MHz", 0.0),
        "sf_MHz": meta.get("f1_sf_MHz", 0.0),
        "o1_Hz": meta.get("f1_o1_Hz", 0.0),
        "bf1_MHz": meta.get("f1_bf1_MHz", 0.0)})
    notes = list(data.warnings)
    if not (ref2 and ref1):
        notes.append("ppm axes from O1/BF1: no processed reference (procs/"
                     "proc2s SF), so the spectrometer referencing is not applied")
    f2, f1, z = ft2d(
        data.data, f2_axis.sw_Hz, f1_axis.sw_Hz,
        f2_axis.obs_MHz or meta["larmor_MHz"],
        f1_axis.obs_MHz or meta["larmor_MHz"], params=p,
        offset2_ppm=off2, offset1_ppm=off1)
    return Data2D(f2_ppm=f2, f1_ppm=f1, z=z.real, nucleus=data.nucleus,
                  larmor_MHz=meta["larmor_MHz"], source=data.source,
                  notes=notes + [f"F1 transformed as {p.mode}"],
                  f2_carrier_ppm=float(off2))
