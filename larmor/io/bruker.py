"""Universal read-only Bruker TopSpin reader built on nmrglue.

Accepts anything a spectroscopist would drag in -- a processed file
(``pdata/1/1r`` or ``2rr``), a raw ``fid``/``ser``, a ``pdata/N`` folder, or an
EXPNO folder -- and figures out for itself what it is: 1D or 2D, raw
(time-domain) or processed (frequency-domain), a genuine spectroscopic 2D or a
pseudo-2D arrayed experiment (relaxation, REDOR) whose indirect dimension is a
list of delays rather than a chemical-shift axis.

Design guarantees kept from the first version:
  - never writes into instrument folders; ``snapshot`` / ``verify_untouched``
    make it checkable and ``read_expno(..., verify=True)`` enforces it;
  - surfaces metadata conflicts (acqus MASR vs the operator-typed title vs
    the NMRFAM booking sidecar ``experiment_addenda.xml``; the resolution
    rule lives in ``larmor.masrate``).
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import nmrglue as ng

from larmor import masrate

# nmrglue warns when it can't parse a pulse program; harmless for our purposes
warnings.filterwarnings("ignore", message="Error reading the pulse program")

#: Bruker FnMODE codes for the indirect dimension
FNMODE = {0: "undefined", 1: "QF", 2: "QSEQ", 3: "TPPI", 4: "States",
          5: "States-TPPI", 6: "Echo-Antiecho"}
#: ... and the processing parameter MC2 of proc2s, which counts from QF: the
#: same modes one place lower. Read through FNMODE until 0.17, a States
#: dataset (FnMODE 4, MC2 3; the shipped MQMAS EXPNO 3620 has both) was
#: labelled TPPI.
MC2 = {0: "QF", 1: "QSEQ", 2: "TPPI", 3: "States", 4: "States-TPPI",
       5: "Echo-Antiecho"}


# --------------------------------------------------------------------------
def snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(Path(root).rglob("*")) if p.is_file()
    }


def verify_untouched(root: Path, before: dict) -> None:
    after = snapshot(root)
    if after != before:
        changed = {k for k in set(before) | set(after)
                   if before.get(k) != after.get(k)}
        raise RuntimeError(f"read-only violation in {root}: {changed}")


# --------------------------------------------------------------------------
@dataclass
class Axis:
    """One dimension of an NMR dataset."""

    label: str                        # isotope ("27Al") or role ("delay")
    unit: str                         # "ppm" | "Hz" | "s" | "point"
    values: np.ndarray | None = None  # coordinates; None for un-FT'd time data
    obs_MHz: float = 0.0              # observe frequency (SFO/SF)
    sw_Hz: float = 0.0


@dataclass
class NMRData:
    """A read Bruker dataset, 1D or 2D, time- or frequency-domain."""

    ndim: int
    domain: str                       # "time" | "freq"
    data: np.ndarray                  # 1D (n,) or 2D (n1, n2); complex in time
    axes: list                        # innermost (direct/F2) LAST, like numpy
    meta: dict = field(default_factory=dict)
    is_pseudo2d: bool = False
    warnings: list = field(default_factory=list)
    source: str = ""
    #: for a processed 2D, the imaginary quadrants {"ri","ir","ii"} oriented
    #: like ``data`` (rr), enabling exact hypercomplex phase correction
    hyper: dict | None = None

    @property
    def nucleus(self) -> str:
        return self.meta.get("nucleus", "")

    @property
    def summary(self) -> str:
        kind = {1: "1D", 2: "pseudo-2D" if self.is_pseudo2d else "2D"}[self.ndim]
        dom = "FID" if self.domain == "time" else "spectrum"
        bits = [f"{kind} {dom}", self.meta.get("nucleus", "?")]
        if self.meta.get("larmor_MHz"):
            bits.append(f"{self.meta['larmor_MHz']:.3f} MHz")
        if self.meta.get("pulse_program"):
            bits.append(self.meta["pulse_program"])
        return " · ".join(bits)


# --------------------------------------------------------------------------
@dataclass
class BrukerRef:
    """Where a path points, once resolved."""

    expno: Path
    procno: int
    target: str                       # "1r" | "2rr" | "fid" | "ser"
    ndim: int


def is_expno(path: str | Path) -> bool:
    p = Path(path)
    return p.is_dir() and (p / "acqus").exists()


def _find_expno(start: Path) -> Path:
    """Walk up until a folder containing acqus is found."""
    p = start if start.is_dir() else start.parent
    for cand in [p, *p.parents]:
        if (cand / "acqus").exists():
            return cand
    raise FileNotFoundError(f"no EXPNO (acqus) above {start}")


def resolve(path: str | Path) -> BrukerRef:
    """Turn any Bruker-ish path into (expno, procno, what-to-read, ndim)."""
    p = Path(path)

    # a processed data file, e.g. .../pdata/1/1r or .../pdata/1/2rr
    if p.is_file() and p.name in ("1r", "1i", "2rr", "2ri", "2ir", "2ii"):
        procno = int(p.parent.name)
        expno = _find_expno(p.parent)
        target = "2rr" if p.name.startswith("2") else "1r"
        return BrukerRef(expno, procno, target, 2 if target == "2rr" else 1)

    # a raw data file
    if p.is_file() and p.name in ("fid", "ser"):
        expno = _find_expno(p)
        return BrukerRef(expno, 1, p.name, 2 if p.name == "ser" else 1)

    # a pdata/N folder
    if p.is_dir() and p.parent.name == "pdata":
        procno = int(p.name)
        expno = _find_expno(p)
        target = "2rr" if (p / "2rr").exists() else "1r"
        return BrukerRef(expno, procno, target, 2 if target == "2rr" else 1)

    # an EXPNO folder: prefer processed pdata/1 if present, else raw
    if is_expno(p):
        if (p / "pdata" / "1" / "2rr").exists():
            return BrukerRef(p, 1, "2rr", 2)
        if (p / "pdata" / "1" / "1r").exists():
            return BrukerRef(p, 1, "1r", 1)
        if (p / "ser").exists():
            return BrukerRef(p, 1, "ser", 2)
        if (p / "fid").exists():
            return BrukerRef(p, 1, "fid", 1)
    raise ValueError(f"not a recognizable Bruker path: {path}")


# --------------------------------------------------------------------------
def _ppm_axis(procs: dict, npts: int) -> np.ndarray:
    """TopSpin processed axis: ppm[i] = OFFSET - i * SW_p / SF / SI.

    (SW_p in Hz, SF in MHz -> SW_p/SF is the span in ppm.)
    """
    offset = float(procs["OFFSET"])
    sw_p, sf, si = float(procs["SW_p"]), float(procs["SF"]), int(procs["SI"])
    return offset - np.arange(npts) * (sw_p / sf / si)


def _isotope(dic: dict, key: str = "acqus") -> str:
    return str(dic.get(key, {}).get("NUC1", "")).strip()


def _read_delays(expno: Path) -> tuple[np.ndarray | None, str]:
    from larmor.satrec import read_vdlist

    if (expno / "vdlist").exists():
        return read_vdlist(expno), "vdlist (s)"
    if (expno / "vclist").exists():
        vals = [float(v) for v in (expno / "vclist").read_text().split()
                if v.strip()]
        return np.array(vals), "vclist"
    return None, ""


def _pseudo2d(expno: Path, proc2s: dict) -> bool:
    """A real spectroscopic F1 has a sane ppm OFFSET and no delay list."""
    if (expno / "vdlist").exists() or (expno / "vclist").exists():
        return True
    try:
        offset = abs(float(proc2s.get("OFFSET", 0.0)))
    except (TypeError, ValueError):
        return True
    return offset > 100000.0          # absurd F1 offset => not FT'd as ppm


def read(path: str | Path, verify: bool = True) -> NMRData:
    """Read any Bruker path into a unified NMRData (read-only)."""
    ref = resolve(path)
    before = snapshot(ref.expno) if verify else None
    try:
        if ref.target == "1r":
            out = _read_1r(ref)
        elif ref.target == "2rr":
            out = _read_2rr(ref)
        elif ref.target == "fid":
            out = _read_fid(ref)
        else:
            out = _read_ser(ref)
    finally:
        if verify:
            verify_untouched(ref.expno, before)
    out.source = str(path)
    return out


def _read_1r(ref: BrukerRef) -> NMRData:
    pdata = ref.expno / "pdata" / str(ref.procno)
    dic, real = ng.bruker.read_pdata(str(pdata))
    procs = dic["procs"]
    ppm = _ppm_axis(procs, real.size)
    acqus = dic.get("acqus", {})
    order = np.argsort(ppm)
    title = _read_title(pdata)
    meta = _meta_1d(acqus, title, ref.expno)
    # spectral reference SR = SF - BF1 (Hz)
    meta["sr_hz"] = (float(procs.get("SF", 0.0))
                     - float(acqus.get("BF1", 0.0))) * 1e6
    # how THIS procno was processed: PH_mod 2 = mc (magnitude), 1 = pk
    # (phased), 0 = no phase correction; the 1r of a magnitude-calculated
    # dataset is |spectrum| and must be treated as such downstream
    meta.update(_procs_mode(procs))
    ax = Axis(meta["nucleus"], "ppm", ppm[order],
              obs_MHz=float(procs.get("SF", 0.0)), sw_Hz=meta.get("sw_Hz", 0.0))
    return NMRData(ndim=1, domain="freq", data=np.asarray(real, float)[order],
                   axes=[ax], meta=meta, warnings=_conflicts(meta, title))


def read_imag(path: str | Path) -> np.ndarray | None:
    """The imaginary channel (``pdata/<procno>/1i``) of a processed 1D
    spectrum, scaled like its ``1r`` and sorted onto the same ascending-ppm
    order the reader gives the real part -- or None when the path is not a
    processed 1D Bruker spectrum or TopSpin wrote no ``1i`` (a magnitude
    dataset, an old export). Never raises: a phase correction without it
    falls back to a Hilbert reconstruction, which is what the caller does
    when this returns None. Read-only."""
    try:
        ref = resolve(path)
    except (ValueError, FileNotFoundError, OSError):
        return None
    if ref.target != "1r":
        return None
    pdata = ref.expno / "pdata" / str(ref.procno)
    if not (pdata / "1i").is_file():
        return None
    try:
        dic, imag = ng.bruker.read_pdata(str(pdata), bin_files=["1i"])
        procs = dic["procs"]
        imag = np.asarray(imag, float).ravel()
        ppm = _ppm_axis(procs, imag.size)
    except Exception:                                    # noqa: BLE001
        return None
    return imag[np.argsort(ppm)]


def _read_2rr(ref: BrukerRef) -> NMRData:
    pdata = ref.expno / "pdata" / str(ref.procno)
    hyper_raw = None
    z = None
    dic = None
    # read all four quadrants when they genuinely exist, so phasing can be exact
    try:
        dic2, comps = ng.bruker.read_pdata(str(pdata), all_components=True)
        if (isinstance(comps, (list, tuple)) and len(comps) == 4
                and all(np.ndim(c) == 2 for c in comps)):
            dic = dic2
            z = np.asarray(comps[0], float)
            hyper_raw = [np.asarray(comps[1], float),   # ri
                         np.asarray(comps[2], float),   # ir
                         np.asarray(comps[3], float)]   # ii
    except Exception:
        pass
    if z is None:                          # not hypercomplex: plain real read
        dic, z = ng.bruker.read_pdata(str(pdata))
        z = np.asarray(z, float)
    procs, proc2s = dic["procs"], dic["proc2s"]
    f2 = _ppm_axis(procs, z.shape[1])
    pseudo = _pseudo2d(ref.expno, proc2s)
    warnings = []
    if pseudo:
        delays, src = _read_delays(ref.expno)
        if delays is not None and len(delays) >= z.shape[0]:
            f1_vals, f1_unit, f1_label = delays[:z.shape[0]], "s", "delay"
        else:
            f1_vals, f1_unit, f1_label = np.arange(z.shape[0]), "point", "index"
        warnings.append("indirect dimension is an arrayed/relaxation axis, "
                        "not a chemical shift")
    else:
        f1_vals = _ppm_axis(proc2s, z.shape[0])
        f1_unit, f1_label = "ppm", _isotope(dic, "acqu2s") or "F1"
    o2, o1 = np.argsort(f2), np.argsort(f1_vals)
    ix = np.ix_(o1, o2)
    z = np.asarray(z, float)[ix]
    hyper = None
    if hyper_raw is not None and not pseudo:
        hyper = {"ri": hyper_raw[0][ix], "ir": hyper_raw[1][ix],
                 "ii": hyper_raw[2][ix]}
    acqus = dic.get("acqus", {})
    meta = _meta_1d(acqus, _read_title(pdata), ref.expno)
    meta["fnmode"] = MC2.get(int(proc2s.get("MC2", 0) or 0), "?")
    axes = [Axis(f1_label, f1_unit, f1_vals[o1],
                 obs_MHz=float(proc2s.get("SF", 0.0))),
            Axis(meta["nucleus"], "ppm", f2[o2],
                 obs_MHz=float(procs.get("SF", 0.0)))]
    return NMRData(ndim=2, domain="freq", data=z, axes=axes, meta=meta,
                   is_pseudo2d=pseudo, warnings=warnings, hyper=hyper)


def group_delay(acqus: dict) -> float:
    """Bruker DSP group delay in points: GRPDLY, else nmrglue's DSPFVS/DECIM
    table value; 0.0 when the data carry no digital filter (analog
    acquisition, or a fid converted by TopSpin: DSPFVS 0, GRPDLY -1). The
    table has no DSPFVS 0 entry; indexing it raised KeyError 0 and the fid
    could not be opened (finding 16#11 of paper/measurements/audit20)."""
    from nmrglue.fileio.bruker import bruker_dsp_table

    try:
        g = float(acqus.get("GRPDLY", 0) or 0)
    except (TypeError, ValueError):
        g = 0.0
    if g > 0:
        return g
    try:
        dspfvs = int(float(acqus.get("DSPFVS", 0) or 0))
        decim = int(float(acqus.get("DECIM", 0) or 0))
    except (TypeError, ValueError):
        return 0.0
    if dspfvs >= 14:
        return 0.0
    return float((bruker_dsp_table.get(dspfvs) or {}).get(decim, 0.0))


def remove_digital_filter(dic: dict, data: np.ndarray) -> np.ndarray:
    """Remove the Bruker DSP group delay (GRPDLY, or the DSPFVS/DECIM table
    value nmrglue uses) from a FID or a ser, the fractional part included.

    nmrglue shifts by the integer part (truncate=True); the fraction is a
    linear phase over SIGNED frequencies, exp(2 pi i frac f / SW), applied
    here. nmrglue's truncate=False applies the whole delay as a ramp over the
    UNsigned bin index 0..N-1 instead, which puts a step of
    360 x frac(GRPDLY) degrees at the carrier: every line on the negative
    side carried it (4.6 deg at the shipped 68.0127, 180 deg at 67.5) --
    LARMOR 0.17-dev f915225 to this fix (found in the ssNake comparison,
    paper/measurements/ssnake_compare)."""
    g = group_delay(dic["acqus"])
    if g <= 0.0:
        return data                    # no digital filter on these data
    out = ng.bruker.remove_digital_filter(dic, data, truncate=True)
    frac = g - np.floor(g)
    if frac > 0.0:
        # the sub-point shift as a phase ramp on the zero-padded fid: on the
        # bare fid the ramp is a CIRCULAR shift, and the start of the fid
        # wrapped onto its last point (up to 5 % of the maximum for a
        # fraction near 1, finding 16#10); with the padding the wrapped part
        # lands in the discarded half
        n = out.shape[-1]
        k = np.fft.fftfreq(2 * n)
        out = np.fft.ifft(np.fft.fft(out, n=2 * n, axis=-1)
                          * np.exp(2j * np.pi * frac * k), axis=-1)[..., :n]
    return out


def _read_fid(ref: BrukerRef) -> NMRData:
    dic, fid = ng.bruker.read(str(ref.expno))
    fid = remove_digital_filter(dic, fid)
    acqus = dic["acqus"]
    meta = _meta_1d(acqus, _read_title(ref.expno / "pdata" / "1"), ref.expno)
    ax = Axis(meta["nucleus"], "s", None, obs_MHz=meta["larmor_MHz"],
              sw_Hz=meta["sw_Hz"])
    return NMRData(ndim=1, domain="time", data=fid.astype(complex), axes=[ax],
                   meta=meta, warnings=["digital filter removed (GRPDLY)"])


def _read_ser(ref: BrukerRef) -> NMRData:
    dic, ser = ng.bruker.read(str(ref.expno))
    acqus, acqu2s = dic["acqus"], dic.get("acqu2s", {})
    td1 = int(acqu2s.get("TD", 0)) or 1
    if ser.ndim == 1:
        # nmrglue could not reshape: do it from the direct-dim TD
        td2 = int(acqus.get("TD", 0))
        ncomplex = td2 // 2
        # round the row length up to the 256-word Bruker block boundary
        block = ((ncomplex + 127) // 128) * 128
        if block and ser.size % block == 0:
            ser = ser.reshape(-1, block)[:, :ncomplex]
        elif ncomplex and ser.size % ncomplex == 0:
            ser = ser.reshape(-1, ncomplex)
        else:
            ser = ser.reshape(td1, -1)
    ser = remove_digital_filter(dic, ser)
    # drop trailing all-zero rows: a ser is often stored with one extra blank
    # acquisition beyond the real array length
    nonzero = np.abs(ser).sum(axis=1) > 0
    if nonzero.any():
        last = int(np.max(np.where(nonzero))) + 1
        ser = ser[:last]
    meta = _meta_1d(acqus, _read_title(ref.expno / "pdata" / "1"), ref.expno)
    pseudo = _pseudo2d(ref.expno, dic.get("proc2s", {}))
    warnings = ["digital filter removed (GRPDLY)"]
    delays, src = _read_delays(ref.expno)
    if pseudo and delays is not None:
        f1 = Axis("delay", "s", delays[:ser.shape[0]])
        warnings.append(f"indirect dimension = {src}")
    else:
        # The indirect dimension has its own SFO1 in acqu2s (an MQMAS is often
        # recorded with it scaled, e.g. 17/12 x SFO1 for 27Al 3QMAS) and its
        # own referenced SF in pdata/1/proc2s; TopSpin builds the F1 ppm axis
        # from those two. Before 0.17 the raw transform used F2's SFO1 and no
        # carrier offset in either dimension: on examples/pCABS2-4/3620 F2 was
        # off by 41.5 ppm and the F1 step by 17/12 against TopSpin's own axes.
        f1 = Axis(_isotope(dic, "acqu2s") or "F1", "point", None,
                  obs_MHz=float(acqu2s.get("SFO1", 0.0) or 0.0),
                  sw_Hz=float(acqu2s.get("SW_h", 0.0)))
        meta["f1_larmor_MHz"] = float(acqu2s.get("SFO1", 0.0) or 0.0)
        meta["f1_o1_Hz"] = float(acqu2s.get("O1", 0.0) or 0.0)
        meta["f1_bf1_MHz"] = float(acqu2s.get("BF1", 0.0) or 0.0)
        sf1, note = _raw_f1_sf_MHz(ref.expno / "pdata" / "1", acqus, acqu2s)
        if sf1 > 0:
            meta["f1_sf_MHz"] = sf1
        if note:
            warnings.append(note)
    meta["fnmode"] = FNMODE.get(int(acqu2s.get("FnMODE", 0) or 0), "?")
    axes = [f1, Axis(meta["nucleus"], "s", None, obs_MHz=meta["larmor_MHz"],
                     sw_Hz=meta["sw_Hz"])]
    return NMRData(ndim=2, domain="time", data=ser.astype(complex), axes=axes,
                   meta=meta, is_pseudo2d=pseudo, warnings=warnings)


def _raw_f1_sf_MHz(pdata: Path, acqus: dict, acqu2s: dict) -> tuple[float, str]:
    """The F1 reference frequency (MHz) for the F1 ppm axis of the RAW ser,
    from pdata/1/proc2s SF (0 when unreadable), and a note when it is not
    proc2s SF as written.

    TopSpin's MQMAS/STMAS shearing AU program xfshear (TopSpin 4.5.0,
    prog/au/bin/xfshear.c) moves the processed data in F1 by an extra "F1
    shift" f1shift (ppm): a t1 phase -pi f1shift SFO1(F1) / SWH(F1) per t1
    point (lines 635 and 694). When it rescales F1 (dra = acqu2s BF1 / acqus
    BF1 != 1, e.g. 17/12 for a spin-5/2 3QMAS) it writes the same shift into
    the reference, SF(F1) = dra BF1 + (dra SR + f1shift SFO1(F1)) 1e-6
    (lines 739-744), and in every case it records the run as procs TI =
    "shearing done" and f1shift as proc2s NOISF1 (lines 751-752; xfshear reads
    it back from there when run again, lines 501-508). A raw ser is not
    moved, so its F1 axis needs SF without the f1shift term. The term is
    removed only when TI says xfshear ran AND proc2s SF equals xfshear's
    formula with that NOISF1 (to 1e-3 ppm); otherwise NOISF1 is TopSpin's
    noise-region limit and proc2s SF is used as written. Until 0.17 it was
    always used as written: on examples/pCABS2-4/3620 (NOISF1 -10 ppm) the
    raw F1 axis, and every peak after LARMOR's own shear, sat 10 ppm high
    (paper/measurements/ssnake_compare, defect 6)."""
    try:
        proc2s = ng.fileio.bruker.read_jcamp(str(pdata / "proc2s"))
        sf1 = float(proc2s.get("SF", 0.0) or 0.0)
    except Exception:                      # noqa: BLE001 -- unreadable: unreferenced
        return 0.0, ""
    try:
        procs = ng.fileio.bruker.read_jcamp(str(pdata / "procs"))
        ti = str(procs.get("TI", "")).strip().strip("<>").strip()
        sf2 = float(procs.get("SF", 0.0) or 0.0)
        shift = float(proc2s.get("NOISF1", 0.0) or 0.0)
        sfo1_1 = float(acqu2s.get("SFO1", 0.0) or 0.0)
        bf1_1 = float(acqu2s.get("BF1", 0.0) or 0.0)
        bf1_2 = float(acqus.get("BF1", 0.0) or 0.0)
    except Exception:                      # noqa: BLE001 -- no procs: as written
        return sf1, ""
    if ti != "shearing done" or not (sf1 > 0 and sf2 > 0 and sfo1_1 > 0
                                      and bf1_1 > 0 and bf1_2 > 0 and shift):
        return sf1, ""
    dra = bf1_1 / bf1_2
    written_ppm = (sf1 - dra * sf2) * 1e6 / sfo1_1   # f1shift inside proc2s SF
    if abs(dra - 1.0) < 1e-9 or abs(written_ppm - shift) > 1e-3:
        return sf1, ""
    return (sf1 - shift * sfo1_1 * 1e-6,
            f"F1 axis of the raw ser: xfshear's F1 shift (proc2s NOISF1 "
            f"{shift:g} ppm) removed from proc2s SF; TopSpin's sheared 2rr "
            f"carries it, the ser does not")


# --------------------------------------------------------------------------
def _read_title(pdata: Path) -> str:
    tp = pdata / "title"
    return tp.read_text(encoding="utf-8", errors="replace") if tp.exists() else ""


#: default MAS rate when none can be found anywhere (flagged uncertain so the
#: user is warned in the app). 35714 Hz is a common 27Al fast-MAS rate here.
#: Owned by larmor.masrate; re-exported so ``bruker.MAS_FALLBACK_HZ`` holds.
MAS_FALLBACK_HZ = masrate.MAS_FALLBACK_HZ

#: pulse-program fragments that imply a STATIC (non-spinning) experiment.
#: Conservative on purpose: qcpmg alone is NOT here (MAS-QCPMG is a real
#: technique), nor are echo sequences (used under MAS all the time).
_STATIC_PULPROGS = ("wcpmg", "wurst", "static")

#: operator words in the title that declare a static experiment
_STATIC_TITLE_RE = re.compile(r"\bstati(?:c|que)\b", re.IGNORECASE)


def _resolve_mas(acqus: dict, title: str,
                 booking_Hz: float | None = None) -> tuple[float, bool]:
    """Resolve the MAS rate from all available sources. Returns
    (rate_Hz, uncertain) where uncertain flags a guess or a disagreement so
    the app can warn (red indicator). rate_Hz == 0.0 means STATIC.

    A recorded ``MASR = 0`` used to fall through to the 35 714 Hz fallback,
    so a static wideline dataset (e.g. 81Br WCPMG on glass) was silently
    simulated as fast MAS -- a static second-order CT pattern is ~2x the MAS
    width for the same Cq, so every downstream number was wrong, not merely
    unconfirmed. Static is now a first-class outcome:

    - MASR present and 0 -> static; certain when the title or the pulse
      program corroborates, else flagged for the user to confirm.
    - no MASR, title says static/statique -> static, certain (operator-typed,
      trusted exactly like an operator-typed "MAS 20 kHz").
    - no MASR, pulse program looks static (wcpmg/wurst/static) -> static,
      flagged (technique hints, does not prove).
    - a positive rate always wins over static hints, but MASR = 0 against a
      title rate is a real disagreement and is flagged -- and so is a
      positive MASR under a static pulse program (wcpmg/wurst): on a
      static probe the rotor controller is not connected and MASR is
      whatever the previous MAS session left behind (measured: the MagLab
      81Br WCPMG set records MASR=14000 for five static acquisitions).

    Three positive sources (``larmor.masrate.resolve``): acqus MASR, the
    title rate and the NMRFAM booking sidecar ``experiment_addenda.xml``
    (``booking_Hz``, read by ``_meta_1d``). Any two agreeing within 2 %
    settle the rate and the third is outvoted; a lone source is trusted;
    all disagreeing keeps the highest, flagged. The sidecar's
    ``magic_angle_spinning=false`` is NOT static evidence (the booking form
    was left blank on spinning MQMAS and 19F echoes too); only a positive
    booked rate counts. A title rate outside 1-150 kHz ("35741 kHz",
    "35.714 Hz") is re-read in the other unit and flagged unless another
    source agrees with it; "0 kHz" is an operator static declaration.
    """
    res, _ = _resolve_mas_full(acqus, title, booking_Hz)
    return res.rate_Hz, res.uncertain


def _resolve_mas_full(acqus: dict, title: str, booking_Hz: float | None = None
                      ) -> tuple[masrate.MasResolution, masrate.MasEvidence]:
    """The resolution with its evidence (what ``_meta_1d`` records)."""
    masr = acqus.get("MASR")
    masr_zero = masr is not None and float(masr) == 0.0
    tr = masrate.parse_title_rate(title or "")
    ev = masrate.MasEvidence(
        acqus_Hz=float(masr) if masr is not None and float(masr) > 0 else None,
        title_Hz=tr.hz, booking_Hz=booking_Hz, title_note=tr.note,
        title_repaired=tr.repaired, title_raw=tr.raw)

    pulprog = str(acqus.get("PULPROG", "")).strip().strip('<>').lower()
    static_title = bool(_STATIC_TITLE_RE.search(title or "")) or tr.static_zero
    static_pp = any(s in pulprog for s in _STATIC_PULPROGS)
    res = masrate.resolve(ev, masr_zero=masr_zero, static_title=static_title,
                          static_pp=static_pp)
    return res, ev


def _meta_1d(acqus: dict, title: str, expno: Path) -> dict:
    # masr_Hz stays the raw acqus reading (so conflict detection and the
    # backward-compat API are unchanged); spin_rate_Hz is the resolved rate the
    # recipe should use (majority of the sources, highest when all disagree,
    # or a flagged fallback). The NMRFAM booking sidecar is read here (parse
    # only, so snapshot/verify_untouched stay green); its `false` spinning
    # flag is informational -- 214 such files sit under spinning titles, e.g.
    # 2025-12/neg8A2O-0F/35 (MQMAS, 'MASR 35.714 kHz').
    booking_hz, booking_flag = masrate.read_booking_rate(Path(expno))
    res, ev = _resolve_mas_full(acqus, title, booking_hz)
    ev.booking_flag = booking_flag
    d = _num_list(acqus.get("D"))
    td = int(acqus.get("TD", 0) or 0)
    sw = float(acqus.get("SW_h", 0.0) or 0.0)
    return {
        "nucleus": str(acqus.get("NUC1", "")).strip(),
        "larmor_MHz": float(acqus.get("SFO1", 0.0)),
        "sw_Hz": float(acqus.get("SW_h", 0.0)),
        "td": int(acqus.get("TD", 0)),
        "pulse_program": str(acqus.get("PULPROG", "")).strip(),
        "masr_Hz": (float(acqus["MASR"]) if acqus.get("MASR") is not None
                    else None),
        "spin_rate_Hz": res.rate_Hz,
        "mas_uncertain": res.uncertain,
        # the three parsed sources, the verdict and the rotor in the probe
        # (larmor.masrate: the Experiment dialog, the conflict lines and the
        # per-session confirmation store all read these)
        "mas_sources": ev.as_dict(),
        "mas_source": res.source,
        "mas_note": res.note,
        "rotor": masrate.rotor_id(title, Path(expno).parent.name),
        "o1_Hz": float(acqus.get("O1", 0.0)),
        "bf1_MHz": float(acqus.get("BF1", 0.0)),
        "title": title,
        "grpdly": acqus.get("GRPDLY"),
        # the delay remove_digital_filter takes out (0 = no digital filter)
        "group_delay": group_delay(acqus),
        "expno": str(expno),
        # the pulse-program constant arrays: CNST[7]/CNST[8] carry the QCPMG
        # spikelet spacing / echo period exactly, so the echo period is READ,
        # never guessed from an autocorrelation (see larmor.qcpmg)
        "cnst": _num_list(acqus.get("CNST")),
        "d": d,
        "l": _num_list(acqus.get("L")),
        # acquisition facts for the quantitativity chips (larmor.quantitativity):
        # scans, the pulse / power arrays, the recycle delay D1, the acquisition
        # time TD/(2*SW_h) and the probe name (the 90-degree pulse memory key)
        "ns": int(acqus.get("NS", 0) or 0),
        "p_us": _num_list(acqus.get("P")),
        "plw_w": _num_list(acqus.get("PLW")),
        "d1_s": (d[1] if len(d) > 1 else None),
        "aq_s": (td / (2.0 * sw) if td and sw > 0 else None),
        "probhd": str(acqus.get("PROBHD", "")).strip().strip("<>").strip(),
        # processing reference (procs/SF) -- needed for a correctly referenced
        # ppm axis; O1/BF1 alone is off by (SFO1-SF)*1e6/SF, tens of ppm on a
        # referenced dataset. Filled by _read_procs_ref() where procs exists.
        **_read_procs_ref(expno),
    }


def _num_list(v) -> list[float]:
    """A Bruker parameter array (CNST/D/L) as a plain float list; [] if absent."""
    if v is None:
        return []
    if isinstance(v, (list, tuple, np.ndarray)):
        out = []
        for x in v:
            try:
                out.append(float(x))
            except (TypeError, ValueError):
                out.append(0.0)
        return out
    try:
        return [float(v)]
    except (TypeError, ValueError):
        return []


def _procs_mode(procs: dict) -> dict:
    """{'ph_mod', 'mc2'} from a procs dict (0 when absent)."""
    out = {}
    for key, name in (("PH_mod", "ph_mod"), ("MC2", "mc2")):
        try:
            out[name] = int(procs.get(key, 0) or 0)
        except (TypeError, ValueError):
            out[name] = 0
    return out


def _read_procs_ref(expno: Path) -> dict:
    """{'sf_MHz', 'sr_hz'} from pdata/1/procs -- the *referenced* spectrometer
    frequency. Returns {} when procs is missing (a freshly acquired dataset),
    so callers fall back to O1/BF1 and can say the axis is unreferenced."""
    p = Path(expno) / "pdata" / "1" / "procs"
    if not p.exists():
        return {}
    try:
        procs = ng.fileio.bruker.read_jcamp(str(p))
    except Exception:
        return {}
    sf = procs.get("SF")
    if sf is None:
        return {}
    try:
        sf = float(sf)
    except (TypeError, ValueError):
        return {}
    if sf <= 0:                # an unprocessed procs writes SF=0: unreferenced
        return {}
    # derive SR from SF/BF1 rather than trusting the SR key: some processing
    # writes a referenced SF but leaves SR at 0, and the frequency-domain
    # reader already defines sr_hz as (SF - BF1) * 1e6 -- keep the two paths
    # consistent. Fall back to the key only when acqus/BF1 is unreadable.
    sr = float(procs.get("SR", 0.0) or 0.0)
    try:
        acqus = ng.fileio.bruker.read_jcamp(str(Path(expno) / "acqus"))
        bf1 = float(acqus.get("BF1", 0.0))
        if bf1 > 0:
            sr = (sf - bf1) * 1e6
    except Exception:
        pass
    return {"sf_MHz": sf, "sr_hz": sr, **_procs_mode(procs)}


def read_acqus_meta(expno: str | Path) -> dict:
    """The ``_meta_1d`` dict of an EXPNO from acqus + pdata/1/title alone --
    no fid/ser is read (``read_expno`` reads the data). {} when the folder
    has no readable acqus; never raises."""
    p = Path(expno)
    try:
        acqus = ng.fileio.bruker.read_jcamp(str(p / "acqus"))
        title = _read_title(p / "pdata" / "1")
        return _meta_1d(acqus, title, p)
    except Exception:
        return {}


def _conflicts(meta: dict, title: str) -> list[str]:
    """The 'MAS rate:' line(s) of `larmor info`, Explorer > dataset info and
    the load message, worded from the three parsed sources in
    ``meta['mas_sources']`` (no title re-parse). The two-source sentence is
    byte-identical to the pre-sidecar one (tutorial 04 pins its prefix)."""
    src = meta.get("mas_sources") or {}
    a, t, b = src.get("acqus_Hz"), src.get("title_Hz"), src.get("booking_Hz")
    said = {"acqus": (a, "acqus says {v:.0f} Hz"),
            "title": (t, "the title says {v:.0f} Hz"),
            "booking": (b, "the booking sidecar says {v:.0f} Hz")}
    present = [n for n in ("acqus", "title", "booking") if said[n][0]]
    agrees = {"acqus": "acqus agrees", "title": "the title agrees",
              "booking": "the booking sidecar agrees"}
    out = []
    source = str(meta.get("mas_source") or "")
    if len(present) >= 2 and source not in ("all", "acqus", "title", "booking",
                                            "static", "fallback"):
        say = {n: said[n][1].format(v=said[n][0]) for n in present}
        if source == "highest":
            if len(present) == 3:
                out.append(f"MAS rate: {say['acqus']}, {say['title']} and "
                           f"{say['booking']} -- confirm before fitting")
            else:
                out.append(f"MAS rate: {say[present[0]]} but {say[present[1]]}"
                           " -- confirm before fitting")
        elif "+" in source and len(present) == 3:
            pair = source.split("+")
            (odd,) = [n for n in present if n not in pair]
            rate = float(meta.get("spin_rate_Hz") or 0.0)
            out.append(f"MAS rate: {say[odd]} but {say[pair[0]]} and "
                       f"{agrees[pair[1]]} -- {odd} outvoted, using "
                       f"{rate:.0f} Hz")
    note = str(src.get("title_note") or "")
    if note:
        out.append(f"MAS rate: {note}")
    return out


# --------------------------------------------------------------------------
# Backward-compatible EXPNO API (used by satrec, tests, older callers)

@dataclass
class BrukerExperiment:
    path: str
    nucleus: str
    sfo1_MHz: float
    pulse_program: str
    td: int
    sw_Hz: float
    masr_Hz: float | None
    title: str
    fid: np.ndarray | None
    processed: np.ndarray | None
    processed_ppm: np.ndarray | None
    conflicts: list = field(default_factory=list)
    #: the three parsed MAS sources (larmor.masrate.MasEvidence.as_dict)
    mas_sources: dict = field(default_factory=dict)

    @property
    def summary(self) -> str:
        lines = [
            f"EXPNO: {self.path}",
            f"nucleus: {self.nucleus}   SFO1: {self.sfo1_MHz:.4f} MHz",
            f"pulse program: {self.pulse_program}   TD: {self.td}   "
            f"SW: {self.sw_Hz:.0f} Hz",
            f"MASR (acqus): {self.masr_Hz} Hz",
        ]
        booking = (self.mas_sources or {}).get("booking_Hz")
        if booking is not None:        # only NMRFAM EXPNOs carry a sidecar
            lines.append(f"MAS (booking sidecar): {booking:.0f} Hz")
        lines.append(
            f"title: {self.title.splitlines()[0] if self.title else '(none)'}")
        for c in self.conflicts:
            lines.append(f"CONFLICT: {c}")
        return "\n".join(lines)


def read_expno(path: str | Path, procno: int = 1,
               verify: bool = True) -> BrukerExperiment:
    """Read one EXPNO folder (kept for satrec and existing callers)."""
    path = Path(path)
    before = snapshot(path) if verify else None
    dic, fid = ng.bruker.read(str(path))
    acqus = dic["acqus"]

    processed = processed_ppm = None
    pdata_dir = path / "pdata" / str(procno)
    if (pdata_dir / "procs").exists() and (pdata_dir / "1r").exists():
        dic_p, processed = ng.bruker.read_pdata(str(pdata_dir))
        processed_ppm = _ppm_axis(dic_p["procs"], processed.size)

    title = _read_title(pdata_dir)
    meta = _meta_1d(acqus, title, path)
    exp = BrukerExperiment(
        path=str(path), nucleus=meta["nucleus"], sfo1_MHz=meta["larmor_MHz"],
        pulse_program=meta["pulse_program"], td=meta["td"],
        sw_Hz=meta["sw_Hz"], masr_Hz=meta["masr_Hz"], title=title, fid=fid,
        processed=processed, processed_ppm=processed_ppm,
        conflicts=_conflicts(meta, title), mas_sources=meta["mas_sources"])
    if verify:
        verify_untouched(path, before)
    return exp
