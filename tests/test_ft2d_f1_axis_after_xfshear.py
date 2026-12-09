"""The F1 ppm axis of a raw 2D transform whose pdata was written by TopSpin's
xfshear with an F1 shift (NOISF1 != 0). Found by comparison with TopSpin
(paper/measurements/ssnake_compare, defect 6); failed before 0.17.

Outside reference: TopSpin's own processed map of the shipped MQMAS,
examples/pCABS2-4/3620/pdata/1 (procs TI "shearing done", proc2s NOISF1 -10),
and the AU program that wrote it, C:/Bruker/TopSpin4.5.0/prog/au/bin/xfshear.c:
  - lines 633-635 and 694: the data are moved in F1 by f1shift x SFO1 x dra Hz
    (here -10 ppm x 184.624 MHz = -1846 Hz) together with the shear;
  - lines 739-744: SF(F1) = dra BF1 + (dra SR + f1shift SFO1 dra) 1e-6, i.e.
    the proc2s SF already contains that shift.
LARMOR (f915225) labelled its raw F1 axis with proc2s SF but its transform does
not move the data, so after LARMOR's own shear (twod.shear, -19/12 in Hz =
-19/17 in LARMOR's F1/F2 ppm units, about the F2 carrier, the pivot xfshear
uses: j = 0 at the middle F2 bin, line 694) every peak sat NOISF1 ppm too high
in F1: measured 4.3 F1 points = 9.4 ppm on 3620 (cmp_2d_noalign.py).

Phase-independent: both maps are hypercomplex magnitudes (TopSpin: the four
quadrants 2rr/2ri/2ir/2ii; LARMOR: ft2d with F2 p0 0 and 90 deg, which are the
F2-real and minus the F2-imaginary halves). The check is the F1 cross-
correlation shift of the sheared LARMOR magnitude, interpolated onto TopSpin's
axes as read, against TopSpin's magnitude: it must be below one F1 point.
"""
from pathlib import Path

import nmrglue as ng
import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from larmor import fourier, twod
from larmor.io import bruker
from larmor.qcpmg import carrier_ppm

D = next(p / "examples" / "pCABS2-4" / "3620" for p in Path(__file__).resolve().parents
         if (p / "examples" / "pCABS2-4").is_dir())


def _ts_axis(p):
    si = int(p["SI"])
    return float(p["OFFSET"]) - np.arange(si) * float(p["SW_p"]) / float(p["SF"]) / si


def _f1_shift_points(a, b, max_pts=12):
    """sub-point shift s (in points along axis 0) maximising sum a(i - s) b(i)"""
    a = a - a.mean()
    b = b - b.mean()
    cs = [float(np.sum(np.roll(a, s, axis=0) * b)) for s in range(-max_pts, max_pts + 1)]
    k = int(np.argmax(cs))
    if 0 < k < len(cs) - 1:
        m1, c0, p1 = cs[k - 1], cs[k], cs[k + 1]
        return k - max_pts + 0.5 * (m1 - p1) / (m1 - 2 * c0 + p1)
    return float(k - max_pts)


@pytest.mark.skipif(not (D / "ser").exists(), reason="shipped example missing")
def test_raw_f1_axis_matches_topspin_after_shear():
    dic_p, quads = ng.bruker.read_pdata(str(D / "pdata" / "1"), all_components=True,
                                        scale_data=True)
    procs, proc2s = dic_p["procs"], dic_p["proc2s"]
    assert procs["TI"] == "shearing done" and float(proc2s["NOISF1"]) == -10.0
    mag_ts = np.sqrt(sum(np.asarray(q, float) ** 2 for q in quads))
    ts2, ts1 = _ts_axis(procs), _ts_axis(proc2s)

    raw = bruker.read(str(D / "ser"))
    f1a, f2a = raw.axes
    meta = raw.meta
    off2, _ = carrier_ppm(meta)

    def run(p2):
        prm = fourier.FT2DParams(mode="States", f2_ops=[{"op": "em", "lb_hz": 200.0}],
                                 f1_ops=[{"op": "em", "lb_hz": 0.3}], f2_zf=2, f1_zf=5,
                                 f2_p0=p2)
        return fourier.ft2d_from_nmrdata(raw, prm), fourier.ft2d(
            raw.data, f2a.sw_Hz, f1a.sw_Hz, f2a.obs_MHz, f1a.obs_MHz, params=prm)[2]

    d0, z0 = run(0.0)
    _, z90 = run(90.0)
    mag = np.sqrt(np.abs(z0) ** 2 + np.abs(z90) ** 2)
    factor = -(19.0 / 12.0) * f2a.obs_MHz / f1a.obs_MHz       # -19/17
    sheared = twod.shear(twod.Data2D(d0.f2_ppm, d0.f1_ppm, mag), factor, ref_ppm=off2)
    it = RegularGridInterpolator((sheared.f1_ppm, sheared.f2_ppm), sheared.z,
                                 bounds_error=False, fill_value=0.0)
    P1, P2 = np.meshgrid(ts1, ts2, indexing="ij")
    mag_l = it(np.stack([P1.ravel(), P2.ravel()], axis=1)).reshape(P1.shape)

    s = _f1_shift_points(mag_l, mag_ts)
    step = abs(ts1[1] - ts1[0])
    assert abs(s) < 1.0, (f"LARMOR's sheared map sits {s:+.2f} F1 points ({s * step:+.2f} ppm) "
                          f"from TopSpin's 2rr on the axes as read (NOISF1 = "
                          f"{float(proc2s['NOISF1'])} ppm)")


@pytest.mark.skipif(not (D / "ser").exists(), reason="shipped example missing")
@pytest.mark.parametrize("ti", ["<shearing done>", "<>"])
def test_f1_shift_is_removed_only_after_xfshear(tmp_path, ti):
    """proc2s NOISF1 is also TopSpin's noise-region limit: without procs TI
    "shearing done" (xfshear.c line 751) proc2s SF is used as written; with
    it, SF minus xfshear's f1shift term (line 743, f1shift = NOISF1)."""
    import shutil
    exp = tmp_path / "3620"
    (exp / "pdata" / "1").mkdir(parents=True)
    for name in ("acqus", "acqu2s", "ser", "pulseprogram"):
        shutil.copy(D / name, exp / name)
    shutil.copy(D / "pdata" / "1" / "proc2s", exp / "pdata" / "1" / "proc2s")
    text = (D / "pdata" / "1" / "procs").read_text()
    assert "##$TI= <shearing done>" in text
    (exp / "pdata" / "1" / "procs").write_text(
        text.replace("##$TI= <shearing done>", f"##$TI= {ti}"))
    proc2s = ng.fileio.bruker.read_jcamp(str(D / "pdata" / "1" / "proc2s"))
    acqu2s = ng.fileio.bruker.read_jcamp(str(D / "acqu2s"))
    sf_written = float(proc2s["SF"])
    raw = bruker.read(str(exp / "ser"))
    if ti == "<>":
        assert raw.meta["f1_sf_MHz"] == sf_written
        assert not any("xfshear" in w for w in raw.warnings)
    else:
        want = sf_written - float(proc2s["NOISF1"]) * float(acqu2s["SFO1"]) * 1e-6
        assert abs(raw.meta["f1_sf_MHz"] - want) < 1e-9
        assert any("xfshear" in w for w in raw.warnings)
