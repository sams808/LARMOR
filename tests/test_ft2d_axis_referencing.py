"""A raw 2D Bruker ser transformed by fourier.ft2d_from_nmrdata carries the
ppm axes TopSpin writes for that dataset, to within one point.

Reference outside LARMOR: TopSpin's processed-axis parameters of the shipped
3620 27Al MQMAS dataset (procs / proc2s OFFSET, SW_p, SF, SI) and acqu2s SFO1
for the F1 scale. The axis centres are compared (the 2rr was sheared in
TopSpin, which leaves the axis parameters alone). Before 0.17 the F2 centre
was off by 41.46 ppm (no carrier offset) and the F1 step by 17/12 (F2's SFO1
used for F1); found by comparison with ssNake 1.7-dev.
"""
from pathlib import Path

import numpy as np
import pytest

from larmor import fourier
from larmor.io import bruker

D = next(p / "examples" / "pCABS2-4" / "3620" for p in Path(__file__).resolve().parents
         if (p / "examples" / "pCABS2-4").is_dir())


def _par(path, key):
    for line in open(path, encoding="latin-1"):
        if line.startswith(f"##${key}="):
            return float(line.split("=", 1)[1])
    raise KeyError(key)


@pytest.mark.skipif(not (D / "ser").exists(), reason="shipped 3620 dataset absent")
def test_raw_2d_axes_match_topspin():
    raw = bruker.read(str(D / "ser"))
    d2 = fourier.ft2d_from_nmrdata(raw, fourier.FT2DParams(mode="States", f2_zf=2, f1_zf=5))
    f2 = np.sort(np.asarray(d2.f2_ppm))
    f1 = np.sort(np.asarray(d2.f1_ppm))
    p2, p1 = D / "pdata" / "1" / "procs", D / "pdata" / "1" / "proc2s"
    si2, sf2, sw2, off2 = (_par(p2, k) for k in ("SI", "SF", "SW_p", "OFFSET"))
    step2 = sw2 / sf2 / si2
    ts_f2 = off2 - np.arange(int(si2)) * step2                 # TopSpin: ppm[i] = OFFSET - i*SW_p/SF/SI
    assert f2.size == int(si2)
    assert abs(np.mean(f2) - np.mean(ts_f2)) < 1.0 * step2
    si1, sf1, sw1p, off1 = (_par(p1, k) for k in ("SI", "SF", "SW_p", "OFFSET"))
    step1 = sw1p / sf1 / si1
    ts_f1 = off1 - np.arange(int(si1)) * step1
    assert abs(np.mean(f1) - np.mean(ts_f1)) < 1.0 * step1
    sfo1_f1 = _par(D / "acqu2s", "SFO1")
    sw1 = _par(D / "acqu2s", "SW_h")
    assert np.mean(np.diff(f1)) == pytest.approx(sw1 / sfo1_f1 / f1.size, rel=1e-3)
