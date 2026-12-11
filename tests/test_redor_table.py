"""REDOR from TopSpin's redor.txt: time axis, several peaks, parabola bias
(findings 18#5, 18#6, 18#13 of paper/measurements/audit20).

The dephasing is the exact isolated-pair form of Mueller et al. (J. Magn.
Reson. A 113, 81 (1995)): S/S0 = (sqrt2 pi / 4) J_1/4(sqrt2 lam)
J_-1/4(sqrt2 lam), lam = D N Tr, evaluated with scipy, outside the module.
The file layout is TopSpin's: a row counter per increment and a time column
equal to 2 x number / spinning speed (so in every real redor.txt on the
development machine, 168 files).
"""
import numpy as np
import pytest
from scipy.special import jv

from larmor import redor


def _mueller(lam):
    x = np.sqrt(2.0) * np.asarray(lam, float)
    return 1.0 - (np.sqrt(2.0) * np.pi / 4.0) * jv(0.25, x) * jv(-0.25, x)


def _block(index, ppm, d_hz, masr_hz, speed_written, n_rows):
    num = np.arange(1, n_rows + 1)
    ds = _mueller(d_hz * 2.0 * num / masr_hz)
    rows = "\n".join(f"{n:10d} {1e10:12.4e} {1e10 * (1 - v):12.4e} {0:13d} {0:13d}"
                     for n, v in zip(num, ds))
    times = "\n".join(f"{2.0 * n / speed_written:12.6g} {v:12.4g} {0:12d}"
                      for n, v in zip(num, ds))
    return (f"Peak {index} (xy {ppm:.3f} ppm)\n\n"
            "    number integral(S0) integral(S*) intensity(S0) intensity(S*)\n\n"
            f"{rows}\n\n    time(mS) DS/S0(integral) DS/S0(intensity)\n\n{times}\n\n")


def _expno(tmp_path, blocks, speed_written):
    p = tmp_path / "pdata" / "1"
    p.mkdir(parents=True)
    (p / "redor.txt").write_text(
        f"Dataset :\n/data/x/9/pdata/1\n\nSpinning speed : {speed_written:.6f}\n\n"
        + "".join(blocks), encoding="ascii")
    return tmp_path


def test_each_row_is_two_rotor_periods(tmp_path):
    """D = 250 Hz on 20 rows at 10 kHz: the pair fit must return 250 Hz and
    the 13C-15N distance of that coupling. One rotor period per row (before
    0.17) returned 500 Hz and a distance 21 % short."""
    e = _expno(tmp_path, [_block(1, 172.1, 250.0, 10000.0, 10000.0, 20)], 10000.0)
    r = redor.analyze_expno(e, pair=("13C", "15N"), regime="pair")
    assert r.d_hz == pytest.approx(250.0, rel=0.01)
    assert r.distance_A == pytest.approx(redor.distance_angstrom("13C", "15N", 250.0), rel=0.004)


def test_speed_written_in_khz(tmp_path):
    e = _expno(tmp_path, [_block(1, 172.1, 250.0, 10000.0, 10.0, 20)], 10.0)
    r = redor.analyze_expno(e, regime="pair")
    assert r.d_hz == pytest.approx(250.0, rel=0.01)
    assert any("kHz" in n for n in r.notes)


def test_two_peaks_are_two_curves(tmp_path):
    """Two blocks with D = 150 and 700 Hz: each peak gives its own coupling,
    and a file with several peaks is not read as one curve."""
    e = _expno(tmp_path, [_block(1, 10.0, 150.0, 20000.0, 20000.0, 24),
                          _block(2, 20.0, 700.0, 20000.0, 20000.0, 24)], 20000.0)
    with pytest.raises(ValueError, match="2 peaks"):
        redor.read_redor_txt(e / "pdata" / "1" / "redor.txt")
    for peak, d in ((1, 150.0), (2, 700.0)):
        r = redor.analyze_expno(e, regime="pair", peak=peak)
        assert r.d_hz == pytest.approx(d, rel=0.01)


def test_parabola_states_its_truncation_bias():
    """The short-time parabola fitted to an exact pair curve up to
    dS/S0 = 0.2 reads D a few per cent low; the result must say so, with the
    size computed from the pair curve."""
    d = 320.0
    t = np.linspace(2e-4, 4e-3, 40)
    ds = _mueller(d * t)
    r = redor.analyze(t, ds, regime="short")
    bias = r.d_hz / d - 1.0
    assert -0.05 < bias < -0.01
    note = next(n for n in r.notes if "parabola reads D" in n)
    # computed at the fitted D, not the true one: same size within 0.3 %
    stated = float(note.split("parabola reads D ")[1].split(" %")[0])
    assert stated == pytest.approx(abs(bias) * 100, abs=0.3)
    assert "low" in note
