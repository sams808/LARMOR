"""FID processing against TopSpin and against analytic lines (findings 16#0,
16#2, 16#4, 16#5, 16#10, 16#11 of paper/measurements/audit20).

The reference spectra are TopSpin's own 1r / 1i of the shipped 27Al example
(examples/pCABS2-4/3616), processed by TopSpin from the same fid with the
procs LARMOR replays; the lines are analytic Lorentzians.
"""
from pathlib import Path

import numpy as np
import pytest

from larmor import comparability as C
from larmor import processing as proc
from larmor.io import bruker

EXPNO = Path(__file__).resolve().parents[1] / "examples" / "pCABS2-4" / "3616"


# ------------------------------------------------------------- TopSpin replay
def test_phase_index_is_topspin_i_over_si():
    """TopSpin phases point i (0 = first stored, highest frequency) by
    PHC0 + PHC1 i/SI; that point is LARMOR's j = SI - i. Exact for every j
    but the shared edge bin j = 0."""
    n, p0, p1 = 512, 19.05, 26340.88
    y = np.exp(1j * np.linspace(0.0, 3.0, n))
    s = proc.from_processed(np.linspace(-10.0, 10.0, n), y.copy(), 100.0)
    got = proc.op_phase(s, p0, p1, pivot_frac=1.0).y
    j = np.arange(1, n)
    want = y[1:] * np.exp(-1j * np.deg2rad(p0 + p1 * (n - j) / n))
    assert np.allclose(got[1:], want, atol=1e-9)


def test_rebuilt_spectrum_is_topspins():
    """The TopSpin replay chain (TDeff on raw points, PHC0/PHC1 as TopSpin
    applies them) rebuilds TopSpin's 1r from the fid to 0.05 % of the peak
    in the line window (0.40 % before 0.17)."""
    params = C.read_params(EXPNO)
    s = proc.apply(proc.from_bruker_fid(str(EXPNO)), C.ops_for(params, phase="own"))
    x = np.asarray(s.x_ppm, float)
    y = np.asarray(s.y, complex).real
    o = np.argsort(x)
    d = bruker.read(EXPNO / "pdata" / "1" / "1r")
    xt = np.asarray(d.axes[0].values, float)
    ot = np.argsort(xt)
    yt = np.interp(x[o], xt[ot], np.asarray(d.data, float).real[ot])
    sel = np.abs(yt) > 0.1 * np.abs(yt).max()
    a = y[o][sel]
    k = float(np.dot(a, yt[sel]) / np.dot(a, a))
    rms = np.sqrt(np.mean((k * a - yt[sel]) ** 2)) / np.abs(yt).max()
    assert rms < 5e-4


# ------------------------------------------------------------- FCOR
def test_first_point_after_filter_removal_is_already_half_weight():
    """After the digital filter is removed the first point of 3616 is about
    half the value the decay extrapolates to, so the fid needs no further
    halving: the default first-point factor is 1 (0.5 before 0.17)."""
    s = proc.from_bruker_fid(str(EXPNO))
    f = np.abs(np.asarray(s.y, complex)[:8])
    t = np.arange(1, 6)
    extrap = np.polyval(np.polyfit(t, f[1:6], 2), 0.0)
    assert 0.3 < f[0] / extrap < 0.6


def test_fid_dialog_opens_the_example_with_fcor_1(qapp):
    from larmor.desktop.fid_dialog import FidDialog
    dlg = FidDialog(None, None)
    try:
        dlg._load(str(EXPNO / "fid"))
        assert dlg.fcor.value() == 1.0
        assert not any(o["op"] == "fcor" for o in dlg._ops())
        # a fid without a digital filter keeps the t = 0 halving
        assert proc.default_fcor({"group_delay": 0.0}) == 0.5
    finally:
        dlg.close()


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


# ------------------------------------------------------------- digital filter
def test_converted_fid_without_group_delay_opens():
    """DSPFVS 0 / GRPDLY -1 (a fid converted by TopSpin): no group delay,
    the data come back unchanged (KeyError 0 before 0.17)."""
    data = np.exp(-np.arange(64) / 10.0) + 0j
    dic = {"acqus": {"GRPDLY": -1, "DSPFVS": 0, "DECIM": 1}}
    assert np.array_equal(bruker.remove_digital_filter(dic, data), data)


def test_fractional_group_delay_does_not_wrap_onto_the_last_point():
    """A decay sampled g = 67.984375 points late (zeros before it): after the
    removal the fid is the decay from t = 0, and nothing of its start wraps
    onto the end (5 % of the maximum before 0.17)."""
    g, n, t2 = 67.984375, 1024, 60.0
    k = np.arange(n)
    raw = np.where(k >= g, np.exp(-(k - g) / t2) * np.exp(2j * np.pi * 0.05 * (k - g)), 0.0)
    dic = {"acqus": {"GRPDLY": g, "DSPFVS": 20, "DECIM": 200}}
    out = bruker.remove_digital_filter(dic, raw.astype(complex))
    m = np.abs(out).max()
    assert np.abs(out[-1]) < 0.005 * m
    assert np.abs(out[-3:]).max() < 0.005 * m


# ------------------------------------------------------------- autophase
def _lorentzian_spectrum(n=4096, sw=100000.0, lines=((0.0, 1.0, 5000.0),)):
    """Complex spectrum of a sum of decays exp(2 pi i f t - pi fwhm t), the
    first point halved (the t = 0 sample of an analytic fid)."""
    t = np.arange(n) / sw
    fid = sum(a * np.exp(2j * np.pi * f * t - np.pi * w * t) for f, a, w in lines)
    fid[0] *= 0.5
    y = np.fft.fftshift(np.fft.fft(fid))
    x = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / sw)) / 100.0
    return proc.from_processed(x, y, 100.0)


def test_autophase_leaves_an_in_phase_line_in_phase():
    """An exactly phased Lorentzian: the default autophase returns p0 = 0 and
    no first order, and the area does not move (p1 378 degrees, area x1.44
    before 0.17)."""
    s = _lorentzian_spectrum()
    p0, p1 = proc.autophase_angles(s)
    assert p1 == 0.0
    assert abs(p0) < 0.5
    a0 = s.y.real.sum()
    a1 = proc.op_phase(_lorentzian_spectrum(), p0, p1, pivot_frac=0.5).y.real.sum()
    assert a1 == pytest.approx(a0, rel=5e-3)


def test_autophase_undoes_a_zero_order_rotation():
    s = _lorentzian_spectrum()
    s.y = s.y * np.exp(-1j * np.deg2rad(40.0))
    p0, p1 = proc.autophase_angles(s)
    assert p0 == pytest.approx(-40.0, abs=0.5) and p1 == 0.0


def test_peaks_autophase_finds_zero_and_first_order_from_two_lines():
    """Two Lorentzians rotated by p0 = 37, p1 = -20 degrees (LARMOR's
    centre-pivot form): after the 'peaks' step each line is back in phase
    within 1.5 degrees of the analytic spectrum at its maximum (the other
    line's dispersion tail sets that limit). One line: p1 = 0."""
    lines = ((-20000.0, 1.0, 2000.0), (15000.0, 0.6, 3000.0))
    s = _lorentzian_spectrum(lines=lines)
    true = s.y.copy()
    n = s.y.size
    s.y = s.y * np.exp(-1j * np.deg2rad(37.0 + (-20.0) * (0.5 - np.arange(n) / n)))
    p0, p1 = proc.autophase_angles(s, method="peaks")
    out = proc.op_phase(s, p0, p1, pivot_frac=0.5).y
    for f in (-20000.0, 15000.0):
        j = int(np.argmin(np.abs(s.x_ppm * 100.0 - f)))
        assert abs(np.degrees(np.angle(out[j] / true[j]))) < 1.5
    one = _lorentzian_spectrum()
    assert proc.autophase_angles(one, method="peaks")[1] == 0.0
