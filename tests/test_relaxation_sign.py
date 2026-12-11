"""Relaxation series: which slice sets the sign, which kind 'auto' means, and
the unit of a vclist result (findings 07#8, 17#5, 17#13, 18#0, 18#3, 18#4,
18#7, 18#15 of paper/measurements/audit20).

The slices are analytic: one Gaussian line whose amplitude follows the
textbook recovery or decay at the given delays. The reader and the slice
processing are replaced by these arrays, so only the analysis is tested.
"""
from pathlib import Path

import numpy as np
import pytest

from larmor import satrec, series

X = np.linspace(-50.0, 50.0, 1001)
LINE = np.exp(-4 * np.log(2) * (X / 6.0) ** 2)


def _slices(amps, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    return np.array([a * LINE + rng.normal(0, noise, X.size) for a in amps])


def _patch(monkeypatch, delays, slices, source="vdlist"):
    monkeypatch.setattr(series, "read_delays", lambda e: (np.asarray(delays, float), source))
    monkeypatch.setattr(series, "process_slices", lambda e, **k: (X, slices))
    monkeypatch.setattr(satrec, "process_slices", lambda e, **k: (X, slices))
    monkeypatch.setattr(satrec, "read_vdlist", lambda e: np.asarray(delays, float))


@pytest.mark.parametrize("phase", [1.0, -1.0])
def test_inversion_recovery_short_of_full_recovery_keeps_its_orientation(
        monkeypatch, tmp_path, phase):
    """Last delay 2 T1: |1 - 2 exp(-2)| = 0.73 is smaller than the inverted
    first slice, which used to set the sign. A pi phase error (phase = -1)
    flips every slice and must not matter."""
    t1 = 0.5
    t = np.array([0.002, 0.01, 0.03, 0.06, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    _patch(monkeypatch, t, phase * _slices(1 - 2 * np.exp(-t / t1)))
    r = series.analyze(tmp_path, kind="invrec", window_ppm=(20.0, -20.0))
    assert r.y[np.argmax(t)] > 0
    assert r.tau == pytest.approx(t1, rel=0.02)


def test_descending_vdlist_and_imperfect_saturation(monkeypatch, tmp_path):
    """A vdlist written from long to short delays, saturation leaving 15 %
    of the magnetisation: I = 1 - 0.85 exp(-t/T1). The guess used to index
    past the end of the list, the model was forced through zero, and the
    sign came from the last (shortest) delay."""
    t1 = 2.0
    t = np.array([16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.03, 0.01])
    _patch(monkeypatch, t, -_slices(1 - 0.85 * np.exp(-t / t1)))
    r = satrec.analyze(tmp_path, window_ppm=(20.0, -20.0))
    assert r.integrals[0] > 0
    assert r.t1_s == pytest.approx(t1, rel=0.02)


def test_vclist_result_is_in_loops(monkeypatch, tmp_path):
    """A vclist holds loop counts: the fitted constant is in loops, not s."""
    n = np.array([1, 2, 4, 8, 16, 32, 64, 128], float)
    _patch(monkeypatch, n, _slices(np.exp(-n / 20.0)), source="vclist")
    r = series.analyze(tmp_path, kind="cpmg", window_ppm=(20.0, -20.0))
    assert r.tau == pytest.approx(20.0, rel=0.02)
    assert r.summary.endswith("loops")
    assert not r.summary.endswith(" s")


# ---------------------------------------------------------------- dialog
@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _dialog(qapp, monkeypatch, tmp_path, delays, slices, kind, pulprog="zg"):
    from larmor.desktop.satrec_dialog import SatrecDialog

    (tmp_path / "ser").write_bytes(b"")
    (tmp_path / "acqus").write_text(
        f"##TITLE= test\n##$PULPROG= <{pulprog}>\n##END=\n", encoding="utf-8")
    _patch(monkeypatch, delays, slices)
    dlg = SatrecDialog(None, None)
    dlg.kind.setCurrentText(kind)
    dlg.expno = str(tmp_path)
    dlg._process()
    dlg._fit()
    return dlg


def test_dialog_decay_whose_last_slice_is_negative_noise(qapp, monkeypatch, tmp_path):
    """CPMG decay to zero: the last slice holds only noise, here negative.
    Its sign used to flip the whole series and fit an upside-down decay."""
    t2 = 0.01
    t = np.array([0.001, 0.002, 0.004, 0.008, 0.015, 0.03, 0.06, 0.12])
    amps = np.exp(-t / t2)
    amps[-1] = -0.01
    dlg = _dialog(qapp, monkeypatch, tmp_path, t, _slices(amps), "cpmg")
    try:
        assert dlg.results[0]["tau"] == pytest.approx(t2, rel=0.03)
    finally:
        dlg.close()


def test_dialog_auto_reads_the_kind_from_the_pulse_program(qapp, monkeypatch, tmp_path):
    """'auto' with an inversion-recovery pulse program (t1ir) fits inversion
    recovery; it used to fit saturation recovery whatever the program."""
    t = np.array([0.002, 0.01, 0.03, 0.06, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 2.0, 4.0])
    dlg = _dialog(qapp, monkeypatch, tmp_path, t,
                  _slices(1 - 2 * np.exp(-t / 0.5)), "auto", pulprog="t1ir")
    try:
        assert dlg.results[0]["kind"] == "invrec"
        assert dlg.results[0]["tau"] == pytest.approx(0.5, rel=0.03)
    finally:
        dlg.close()
