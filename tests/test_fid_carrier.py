"""A spectrum transformed from a raw fid sits on TopSpin's referenced axis.

The independent reference is TopSpin's own processed spectrum of the same
EXPNO (pdata/1/1r + 1i of the shipped 27Al example, 3616): the centre of
LARMOR's magnitude spectrum of the fid must be within 2 ppm of the centre of
TopSpin's magnitude spectrum. Until 0.17 the Open FID dialog, the raw-fid preview, the
processing panel's raw mode and the relaxation slices put the carrier at
0 ppm, 41.3 ppm away from TopSpin's axis on this dataset
(paper/measurements/audit20, findings 05#1, 16#1, 17#2).
"""
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

EXPNO = Path(__file__).resolve().parents[1] / "examples" / "pCABS2-4" / "3616"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _topspin_magnitude():
    """TopSpin's magnitude spectrum |1r + i 1i| on its own axis."""
    from larmor.io import bruker
    d = bruker.read(EXPNO / "pdata" / "1" / "1r")
    x = np.asarray(d.axes[0].values, float)
    re = np.asarray(d.data, float).real
    im = bruker.read(EXPNO / "pdata" / "1" / "1i").data
    y = np.hypot(re, np.asarray(im, float).real)
    o = np.argsort(x)
    return x[o], y[o], float(np.median(np.abs(np.diff(x))))


def _centre(ppm, amp):
    """First moment of |amp| over -50 .. 150 ppm (the 27Al line and its
    wings); the phase and the window change the shape, not this centre by
    more than about a ppm (0.8 ppm measured, audit20/fix/h4_axis_diag.py),
    while the carrier at 0 ppm moved it by 41 ppm."""
    ppm, a = np.asarray(ppm, float), np.abs(np.asarray(amp))
    s = (ppm > -50.0) & (ppm < 150.0)
    return float(np.sum(ppm[s] * a[s]) / np.sum(a[s]))


def _offset_to_topspin(ppm, amp):
    xr, yr, _ = _topspin_magnitude()
    return _centre(ppm, amp) - _centre(xr, yr)


def test_open_fid_dialog_puts_the_line_where_topspin_does(qapp):
    from larmor.desktop.fid_dialog import FidDialog
    dlg = FidDialog(None, str(EXPNO / "fid"))
    got = []
    dlg.accepted_1d.connect(lambda ppm, amp, meta: got.append((ppm, amp, meta)))
    dlg.lb.setValue(50)
    dlg._accept()
    ppm, amp, meta = got[-1]
    # magnitude: the comparison is about the axis, not about the phase
    assert abs(_offset_to_topspin(ppm, amp)) < 2.0
    ft = [o for o in meta["processing"] if o["op"] == "ft"][0]
    assert abs(ft["offset_ppm"]) > 10.0          # the carrier is not at 0 ppm here


def test_raw_fid_preview_and_panel_raw_mode_use_the_carrier(qapp, monkeypatch):
    from larmor.desktop.app import MainWindow
    w = MainWindow()
    try:
        w.load_source(str(EXPNO / "fid"), keep_fit=False)
        qapp.processEvents()
        assert abs(_offset_to_topspin(w.exp_ppm, w.exp_amp)) < 2.0
        # the panel's raw mode on the referenced 1r starts from the carrier
        w.load_source(str(EXPNO / "pdata" / "1" / "1r"), keep_fit=False)
        qapp.processEvents()
        pp = w.proc_panel
        pp.off.setValue(0.0)
        pp.rb_raw.setChecked(True)
        assert abs(pp.off.value()) > 10.0
        pp._live_timer.stop()
        pp.btnApply.click()
        qapp.processEvents()
        assert "processing failed" not in w.statusBar().currentMessage()
        assert abs(_offset_to_topspin(w.exp_ppm, w.exp_amp)) < 2.0
    finally:
        w.close()
