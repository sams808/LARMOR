"""Correlated noise in the desktop: the fit-health text, the fit report and
status line, Fit ▸ Errors ▸ Correlated noise…, the Monte-Carlo noise choice
and the χ² profile's rescan.

The expected step on the shipped ²⁷Al example comes from its own procs,
read here with nmrglue (TDeff 800 → 400 complex points, SI 2048:
k = round(2048 / 400) = 5); the effective number of points from N / f².
Worker threads are not used: slots are called directly, as in
test_fit_health_ui.py.
"""
import json
import os
import types
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("LARMOR_NO_SESSION", "1")

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QComboBox, QPushButton, QSpinBox,
)

from larmor import fithealth  # noqa: E402
from larmor.recipe import Param, Recipe, SiteModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "examples" / "pCABS2-4_27Al.recipe.json"
EXPNO = ROOT / "examples" / "pCABS2-4" / "3616"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(qapp, monkeypatch):
    monkeypatch.setenv("LARMOR_NO_SESSION", "1")
    from larmor.desktop.app import MainWindow

    w = MainWindow()
    w.show()
    qapp.processEvents()
    yield w
    w._window_bar.close_all()
    w.close()


def _rec(noise=None):
    r = Recipe(nucleus="11B", larmor_frequency_MHz=160.0, sites=[SiteModel(
        model="gauss_lor", label="A", params={
            "isotropic_chemical_shift_ppm": Param(15.0),
            "shift_fwhm_ppm": Param(6.0), "amplitude": Param(100.0),
            "gl": Param(0.5, vary=False)})])
    if noise is not None:
        r.fit_noise = noise
    return r


# ------------------------------------------------------------ fithealth
def test_health_reports_noise_calmly_and_only_for_a_fit():
    n, f = 614, 3.9
    noise = {"fit_every": 1, "residual": {"n": n, "lag1": 0.97, "f": f,
                                          "n_eff": n / f ** 2, "max_lag": 10},
             "processing": {"f": 2.64, "lag1": 0.89}, "stderr_correction": "",
             "stderr_factor": None}
    x = np.linspace(-50, 150, 400)
    y = np.exp(-0.5 * ((x - 60) / 8) ** 2)
    lm = types.SimpleNamespace(var_names=["a"], covar=np.eye(1), redchi=1.0)
    h = fithealth.assess(_rec(noise), y, y, lmfit_result=lm, rmsd=0.01,
                         window=(40.0, -10.0))
    bits = h.noise_bits()
    # N_eff = N / f² = 614 / 15.21 = 40.4
    assert bits[0] == "residual ρ₁ 0.97 (N_eff ≈ 40 of 614)"
    assert "errors ≈ ×2.64 the listed ones (processing)" in bits[1]
    assert not any(f.kind == "noise" for f in h.flags)       # information, no flag
    assert "residual ρ₁ 0.97" in h.summary() and "⚠ residual ρ" not in h.summary()
    assert "· noise: residual ρ₁ 0.97" in h.tooltip()
    # with the correction applied, the factor is what the errors include
    h2 = fithealth.assess(_rec(dict(noise, stderr_factor=2.64, fit_every=5)),
                          y, y, lmfit_result=lm, rmsd=0.01, window=(40.0, -10.0))
    assert "every 5th point fitted" in h2.noise_bits()
    assert "errors include ×2.64 for correlated noise" in h2.noise_bits()
    # an unfitted model has no fit to report on
    h0 = fithealth.assess(_rec(noise), None, None, fitted=False, window=(40.0, -10.0))
    assert h0.noise is None and h0.noise_bits() == []
    # an edit after the fit carries the fit's noise report (stale, like the rest)
    rd = _rec(noise).to_dict()
    rd["sites"][0]["params"]["amplitude"]["value"] = 90.0
    h.recipe_sig = fithealth.recipe_signature(_rec(noise).to_dict())
    hs = fithealth.reassess_live(h, rd, y, y)
    assert hs.stale and hs.noise == h.noise


# -------------------------------------------------------- fit report / status
def test_fit_done_reports_noise_in_report_and_status(qapp, win):
    from test_fit_health_ui import _fitted

    _x, _y, result = _fitted(win, qapp)
    rc = result.residual_correlation
    assert rc is not None
    text = win.report.toPlainText()
    assert "[[Noise correlation]]" in text
    assert f"residual lag-1 autocorrelation {rc.lag1:.2f}" in text
    msg = win.statusBar().currentMessage()
    assert "fit done  ·  " in msg and f"residual ρ₁ {rc.lag1:.2f}" in msg


# ------------------------------------------------------ the noise dialog
def _clipped(dlg) -> list:
    """Visible buttons / combos / spin boxes narrower than their size hint."""
    out = []
    for cls in (QPushButton, QComboBox, QSpinBox):
        for w in dlg.findChildren(cls):
            if w.isVisibleTo(dlg) and w.width() + 2 < w.sizeHint().width():
                out.append(f"{cls.__name__} {w.text() if hasattr(w, 'text') else ''}"
                           f" {w.width()} < {w.sizeHint().width()}")
    return out


def _example(win):
    if not RECIPE.exists():
        pytest.skip("shipped example not present")
    from larmor.io import bruker

    d = json.loads(RECIPE.read_text(encoding="utf-8"))
    d["source_path"] = str(EXPNO)
    exp = bruker.read_expno(str(EXPNO))
    win.exp_ppm, win.exp_amp = exp.processed_ppm, exp.processed.astype(float)
    win.recipe = d
    return d


def test_noise_dialog_suggests_k_from_procs_and_applies_undoably(win, qapp):
    import nmrglue as ng
    from larmor.desktop.noise_dialog import NoiseDialog

    _example(win)
    procs = ng.fileio.bruker.read_jcamp(str(EXPNO / "pdata" / "1" / "procs"))
    k = int(round(int(procs["SI"]) / (int(procs["TDeff"]) // 2)))
    assert k == 5

    n = len(getattr(win, "_tool_windows", []) or [])
    dlg = win.open_noise_options()
    qapp.processEvents()
    assert isinstance(dlg, NoiseDialog)
    assert not dlg.isModal() and dlg.isVisible() and dlg in win._tool_windows
    assert len(win._tool_windows) == n + 1
    assert win.open_noise_options() is dlg                # raised, not duplicated
    assert len(win._tool_windows) == n + 1
    assert "zero-filled" in dlg.lblProcessing.text()
    assert dlg.btnSuggest.isEnabled()
    assert dlg.errors.model().item(1).isEnabled()
    assert _clipped(dlg) == []

    # the wheel never changes a value
    dlg.every.setValue(1)
    ev = QWheelEvent(QPointF(5, 5), QPointF(dlg.every.mapToGlobal(QPoint(5, 5))),
                     QPoint(0, 0), QPoint(0, 120), Qt.NoButton, Qt.NoModifier,
                     Qt.NoScrollPhase, False)
    QApplication.sendEvent(dlg.every, ev)
    assert dlg.every.value() == 1

    dlg.btnSuggest.click()
    assert dlg.every.value() == k
    dlg.errors.setCurrentIndex(dlg.errors.findData("processing"))
    undo_before = len(win.undo_stack)
    dlg.btnApply.click()
    assert win.recipe["fit_every"] == k
    assert win.recipe["stderr_correction"] == "processing"
    assert len(win.undo_stack) == undo_before + 1
    win.undo()
    assert int(win.recipe.get("fit_every") or 1) == 1
    assert not win.recipe.get("stderr_correction")

    # a layout check that cannot fail is no check: squeezed, it reports
    dlg.resize(120, 200)
    dlg.every.resize(10, dlg.every.height())
    assert _clipped(dlg)


def test_noise_dialog_without_prediction_explains_why(win, qapp):
    x = np.linspace(200.0, -100.0, 3001)
    win.exp_ppm, win.exp_amp = x, np.exp(-((x - 10.0) ** 2) / 50.0)
    win.recipe = _rec().to_dict()
    dlg = win.open_noise_options()
    qapp.processEvents()
    assert not dlg.btnSuggest.isEnabled()
    assert dlg.btnSuggest.toolTip().startswith("Not available")
    assert not dlg.errors.model().item(1).isEnabled()      # × f from the processing
    assert dlg.errors.model().item(2).isEnabled()          # × f from the residual
    assert "not measured yet" in dlg.lblResidual.text()


# --------------------------------------------------- Monte Carlo / profile
def test_monte_carlo_dialog_passes_the_noise_model(qapp, monkeypatch):
    from larmor import autofit
    from larmor.desktop.montecarlo_dialog import MonteCarloDialog

    seen = {}

    def fake(*a, **k):
        seen.update(k)
        raise RuntimeError("stub")

    monkeypatch.setattr(autofit, "monte_carlo_errors", fake)
    x = np.linspace(60, -20, 200)
    dlg = MonteCarloDialog(None, _rec().to_dict(), x, np.ones_like(x), (60.0, -20.0))
    assert [dlg.noise.itemData(i) for i in range(dlg.noise.count())] == [
        "white", "correlated"]
    assert set(autofit.MC_NOISE_MODELS) == {"white", "correlated"}
    dlg._run()
    assert seen["noise_model"] == "white"                  # the default is unchanged
    dlg.noise.setCurrentIndex(1)
    dlg._run()
    assert seen["noise_model"] == "correlated"
    dlg.close()


def test_profile_rescan_button_uses_the_suggested_scan(qapp, monkeypatch):
    from larmor import autofit
    from larmor.desktop.tool_dialogs import ErrorsDialog

    calls = []

    def fake(*a, **k):
        calls.append((k["span"], k["n_points"]))
        v = np.linspace(14.0, 16.0, k["n_points"])
        return types.SimpleNamespace(
            values=v, chi2=1.0 + (v - 15.0) ** 2, level68=1.1, level95=1.4,
            summary="stub", notes=["1σ not bounded on either side within the scan"],
            fit_at_minimum=True,
            rescan={"span": 6.0, "n_points": 31} if len(calls) == 1 else None)

    monkeypatch.setattr(autofit, "error_profile", fake)
    x = np.linspace(60, -20, 200)
    dlg = ErrorsDialog(None, _rec().to_dict(), x, np.ones_like(x), (60.0, -20.0))
    assert not dlg.btnRescan.isEnabled()
    dlg._run()
    assert calls == [(3.0, 15)] and dlg.btnRescan.isEnabled()
    assert "span 6" in dlg.btnRescan.toolTip()
    dlg.btnRescan.click()
    assert calls[-1] == (6.0, 31)
    assert dlg.span.value() == 6.0 and dlg.points.value() == 31
    assert not dlg.btnRescan.isEnabled()                   # nothing more to suggest
    dlg.close()
