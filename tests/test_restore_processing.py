"""A recorded processing chain survives a project reopen, a session restore,
a later step and the processing panel (audit20 findings 10#1, 10#2, 10#3,
10#6).

Reference everywhere: larmor.loader / larmor.processing replaying the
recorded chain on the source, Qt-free (the core's own replay, independent of
the window), or the workspace as it was before the save. A step that changes
nothing must change nothing.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

os.environ.setdefault("LARMOR_NO_SESSION", "1")
pytest.importorskip("PySide6")

SFO = 162.0
SITE = {"model": "gauss_lor", "label": "L", "params": {
    "isotropic_chemical_shift_ppm": {"value": 5.0, "vary": True},
    "shift_fwhm_ppm": {"value": 3.0, "vary": True, "min": 0.1},
    "amplitude": {"value": 2.0, "vary": True, "min": 0.0},
    "gl": {"value": 0.0, "vary": False, "min": 0.0, "max": 1.0}}}


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _csv(path):
    """Two Lorentzians on a 2048-point axis, written as a LARMOR CSV."""
    x = np.linspace(-50.0, 50.0, 2048)
    y = 1.0 / (1 + (x / 1.5) ** 2) + 0.4 / (1 + ((x - 20.0) / 2.5) ** 2)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# nucleus=31P\n# larmor_MHz=162.0\n# spin_rate_Hz=10000.0\n")
        f.write("ppm,intensity\n")
        for a, b in zip(x, y):
            f.write(f"{float(a)!r},{float(b)!r}\n")
    return x, y


def _window(qapp):
    from larmor.desktop.app import MainWindow

    w = MainWindow()
    w._report_project_notes = lambda notes: None
    w._confirm_open_mode = lambda: "replace"
    return w


def _replay(x, y, chain):
    """The chain applied by the core to the source arrays."""
    from larmor import processing as proc

    s = proc.apply(proc.from_processed(x, y.astype(complex), SFO),
                   [dict(o) for o in chain])
    o = np.argsort(s.x_ppm)
    return np.asarray(s.x_ppm)[o], s.y.real[o]


def test_project_reopen_then_a_step_applies_the_chain_once(qapp, tmp_path):
    from larmor import project

    csv = tmp_path / "spec.csv"
    x, y = _csv(csv)
    chain = [{"op": "sr", "sr_hz": 810.0}, {"op": "scale", "factor": 2.0}]
    w = _window(qapp)
    w.load_source(str(csv), keep_fit=False)
    w.apply_processing([dict(o) for o in chain], False)
    w.recipe["sites"] = [json.loads(json.dumps(SITE))]
    w.on_structure_changed()
    w._sync_active()
    bundle, _ = project.build_bundle(w.workspaces, w.active_ws, str(tmp_path))
    proj = tmp_path / "a.larproj.json"
    proj.write_text(json.dumps(bundle), encoding="utf-8")
    w.close()

    w = _window(qapp)
    w._open_project_path(str(proj))
    assert w.append_processing_step({"op": "offset", "value": 0.0})
    ref_x, ref_y = _replay(x, y, chain)
    # the 0.16 window replayed sr + scale on the processed spectrum:
    # peak 5.02 -> 10.02 ppm, height x2
    assert np.allclose(w.exp_ppm, ref_x, atol=1e-9)
    assert np.allclose(w.exp_amp, ref_y, atol=1e-9)
    assert [o["op"] for o in w.recipe["processing"]] == ["sr", "scale", "offset"]
    w.close()


def test_project_reopen_without_the_source_keeps_the_saved_spectrum(qapp, tmp_path):
    from larmor import project

    csv = tmp_path / "spec.csv"
    _csv(csv)
    w = _window(qapp)
    w.load_source(str(csv), keep_fit=False)
    w.apply_processing([{"op": "sr", "sr_hz": 810.0}], False)
    w._sync_active()
    saved = (w.exp_ppm.copy(), w.exp_amp.copy())
    bundle, _ = project.build_bundle(w.workspaces, w.active_ws, str(tmp_path))
    proj = tmp_path / "b.larproj.json"
    proj.write_text(json.dumps(bundle), encoding="utf-8")
    w.close()
    csv.unlink()

    w = _window(qapp)
    notes = []
    w._report_project_notes = lambda n: notes.extend(n)
    w._open_project_path(str(proj))
    w.append_processing_step({"op": "offset", "value": 0.0})
    # the chain cannot be re-read: it is folded into the saved spectrum
    # (and said so) instead of being applied a second time on top of it
    assert np.allclose(w.exp_ppm, saved[0]) and np.allclose(w.exp_amp, saved[1])
    assert any("no longer replayable" in n for n in notes)
    w.close()


def test_session_restore_shows_the_processed_spectrum(qapp, tmp_path, monkeypatch):
    csv = tmp_path / "spec.csv"
    x, y = _csv(csv)
    chain = [{"op": "sr", "sr_hz": 810.0}, {"op": "offset", "value": -0.2}]
    monkeypatch.delenv("LARMOR_NO_SESSION", raising=False)
    w = _window(qapp)
    w.load_source(str(csv), keep_fit=False)
    w.apply_processing([dict(o) for o in chain], False)
    w.recipe["sites"] = [json.loads(json.dumps(SITE))]
    w.on_structure_changed()
    w._flush_session()
    w.close()

    w2 = _window(qapp)                        # __init__ -> _restore_session
    ref_x, ref_y = _replay(x, y, chain)
    # 0.16 restored the raw source (peak at 0.02 ppm) under this recipe
    assert np.allclose(w2.exp_ppm, ref_x, atol=1e-9)
    assert np.allclose(w2.exp_amp, ref_y, atol=1e-9)
    assert len(w2.recipe["sites"]) == 1
    # the next step starts from the unprocessed source, not on top of it
    w2.append_processing_step({"op": "offset", "value": 0.0})
    assert np.allclose(w2.exp_amp, ref_y, atol=1e-9)
    monkeypatch.setenv("LARMOR_NO_SESSION", "1")
    w2.close()


def test_recorded_phase_pivot_survives_a_later_step(qapp, tmp_path):
    from larmor import loader
    from larmor.recipe import Recipe

    csv = tmp_path / "spec.csv"
    _csv(csv)
    rec = Recipe(sample="c", source_kind="csv", source_path=str(csv),
                 nucleus="31P", larmor_frequency_MHz=SFO, spin_rate_Hz=1e4,
                 processing=[{"op": "hilbert"},
                             {"op": "phase", "p0": 20.0, "p1": 90.0,
                              "pivot_frac": 1.0}])
    path = tmp_path / "c.recipe.json"
    rec.save(path)
    ppm, amp, *_ = loader.load_any(str(path))
    o = np.argsort(ppm)
    ref = np.asarray(amp)[o]
    w = _window(qapp)
    w.load_source(str(path), keep_fit=False)
    w.append_processing_step({"op": "offset", "value": 0.0})
    # 0.16 re-pivoted the phase to mid-spectrum (0.616 of the peak here)
    assert np.max(np.abs(w.exp_amp - ref)) < 1e-9
    ph = [s for s in w.recipe["processing"] if s["op"] == "phase"][0]
    assert ph["pivot_frac"] == 1.0 and ph["p0"] == 20.0
    w.close()


def test_moving_the_pivot_line_keeps_the_spectrum(qapp, tmp_path):
    """With the panel open the phase is re-expressed about the line shown:
    the same spectrum (op_phase: p0 + p1 (pivot - idx))."""
    csv = tmp_path / "spec.csv"
    _csv(csv)
    w = _window(qapp)
    w.load_source(str(csv), keep_fit=False)
    w.show()
    w.proc_dock.show()
    qapp.processEvents()
    assert w.view._pivot is not None           # the panel brings the line
    w.apply_processing([{"op": "hilbert"},
                        {"op": "phase", "p0": 10.0, "p1": 60.0}], False)
    before = w.exp_amp.copy()
    old = w.view.phase_pivot_frac()
    w.view._pivot.setValue(-30.0)
    w._on_pivot_moved(w.view.phase_pivot_frac())
    assert w.view.phase_pivot_frac() != old
    w.proc_panel._emit([])
    assert np.max(np.abs(w.exp_amp - before)) < 1e-9
    w.close()


def test_panel_round_trip_keeps_a_topspin_chain(qapp):
    """sync_from_ops then _emit must give back a chain that makes the same
    spectrum: no clamping (p1 -1147.7 became -720, PHC0 249.5 became 180),
    no rounding (lb 1125.9345 -> 1125.93), the pivot kept."""
    from larmor import processing as proc
    from larmor.desktop.panels import ProcessingPanel

    p = ProcessingPanel()
    got = []
    p.apply_requested.connect(lambda ops, raw: got.append(ops))
    chain = [{"op": "em", "lb_hz": 1125.9345}, {"op": "zf", "factor": 2},
             {"op": "ft", "offset_ppm": 12.34567},
             {"op": "phase", "p0": 249.5, "p1": -1147.7123, "pivot_frac": 1.0},
             {"op": "sr", "sr_hz": -210.8612}]
    assert p.sync_from_ops([dict(o) for o in chain], True)
    p._emit([])
    out = got[-1]
    rng = np.random.default_rng(3)
    t = np.arange(512)
    fid = (np.exp(2j * np.pi * 0.11 * t - t / 90.0)
           + 0.5 * np.exp(-2j * np.pi * 0.23 * t - t / 60.0)
           + 1e-3 * rng.standard_normal(512))

    def run(ops):
        s = proc.Spectrum1D(x_ppm=np.zeros(512), y=fid.copy(), sfo1_MHz=SFO,
                            sw_Hz=20000.0, domain="time")
        return proc.apply(s, [dict(o) for o in ops]).y

    assert np.max(np.abs(run(out) - run(chain))) < 1e-9 * np.max(np.abs(run(chain)))
    em = next(o for o in out if o["op"] == "em")
    assert em["lb_hz"] == 1125.9345
    ph = next(o for o in out if o["op"] == "phase")
    assert ph["p1"] == -1147.7123 and ph["pivot_frac"] == 1.0
    assert ph["p0"] == pytest.approx(249.5 - 360.0)      # the same angle
