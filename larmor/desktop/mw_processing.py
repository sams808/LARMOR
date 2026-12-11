"""Main-window mixin: the workbench side of ``larmor.processing``.

``apply_processing`` and the display refresh (FID / spectrum toggle, real /
imag / magnitude channels), drag-to-phase, calibrate / measure / reset,
the manual, two-point, iterative and pybaselines baseline tools, zones,
the experiment parameters dialog, the processing-steps editor, WURST
correction and spectrum subtraction.

Owned state: ``_proc_base``, ``_proc_spec``, ``_proc_fid``,
``_proc_apply_count``, ``_phase_live`` / ``_phase_start`` /
``_phase_pivot_frac_last``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox


#: the frequency-domain ops that rotate the complex spectrum and therefore
#: need a non-zero imaginary part to do anything
_PHASE_OPS = frozenset({"phase", "autophase"})
#: the ops that create a complex signal on their own (nothing to add before)
_COMPLEX_MAKERS = frozenset({"hilbert", "ift", "ft"})


def _complex_for_phase(s, ops: list) -> tuple[list, bool]:
    """Insert ``{"op": "hilbert"}`` in front of the chain when it phases a
    frequency-domain spectrum whose imaginary part is identically zero and
    nothing earlier in the chain makes one. Returns (ops, inserted).

    Pure function of the start spectrum and the chain, so the rule is
    testable without a window: a 1r without its 1i, a CSV or a dmfit
    spectrum is real-only, and ``y * exp(i*phi)`` taken real is just
    ``y * cos(phi)`` -- Autophase 'did nothing' and a typed p0 merely
    scaled the spectrum."""
    if s.domain != "freq" or np.any(np.imag(s.y)):
        return ops, False
    for o in ops:
        name = o.get("op")
        if name in _COMPLEX_MAKERS:
            return ops, False
        if name in _PHASE_OPS:
            return [{"op": "hilbert"}] + list(ops), True
    return ops, False


class _ProcessingMixin:
    """Live processing, phasing, calibration, baseline tools."""

    def edit_processing_steps(self):
        from larmor.desktop.dialogs import ProcessingStepsDialog

        ops = (self.recipe.get("processing") if self.recipe else None) or []
        if not ops:
            self.statusBar().showMessage("no processing steps applied yet")
            return
        dlg = ProcessingStepsDialog(self, ops)
        if dlg.exec():
            self.apply_processing(dlg.result_ops(),
                                  bool(self.recipe.get("processing_from_raw")))

    def edit_experiment(self, focus=None):
        if self.recipe is None:
            return
        from larmor.desktop.dialogs import ExperimentDialog

        focus = focus if isinstance(focus, str) else None   # a QAction passes `checked`
        self.snapshot(with_axis=True)         # an SR change re-references the axis
        old_sr = self.recipe.get("sr_hz", 0.0) or 0.0
        dlg = ExperimentDialog(
            self, self.recipe, acq=self._experiment_acquisition(), focus=focus,
            measure=lambda: self._run_sideband_detection(scan=True))
        if dlg.exec():
            self.recipe["mas_uncertain"] = False     # user confirmed the params
            mas_msg = self._commit_mas_choice(dlg)
            # a changed SR re-references the ppm axis: delta = (nu - SF) / SF,
            # so a LARGER SR moves every peak to LOWER ppm (TopSpin's
            # direction; this used to add the shift instead)
            new_sr = self.recipe.get("sr_hz", 0.0) or 0.0
            larmor = self.recipe.get("larmor_frequency_MHz", 0.0) or 0.0
            if larmor and abs(new_sr - old_sr) > 1e-9 and self.exp_ppm.size:
                from larmor.referencing import axis_shift_ppm
                d_ppm = axis_shift_ppm(old_sr, new_sr, larmor)
                self.exp_ppm = self.exp_ppm + d_ppm
                if self._proc_base is not None:
                    self._proc_base = (self._proc_base[0] + d_ppm,
                                       self._proc_base[1])
                self.view.set_experiment(self.exp_ppm, self.exp_amp)
                # move the fitted sites with the re-referenced axis (see calibrate)
                self._shift_recipe_positions(self.recipe, d_ppm)
                if self.recipe.get("sites"):
                    self.lines_table.rebuild(self.recipe, self.hidden)
                    self.request_simulation()
            if self._refresh_sideband_exprs():   # linked copies follow νrot
                self.lines_table.rebuild(self.recipe, self.hidden)
                self._update_paddles()
            self._update_exp_label()
            self._maybe_offer_sidebands()     # νrot / SR may have changed
            from larmor.sidebands import format_hz
            nu = float(self.recipe.get("spin_rate_Hz", 0.0) or 0.0)
            self.statusBar().showMessage(
                f"experiment updated — νrot {format_hz(nu)} Hz confirmed"
                + (f"; {mas_msg}" if mas_msg else "")
                + " — re-simulating (a new spin rate builds a new kernel once)")
            self.request_simulation()
            self._persist_session()
            # a typed 90° pulse / flip angle / T1 re-judges the last fit's
            # quantitativity chips at once (the live pass picks the override
            # up on the next simulation anyway)
            if self._health_fit is not None:
                self._health_requantify()
        else:
            self.undo_stack.pop()   # dialog cancelled: drop the snapshot

    def _commit_mas_choice(self, dlg) -> str:
        """After OK in the Experiment dialog: write the per-session MAS
        confirmation store (larmor.masrate) from the dialog's Remember /
        Forget state and update ``recipe.provenance["mas_rate"]``. Returns
        the status fragment ('remembered for …', 'forgotten', or '').
        A recipe without the block (CSV / fxmla / VOCS) writes nothing."""
        block = (self.recipe.get("provenance") or {}).get("mas_rate")
        if not block or not block.get("session"):
            return ""
        from larmor import masrate

        key = (block["session"], block.get("rotor") or "",
               block.get("nucleus") or "")
        ev = masrate.MasEvidence.from_dict(block)
        if getattr(dlg, "forget_requested", False):
            masrate.forget(key, ev)
            block["confirmed"] = None
            block["confirmed_note"] = ""
            block["source"] = masrate.resolve(ev).source
            block["uncertain"] = False
            return "forgotten"
        remember = getattr(dlg, "remember_mas", None)
        if remember is not None and remember.isChecked():
            rate = float(self.recipe.get("spin_rate_Hz", 0.0) or 0.0)
            masrate.remember(key, ev, rate, note="Experiment parameters")
            import datetime as _dt
            block.update(source="confirmed", uncertain=False,
                         confirmed=_dt.datetime.now().isoformat(timespec="seconds"),
                         confirmed_note="Experiment parameters")
            return "remembered for " + masrate.describe_key(key)
        block["uncertain"] = False
        return ""

    def _experiment_acquisition(self):
        """The quantitativity.Check the Experiment dialog shows: the one behind
        the verdict on screen, else a fresh judgement of the cached facts
        against the current sites (so the 90° pulse can be typed before the
        first fit); None for a non-Bruker source."""
        chk = getattr(self._health, "acquisition", None)
        if chk is not None:
            return chk
        facts = self._acq_facts()
        if facts is None:
            return None
        from larmor import quantitativity

        try:
            return quantitativity.check(
                facts, (self.recipe or {}).get("sites") or [],
                ((self.recipe or {}).get("provenance") or {}).get("quantitativity"))
        except Exception:                                 # noqa: BLE001
            return None

    # ------------------------------------------------------------- baseline
    def _baseline_mode(self, on: bool):
        if on:
            self.proc_panel.btnTpPick.setChecked(False)   # not the 2-point picker
            self.proc_panel.btnDrag.setChecked(False)     # nor drag-to-phase
        self.view.set_baseline_mode(on)
        self._set_add_mode(None)
        if on:
            self.statusBar().showMessage(
                "manual baseline (dmfit-style): click to add anchor points, "
                "drag to shape — it is subtracted automatically when you turn "
                "'Pick anchors' back off")
        elif len(self.view.baseline_anchors()) >= 2:
            # dmfit behaviour: exiting anchor mode auto-applies the correction
            self.apply_manual_baseline()

    def start_twopoint_bg(self):
        """Process-menu entry point: reveal the processing panel and arm its
        two-point picker so the user can click two baseline points. The panel's
        Pick / Subtract / Clear buttons then drive it (same flow as the panel)."""
        self.proc_dock.show()
        self.proc_dock.raise_()
        self.proc_panel.btnTpPick.setChecked(True)     # -> _twopoint_mode(True)

    def _twopoint_mode(self, on: bool):
        """Pick two baseline points; subtract the straight line through them."""
        self.proc_panel.btnBlPick.setChecked(False)   # not the anchor baseline
        if on:
            self.proc_panel.btnDrag.setChecked(False)  # nor drag-to-phase
        self.view.set_baseline_mode(on)
        self._set_add_mode(None)
        if on:
            self.statusBar().showMessage(
                "2-point background: click TWO baseline points (one each side of "
                "the peaks); the straight line through them is subtracted when you "
                "turn 'Pick 2 points' back off")
        elif len(self.view.baseline_anchors()) >= 2:
            self.apply_twopoint_bg()

    def apply_twopoint_bg(self):
        """Subtract the straight line through the first and last picked points — a
        flat/tilted 2-point background, extrapolated across the whole spectrum."""
        pts = self.view.baseline_anchors()
        if len(pts) < 2 or self.exp_ppm is None or not len(self.exp_ppm):
            self.statusBar().showMessage("click two baseline points first")
            return
        (x1, y1), (x2, y2) = pts[0], pts[-1]
        if abs(x2 - x1) < 1e-9:
            self.statusBar().showMessage("pick two points at different positions")
            return
        m = (y2 - y1) / (x2 - x1)                      # line through the two points
        base = m * (self.exp_ppm - x1) + y1
        self.snapshot(with_axis=True)                 # undoable (changes the data)
        self.exp_amp = self.exp_amp - base
        if self._proc_base is not None:               # keep live-processing in sync
            bx, by = self._proc_base
            self._proc_base = (bx, by - (m * (bx - x1) + y1))
        self.view.clear_baseline()
        self.proc_panel.btnTpPick.setChecked(False)
        self.view.set_experiment(self.exp_ppm, self.exp_amp)
        self.request_simulation()
        self.statusBar().showMessage(
            "2-point (linear) background subtracted — 'Reset to original' / Undo")

    def apply_manual_baseline(self):
        base = self.view.baseline_curve(self.exp_ppm)
        if base is None:
            self.statusBar().showMessage("place at least 2 baseline anchors first")
            return
        self.exp_amp = self.exp_amp - base
        self.view.clear_baseline()
        self.proc_panel.btnBlPick.setChecked(False)
        self.view.set_experiment(self.exp_ppm, self.exp_amp)
        self.request_simulation()
        self.statusBar().showMessage(
            "manual baseline subtracted ('Reset to original' undoes)")

    def apply_iterbaseline(self):
        """Iterative dead-time baseline correction (Yon et al. 2020) — interactive
        dialog with a live preview, then apply as a recorded processing step."""
        if self.exp_ppm is None or self.exp_amp is None:
            self.statusBar().showMessage("open a spectrum first")
            return
        from PySide6.QtWidgets import QDialog

        from larmor.desktop.baseline_dialog import BaselineDialog

        dlg = BaselineDialog(self, self.exp_ppm, self.exp_amp)
        # QDialog.Accepted on the CLASS: the enum is not reachable through
        # the instance in PySide6 6.x (AttributeError), so Apply crashed the
        # moment the dialog closed -- caught by the dialog's first test
        if dlg.exec() != QDialog.Accepted:
            return
        if not self.append_processing_step({"op": "iterbaseline", **dlg.params()}):
            return
        self.statusBar().showMessage(
            "iterative baseline (Yon et al. 2020) applied — "
            "'Reset to original' undoes")

    def apply_pybaseline(self, method=None):
        """Baseline correction through pybaselines (Erb 2022): the dialog with
        its live preview (opened on ``method`` when given), then the chosen
        method APPENDED to the recorded chain as a ``pybaseline`` step -- an
        earlier phase or window is kept and a saved fit replays the whole
        chain. The panel is synced to the new chain afterwards: it emits the
        absolute chain from its widgets plus the steps it carries, and only
        ``_on_proc_view_changed`` syncs it otherwise, so without this its next
        Apply would silently drop the step."""
        if self.exp_ppm is None or self.exp_amp is None or not len(self.exp_ppm):
            self.statusBar().showMessage("open a spectrum first")
            return
        from PySide6.QtWidgets import QDialog

        from larmor.desktop.pybaseline_dialog import PybaselineDialog

        if not isinstance(method, str):     # a QAction hands over its checked flag
            method = None
        dlg = PybaselineDialog(self, self.exp_ppm, self.exp_amp, method=method)
        if dlg.exec() != QDialog.Accepted:
            return
        step = {"op": "pybaseline", **dlg.params()}
        if not self.append_processing_step(step):
            return                          # it did not run; apply_processing said why
        self.statusBar().showMessage(
            f"{dlg.method_label()} baseline (pybaselines) applied — "
            "'Reset to original' undoes")

    # ------------------------------------------------------------- zones
    def add_zone(self):
        if self.recipe is None:
            return
        (x0, x1), _ = self.view.getPlotItem().getViewBox().viewRange()
        width = abs(x1 - x0) * 0.25
        center = (x0 + x1) / 2.0
        zones = self.recipe.get("fit_zones") or []
        zones.append([center + width / 2.0, center - width / 2.0])
        self.recipe["fit_zones"] = zones
        self._sync_zones()
        self.statusBar().showMessage(
            "fit zone added — drag its edges; the fit uses the union of all "
            "zones instead of the zoom")

    def clear_zones(self):
        if self.recipe is None:
            return
        self.recipe["fit_zones"] = []
        self._sync_zones()

    def _sync_zones(self):
        zones = (self.recipe or {}).get("fit_zones") or []
        self.view.set_zones(zones, on_change=self._zones_changed)
        self._persist_session()

    def _zones_changed(self, values: list):
        if self.recipe is not None:
            self.recipe["fit_zones"] = values
            self._persist_session()

    # ------------------------------------------------------------- processing
    def _raw_carrier_ppm(self) -> float:
        """Carrier position (ppm) of the current Bruker EXPNO on its
        referenced axis (qcpmg.carrier_ppm of acqus + pdata/1/procs); 0.0 when
        the source is not a Bruker dataset."""
        from larmor.io import bruker
        from larmor.qcpmg import carrier_ppm

        src = getattr(self, "source_path", None)
        if not src:
            return 0.0
        p = Path(str(src))
        if not bruker.is_expno(p):
            try:
                p = bruker.resolve(p).expno
            except Exception:
                return 0.0
        meta = bruker.read_acqus_meta(p)
        return float(carrier_ppm(meta)[0]) if meta else 0.0

    def _raw_fcor_default(self) -> float:
        """processing.default_fcor of the current Bruker EXPNO (1.0 when
        its digital filter is removed); 1.0 for any other source."""
        from larmor.io import bruker
        from larmor.processing import default_fcor

        src = getattr(self, "source_path", None)
        if not src:
            return 1.0
        p = Path(str(src))
        if not bruker.is_expno(p):
            try:
                p = bruker.resolve(p).expno
            except Exception:
                return 1.0
        meta = bruker.read_acqus_meta(p)
        return default_fcor(meta) if meta else 1.0

    def apply_processing(self, ops: list, use_raw: bool):
        if not self.source_path:
            return
        # only the 1D workbench is processed live; ignore while a 2D map is up
        if self.central_stack.currentWidget() is not self.view:
            return
        if not use_raw and not self.exp_ppm.size:
            return
        import dataclasses

        from larmor import processing as proc
        from larmor.io import bruker

        live = getattr(self.proc_panel, "chkLive", None)
        live = bool(live and live.isChecked())
        if not live:
            self.statusBar().showMessage("processing…")
            QApplication.processEvents()
        try:
            if use_raw:
                src = Path(self.source_path)
                if not bruker.is_expno(src):
                    # a dropped `fid` FILE leaves source_path at the file (the
                    # preview); resolve it to its EXPNO instead of refusing
                    try:
                        src = bruker.resolve(src).expno
                    except Exception:
                        raise ValueError(
                            "raw-fid processing needs a Bruker EXPNO")
                s = proc.from_bruker_fid(str(src))
            else:
                # apply the pipeline from the UNPROCESSED baseline every time, so
                # a live slider shows the absolute phase rather than compounding
                if self._proc_base is None:
                    base_amp = self.exp_amp.copy()
                    imag = self._exp_imag
                    if imag is not None and imag.size == base_amp.size:
                        # TopSpin's own imaginary channel: phase corrections
                        # rotate the true complex spectrum, as TopSpin would
                        base_amp = base_amp + 1j * imag
                    self._proc_base = (self.exp_ppm.copy(), base_amp)
                base_ppm, base_amp = self._proc_base
                sfo1 = self.recipe.get("larmor_frequency_MHz", 0.0) if self.recipe else 0.0
                s = proc.from_processed(base_ppm, base_amp, sfo1)
            # TopSpin-style p1 pivot: rotate first-order phase about the pivot
            # line (default: the tallest peak), not the fixed spectrum centre
            ops, piv = self._phase_ops_at_pivot(ops)
            ops, hilbert_added = _complex_for_phase(s, ops)
            if hilbert_added:
                # a real-only source (CSV, dmfit, no 1i): a phase rotation of
                # a spectrum with a zero imaginary part only scales it by
                # cos(phi) -- the reason 'Autophase did nothing'. Reconstruct
                # the imaginary part first and show the panel doing so.
                self.proc_panel.arm_hilbert()
            # Autophase becomes the explicit p0 / p1 it found (folded into
            # the controls' own phase step), like TopSpin's apk filling
            # PHC0 / PHC1 -- an opaque step the panel cannot show was
            # re-emitted away by its very next live tick
            ops, auto_folds = proc.resolve_autophase(s, ops, pivot_frac=piv)
            # split at the LAST ft: the state just before it is the windowed,
            # zero-filled FID the transform sees (the FID display). Copied --
            # ops mutate the Spectrum1D in place and op_ft reassigns y / x_ppm
            # / domain on the same object, so a reference would become the
            # spectrum.
            k = max((i for i, o in enumerate(ops) if o.get("op") == "ft"),
                    default=None)
            if k is None:
                s = proc.apply(s, ops)
                fid = None
            else:
                s = proc.apply(s, ops[:k])
                fid = dataclasses.replace(s, y=np.array(s.y, copy=True))
                s = proc.apply(s, ops[k:])
            if s.domain != "freq":
                raise ValueError("pipeline must end in the frequency domain")
        except Exception as exc:
            self._proc_spec = self._proc_fid = None   # never show a stale result
            if not live:                       # never nag on every keystroke
                QMessageBox.warning(self, "Processing failed", str(exc))
            self.statusBar().showMessage("processing failed")
            if self.proc_panel.view_state() != ("freq", "real"):
                self._display_fallback()       # the canvas may show an old FID
            return
        order = np.argsort(s.x_ppm)
        self.exp_ppm, self.exp_amp = np.asarray(s.x_ppm)[order], s.y.real[order]
        self._proc_spec = proc.Spectrum1D(
            x_ppm=np.asarray(s.x_ppm, float)[order],
            y=np.asarray(s.y, complex)[order],
            sfo1_MHz=s.sfo1_MHz, sw_Hz=s.sw_Hz)
        self._proc_fid = fid
        self._proc_apply_count += 1
        self._update_sn()
        # remember the pipeline in the recipe: saving the fit then saves the
        # processing that produced the spectrum it was fitted against
        if self.recipe is not None:
            self.recipe["processing"] = list(ops)
            self.recipe["processing_from_raw"] = bool(use_raw)
        self.request_simulation()
        # the panel now mirrors the RECORDED chain: its widgets take the
        # phase / window / SR steps and it carries the rest (baseline,
        # pybaseline, subtract_avg, ...), so its next live tick re-emits the
        # same chain instead of the widgets' leftovers. Safe here: the live
        # timer it stops only ever starts from a widget edit, and no event
        # is processed inside this method in live mode.
        self.proc_panel.sync_from_ops(list(ops), use_raw)
        if auto_folds:
            p0, p1 = auto_folds[-1]
            msg = (f"autophase: p0 {p0:+.1f}°, p1 {p1:+.1f}° — written into the "
                   "Phase controls (nudge them from there)")
        else:
            msg = f"processing applied ({len(ops)} step(s), stored in the recipe)"
        self.statusBar().showMessage(
            msg + (" — imaginary channel reconstructed by a Hilbert transform "
                   "(this source has no 1i)" if hilbert_added else ""))
        # draw whichever projection the panel selects (last, so a FID /
        # channel hint replaces the generic status line)
        self._refresh_display()

    def append_processing_step(self, step: dict) -> bool:
        """Apply ``step`` ON TOP of the recorded chain -- the menu entries'
        way (Autophase, Polynomial, Subtract averages, Iterative,
        pybaselines): an earlier phase or window is kept and a saved fit
        replays the whole chain. Replacing the chain with the single step,
        as these entries used to, dropped the phase from the display and the
        recipe. Returns False when the pipeline did not run (no source, a
        2D map up) -- apply_processing has said why."""
        if self.exp_ppm is None or not len(self.exp_ppm):
            self.statusBar().showMessage("open a spectrum first")
            return False
        recipe = self.recipe or {}
        ops = list(recipe.get("processing") or []) + [dict(step)]
        use_raw = bool(recipe.get("processing_from_raw"))
        n0 = self._proc_apply_count
        self.apply_processing(ops, use_raw)
        return self._proc_apply_count != n0

    # ------------------------------------------------------- drag to phase (F2)
    def start_phase_drag(self):
        """Process ▸ Phase ▸ Drag to phase (Ctrl+P): reveal the Processing panel and
        toggle its Drag-to-phase button -- the single source of truth for the
        mode; its toggled signal runs _phase_drag_mode."""
        self.proc_dock.show()
        self.proc_dock.raise_()
        self.proc_panel.btnDrag.setChecked(not self.proc_panel.btnDrag.isChecked())

    def _phase_drag_mode(self, on: bool):
        """Arm / release the TopSpin gesture on the plot (horizontal drag =
        p0, vertical = p1 about the pivot line). Entering shows the dock (the
        pivot and the p0/p1 numbers are the visible feedback), releases the
        two baseline pickers and add mode, and ticks 'Hilbert first' in pdata
        mode: the workbench spectrum is real-only (exp_amp = y.real and
        from_processed zero-fills the imaginary part), so without the
        reconstructed imaginary channel a phase step would merely scale the
        spectrum by cos(p0). Hilbert is never unticked on exit."""
        pp = self.proc_panel
        if on:
            self.proc_dock.show()
            self.proc_dock.raise_()
            pp.btnBlPick.setChecked(False)
            pp.btnTpPick.setChecked(False)
            self._set_add_mode(None)
            hilb = ""
            if not pp.rb_raw.isChecked() and not pp.chkHilbert.isChecked():
                pp.arm_hilbert()            # silent: the first move applies it
                hilb = (" · Hilbert first switched on (the workbench spectrum "
                        "has no imaginary part)")
            self.view.set_phase_drag_mode(True)
            self._phase_pivot_frac_last = self.view.phase_pivot_frac()
            self._phase_live = False
            self.statusBar().showMessage(
                "drag to phase: ← → p0 · ↑ ↓ p1 about the pivot · Shift = fine "
                "· Ctrl+drag = pan · Esc to stop" + hilb)
            return
        self.view.set_phase_drag_mode(False)
        # the pivot survives while the panel is open, goes with a closed panel
        self.view.show_phase_pivot(not self.proc_dock.isHidden())
        self._phase_live = False
        p0, p1 = pp.phase_values()
        self.statusBar().showMessage(
            f"phase kept: p0 {p0:+.2f}°  p1 {p1:+.1f}° — stored in the recipe "
            "as a phase step; Undo reverts each drag")

    def on_phase_dragged(self, dp0: float, dp1: float):
        """Cumulative gesture deltas from the view. One undo snapshot on the
        FIRST move of a gesture (the paddle idiom), then the panel's p0/p1
        follow the pointer and -- with 'live' ticked -- re-apply through the
        same op-list builder the sliders use, so Hilbert / magnitude / SR and
        the recipe record are identical to typing the numbers."""
        if (self.recipe is None or not self.exp_ppm.size
                or self.central_stack.currentWidget() is not self.view
                or self.view.domain != "freq"):
            return
        pp = self.proc_panel
        if not self._phase_live:
            self.snapshot(with_axis=True)
            self._phase_start = pp.phase_values()
            self._phase_live = True
        live = pp.chkLive.isChecked()
        pp.set_phase(self._phase_start[0] + dp0, self._phase_start[1] + dp1,
                     apply=live)
        if live:
            self._phase_pivot_frac_last = self.view.phase_pivot_frac()
        p0, p1 = pp.phase_values()
        # after set_phase, so it replaces apply_processing's generic line
        self.statusBar().showMessage(
            f"phase: p0 {p0:+.2f}°   p1 {p1:+.1f}°   "
            "(Shift = fine · Ctrl+drag = pan · Esc to stop)")

    def on_phase_drag_released(self):
        pp = self.proc_panel
        if self._phase_live and not pp.chkLive.isChecked():
            pp.set_phase(*pp.phase_values())     # the one deferred apply
            self._phase_pivot_frac_last = self.view.phase_pivot_frac()
        self._phase_live = False
        self._persist_session()

    def _phase_ops_at_pivot(self, ops: list) -> tuple[list, float]:
        """Phase steps expressed about the live pivot line, the same spectrum.

        A step that records its pivot keeps it while no pivot line is shown
        (the 0.5 fallback says nothing about where the user phased) and is
        otherwise re-expressed about the line, p0 compensated
        (phasedrag.compensate_p0), so the panel's next p1 turns about the
        line the user sees. A step without one takes the live pivot. Until
        0.17 every phase step was rewritten to the live pivot with its p0
        unchanged: a recorded phase re-pivoted to mid-spectrum whenever any
        step was appended with the dock closed (finding 10#3)."""
        from larmor.phasedrag import compensate_p0

        shown = self.view.has_phase_pivot()
        piv = self.view.phase_pivot_frac()
        out = []
        for o in ops:
            if o.get("op") != "phase":
                out.append(o)
                continue
            pv0 = o.get("pivot_frac")
            if pv0 is None:
                out.append(dict(o, pivot_frac=piv))
            elif shown and float(pv0) != piv:
                p0 = compensate_p0(float(o.get("p0", 0.0)),
                                   float(o.get("p1", 0.0)), float(pv0), piv)
                out.append(dict(o, p0=p0, pivot_frac=piv))
            else:
                out.append(dict(o))
        return out, piv

    def _on_proc_dock_visible(self, on: bool):
        """The pivot line came up with the panel: the panel's p0 is
        re-expressed about it (same spectrum), so its next p1 turns about
        the line shown."""
        if on and self.view.has_phase_pivot():
            self.proc_panel.repivot(self.view.phase_pivot_frac())

    def _seed_proc_base(self, recipe: dict | None) -> bool:
        """``_proc_base`` from the recipe's source WITHOUT its recorded chain
        (with the 1r's 1i and the recorded axis calibration), so the live
        pipeline re-applies the chain once -- the recipe-open rule
        (mw_files.load_source), shared with the project and session restore,
        where the chain was applied twice (finding 10#1). True when seeded or
        when nothing needs a base (no chain; a raw-fid chain re-reads the
        fid); False when the chain is recorded but its source cannot be
        read (``_proc_base`` stays None)."""
        from larmor.loader import imag_part, load_recipe
        from larmor.recipe import Recipe

        self._proc_base = None
        rec = recipe or {}
        if not rec.get("processing") or rec.get("processing_from_raw"):
            return True
        try:
            b_ppm, b_amp, *_ = load_recipe(Recipe.from_dict(rec), replay=False)
        except Exception:
            return False
        b_ppm = np.asarray(b_ppm, float)
        b_amp = np.asarray(b_amp, float)
        order = np.argsort(b_ppm)
        b_ppm, b_amp = b_ppm[order], b_amp[order]
        imag = imag_part(None, rec, b_amp.size)
        if imag is not None:
            b_amp = b_amp + 1j * np.asarray(imag)[order]
        cal = float(rec.get("calibration_ppm") or 0.0)
        self._proc_base = (b_ppm + cal, b_amp)
        return True

    def _on_pivot_moved(self, new_frac: float):
        """The pivot line was dragged. While phasing, p0 is re-expressed so
        the spectrum on screen does not change (op_phase applies
        p0 + p1*(pivot_frac - idx)) and the recipe records the new pivot with
        the re-expressed p0; no undo entry -- dragging the pivot back is the
        undo. With the mode off the pre-existing behaviour stays (the pivot
        governs the next apply)."""
        pp = self.proc_panel
        old, self._phase_pivot_frac_last = self._phase_pivot_frac_last, new_frac
        # the controls follow the line (same spectrum, p0 re-expressed) in
        # both modes; only a drag in progress re-applies at once
        pp.repivot(new_frac, old_frac=old,
                   apply=self.view.phase_drag_active() and pp.chkLive.isChecked())

    # ------------------------------------------- display projections (F6)
    def _proc_spec_valid(self) -> bool:
        """Is the complex pipeline result the spectrum on the workbench? Exact
        (same code path produced both; ~50 us on 64k points), so a bypassing
        edit of the exp arrays (2-point / manual baseline, WURST, subtract,
        calibrate, SR, undo, workspace switch, any load) can never leave a
        stale imaginary channel or FID on screen."""
        sp = self._proc_spec
        return (sp is not None and sp.y.size == self.exp_amp.size
                and np.array_equal(sp.x_ppm, self.exp_ppm)
                and np.array_equal(sp.y.real, self.exp_amp))

    def _mirror_view_actions(self):
        """Menu + sidebar follow the panel (setChecked: no triggered)."""
        domain, channel = self.proc_panel.view_state()
        self.actTimeDomain.setChecked(domain == "time")
        self.sbFid.setChecked(domain == "time")
        self.actChannel[channel].setChecked(True)

    def _display_fallback(self, hint: str | None = None):
        """Controls and canvas back to the real spectrum."""
        self.proc_panel.reset_view()
        self.view.set_experiment(self.exp_ppm, self.exp_amp)
        self._mirror_view_actions()
        if hint:
            self.statusBar().showMessage(hint)

    def _on_view_experiment_set(self):
        """A real spectrum was placed on the canvas. With the FID or another
        channel selected: drop the selection when the complex result no
        longer matches the data (new spectrum, bypassing edit); re-draw the
        channel when the same spectrum was merely re-placed (workspace
        switch back, reload of an identical file)."""
        pp = getattr(self, "proc_panel", None)
        if pp is None:
            return
        domain, channel = pp.view_state()
        if (domain, channel) == ("freq", "real"):
            return
        if domain == "time" or not self._proc_spec_valid():
            pp.reset_view()
            if not self._proc_spec_valid():
                self._proc_spec = self._proc_fid = None
            self._mirror_view_actions()
            return
        self._refresh_display()

    def _refresh_display(self):
        """Draw the projection the panel selects of the last pipeline result:
        (freq, real) the real spectrum as always; (freq, imag | magnitude)
        that channel of the complex result on the same ppm axis; (time, ch)
        the windowed FID captured before the last ft. What the result cannot
        honour falls back to the real spectrum with a hint."""
        from larmor import processing as proc

        pp = self.proc_panel
        domain, channel = pp.view_state()
        if (domain, channel) == ("freq", "real"):
            self.view.set_experiment(self.exp_ppm, self.exp_amp)
            self._mirror_view_actions()
            return
        if not self._proc_spec_valid():
            self._display_fallback(
                "display reset to the real spectrum — Apply processing "
                "rebuilds the complex channel")
            return
        if domain == "time":
            fid = self._proc_fid
            if fid is None:
                self._display_fallback(
                    "the time domain needs a transform in the pipeline — pick "
                    "raw fid, or tick re-apodize (needs the Larmor frequency)")
                return
            t_ms = proc.time_axis_s(fid) * 1e3
            label = {"real": "FID (real)", "imag": "FID (imag)",
                     "magnitude": "|FID|"}[channel]
            self.view.set_fid(t_ms, proc.channel_view(fid.y, channel), label)
            self.statusBar().showMessage(
                f"time domain — {fid.y.size} points, AQ {t_ms[-1]:.2f} ms · "
                "LB / WDW / ZF re-apply live · FID ⇄ spectrum (Ctrl+T) returns")
        else:
            self.view.set_channel_trace(
                proc.channel_view(self._proc_spec.y, channel),
                "experiment (imag)" if channel == "imag" else "|experiment|")
            msg = (("showing the imaginary channel" if channel == "imag"
                    else "showing |S| (display only)")
                   + " — the fit always uses the real spectrum")
            if not np.any(self._proc_spec.y.imag):
                msg += " · this spectrum has no imaginary channel: tick Hilbert first"
            self.statusBar().showMessage(msg)
        self._mirror_view_actions()

    def _on_proc_view_changed(self, domain: str, channel: str):
        """The panel (or its menu / sidebar mirrors) asked for a display
        projection. A non-default one needs a valid complex result: when
        there is none (fresh data, a bypassing edit) the panel is first synced
        to the RECORDED chain so the forced Apply replays that chain -- not
        the panel's leftovers -- then the time domain arms re-apodization for
        a pdata source (no ft in the chain) and the imaginary channel arms
        Hilbert (a real-only spectrum has none)."""
        pp = self.proc_panel
        want_default = (domain, channel) == ("freq", "real")
        if (self.central_stack.currentWidget() is not self.view
                or not self.exp_ppm.size or self.recipe is None):
            pp.reset_view()
            self._mirror_view_actions()
            if not want_default:
                self.statusBar().showMessage("load a 1D spectrum first")
            return
        if want_default:
            self._refresh_display()
            return
        need_apply = False
        if not self._proc_spec_valid():
            ok = pp.sync_from_ops(self.recipe.get("processing") or [],
                                  bool(self.recipe.get("processing_from_raw")))
            if not ok:
                self._display_fallback(
                    "the recorded pipeline has steps the panel cannot drive "
                    "(lp / shift_fid / whole-echo) — Process ▸ Processing steps")
                return
            need_apply = True
        if domain == "time" and not pp.chain_has_ft():
            pp.arm_reapodize()
            need_apply = True
            self.statusBar().showMessage(
                "re-apodizing a processed spectrum: Hilbert-reconstructed "
                "imaginary channel, the window compounds with the one already "
                "applied (raw-fid mode / Open FID are exact)")
        elif (channel != "real" and not pp.chain_has_ft()
                and not pp.chkHilbert.isChecked() and self._exp_imag is None):
            # no 1i next to this spectrum: the imaginary channel has to be
            # reconstructed (with a 1i the apply above already shows it)
            pp.arm_hilbert()
            need_apply = True
        if need_apply or (domain == "time" and self._proc_fid is None):
            n0 = self._proc_apply_count
            pp.btnApply.click()       # -> _emit([]) -> apply_processing -> _refresh_display
            if (self._proc_apply_count == n0
                    and pp.view_state() != ("freq", "real")):
                # the pipeline did not run (no source file, a 2D map up)
                self._display_fallback(
                    "processing could not run — the display stays on the "
                    "real spectrum")
        else:
            self._refresh_display()

    def _toggle_time_domain(self, on: bool):
        """Process ▸ FID ⇄ spectrum (Ctrl+T) and the sidebar FID button:
        reveal the Processing dock and drive its button, which emits the
        view_changed the workbench listens to (same flow as the panel)."""
        pp = self.proc_panel
        if on:
            self.proc_dock.show()
            self.proc_dock.raise_()
        if pp.btnDomain.isChecked() != bool(on):
            pp.btnDomain.setChecked(bool(on))        # -> view_changed
        self._mirror_view_actions()          # the trigger never stays out of sync

    def _set_channel(self, name: str):
        pp = self.proc_panel
        rb = {"real": pp.rb_real, "imag": pp.rb_imag, "magnitude": pp.rb_mag}[name]
        if not rb.isChecked():
            rb.setChecked(True)                      # -> view_changed
        self._mirror_view_actions()

    def _cycle_channel(self):
        from larmor.processing import CHANNELS

        cur = self.proc_panel.view_state()[1]
        self._set_channel(CHANNELS[(CHANNELS.index(cur) + 1) % len(CHANNELS)])

    # ------------------------------------------------------------- calibrate
    def start_calibrate(self):
        if not self.exp_ppm.size:
            self.statusBar().showMessage("load a spectrum first")
            return
        self.view.set_calibrate_mode(True)
        self.statusBar().showMessage(
            "calibrate: click the peak whose shift you want to set")

    @staticmethod
    def _shift_recipe_positions(recipe, delta: float):
        """Shift every site's absolute ppm position by delta. Used when the axis
        is re-referenced (calibrate / SR) so the fitted model tracks the peaks
        instead of being left behind. Widths/η/σ/amplitude are unaffected."""
        for s in recipe.get("sites", []):
            params = s.get("params", {})
            for pname in ("isotropic_chemical_shift_ppm", "shift_ppm"):
                p = params.get(pname)
                if isinstance(p, dict) and "value" in p:
                    p["value"] = float(p["value"]) + delta

    def on_calibrate_picked(self, peak_ppm: float):
        from PySide6.QtWidgets import QInputDialog

        self.view.set_calibrate_mode(False)
        target, ok = QInputDialog.getDouble(
            self, "Calibrate axis", f"Set the peak at {peak_ppm:.2f} ppm to:",
            peak_ppm, -100000.0, 100000.0, 3)
        if not ok:
            return
        delta = float(target) - float(peak_ppm)
        if abs(delta) < 1e-12:
            return
        self.snapshot(with_axis=True)         # calibration is now undoable
        self.exp_ppm = self.exp_ppm + delta
        if self._proc_base is not None:
            self._proc_base = (self._proc_base[0] + delta, self._proc_base[1])
        self.view.set_experiment(self.exp_ppm, self.exp_amp)
        larmor = self.recipe.get("larmor_frequency_MHz", 0.0) if self.recipe else 0.0
        if self.recipe is not None:
            # re-referencing relabels the axis; move the fitted sites the same way
            # so the model stays on the peaks (was: only exp_ppm shifted -> desync)
            self.recipe["calibration_ppm"] = \
                self.recipe.get("calibration_ppm", 0.0) + delta
            self._shift_recipe_positions(self.recipe, delta)
            if self.recipe.get("sites"):
                self.lines_table.rebuild(self.recipe, self.hidden)
        self.request_simulation()
        hz = delta * larmor
        self.statusBar().showMessage(
            f"axis shifted by {delta:+.3f} ppm"
            + (f"  (SR {hz:+.1f} Hz)" if larmor else ""))
        self._maybe_offer_sidebands()         # the axis moved under the guides

    # --------------------------------------------------------------- measure
    def toggle_measure(self, on: bool):
        self.view.set_measure_mode(on)
        if not on:
            self.statusBar().showMessage("")

    def on_measure_changed(self, p1: float, p2: float):
        larmor = self.recipe.get("larmor_frequency_MHz", 0.0) if self.recipe else 0.0
        dppm = abs(p1 - p2)
        msg = f"Δ = {dppm:.3f} ppm"
        if larmor:
            dhz = dppm * larmor
            msg += (f"   {dhz / 1000.0:.3f} kHz" if dhz >= 1000.0
                    else f"   {dhz:.1f} Hz")
        msg += f"   ({p1:.2f} → {p2:.2f} ppm)"
        self.statusBar().showMessage(msg)

    def reset_processing(self):
        """Process ▸ Reset to original: reload the source in place and keep
        the lines. The processing record comes from the RELOAD (none for a
        1r, the file's own chain for a reopened recipe), not from the recipe
        that was on screen -- that one still listed every step the panel had
        applied while the data was back to raw, so a saved fit replayed a
        chain the user had just dropped; the panel is synced the same way."""
        if self.source_path:
            keep = json.loads(json.dumps(self.recipe)) if self.recipe else None
            self._ws_mode = "reuse"        # reload in place, same workspace
            self.load_source(self.source_path)
            if keep is not None:
                fresh = self.recipe or {}
                keep["processing"] = list(fresh.get("processing") or [])
                keep["processing_from_raw"] = bool(fresh.get("processing_from_raw"))
                self.recipe = keep
                self.proc_panel.sync_from_ops(keep["processing"],
                                              keep["processing_from_raw"])
                self.on_structure_changed()

    def open_wurst_correct(self):
        """Process > WURST excitation profile: divide the current spectrum by
        the computed WURST-N sweep weighting so intensities across a swept
        wideline pattern are comparable. The amplitude half of swept-pulse
        physics; autophase's p2 is the phase half. Recorded in the recipe's
        provenance."""
        from PySide6.QtWidgets import (QDialog, QDialogButtonBox,
                                       QDoubleSpinBox, QFormLayout)

        from larmor.processing import wurst_profile

        if not self.exp_ppm.size:
            self.statusBar().showMessage("load a spectrum first")
            return
        sfo = float((self.recipe or {}).get("larmor_frequency_MHz", 0.0) or 0.0)
        if sfo <= 0:
            QMessageBox.warning(self, "WURST profile",
                                "the Larmor frequency is needed — set it in "
                                "Experiment parameters first")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("WURST excitation profile")
        form = QFormLayout(dlg)
        span_khz = float(np.ptp(self.exp_ppm)) * sfo / 1e3
        centre = QDoubleSpinBox(); centre.setRange(-1e6, 1e6)
        centre.setDecimals(1); centre.setSuffix(" ppm")
        centre.setValue(float(0.5 * (self.exp_ppm.max() + self.exp_ppm.min())))
        form.addRow("sweep centre (carrier)", centre)
        sweep = QDoubleSpinBox(); sweep.setRange(1.0, 100000.0)
        sweep.setDecimals(1); sweep.setSuffix(" kHz")
        sweep.setValue(round(span_khz, 1))
        sweep.setToolTip("the WURST pulse's total sweep width (e.g. 2000 kHz "
                         "for a 2 MHz WCPMG sweep)")
        form.addRow("sweep width", sweep)
        order = QDoubleSpinBox(); order.setRange(2.0, 200.0)
        order.setDecimals(0); order.setValue(80.0)
        order.setToolTip("the N in WURST-N (envelope 1 − |cos(πt/τ)|^N)")
        form.addRow("WURST order N", order)
        floor = QDoubleSpinBox(); floor.setRange(1.0, 100.0)
        floor.setDecimals(0); floor.setSuffix(" %"); floor.setValue(10.0)
        floor.setToolTip("never divide by less than this fraction of full "
                         "excitation — dividing further amplifies edge noise")
        form.addRow("correction floor", floor)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        self.snapshot(with_axis=True)       # undoable (changes the data)
        w = wurst_profile(self.exp_ppm, sfo, float(centre.value()),
                          float(sweep.value()), n=float(order.value()),
                          floor=float(floor.value()) / 100.0)
        self.exp_amp = self.exp_amp / w
        self.view.set_experiment(self.exp_ppm, self.exp_amp)
        if self.recipe is not None:
            prov = dict(self.recipe.get("provenance") or {})
            prov["wurst_correct"] = {
                "centre_ppm": float(centre.value()),
                "sweep_kHz": float(sweep.value()),
                "n": float(order.value()),
                "floor": float(floor.value()) / 100.0}
            self.recipe["provenance"] = prov
        if self.recipe and self.recipe.get("sites"):
            self.request_simulation()
        self._update_sn(); self._refresh_overlays()
        self.statusBar().showMessage(
            f"WURST profile divided out ({sweep.value():.0f} kHz sweep, "
            f"N={order.value():.0f}) — File ▸ Export ▸ Save spectrum as CSV… to keep it")

    def open_subtract(self):
        from larmor.desktop.subtract_dialog import SubtractDialog

        if not self.exp_ppm.size:
            self.statusBar().showMessage("load a spectrum first")
            return
        meta = {"nucleus": self.recipe.get("nucleus", "") if self.recipe else "",
                "larmor_MHz": (self.recipe.get("larmor_frequency_MHz", 0.0)
                               if self.recipe else 0.0)}
        dlg = SubtractDialog(self, self.exp_ppm, self.exp_amp, meta)
        dlg.applied.connect(self._subtract_applied)
        dlg.exec()

    def _subtract_applied(self, ppm, amp):
        self.snapshot()
        self.exp_ppm, self.exp_amp = np.asarray(ppm), np.asarray(amp)
        self._proc_base = None
        self.view.set_experiment(self.exp_ppm, self.exp_amp)
        if self.recipe is not None:
            base = self.recipe.get("sample") or "spectrum"
            if "− background" not in base and "minus" not in base:
                self.recipe["sample"] = base + " − background"
            self.view.set_title(self.recipe["sample"])
        if not (self.recipe and self.recipe.get("sites")):
            self.view.set_model(None, None, None, None, self.hidden)
        else:
            self.request_simulation()
        self._update_sn(); self._refresh_overlays()
        self.statusBar().showMessage(
            "background subtracted — File ▸ Export ▸ Save spectrum as CSV… to keep the result")
