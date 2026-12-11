"""Fit ▸ Errors ▸ Correlated noise…: what the last fit measured about noise
correlation, and the two recipe options that account for it.

A processed spectrum is apodised and zero-filled, so neighbouring points
share their noise and every error estimate that assumes independent points
comes out too small (larmor.noisecorr; the "Error analysis" manual page).
This window shows the residual's lag-1 autocorrelation from the last fit and
the prediction from TopSpin's acqus/procs, and sets ``fit_every`` (fit every
k-th point) and ``stderr_correction`` (multiply the errors by the predicted
or measured inflation) in the recipe. The physics is in the core; this is
only the UI. Non-modal: it never blocks the workbench.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QGridLayout, QGroupBox, QLabel,
    QPushButton, QSpinBox, QVBoxLayout,
)

from larmor.desktop import theme

#: (combo text, recipe value, tooltip) of the error-bar choices
ERROR_CHOICES = (
    ("covariance (as computed)", "",
     "the standard errors of the fit's covariance matrix, which assume "
     "independent points (the default)"),
    ("× f predicted from the processing", "processing",
     "multiply every standard error by the inflation f = √(1 + 2 Σ ρₖ) "
     "predicted from TopSpin's acqus/procs (TD, TDeff, SI, window) for the "
     "fitted points"),
    ("× f measured on the residual", "residual",
     "multiply every standard error by the inflation measured on the fit "
     "residual, its autocorrelation summed to the first zero; the residual "
     "also holds any misfit, which the factor includes"),
)


class _NoWheel(QObject):
    """Eats wheel events on the value fields: scrolling over the window never
    changes a setting (type a value or use the arrows)."""

    def eventFilter(self, obj, ev):                           # noqa: N802
        if ev.type() == QEvent.Wheel:
            ev.ignore()
            return True
        return False


class NoiseDialog(QDialog):
    """Correlated noise: the last fit's report and the two recipe options."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.setWindowTitle("Correlated noise")
        self.resize(620, 460)
        self._pn = None
        self._why = ""
        v = QVBoxLayout(self)

        intro = QLabel(
            "A processed spectrum is apodised and zero-filled, so neighbouring "
            "points share their noise. Error bars that assume independent points "
            "then come out too small. Both options below are saved in the recipe "
            "and used by the next fit (F5).")
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color:{theme.active().text_dim};")
        v.addWidget(intro)

        box = QGroupBox("Last fit")
        bl = QVBoxLayout(box)
        self.lblResidual = QLabel("")
        self.lblResidual.setWordWrap(True)
        self.lblResidual.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lblResidual.setToolTip(
            "lag-1 autocorrelation of the residual on the fitted points; "
            "N_eff = N / f² with f = √(1 + 2 Σ ρₖ) summed to the first lag "
            "where ρ is no longer positive")
        bl.addWidget(self.lblResidual)
        self.lblProcessing = QLabel("")
        self.lblProcessing.setWordWrap(True)
        self.lblProcessing.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lblProcessing.setToolTip(
            "the noise autocorrelation predicted from TopSpin's acqus/procs: "
            "complex points used (TDeff/2), zero fill to SI and the window "
            "function")
        bl.addWidget(self.lblProcessing)
        v.addWidget(box)

        opts = QGroupBox("Options for the next fit")
        g = QGridLayout(opts)
        g.addWidget(QLabel("Fit every"), 0, 0)
        self.every = QSpinBox()
        self.every.setRange(1, 512)
        self.every.setSuffix(" point(s)")
        self.every.setKeyboardTracking(False)
        self.every.setToolTip(
            "fit every k-th point of the window only (1 = every point); "
            "Suggest takes the largest k up to SI / (TDeff/2) that the "
            "processing predicts costs under 1 % precision")
        g.addWidget(self.every, 0, 1)
        self.btnSuggest = QPushButton("Suggest")
        self.btnSuggest.clicked.connect(self._suggest)
        g.addWidget(self.btnSuggest, 0, 2)
        g.addWidget(QLabel("Error bars"), 1, 0)
        self.errors = QComboBox()
        for text, value, tip in ERROR_CHOICES:
            self.errors.addItem(text, value)
            self.errors.setItemData(self.errors.count() - 1, tip, Qt.ToolTipRole)
        self.errors.setToolTip("how the next fit reports its standard errors; a "
                               "recipe note states any factor applied")
        g.addWidget(self.errors, 1, 1, 1, 2)
        g.setColumnStretch(3, 1)
        v.addWidget(opts)
        self._nowheel = _NoWheel(self)
        for w in (self.every, self.errors):
            w.setFocusPolicy(Qt.StrongFocus)
            w.installEventFilter(self._nowheel)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color:{theme.active().text_dim};")
        v.addWidget(self.status)
        v.addStretch(1)

        bb = QDialogButtonBox(QDialogButtonBox.Close | QDialogButtonBox.Help)
        self.btnApply = bb.addButton("Apply", QDialogButtonBox.ApplyRole)
        self.btnApply.setToolTip("save both options in the recipe (undoable); "
                                 "F5 fits again with them")
        self.btnApply.clicked.connect(self._apply)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.Close).clicked.connect(self.accept)
        bb.helpRequested.connect(self._help)
        v.addWidget(bb)
        self.refresh()

    # ------------------------------------------------------------------
    def _recipe(self) -> dict:
        return getattr(self.owner, "recipe", None) or {}

    def refresh(self):
        """Read the recipe and the processing again and fill the window."""
        from larmor import noisecorr
        from larmor.recipe import Recipe

        rd = self._recipe()
        nz = rd.get("fit_noise") or {}
        r = nz.get("residual") or {}
        if r.get("lag1") is not None:
            rc = noisecorr.ResidualCorrelation(
                n=int(r.get("n") or 0), lag1=float(r["lag1"]),
                f=None if r.get("f") is None else float(r["f"]),
                max_lag=int(r.get("max_lag") or noisecorr.DEFAULT_MAX_LAG))
            t = rc.text()
            k = int(nz.get("fit_every") or 1)
            if k > 1:
                t = f"fitted every {k}th point; " + t
            fac = nz.get("stderr_factor")
            if fac:
                t += (f". Errors shown include ×{float(fac):.2f} "
                      f"({nz.get('stderr_correction') or ''})")
            self.lblResidual.setText(t[:1].upper() + t[1:])
        else:
            self.lblResidual.setText("Residual: not measured yet (fit first, F5).")
        self._pn, self._why = None, ""
        try:
            ppm = getattr(self.owner, "exp_ppm", None)
            self._pn, self._why = noisecorr.predict_for_recipe(
                Recipe.from_dict(rd), ppm)
        except Exception as exc:                                  # noqa: BLE001
            self._pn, self._why = None, str(exc)
        k_now = int(rd.get("fit_every") or 1)
        if self._pn is not None:
            t = self._pn.text(k_now)
            self.lblProcessing.setText(t[:1].upper() + t[1:])
            self.btnSuggest.setEnabled(True)
            self.btnSuggest.setToolTip(
                f"k = {self._pn.suggested_step} for this spectrum: the largest "
                "step up to SI / (TDeff/2) predicted to cost under 1 % precision")
        else:
            self.lblProcessing.setText(
                f"Processing: no prediction ({self._why or 'not a TopSpin 1r'}).")
            self.btnSuggest.setEnabled(False)
            self.btnSuggest.setToolTip(
                "Not available: needs a TopSpin-processed 1r with its acqus/procs "
                f"({self._why or 'no prediction'})")
        item = self.errors.model().item(1)
        if item is not None:
            item.setEnabled(self._pn is not None)
        self.every.setValue(k_now)
        cur = str(rd.get("stderr_correction") or "")
        i = self.errors.findData(cur)
        self.errors.setCurrentIndex(i if i >= 0 else 0)

    def _suggest(self):
        if self._pn is not None:
            self.every.setValue(int(self._pn.suggested_step))

    def _apply(self):
        rd = self._recipe()
        if not rd:
            self.status.setText("Open a spectrum and build a model first.")
            return
        k = int(self.every.value())
        corr = str(self.errors.currentData() or "")
        if int(rd.get("fit_every") or 1) == k and str(rd.get("stderr_correction") or "") == corr:
            self.status.setText("No change.")
            return
        snap = getattr(self.owner, "snapshot", None)
        if callable(snap):
            snap()
        rd = self._recipe()
        rd["fit_every"] = k
        rd["stderr_correction"] = corr
        persist = getattr(self.owner, "_persist_session", None)
        if callable(persist):
            persist()
        msg = (f"saved: fit every {k} point(s), error bars "
               f"{self.errors.currentText()} — F5 fits again with them")
        self.status.setText(msg[:1].upper() + msg[1:])
        sb = getattr(self.owner, "statusBar", None)
        if callable(sb):
            sb().showMessage(msg)

    def _help(self):
        from larmor.desktop.help_dialog import show_help
        show_help(self, "error-analysis", "Error analysis")
