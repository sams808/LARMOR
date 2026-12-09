"""The LARMOR recipe: a small, diffable JSON description of a fit.

This is the file format both Guided and Expert modes share. It references the
source data by path + SHA-256 rather than embedding it (the core fix over
dmfit's .fxmla, which inlines the full spectrum into every saved fit),
together with the acquisition block read from the instrument files and the
software that produced the fit.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

RECIPE_VERSION = 2

#: schema migrations: {from_version: transform(dict) -> dict}. A recipe at
#: version v is passed through _MIGRATIONS[v], then _MIGRATIONS[v+1], ...
#: until it reaches RECIPE_VERSION; each step appends a note. Recipes from
#: other people's machines are now in circulation, so the day the schema
#: changes, the hook must already exist -- the version field was previously
#: written and then discarded on load. The project bundle's table
#: (larmor.project._MIGRATIONS, v1 -> v2) runs through the same
#: run_migrations loop, so both formats share one tested migration path.
def migrate_phase_ops_v1(ops: list | None, from_raw: bool = False) -> list:
    """Recorded 1D phase steps of a v1 recipe rewritten in the v2 (TopSpin-
    identical) convention of processing.op_phase, so the chain replays the
    spectrum it replayed before.

    v1 applied exp(+i(p0 + p1 (idx - f))) to whatever complex spectrum the
    chain held. That spectrum was in LARMOR's convention (numpy's FFT) when
    it came from the fid or from a ``hilbert`` step, and in TopSpin's
    conjugate convention when it was a processed 1r with its 1i (an ``ft``
    after ``ift`` keeps the convention it started from). v2 applies
    exp(-i(p0 + p1 (f - idx))) to LARMOR's convention, and a 1r now carries
    -1i (loader.imag_part). Equal spectra need, at each step:
    LARMOR convention: p0 -> -p0, p1 unchanged; TopSpin's (1r + 1i, or a
    real-only source, where only cos(theta) survives): p0 unchanged,
    p1 -> -p1."""
    if not ops:
        return list(ops or [])
    if not from_raw:
        try:
            from larmor.processing import chain_start_domain
            from_raw = chain_start_domain(ops) == "time"
        except Exception:                                 # noqa: BLE001
            from_raw = False
    larmor_conv = bool(from_raw)
    out = []
    for step in ops:
        step = dict(step) if isinstance(step, dict) else step
        name = step.get("op") if isinstance(step, dict) else None
        if name == "hilbert":
            larmor_conv = True
        elif name == "phase":
            if larmor_conv:
                step["p0"] = -float(step.get("p0", 0.0) or 0.0)
            else:
                step["p1"] = -float(step.get("p1", 0.0) or 0.0)
        out.append(step)
    return out


def _v1_to_v2(d: dict) -> dict:
    """Schema v2 (LARMOR 0.17): phase steps in TopSpin's PHC0/PHC1 sense
    (processing.op_phase, convention note); see migrate_phase_ops_v1."""
    d = dict(d)
    if isinstance(d.get("processing"), list):
        d["processing"] = migrate_phase_ops_v1(
            d["processing"], bool(d.get("processing_from_raw")))
    # the QCPMG dialog's phase record (provenance, never replayed): v1 applied
    # exp(-i(p0 + p1 (idx - f) + ...)), v2 exp(-i(p0 + p1 (f - idx) + ...)),
    # so the same spectrum is p1 -> -p1 with p0 and p2 unchanged
    prov = d.get("provenance")
    if isinstance(prov, dict) and isinstance(prov.get("qcpmg_p1_deg"), (int, float)):
        d["provenance"] = {**prov, "qcpmg_p1_deg": -float(prov["qcpmg_p1_deg"])}
    return d


_MIGRATIONS: dict = {1: _v1_to_v2}


def run_migrations(d: dict, version: int, migrations: dict, target: int,
                   label: str = "recipe") -> tuple[dict, list[str]]:
    """Walk ``d`` from schema ``version`` towards ``target`` through
    ``migrations`` ({from_version: transform}), one hop at a time, noting each
    hop that changed something (a v1 recipe without a phase step passes the
    v1 -> v2 hop as it was, and a note would only be noise). Stops at the
    first missing hop (nothing to do for it) exactly as the recipe loader
    always has. Returns ``(migrated dict, notes)``."""
    notes: list[str] = []
    v = version
    while v < target:
        step = migrations.get(v)
        if step is None:
            break                        # nothing to do for this hop
        before = d
        d = step(d)
        if d != before:
            notes.append(f"{label} migrated from schema v{v} to v{v + 1}")
        v += 1
    return d, notes


@dataclass
class Param:
    """One fittable quantity: value, uncertainty, and fit behavior.

    Constraints (ssNake-inspired, but algebraic):
      - vary=False           freezes the parameter at `value`
      - min / max            box bounds enforced during the fit
      - expr                 links this parameter to others by an algebraic
                             expression, e.g. "0.5 * s0.amplitude" or
                             "s0.shift_fwhm_ppm" (shared linewidth) or
                             "s0.isotropic_chemical_shift_ppm + 30".
                             Site parameters are addressed as s<index>.<name>.
                             A linked parameter is not varied independently;
                             its value and stderr are derived (with full error
                             propagation via lmfit).
    """

    value: float
    stderr: float | None = None
    vary: bool = True
    min: float | None = None
    max: float | None = None
    expr: str | None = None


@dataclass
class SiteModel:
    """One spectral component.

    model:
      - "czjzek": Czjzek distribution of quadrupolar tensors
          params: isotropic_chemical_shift_ppm, sigma_Cq_MHz, shift_fwhm_ppm, amplitude
      - "gauss_lor": analytic pseudo-Voigt, y = gl*Gaussian + (1-gl)*Lorentzian
          params: isotropic_chemical_shift_ppm, shift_fwhm_ppm, amplitude, gl
    """

    model: str
    label: str = ""
    params: dict[str, Param] = field(default_factory=dict)
    #: for the "spectrum" (background) model: the reference trace it renders,
    #: {"ppm": [...], "amp": [...]} (amp pre-normalized to unit peak)
    ref: dict | None = None
    #: for the "function" model: a y(x; a,b,c,d) expression string
    func: str | None = None
    #: structural species tag (BO3/BO4, Al(IV)…, Qn, free text) that groups
    #: lines for the Report's summed populations and named ratios (N4, ⟨CN⟩,
    #: ⟨n⟩ -- larmor.families); "" = untagged, never grouped. Omitted from the
    #: saved recipe when empty, so an untagged recipe keeps opening in older
    #: LARMOR versions (their SiteModel rejects unknown site keys). Last field
    #: so positional SiteModel(model, label, params) construction still works.
    family: str = ""
    #: a LINKED spinning-sideband copy: {"parent": <site index>, "k": <order>}.
    #: Its position constraint is parent ± k·νrot/ν0; larmor.sidebands.
    #: refresh_linked recomputes it from the recipe's spin_rate_Hz whenever
    #: the rate changes (Experiment dialog, the detector's Use, a kept fit
    #: carried onto a new spectrum). None = an ordinary line, or a copy made
    #: before the marker existed (its constant offset is left alone). Omitted
    #: from the saved recipe when None, like ``family``.
    sideband: dict | None = None


@dataclass
class Recipe:
    sample: str = ""
    source_kind: str = ""        # "fxmla" | "bruker"
    source_path: str = ""
    source_sha256: str = ""
    nucleus: str = ""
    larmor_frequency_MHz: float = 0.0
    spin_rate_Hz: float = 0.0
    #: True when the MAS rate had to be guessed (missing) or the sources
    #: disagreed — the app shows a red MAS indicator so the user checks it.
    mas_uncertain: bool = False
    #: spectral reference SR = SF − BF1 (Hz); shifts the ppm axis by SR/SFO1
    sr_hz: float = 0.0
    engine: str = "czjzek-kernel+lmfit"
    sites: list[SiteModel] = field(default_factory=list)
    #: ordered processing pipeline ({"op": name, ...}) applied to the source
    #: data before fitting; replayed on load so a recipe carries its
    #: processing, making the fit reproducible end to end
    processing: list = field(default_factory=list)
    #: True when `processing` starts from the raw fid rather than pdata
    processing_from_raw: bool = False
    fit_window_ppm: tuple[float, float] | None = None
    #: optional list of [hi_ppm, lo_ppm] regions (dmfit's "Zones"); when set,
    #: the fit residual is evaluated only inside their union
    fit_zones: list = field(default_factory=list)
    fit_rmsd: float | None = None
    #: fit every k-th point of the window only (1 = every point). Processed
    #: spectra are oversampled by the zero fill, so neighbouring points carry
    #: correlated noise; k near SI / (TDeff/2) leaves about one point per
    #: independent one (larmor.noisecorr). Omitted from the file when 1.
    fit_every: int = 1
    #: multiply the covariance standard errors by the noise-correlation
    #: inflation f (larmor.noisecorr): "processing" (predicted from TopSpin's
    #: acqus/procs) or "residual" (from the fit residual's autocorrelation);
    #: "" keeps the covariance errors (the default). Omitted when "".
    stderr_correction: str = ""
    #: written by every fit: the residual's lag-1 autocorrelation and
    #: inflation, the processing prediction, the fit step and the error factor
    #: applied (larmor.fit). Omitted when empty.
    fit_noise: dict = field(default_factory=dict)
    #: MQMAS isotropic-axis (F1) reference offset in ppm. mrsimulator's ThreeQ_VAS
    #: puts a pure-CS site on the diagonal (F1 = δiso); an experimental Bruker/
    #: dmfit F1 axis is referenced by its own convention, so the model must be
    #: shifted along F1 by this amount to align. Fitted by fit_2d, then reused by
    #: the display overlay. δiso still handles the diagonal position, so this is
    #: independent (F1-only) and not degenerate with the shifts.
    mqmas_f1_ref_ppm: float = 0.0
    #: F1 isotropic-axis affine SCALE α (with mqmas_f1_ref_ppm = offset β): the
    #: experiment's F1 axis is F1_exp = α·F1_model + β relative to mrsimulator's
    #: sheared convention. Both are fitted by fit_2d (isotropic-axis referencing).
    mqmas_f1_scale: float = 1.0
    #: when True (default) fit_2d auto-fits the F1 affine (α, β); set False to
    #: hold them at the user's values (dmfit-style manual referencing).
    mqmas_f1_ref_vary: bool = True
    notes: list[str] = field(default_factory=list)
    #: how the spectrum was DERIVED, when it did not come straight off the
    #: instrument -- e.g. the full QCPMG processing record (all qcpmg_* keys:
    #: period, split offset, echo top, realign, apodization, phases, T2...).
    #: Free-form {str: scalar}; written into the saved recipe so a published
    #: wideline fit carries its processing method. Previously the dialog
    #: emitted 21 keys, the workbench kept 5, and the rest vanished.
    provenance: dict = field(default_factory=dict)
    #: the flat acquisition / processing record read from acqus, pdata/<procno>/
    #: procs, the title, uxnmr.info and the booking sidecar by
    #: ``larmor.acquisition.read_block`` at load (keys: acquisition.BLOCK_KEYS,
    #: JSON scalars); {} for CSV / dmfit / Varian sources and 2D recipes.
    #: Additive: RECIPE_VERSION stays 1 and older readers drop it with a note.
    acquisition: dict = field(default_factory=dict)
    #: the software that produced the fit (``larmor.provenance.software_stamp``,
    #: written by ``fit.fit``): LARMOR version + git commit, mrsimulator, lmfit,
    #: numpy, scipy, nmrglue, python, platform, the fitting time.
    software: dict = field(default_factory=dict)

    # ---------- serialization ----------
    def to_dict(self) -> dict:
        d = asdict(self)
        # an empty family is not written: an untagged recipe stays byte-
        # compatible with readers that predate the field (their
        # SiteModel(**s) raises TypeError on an unknown site key)
        for s in d["sites"]:
            if not s.get("family"):
                s.pop("family", None)
            if not s.get("sideband"):
                s.pop("sideband", None)
        # the noise-correlation fields are written only when they say
        # something, so a recipe that does not use them keeps opening in
        # versions that predate them without an "unknown field" note
        if int(d.get("fit_every") or 1) == 1:
            d.pop("fit_every", None)
        if not d.get("stderr_correction"):
            d.pop("stderr_correction", None)
        if not d.get("fit_noise"):
            d.pop("fit_noise", None)
        d["larmor_recipe_version"] = RECIPE_VERSION
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "Recipe":
        d = dict(d)
        version = d.pop("larmor_recipe_version", None)
        migration_notes: list[str] = []
        if isinstance(version, int) and version < RECIPE_VERSION:
            d, migration_notes = run_migrations(d, version, _MIGRATIONS,
                                                RECIPE_VERSION)
        sites = []
        # forward compatibility at the SITE level too: a site key this
        # version does not know (written by a newer LARMOR) is dropped with a
        # note instead of a TypeError from SiteModel(**s)
        site_known = {f.name for f in fields(SiteModel)}
        unknown_site_keys: set[str] = set()
        for s in d.pop("sites", []):
            s = dict(s)   # never mutate the caller's dicts
            params = {k: Param(**p) for k, p in s.pop("params", {}).items()}
            for k in [k for k in s if k not in site_known]:
                unknown_site_keys.add(k)
                s.pop(k)
            sites.append(SiteModel(params=params, **s))
        window = d.pop("fit_window_ppm", None)
        # forward compatibility: a recipe written by a NEWER LARMOR may carry
        # fields this version does not know. Drop them with a note instead of
        # refusing to open the file.
        known = {f.name for f in fields(cls)} - {"sites", "fit_window_ppm"}
        unknown = [k for k in d if k not in known]
        extra_note = None
        if unknown:
            extra_note = ("ignored unknown recipe fields (written by a newer "
                          "LARMOR?): " + ", ".join(sorted(unknown)))
            for k in unknown:
                d.pop(k)
        recipe = cls(sites=sites, **d)
        recipe.fit_window_ppm = tuple(window) if window else None
        if extra_note:
            recipe.notes.append(extra_note)
        if unknown_site_keys:
            recipe.notes.append(
                "ignored unknown site fields (written by a newer LARMOR?): "
                + ", ".join(sorted(unknown_site_keys)))
        for n in migration_notes:
            recipe.notes.append(n)
        return recipe

    @classmethod
    def load(cls, path: str | Path) -> "Recipe":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
