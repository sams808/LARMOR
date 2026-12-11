"""Batch publication report from a set of already-made fits.

Point it at several saved fits (LARMOR .recipe.json, dmfit .fxmla, or .larproj)
— ideally the same nucleus / acquisition — and it re-loads each with its data,
re-fits for fresh errors (covariance or Monte-Carlo), quantifies the site
populations, and writes a **publication table** (CSV + LaTeX + Markdown), a
per-fit overlay figure, and a Markdown report to a chosen folder.

The heavy lifting reuses the rest of LARMOR: `loader.load_any` (any fit format
+ its data), `fit.fit` (covariance errors), `autofit.monte_carlo_errors`
(bootstrap errors), `quantify.quantify` (populations), and `engine.simulate`
(the overlay curves). This module is Qt-free and testable; the desktop dialog is
only a front-end.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from larmor import acquisition
from larmor import autofit
from larmor import fit as fitmod
from larmor import paramstatus
from larmor import quantify as quantmod
from larmor.recipe import Recipe


# --------------------------------------------------------------------------
@dataclass
class FitEntry:
    path: str
    sample: str
    nucleus: str
    larmor_MHz: float
    spin_rate_Hz: float
    recipe: dict
    ppm: np.ndarray
    amp: np.ndarray
    window: tuple | None
    warnings: list[str] = field(default_factory=list)

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(s.get("model", "?") for s in self.recipe.get("sites", []))


def _fit_entry(path: str, rec: dict, ppm, amp, warns=()) -> FitEntry:
    from larmor.io import scan

    # the report never labels a spectrum "1r": the sample folder's key
    sample = scan.sample_label(path, rec)
    return FitEntry(
        path=path, sample=sample, nucleus=rec.get("nucleus", ""),
        larmor_MHz=float(rec.get("larmor_frequency_MHz", 0.0) or 0.0),
        spin_rate_Hz=float(rec.get("spin_rate_Hz", 0.0) or 0.0),
        recipe=rec, ppm=np.asarray(ppm, float), amp=np.asarray(amp, float),
        window=tuple(rec["fit_window_ppm"]) if rec.get("fit_window_ppm")
        else None, warnings=list(warns or []))


def _larproj_workspaces(path: str) -> list[dict] | None:
    """The saved workspaces of a LARMOR project bundle (larmor.project --
    1D entries carry ppm/amp/recipe embedded directly, no separate data load
    needed), or None if `path` isn't one -- callers fall back to the normal
    single-fit load_any path for anything else. The bundle is read through
    project.load_bundle so schema migrations apply uniformly; v2 entries carry
    a ``kind``, and only 1d entries have ``exp_ppm``, which load_entries's
    existing ``not ppm`` guard uses to skip 2d / figure / batch entries."""
    try:
        from larmor.project import load_bundle
        d, _notes = load_bundle(path)
    except Exception:
        return None
    if not isinstance(d, dict) or "workspaces" not in d:
        return None
    return d.get("workspaces") or []


def load_entries(paths) -> tuple[list[FitEntry], list[str]]:
    """Load each fit file with its source data. Returns (entries, warnings).

    A LARMOR project bundle (`.larproj.json`, several spectra saved as one
    file) expands into one entry per workspace that carries a fit -- it
    isn't itself a single Recipe, so load_any's plain `.json` branch can't
    read it (previously: silently skipped with "could not load", the project
    file's own source_path-less shape never matching a Recipe well enough to
    find real data -- this is what the docs already claimed worked)."""
    from larmor.loader import load_any

    entries, warnings = [], []
    for p in paths:
        p = str(p)
        workspaces = _larproj_workspaces(p)
        if workspaces is not None:
            if not workspaces:
                warnings.append(f"{Path(p).name}: no spectra in this project — skipped")
                continue
            for w in workspaces:
                rec = w.get("recipe")
                ppm = w.get("exp_ppm")
                if not rec or not rec.get("sites") or not ppm:
                    continue
                entries.append(_fit_entry(p, rec, ppm, w.get("exp_amp", [])))
            continue
        try:
            ppm, amp, rec, meta, warns = load_any(p)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"{Path(p).name}: could not load ({exc}) — skipped")
            continue
        if not rec.get("sites"):
            warnings.append(f"{Path(p).name}: no fitted sites — skipped")
            continue
        entries.append(_fit_entry(p, rec, ppm, amp, warns))
    return entries, warnings


def homogeneity(entries: list[FitEntry]) -> list[str]:
    """Warn about the mixes the user asked to be told about."""
    notes = []
    nuclei = {e.nucleus for e in entries}
    if len(nuclei) > 1:
        notes.append(f"⚠ mixed nuclei: {', '.join(sorted(nuclei))} — the table "
                     "columns and populations are only comparable within a nucleus")
    lar = [e.larmor_MHz for e in entries if e.larmor_MHz]
    if lar and (max(lar) - min(lar)) / (np.mean(lar) or 1) > 0.05:
        notes.append(f"⚠ Larmor frequencies span {min(lar):.1f}–{max(lar):.1f} MHz "
                     "(different fields) — δ₂-dependent widths are not directly "
                     "comparable")
    modelsets = {e.models for e in entries}
    if len(modelsets) > 1:
        notes.append("⚠ different model sets across fits — some table cells will "
                     "be blank where a column does not apply")
    return notes


# --------------------------------------------------------------------------
# the publication columns (model-aware; each cell carries an error)

def _p(site, name):
    p = site.get("params", {}).get(name)
    return p["value"] if p else None


def _site_cells(site: dict, errors: dict
                ) -> list[tuple[str, float, float | None, str]]:
    """Ordered (header, value, error, source parameter) for one site. `errors`
    maps param name -> error (covariance stderr or MC σ). Derived quantities
    propagate the error and point at the parameter they derive from (the
    Czjzek 2σ and √⟨P_Q²⟩ columns at ``sigma_Cq_MHz``), so a status marker
    on the source reaches every column made from it."""
    P = site.get("params", {})
    out: list[tuple[str, float, float | None, str]] = []

    pos = _p(site, "isotropic_chemical_shift_ppm")
    if pos is not None:
        out.append(("δiso (ppm)", pos, errors.get("isotropic_chemical_shift_ppm"),
                    "isotropic_chemical_shift_ppm"))

    if "sigma_Cq_MHz" in P:                       # Czjzek family
        s = P["sigma_Cq_MHz"]["value"]
        se = errors.get("sigma_Cq_MHz")
        from larmor.czjzek_dist import rms_pq
        # d = 5 for czjzek / czjzek_corr; czjzek_d carries its own d, and
        # √⟨P_Q²⟩ = 2√d·σ is linear in σ so the error propagates by the same
        # factor (σ_Cz = sCZ_CQ = 2σ is the Czjzek-paper width, not the mode)
        d = float((P.get("czjzek_d") or {}).get("value", 5.0))
        out.append(("σ (MHz)", s, se, "sigma_Cq_MHz"))
        out.append(("sCZ_CQ=2σ (MHz)", 2.0 * s, (2.0 * se) if se else None,
                    "sigma_Cq_MHz"))
        out.append(("√⟨P_Q²⟩ (MHz)", rms_pq(s, d),
                    rms_pq(se, d) if se else None, "sigma_Cq_MHz"))
    if "Cq_MHz" in P:                             # discrete / amorphous
        out.append(("C_Q (MHz)", P["Cq_MHz"]["value"], errors.get("Cq_MHz"), "Cq_MHz"))
    for ek in ("eta", "etaQ", "eta_q"):
        if ek in P:
            out.append(("η", P[ek]["value"], errors.get(ek), ek))
            break
    if "eps" in P:
        out.append(("ε", P["eps"]["value"], errors.get("eps"), "eps"))
    if "Cq_fwhm_MHz" in P:
        out.append(("ΔC_Q (MHz)", P["Cq_fwhm_MHz"]["value"],
                    errors.get("Cq_fwhm_MHz"), "Cq_fwhm_MHz"))
    for wk, wl in (("shift_fwhm_ppm", "dCS/FWHM (ppm)"),
                   ("gauss_fwhm_ppm", "Gauss FWHM (ppm)"),
                   ("lorentz_fwhm_ppm", "Lorentz FWHM (ppm)")):
        if wk in P:
            out.append((wl, P[wk]["value"], errors.get(wk), wk))
    # general-d / correlated Czjzek and two-site exchange
    for ek, el in (("czjzek_d", "d (Czjzek)"),
                   ("shift_slope_ppm_per_MHz", "dδ/dC_Q (ppm/MHz)"),
                   ("split_ppm", "Δδ (ppm)"), ("pop_a", "p_A"),
                   ("k_ex_hz", "k_ex (s⁻¹)")):
        if ek in P:
            out.append((el, P[ek]["value"], errors.get(ek), ek))
    return out


def _site_columns(site: dict, errors: dict) -> list[tuple[str, float, float | None]]:
    """Ordered (header, value, error) for one site -- ``_site_cells`` without
    the source-parameter column (the 3-tuple contract callers rely on)."""
    return [(h, v, e) for h, v, e, _src in _site_cells(site, errors)]


# --------------------------------------------------------------------------
@dataclass
class BatchTable:
    headers: list[str]                 # column order (union across all rows)
    rows: list[dict]                   # each: sample, site, label, model, cells{header:(v,e)}, pop
    notes: list[str] = field(default_factory=list)
    error_method: str = "covariance"
    #: named ratios of tagged fits (N3): {sample, name, description, value,
    #: err, basis} per defined ratio; written to ratios.csv + the report
    ratios: list[dict] = field(default_factory=list)


def _errors_for(entry: FitEntry, method: str, n_mc: int, seed: int,
                progress=None) -> tuple[Recipe, dict, dict]:
    """Return (fitted recipe, {(site,param):err}, quant table). Always does one
    covariance fit (best fit + populations); for 'montecarlo' the parameter
    errors are replaced by the bootstrap σ. The quant table's family block
    (N3) takes the matching basis: the full covariance of that fit, or
    the per-trial integrals of the Monte-Carlo run."""
    rec = Recipe.from_dict(entry.recipe)
    fr = fitmod.fit(rec, entry.ppm, entry.amp, window_ppm=entry.window)
    errors = {(i, pn): p.stderr
              for i, s in enumerate(rec.sites) for pn, p in s.params.items()}
    mc = None
    if method == "montecarlo":
        mc = autofit.monte_carlo_errors(
            rec, entry.ppm, entry.amp, window_ppm=entry.window,
            n_trials=n_mc, seed=seed, progress=progress, parallel=True)
        for mp in mc.params:
            errors[(mp.site, mp.param)] = mp.std
    if mc is not None:
        quant = quantmod.quantify(rec, window_ppm=entry.window, mc=mc)
    else:
        quant = quantmod.quantify(
            rec, window_ppm=entry.window,
            uvars=fitmod.amplitude_uvars(fr.lmfit_result, rec),
            lmfit_result=fr.lmfit_result)
    return rec, errors, quant


def build_table(entries: list[FitEntry], error_method: str = "covariance",
                n_mc: int = 200, seed: int = 0, progress=None,
                should_stop=None) -> BatchTable:
    """Refit every entry, compute errors + populations, and assemble the table."""
    rows: list[dict] = []
    headers: list[str] = []
    ratios: list[dict] = []
    for k, e in enumerate(entries):
        if should_stop is not None and should_stop():
            break
        rec, errors, quant = _errors_for(e, error_method, n_mc, seed)
        qrows = {r["site"]: r for r in quant["rows"]}
        for i, s in enumerate(rec.sites):
            sdict = {"model": s.model, "label": s.label,
                     "params": {pn: {"value": p.value, "stderr": p.stderr}
                                for pn, p in s.params.items()}}
            perr = {pn: errors.get((i, pn)) for pn in sdict["params"]}
            site_cells = _site_cells(sdict, perr)
            cells = {h: (v, err) for h, v, err, _src in site_cells}
            for h in cells:
                if h not in headers:
                    headers.append(h)
            qr = qrows.get(f"s{i}", {})
            # † fixed · ‡ at a bound · § linked, derived from the refitted
            # recipe's own Params (paramstatus): one status per column from
            # the parameter it comes from, the population's from the amplitude
            ascale = paramstatus.amplitude_scale(rec)
            flags = {h: paramstatus.param_status(s.model, src, s.params[src], ascale)
                     for h, _v, _e, src in site_cells}
            names: dict[str, str] = {}
            for h, _v, _e, src in site_cells:
                names.setdefault(src, h)
            rows.append({
                "sample": e.sample, "site": f"s{i}",
                "label": s.label or s.model, "model": s.model,
                "cells": cells,
                "pop": (qr.get("fraction_pct"), qr.get("fraction_err_pct")),
                "flags": flags,
                "pop_flag": paramstatus.param_status(s.model, "amplitude",
                                                     s.params.get("amplitude"), ascale),
                "constraints": paramstatus.site_constraints(rec, i),
                "names": names,
            })
        # Σ family rows (N3): one per tagged family, empty parameter cells,
        # the population its summed fraction with the propagated error; the
        # defined named ratios go to table.ratios (ratios.csv / report)
        basis = quant.get("family_basis", "")
        for j, fam in enumerate(quant.get("families") or []):
            rows.append({
                "sample": e.sample, "site": f"f{j}",
                "label": f"Σ {fam['family']}", "model": "family",
                "cells": {},
                "pop": (fam.get("fraction_pct"), fam.get("fraction_err_pct")),
                "flags": {}, "pop_flag": None, "constraints": {}, "names": {},
            })
        for rt in quant.get("ratios") or []:
            if rt.get("defined") and rt.get("value") is not None:
                ratios.append({"sample": e.sample, "name": rt["name"],
                               "description": rt.get("description", ""),
                               "value": rt["value"], "err": rt.get("err"),
                               "basis": basis})
        if progress:
            progress(k + 1, len(entries))
    notes = homogeneity(entries)
    return BatchTable(headers=headers, rows=rows, notes=notes,
                      error_method=error_method, ratios=ratios)


# --------------------------------------------------------------------------
# formatting helpers

def _fmt(v, e) -> str:
    if v is None:
        return ""
    if e is not None and np.isfinite(e) and e > 0:
        return f"{v:.4g} ± {e:.2g}"
    return f"{v:.4g}"


def _slug(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", s).strip("_") or "fit"


def _all_columns(t: BatchTable) -> list[str]:
    return t.headers + ["pop (%)"]


def _flag(row: dict, h: str):
    """The non-free ParamStatus of a cell (the population's is the
    amplitude's), or None. Rows built before N5 carry no flags."""
    st = row.get("pop_flag") if h == "pop (%)" else (row.get("flags") or {}).get(h)
    # 'default' (held at the model default, paramstatus) is silent like free
    return st if (st is not None and st.kind not in ("free", "default")) else None


def _marked_kinds(t: BatchTable) -> set[str]:
    return {st.kind for r in t.rows for h in _all_columns(t)
            for st in [_flag(r, h)] if st is not None}


_LEGEND_WORD = {"fixed": "held fixed", "at_bound": "finished at a bound",
                "linked": "linked"}


def _legend(kinds: set[str], style: str = "text") -> str:
    """'† held fixed · ‡ finished at a bound · § linked' for the kinds
    present (LaTeX glyphs for style 'latex')."""
    glyph = ({"fixed": r"$\dagger$", "at_bound": r"$\ddagger$", "linked": r"$\S$"}
             if style == "latex" else paramstatus.MARK)
    return " · ".join(f"{glyph[k]} {_LEGEND_WORD[k]}"
                      for k in ("fixed", "at_bound", "linked") if k in kinds)


def _cell_text(row: dict, h: str) -> str:
    """``value ± err`` plus the status glyph -- the one path CSV-free
    renderings (LaTeX, Markdown) share; the CSV writes numbers unmarked and
    carries the status in its own ``<col> flag`` column."""
    if h == "pop (%)":
        txt = _fmt(*row["pop"])
    else:
        v, e = row["cells"].get(h, (None, None))
        txt = _fmt(v, e)
    st = _flag(row, h)
    if txt and st is not None:
        txt += " " + st.marker
    return txt


def _latex_cell(txt: str) -> str:
    txt = txt.replace("±", r"$\pm$")
    for k in ("fixed", "at_bound", "linked"):
        txt = txt.replace(" " + paramstatus.MARK[k], paramstatus.LATEX[k])
    return txt


def write_csv(t: BatchTable, path: Path) -> None:
    cols = _all_columns(t)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample", "site", "label", "model", *cols,
                    *[c + " err" for c in cols],
                    *[c + " flag" for c in cols]])
        for r in t.rows:
            vals, errs, flags = [], [], []
            for h in cols:
                if h == "pop (%)":
                    v, e = r["pop"]
                else:
                    v, e = r["cells"].get(h, (None, None))
                vals.append("" if v is None else f"{v:.6g}")
                errs.append("" if e is None else f"{e:.6g}")
                st = _flag(r, h)
                flags.append(st.csv_flag if st is not None else "")
            w.writerow([r["sample"], r["site"], r["label"], r["model"],
                        *vals, *errs, *flags])


def _n_sites(t: BatchTable) -> int:
    """Real fitted sites: the Σ family rows (model 'family') do not count."""
    return sum(1 for r in t.rows if r.get("model") != "family")


def write_ratios_csv(t: BatchTable, path: Path) -> None:
    """``ratios.csv`` -- one row per (sample, named ratio) with the error
    basis it was propagated on (N3)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample", "name", "description", "value", "err", "basis"])
        for r in t.ratios:
            w.writerow([r["sample"], r["name"], r.get("description", ""),
                        "" if r.get("value") is None else f"{r['value']:.6g}",
                        "" if r.get("err") is None else f"{r['err']:.6g}",
                        r.get("basis", "")])


def write_latex(t: BatchTable, path: Path) -> None:
    cols = _all_columns(t)
    lines = [r"% LARMOR batch publication table",
             r"\begin{table}[htbp]\centering",
             r"\caption{Fitted parameters (%s errors).}" % t.error_method,
             r"\begin{tabular}{ll" + "r" * len(cols) + "}",
             r"\hline"]
    header = " & ".join(["Sample", "Site"] + [c.replace("_", r"\_")
                                              .replace("²", r"$^2$")
                                              .replace("√", r"$\sqrt{~}$")
                                              for c in cols]) + r" \\"
    lines += [header, r"\hline"]
    for r in t.rows:
        cells = [_latex_cell(_cell_text(r, h)) for h in cols]
        lines.append(" & ".join([r["sample"].replace("_", r"\_"),
                                 r["label"].replace("_", r"\_")] + cells) + r" \\")
    lines.append(r"\hline")
    marked = _marked_kinds(t)
    if marked:      # one generic legend row; the detail is in table.csv / report.md
        lines.append(r"\multicolumn{" + str(2 + len(cols)) + r"}{l}{\footnotesize "
                     + _legend(marked, "latex")
                     + r" --- bounds and expressions in table.csv and report.md} \\")
    lines += [r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _markdown_table(t: BatchTable) -> str:
    cols = _all_columns(t)
    head = "| Sample | Site | Model | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (3 + len(cols))
    out = [head, sep]
    for r in t.rows:
        cells = [_cell_text(r, h) for h in cols]
        out.append(f"| {r['sample']} | {r['label']} | {r['model']} | "
                   + " | ".join(cells) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------
# per-fit overlay figure (data + model + components + residual)

def render_overlay(entry: FitEntry, recipe: Recipe, path: Path) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from larmor import engine

    try:
        x, total, per = engine.simulate(recipe, exp_ppm=entry.ppm)
    except Exception:
        return False
    total = np.asarray(total, float)
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.6, 4.2), sharex=True,
                                  gridspec_kw={"height_ratios": [4, 1],
                                               "hspace": 0.05})
    ax.plot(entry.ppm, entry.amp, color="#222", lw=1.0, label="experiment")
    ax.plot(entry.ppm, total, color="#c0392b", lw=1.3, ls=(0, (4, 2)),
            label="model")
    from larmor.figures import site_color
    for i, ys in enumerate(per):
        ax.fill_between(entry.ppm, np.asarray(ys, float),
                        color=site_color(i), alpha=0.18)
    ax.set_xlim(entry.ppm.max(), entry.ppm.min())
    ax.set_yticks([])
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"{entry.sample}  ·  {entry.nucleus}", fontsize=9)
    axr.plot(entry.ppm, entry.amp - total, color="#888", lw=0.7)
    axr.axhline(0, color="#ccc", lw=0.6)
    axr.set_xlim(entry.ppm.max(), entry.ppm.min())
    axr.set_yticks([])
    axr.set_xlabel(f"{entry.nucleus} shift (ppm)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------
@dataclass
class BatchResult:
    outdir: str
    files: list[str]
    n_fits: int
    n_sites: int
    error_method: str
    warnings: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        return (f"{self.n_fits} fits · {self.n_sites} sites · {self.error_method} "
                f"errors → {len(self.files)} files in {self.outdir}")


def run_batch(paths, outdir, *, error_method: str = "covariance", n_mc: int = 200,
              seed: int = 0, make_plots: bool = True,
              formats=("csv", "latex", "markdown"), progress=None,
              should_stop=None, acquisition_table: bool = True) -> BatchResult:
    """Full pipeline. `progress(stage, k, n)` is called for 'load'/'fit'/'plot'.
    ``acquisition_table`` adds Table S1 (``acquisition.csv`` / ``.tex`` and an
    '## Acquisition' section of report.md) from the fits' acquisition blocks
    -- nothing is written when no fit carries one (CSV / dmfit sources)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []

    entries, warnings = load_entries(paths)
    if not entries:
        raise ValueError("no usable fits: " + "; ".join(warnings))

    table = build_table(
        entries, error_method=error_method, n_mc=n_mc, seed=seed,
        progress=(lambda k, n: progress("fit", k, n)) if progress else None,
        should_stop=should_stop)

    # per-fit refit recipes (rebuild once more for the plots, cheap vs the fit)
    figdir = outdir / "figures"
    plot_links: dict[str, str] = {}
    if make_plots:
        figdir.mkdir(exist_ok=True)
        for k, e in enumerate(entries):
            rec = Recipe.from_dict(e.recipe)
            try:
                fitmod.fit(rec, e.ppm, e.amp, window_ppm=e.window)
            except Exception:
                pass
            fp = figdir / f"{_slug(e.sample)}.png"
            if render_overlay(e, rec, fp):
                plot_links[e.sample] = f"figures/{fp.name}"
                files.append(str(fp))
            if progress:
                progress("plot", k + 1, len(entries))

    if "csv" in formats:
        p = outdir / "table.csv"; write_csv(table, p); files.append(str(p))
        if table.ratios:
            p = outdir / "ratios.csv"; write_ratios_csv(table, p); files.append(str(p))
    if "latex" in formats:
        p = outdir / "table.tex"; write_latex(table, p); files.append(str(p))
    # Table S1: the acquisition blocks the fits carry (a re-read for a Bruker
    # source without a stored block; nothing for CSV / dmfit sources)
    acq_table = None
    acq_para = ""
    if acquisition_table:
        blocks, spin = [], {}
        for e in entries:
            b = acquisition.block_for_recipe(e.recipe)
            if b:
                blocks.append(b)
                spin[b.get("expno_path")] = (e.recipe.get("spin_rate_Hz"),
                                             e.recipe.get("mas_uncertain"))
            else:
                warnings = list(warnings) + [f"no acquisition record for {e.sample}"]
        if blocks:
            acq_table = acquisition.table(blocks, spin_rates=spin)
            acq_para = acquisition.paragraph(blocks, spin_rates=spin)
            if "csv" in formats:
                p = outdir / "acquisition.csv"
                p.write_text(acquisition.table_csv(acq_table), encoding="utf-8")
                files.append(str(p))
            if "latex" in formats:
                p = outdir / "acquisition.tex"
                p.write_text(acquisition.table_latex(
                    acq_table, caption="Acquisition parameters."), encoding="utf-8")
                files.append(str(p))
    if "markdown" in formats:
        p = outdir / "report.md"
        _write_report(p, entries, table, plot_links, warnings, acq=acq_table,
                      acq_paragraph=acq_para)
        files.append(str(p))

    n_sites = _n_sites(table)
    return BatchResult(outdir=str(outdir), files=files, n_fits=len(entries),
                       n_sites=n_sites, error_method=error_method,
                       warnings=warnings + table.notes)


def _constraint_lines(table: BatchTable) -> list[str]:
    """One Markdown bullet per sample -- ``**glassA** — fixed: gl (BO3) ·
    at a bound: dCS/FWHM (ppm) (BO3) lower bound 8 · linked: —`` -- from the
    rows' derived ``constraints`` (paramstatus.site_constraints); samples
    with nothing to declare are left out, so an unconstrained batch has no
    section."""
    per_sample: dict[str, list[dict]] = {}
    for r in table.rows:
        per_sample.setdefault(r["sample"], []).append(r)
    out = []
    for sample, rows in per_sample.items():
        fixed, at_bound, linked = [], [], []
        for r in rows:
            c = r.get("constraints") or {}
            names = r.get("names") or {}
            lab = r["label"]
            fixed += [f"{names.get(pn, pn)} ({lab})" for pn in c.get("fixed", [])]
            at_bound += [f"{names.get(pn, pn)} ({lab}) "
                         f"{'lower' if side == 'min' else 'upper'} bound {bound:.4g}"
                         for pn, side, bound in c.get("at_bound", [])]
            linked += [f"{names.get(pn, pn)} ({lab}) = {expr}"
                       for pn, expr in c.get("linked", [])]
        if not (fixed or at_bound or linked):
            continue
        out.append(f"- **{sample}** — fixed: {', '.join(fixed) or '—'} · "
                   f"at a bound: {', '.join(at_bound) or '—'} · "
                   f"linked: {', '.join(linked) or '—'}")
    return out


def _write_report(path: Path, entries, table: BatchTable, plot_links, warnings,
                  acq=None, acq_paragraph: str = ""):
    from datetime import date

    method = {"covariance": "covariance matrix (lmfit)",
              "montecarlo": "Monte-Carlo (parametric bootstrap)"}.get(
        table.error_method, table.error_method)
    lines = [
        "# LARMOR batch fit report",
        "",
        f"*{len(entries)} fits · {_n_sites(table)} sites · generated "
        f"{date.today().isoformat()}*",
        "",
        "## Fits", "",
    ]
    nuclei = sorted({e.nucleus for e in entries})
    fields_ = sorted({round(e.larmor_MHz, 1) for e in entries if e.larmor_MHz})
    lines.append(f"- **Nucleus:** {', '.join(nuclei) or '—'}")
    lines.append(f"- **Larmor:** {', '.join(f'{f:g}' for f in fields_)} MHz")
    lines.append(f"- **Errors:** {method}")
    lines.append("")
    for n in table.notes:
        lines.append(f"> {n}")
    if table.notes:
        lines.append("")
    errors_para = ("Errors are ± one standard error. Population % is the integrated "
                   "area over the fit window (first-order amplitude error). "
                   "`table.csv` / `table.tex` hold the same data.")
    marked = _marked_kinds(table)
    if marked:
        errors_para += (" Marked values: " + _legend(marked, "text")
                        + " — the bound or expression of each is listed under "
                          "*Constraints* below and in the `… flag` columns of "
                          "`table.csv`.")
    if _n_sites(table) != len(table.rows):
        errors_para += (" Family rows (Σ) sum their lines; their errors "
                        "propagate the fit's covariance, amplitudes and "
                        "lineshape parameters (covariance method), or are "
                        "the spread of per-trial sums "
                        "(Monte-Carlo), never a quadrature of independent "
                        "errors.")
    lines += ["## Table", "", _markdown_table(table), "", errors_para, ""]
    if table.ratios:
        lines += ["## Named ratios", "",
                  "| Sample | Ratio | Definition | Value | Error basis |",
                  "|---|---|---|---|---|"]
        for r in table.ratios:
            lines.append(f"| {r['sample']} | {r['name']} | {r.get('description', '')} "
                         f"| {_fmt(r.get('value'), r.get('err'))} | {r.get('basis', '')} |")
        lines += ["", "`ratios.csv` holds the same rows.", ""]
    constraints = _constraint_lines(table)
    if constraints:
        lines += ["## Constraints", "",
                  "Per sample: parameters held fixed, parameters that finished "
                  "at a bound (the value shown IS the bound), and linked "
                  "parameters with their expression.", ""] + constraints + [""]
    if plot_links:
        lines += ["## Fits (overlays)", ""]
        for e in entries:
            if e.sample in plot_links:
                lines.append(f"### {e.sample}")
                lines.append("")
                lines.append(f"![{e.sample}]({plot_links[e.sample]})")
                lines.append("")
    if acq is not None:
        # Table S1: the paragraph with ranges, the table with varying columns
        # in bold, and the one-line verdict a referee looks for
        lines += ["## Acquisition", ""]
        if acq_paragraph:
            lines += [acq_paragraph, ""]
        lines += [acquisition.table_markdown(acq), ""]
        var = acq.varying_headers()
        lines.append("Parameters that vary across the series: " + ", ".join(var) + "."
                     if var else
                     "All acquisition parameters are identical across the series.")
        lines.append("")
    if warnings:
        lines += ["## Load notes", ""] + [f"- {w}" for w in warnings] + [""]
    path.write_text("\n".join(lines), encoding="utf-8")
