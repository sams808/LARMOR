"""Export a fit in several formats: text, CSV, JSON recipe, and dmfit .fxmla.

- text  : columns ppm, experiment, model, one column per component — for
          plotting elsewhere (Origin, matplotlib, gnuplot).
- csv   : the parameter table (line, model, parameter, value, ± error,
          min, max, link, vary, at_bound) — for a paper's supporting
          information. ``vary`` is True/False as stored; ``at_bound`` reads
          ``min`` / ``max`` when a free value sits at its effective bound
          (larmor.paramstatus, the fit's own rule) and is blank otherwise.
- json  : the LARMOR recipe (via Recipe.save) — the reproducible unit.
- fxmla : a dmfit-compatible file, so a fit made in LARMOR opens in dmfit
          (the σ = sCZ_CQ/2 convention is inverted on the way out).
- curves: the publication-bundle CSV (``export_curves_csv``, not in FORMATS):
          the experiment exactly as fitted on its own ppm axis, model,
          residual and one column per component, with a ``# key=value``
          header that reopens in LARMOR as a spectrum.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from larmor import paramstatus
from larmor.recipe import Recipe

SCZ_FROM_SIGMA = 2.0            # dmfit sCZ_CQ = 2 × mrsimulator σ (Phase 0)


# --------------------------------------------------------------------------
def curve_table(recipe: Recipe, exp_ppm: np.ndarray, exp_amp: np.ndarray, *,
                on_experiment_axis: bool = False, site_prefix: bool = False,
                ) -> tuple[list[str], list[np.ndarray]]:
    """The curves of a fit as ``(labels, columns)``: ppm, experiment, model,
    residual (= experiment - model), then one column per site.

    ``on_experiment_axis=False`` (export_text's layout): the MODEL axis
    (``engine.simulate``'s, a Czjzek kernel axis covering the data) with the
    experiment interpolated onto it. ``True``: the EXPERIMENTAL axis sorted
    ascending (``argsort(kind="stable")``), the experiment never interpolated
    or otherwise altered, and the model/components brought onto it with the
    same ``np.interp`` call ``fit.fit`` uses for its RMSD -- so a file of
    these columns reproduces ``Recipe.fit_rmsd``. ``site_prefix`` names the
    components ``s<i>_<label>`` (pandas-friendly, joins onto the batch table's
    ``site`` column) instead of the bare label."""
    from larmor import engine

    exp_ppm = np.asarray(exp_ppm, float)
    exp_amp = np.asarray(exp_amp, float)
    x_model, total, per_site = engine.simulate(recipe, exp_ppm=exp_ppm)
    names = [s.label or f"site{i}" for i, s in enumerate(recipe.sites)]
    if site_prefix:
        names = [f"s{i}_{n}" for i, n in enumerate(names)]
    if on_experiment_axis:
        order = np.argsort(exp_ppm, kind="stable")
        x = exp_ppm[order]
        experiment = exp_amp[order]
        model = np.interp(x, x_model, total)
        comps = [np.interp(x, x_model, np.asarray(y, float)) for y in per_site]
    else:
        x = x_model
        experiment = np.interp(x, exp_ppm, exp_amp)
        model = total
        comps = list(per_site)
    residual = experiment - model
    return (["ppm", "experiment", "model", "residual", *names],
            [x, experiment, model, residual, *comps])


def export_text(recipe: Recipe, exp_ppm: np.ndarray, exp_amp: np.ndarray,
                path: str | Path) -> str:
    """Whitespace columns: ppm, experiment, model, per-component curves."""
    labels, cols = curve_table(recipe, exp_ppm, exp_amp)
    lines = ["# " + "\t".join(labels)]
    for row in zip(*cols):
        lines.append("\t".join(f"{v:.6g}" for v in row))
    text = "\n".join(lines) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    return text


def export_curves_csv(recipe: Recipe, exp_ppm: np.ndarray, exp_amp: np.ndarray,
                      path: str | Path, *, raw: np.ndarray | None = None,
                      header: dict | None = None) -> dict:
    """The publication-bundle curves file: ``ppm, experiment,
    [experiment_raw,] model, residual, s0_<label>, s1_<label> …`` on the
    experimental axis (ascending). ``ppm``, ``experiment`` and
    ``experiment_raw`` are written with ``repr`` so they round-trip
    bit-exactly (the experiment is the array the fit saw, never re-derived);
    model, residual and components with ``.9g``. ``raw`` (the pre-baseline
    trace, same axis) adds the ``experiment_raw`` column. Header lines follow
    ``spectra.read_csv``'s ``# key=value`` convention -- sample, nucleus,
    larmor_MHz, spin_rate_Hz from the recipe plus every entry of ``header``
    (source_path, fit_window_ppm, processing, excluded…) -- so File ▸ Open
    reopens the file as the fitted spectrum. Returns the arrays written
    (``ppm``, ``experiment``, ``experiment_raw``, ``model``, ``residual``,
    ``components``, ``columns``) so a caller can compute its RMSD from
    exactly what is on disk."""
    import csv

    labels, cols = curve_table(recipe, exp_ppm, exp_amp,
                               on_experiment_axis=True, site_prefix=True)
    x, experiment, model, residual = cols[:4]
    comps = cols[4:]
    raw_col = None
    if raw is not None:
        order = np.argsort(np.asarray(exp_ppm, float), kind="stable")
        raw_col = np.asarray(raw, float)[order]
    meta = {"sample": recipe.sample or "", "nucleus": recipe.nucleus or "",
            "larmor_MHz": recipe.larmor_frequency_MHz,
            "spin_rate_Hz": recipe.spin_rate_Hz}
    meta.update(header or {})
    exact = [x, experiment] + ([raw_col] if raw_col is not None else [])
    approx = [model, residual, *comps]
    columns = (labels[:2] + (["experiment_raw"] if raw_col is not None else [])
               + labels[2:])
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("# LARMOR curves\n")
        for k, v in meta.items():
            f.write(f"# {k}={v}\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        for i in range(x.size):
            w.writerow([repr(float(c[i])) for c in exact]
                       + [format(float(c[i]), ".9g") for c in approx])
    return {"columns": columns, "ppm": x, "experiment": experiment,
            "experiment_raw": raw_col, "model": model, "residual": residual,
            "components": comps}


def export_csv_params(recipe: Recipe, path: str | Path) -> str:
    """The parameter table as CSV (one row per parameter). The trailing
    ``vary`` / ``at_bound`` columns say which values were held and which
    finished pinned at a bound (``min`` / ``max``); stderr is written as
    stored (a held value's 0.0 stays 0.0 -- ``vary`` explains it)."""
    rows = ["line,model,parameter,value,stderr,min,max,link,vary,at_bound"]
    ascale = paramstatus.amplitude_scale(recipe)
    for i, site in enumerate(recipe.sites):
        letter = _letter(i)
        for pname, p in site.params.items():
            rows.append(",".join([
                letter, site.model, pname,
                _num(p.value), _num(p.stderr),
                _num(p.min), _num(p.max),
                (p.expr or "").replace(",", ";"),
                str(bool(p.vary)),
                paramstatus.param_status(site.model, pname, p, ascale).side,
            ]))
    if recipe.fit_rmsd is not None:
        rows.append(f"# RMSD,{recipe.fit_rmsd:.6g}")
    text = "\n".join(rows) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    return text


def export_json(recipe: Recipe, path: str | Path) -> None:
    recipe.save(path)


def _letter(i: int) -> str:
    from larmor.cellparse import index_to_letter

    return index_to_letter(i)


def _num(v) -> str:
    return "" if v is None else f"{v:.8g}"


# --------------------------------------------------------------------------
def export_fxmla(recipe: Recipe, exp_ppm: np.ndarray, exp_amp: np.ndarray,
                 path: str | Path) -> str:
    """Write a .fxmla in the layout dmfit 20230120 writes itself: parameters
    flat under each <line>, no units on the quadrupolar values, the spin rate
    in Hz, and the spectrum as a CSDM JSON object (base64 float32) whose
    coordinates_offset is the first point's frequency. The earlier layout
    (values nested in <GaussLor>/<QUAD> with Unit="KHz", a SIMP spectrum,
    the spin rate in kHz) was read by dmfit 20230120 with CQ x 1.0583, the
    spectrum 41 ppm away and a spin rate of 26 Hz (audit20 15#3).

    czjzek / czjzek_d -> CzSimple, amorphous -> Amorphous, gauss_lor ->
    Gaus/Lor, gl_norm -> Gaus/Lor with its area and area fraction turned into
    a height and a height fraction. Amplitudes of CzSimple and Amorphous lines
    go through dmfit's line-area law (larmor.io.fxmla.DMFIT_AREA_C), so the
    import gives back the same peak. What has no dmfit equivalent is listed
    by fxmla_losses() and marked in the file."""
    freq = recipe.larmor_frequency_MHz or 1.0
    lines_xml = [_line_xml(recipe, site, i) for i, site in enumerate(recipe.sites)]
    header = (
        '<?xml version="1.0" encoding="utf-8" ?>\n'
        "<NMRFit>\n"
        "<FitParameters>\n"
        "\t<DMFitVersion>LARMOR-export</DMFitVersion>\n"
        "\t<FitMode>0</FitMode>\n"
        "\t<FitModeAsc>Fit 1D</FitModeAsc>\n"
        "\t<ComputeParam>\n"
        "\t\t<ShapeSize>32768</ShapeSize>\n"
        "\t\t<npasab>64</npasab>\n"
        "\t</ComputeParam>\n"
        "\t<Dimension>F2\n"
        f"\t\t<nucleus>{recipe.nucleus}</nucleus>\n"
        f"\t\t<frequency>{freq:.10g}</frequency>\n"
        f"\t\t<spinrate>{(recipe.spin_rate_Hz or 0.0):.10g}</spinrate>\n"
    )
    body = "".join(lines_xml)
    footer = "\t</Dimension>\n</FitParameters>\n"
    expdata = _csdm_block(recipe, exp_ppm, exp_amp, freq)
    text = header + body + footer + expdata + "</NMRFit>\n"
    Path(path).write_text(text, encoding="utf-8")
    return text


#: dmfit sCZ_CQ = 2 sigma (mrsimulator); dmfit's CQ box = 2 sCZ_CQ = 4 sigma
_EXACT = ("gauss_lor", "gl_norm", "czjzek", "czjzek_d", "amorphous")


def fxmla_losses(recipe: Recipe) -> list[str]:
    """What an .fxmla export of ``recipe`` does not carry: one entry per line
    whose model has no dmfit equivalent (written as a Gaus/Lor envelope) or
    whose line broadening has no dmfit parameter LARMOR can write."""
    out = []
    for i, s in enumerate(recipe.sites):
        name = s.label or f"line{i}"
        if s.model not in _EXACT:
            out.append(f"{name}: {s.model} exported as Gaus/Lor (an envelope)")
        elif s.model in ("czjzek", "czjzek_d", "amorphous") and \
                float(getattr(s.params.get("line_fwhm_ppm"), "value", 0.0) or 0.0) > 0.0:
            out.append(f"{name}: line broadening (line_fwhm_ppm) not written")
    return out


def _dmfit_amp(recipe: Recipe, site, model_name: str, cq_khz: float) -> float:
    """dmfit <amp> of a CzSimple / Amorphous line: the amp whose dmfit line
    area equals the area of the LARMOR line (fxmla.dmfit_line_area)."""
    from larmor.io.fxmla import dmfit_line_area, unit_peak_area

    a = float(site.params["amplitude"].value)
    per_amp = dmfit_line_area(model_name, 1.0, cq_khz, recipe.nucleus,
                              recipe.larmor_frequency_MHz)
    if not per_amp:
        return a
    return a * unit_peak_area(recipe, site) / per_amp


def _line_xml(recipe: Recipe, site, i: int) -> str:
    p = {k: v.value for k, v in site.params.items()}
    pos = p.get("isotropic_chemical_shift_ppm", 0.0)
    name = site.label or f"line{i}"
    t3, t4 = "\t\t\t", "\t\t"
    lost = [x for x in fxmla_losses(Recipe(sites=[site])) if x]
    note = "" if not lost else \
        "  <!-- LARMOR " + "; ".join(x.split(": ", 1)[1] for x in lost) + " -->"
    if site.model in ("czjzek", "czjzek_d"):
        sigma = p.get("sigma_Cq_MHz", 1.0)
        scz_khz = sigma * SCZ_FROM_SIGMA * 1000.0
        cq_khz = 2.0 * scz_khz
        d = float(p.get("czjzek_d", 5.0))        # dmfit's <d>; 5 for czjzek
        amp = _dmfit_amp(recipe, site, "CzSimple", cq_khz)
        return (
            f"{t4}<line>{note}\n"
            f"{t3}<ModelName>CzSimple</ModelName>\n"
            f"{t3}<Name>{name}</Name>\n"
            f"{t3}<amp>{amp:.10g}</amp>\n"
            f'{t3}<pos Unit="ppm">{pos:.10g}</pos>\n'
            f"{t3}<gl>0.5</gl>\n"
            f'{t3}<dCS Unit="ppm">{p.get("shift_fwhm_ppm", 10.0):.10g}</dCS>\n'
            f"{t3}<CQ>{cq_khz:.10g}</CQ>\n"
            f"{t3}<d>{d:g}</d>\n"
            f"{t3}<sCZ_CQ>{scz_khz:.10g}</sCZ_CQ>\n"
            f"{t3}<CQ_max>{cq_khz:.10g}</CQ_max>\n"
            f"{t4}</line>\n"
        )
    if site.model == "amorphous":
        cq_khz = p.get("Cq_MHz", 0.0) * 1000.0
        amp = _dmfit_amp(recipe, site, "Amorphous", cq_khz)
        return (
            f"{t4}<line>{note}\n"
            f"{t3}<ModelName>Amorphous</ModelName>\n"
            f"{t3}<Name>{name}</Name>\n"
            f"{t3}<amp>{amp:.10g}</amp>\n"
            f'{t3}<pos Unit="ppm">{pos:.10g}</pos>\n'
            f"{t3}<gl>{p.get('gl', 0.0):.10g}</gl>\n"
            f'{t3}<dCS Unit="ppm">{p.get("shift_fwhm_ppm", 0.0):.10g}</dCS>\n'
            f"{t3}<CQ>{cq_khz:.10g}</CQ>\n"
            f"{t3}<etaQ>{p.get('eta', 0.0):.10g}</etaQ>\n"
            f"{t3}<FWHM_CQ>{p.get('Cq_fwhm_MHz', 0.0) * 1000.0:.10g}</FWHM_CQ>\n"
            f"{t3}<FWHM_etaQ>{p.get('eta_fwhm', 0.0):.10g}</FWHM_etaQ>\n"
            f"{t4}</line>\n"
        )
    amp = p.get("amplitude", 1.0)
    wid = p.get("shift_fwhm_ppm", 10.0)
    gl = p.get("gl", 0.5)
    if site.model == "gl_norm":
        # area A and area fraction g -> height and height fraction: unit-area
        # Gaussian and Lorentzian of FWHM w peak at 2 sqrt(ln2/pi)/w and
        # 2/(pi w) (analytic.gl_unit_area)
        g_pk = 2.0 * np.sqrt(np.log(2.0) / np.pi) / wid
        l_pk = 2.0 / (np.pi * wid)
        height = amp * (gl * g_pk + (1.0 - gl) * l_pk)
        gl = amp * gl * g_pk / height if height else gl
        amp = height
    return (
        f"{t4}<line>{note}\n"
        f"{t3}<ModelName>Gaus/Lor</ModelName>\n"
        f"{t3}<Name>{name}</Name>\n"
        f"{t3}<amp>{amp:.10g}</amp>\n"
        f'{t3}<pos Unit="ppm">{pos:.10g}</pos>\n'
        f'{t3}<wid Unit="ppm">{wid:.10g}</wid>\n'
        f"{t3}<gl>{gl:.10g}</gl>\n"
        f"{t4}</line>\n"
    )


def _csdm_block(recipe: Recipe, exp_ppm: np.ndarray, exp_amp: np.ndarray,
                freq_MHz: float) -> str:
    """The spectrum as dmfit 20230120 writes it: a CSDM 1.0 object, one linear
    frequency dimension (coordinates_offset = first point in Hz, increment in
    Hz, origin_offset = the Larmor frequency), base64 float32 intensities."""
    import base64
    import json

    ppm = np.asarray(exp_ppm, float)
    amp = np.asarray(exp_amp, float)
    order = np.argsort(ppm)[::-1]         # dmfit: descending ppm
    ppm, amp = ppm[order], amp[order]
    n = ppm.size
    hz = ppm * freq_MHz                   # ppm -> Hz from the Larmor frequency
    x0 = float(hz[0]) if n else 0.0
    dx = float((hz[-1] - hz[0]) / (n - 1)) if n > 1 else -1.0
    sample = recipe.sample or "exported from LARMOR"
    payload = {"csdm": {
        "version": "1.0",
        "read_only": False,
        "description": sample,
        "dimensions": [{
            "type": "linear", "count": int(n), "quantity_name": "Frequency",
            "increment": f"{dx:.12g} Hz",
            "coordinates_offset": f"{x0:.12g} Hz",
            "origin_offset": f"{freq_MHz:.12g} MHz",
            "label": f"{recipe.nucleus} - Frequency"}],
        "dependent_variables": [{
            "type": "internal", "name": "NMR Spectrum", "encoding": "base64",
            "numeric_type": "float32", "quantity_type": "scalar",
            "components": [base64.b64encode(
                amp.astype("<f4").tobytes()).decode("ascii")]}]}}
    text = json.dumps(payload, indent="\t")
    # a JSON string may hold '<' or '&' (a sample name); escape them so the
    # file stays well-formed XML
    text = text.replace("&", "\\u0026").replace("<", "\\u003c")
    return f"<ExpData>\n<Data>\n{text}\n</Data>\n</ExpData>\n"


# --------------------------------------------------------------------------
FORMATS = {
    "text (.txt)": ("txt", export_text),
    "parameters (.csv)": ("csv", export_csv_params),
    "LARMOR recipe (.json)": ("json", export_json),
    "dmfit (.fxmla)": ("fxmla", export_fxmla),
}
