"""Reader for dmfit .fxmla fit files, and conversion to LARMOR recipes.

A .fxmla file is XML holding:
  - <FitParameters>: per-dimension list of <line> elements, each one lineshape
    model (CzSimple = simple Czjzek, "Gaus/Lor", "ss band", ...) with parameters
    carrying optional Unit= and Fix= attributes,
  - <ExpData>: the experimental spectrum inlined as a dmfit "SIMP" ASCII block.

Czjzek width convention (established empirically in Phase 0 against
CaAlGlass.fxmla, RMSD minimum sharply at exactly 1/2):

    mrsimulator CzjzekDistribution sigma [MHz] = dmfit sCZ_CQ [kHz] / 2000

dmfit also stores CQ = 2 * sCZ_CQ (the mode of the |Cq| distribution) and
CQ_max as a derived duplicate of CQ.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from larmor.recipe import Param, Recipe, SiteModel, sha256_of
from larmor.models.quadrupolar import AMORPH_CQ_MAX


@dataclass
class DmfitParam:
    value: float
    unit: str | None = None
    fix_flag: bool = False  # dmfit's Fix="*" attribute, stored verbatim


@dataclass
class DmfitLine:
    model_name: str
    model_nb: int | None
    name: str
    params: dict[str, DmfitParam] = field(default_factory=dict)


@dataclass
class DmfitDimension:
    label: str               # "F2", "F1"
    nucleus: str
    frequency_MHz: float
    spin_rate: float | None
    lines: list[DmfitLine] = field(default_factory=list)


@dataclass
class DmfitSpectrum:
    header: dict[str, float]
    amplitude: np.ndarray        # real part; imaginary column is stored separately
    imaginary: np.ndarray

    @property
    def ppm(self) -> np.ndarray:
        """Frequency axis in ppm, dmfit SIMP convention: (X0 + i*dX - Sr)/Sf."""
        h = self.header
        n = int(h["NP"])
        if "dX" in h:
            freq = h["X0"] + np.arange(n) * h["dX"]
        else:  # older SIMP blocks: X0 is the left edge, SW spans the axis
            freq = h["X0"] - np.arange(n) * (h["SW"] / n)
        return (freq - h.get("Sr", 0.0)) / h["Sf"]


@dataclass
class DmfitFile:
    path: str
    version: str
    fit_mode: str                    # e.g. "Fit 1D", "MQMAS"
    dimensions: list[DmfitDimension]
    spectrum: DmfitSpectrum | None
    comment: str = ""

    @property
    def is_2d(self) -> bool:
        return "NI" in (self.spectrum.header if self.spectrum else {})


# --------------------------------------------------------------------------
def read(path: str | Path) -> DmfitFile:
    """Parse a dmfit .fxmla file. Read-only; never modifies the source.

    Handles both generations of the format: the classic all-XML file (SIMP
    ASCII spectrum in ``<ExpData><Data>``), and the newer dmfit export
    (seen from dmfit #20230120) whose ``<ExpData><Data>`` holds a **CSDM
    JSON** block instead — base64 float32 spectrum plus the full Bruker
    metadata verbatim. That metadata (audit trails, acqus) is full of raw
    unescaped ``<...>`` tokens, so the newer files are NOT well-formed XML
    and a strict parse raises ParseError; ``_read_lenient`` then extracts
    the (well-formed) ``<FitParameters>`` island and the JSON payload
    separately, so a fit dmfit itself wrote today still imports."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return _read_lenient(path, text)

    fitparams = root.find("FitParameters")
    version, fit_mode, dimensions = _parse_fitparameters(fitparams)

    data_txt = (root.findtext("ExpData/Data") or "").strip()
    if data_txt.startswith("{"):
        # dmfit 20230120 writes the spectrum as CSDM JSON; a file without raw
        # Bruker text in it is well-formed XML and arrives here (audit20 15#6)
        import json as _json
        try:
            spectrum, comment = _spectrum_from_csdm(_json.loads(data_txt))
        except Exception:
            spectrum, comment = None, ""
        return DmfitFile(
            path=str(path), version=version, fit_mode=fit_mode,
            dimensions=dimensions, spectrum=spectrum, comment=str(comment),
        )
    spectrum = _parse_simp_block(root)
    comment = spectrum.header.pop("_comment", "") if spectrum else ""

    return DmfitFile(
        path=str(path), version=version, fit_mode=fit_mode,
        dimensions=dimensions, spectrum=spectrum, comment=str(comment),
    )


def _parse_fitparameters(fitparams: ET.Element):
    """(version, fit_mode, dimensions) from a parsed <FitParameters> element —
    shared by the strict and lenient read paths."""
    version = fitparams.findtext("DMFitVersion", default="")
    fit_mode = fitparams.findtext("FitModeAsc", default="")

    dimensions = []
    for dim_el in fitparams.findall("Dimension"):
        label = (dim_el.text or "").strip()
        spin_rate_txt = dim_el.findtext("spinrate")
        dim = DmfitDimension(
            label=label,
            nucleus=dim_el.findtext("nucleus", default=""),
            frequency_MHz=float(dim_el.findtext("frequency", default="0")),
            spin_rate=float(spin_rate_txt) if spin_rate_txt else None,
        )
        for line_el in dim_el.findall("line"):
            model_nb_txt = line_el.findtext("ModelNb")
            line = DmfitLine(
                model_name=line_el.findtext("ModelName", default=""),
                model_nb=int(model_nb_txt) if model_nb_txt else None,
                name=line_el.findtext("Name", default="") or "",
            )
            # every leaf element with a float-parsable text is a parameter.
            # dmfit .fxmla nests params one level under groups; the flatter
            # .fxml (fit-parameters-only export) lists them directly under
            # <line> -- handle both by treating any leaf (childless) element as
            # a parameter and descending into any element that has children.
            def _collect(el):
                if el.tag in ("ModelName", "ModelNb", "Name"):
                    return
                kids = list(el)
                if kids:
                    for kid in kids:
                        _collect(kid)
                    return
                try:
                    value = float((el.text or "").strip())
                except (ValueError, TypeError):
                    return
                # .fxmla marks fitted params Fix="*"; the flat .fxml uses Fit="*"
                line.params[el.tag] = DmfitParam(
                    value=value, unit=el.get("Unit"),
                    fix_flag=el.get("Fix") == "*" or el.get("Fit") == "*",
                )

            for group in line_el:
                _collect(group)
            dim.lines.append(line)
        dimensions.append(dim)

    return version, fit_mode, dimensions


def _read_lenient(path: Path, text: str) -> DmfitFile:
    """Fallback for a dmfit file that is not well-formed XML as a whole (the
    newer CSDM-JSON ``<ExpData>`` embeds raw Bruker audit text with bare
    ``<``/``>``): parse the two islands separately — ``<FitParameters>`` is
    always clean XML, and the ``<Data>`` payload is valid JSON (JSON strings
    are perfectly happy holding '<'; only the XML wrapper ever chokes)."""
    import json as _json
    import re as _re

    m = _re.search(r"<FitParameters>.*?</FitParameters>", text, _re.DOTALL)
    if not m:
        raise ValueError(f"{path.name}: no <FitParameters> block found")
    version, fit_mode, dimensions = _parse_fitparameters(ET.fromstring(m.group(0)))

    spectrum, comment = None, ""
    md = _re.search(r"<Data>\s*(\{.*\})\s*</Data>", text, _re.DOTALL)
    if md:
        try:
            spectrum, comment = _spectrum_from_csdm(_json.loads(md.group(1)))
        except Exception:
            spectrum = None                # fit params still usable without it

    return DmfitFile(
        path=str(path), version=version, fit_mode=fit_mode,
        dimensions=dimensions, spectrum=spectrum, comment=comment,
    )


def _spectrum_from_csdm(payload: dict) -> tuple[DmfitSpectrum, str]:
    """A DmfitSpectrum from dmfit's CSDM-JSON <Data> payload (1D linear
    frequency dimension, base64 float32 components). The ppm axis maps onto
    the existing SIMP header convention ((X0 + i*dX - Sr)/Sf) by storing
    X0 = coordinates_offset [Hz], dX = increment [Hz], Sf = origin_offset
    [MHz], Sr = 0 — Hz/MHz = ppm relative to the origin offset, exactly how
    TopSpin's own axis is defined."""
    import base64

    cs = payload["csdm"]
    dim = cs["dimensions"][0]
    dv = cs["dependent_variables"][0]

    def _qty(s: str, unit: str) -> float:
        v, u = s.split()
        if u.lower() != unit.lower():
            raise ValueError(f"unexpected unit {u!r} (wanted {unit})")
        return float(v)

    n = int(dim["count"])
    x0 = _qty(dim["coordinates_offset"], "Hz")
    dx = _qty(dim["increment"], "Hz")
    sf = _qty(dim["origin_offset"], "MHz")
    if dv.get("encoding") != "base64":
        raise ValueError(f"unsupported CSDM encoding {dv.get('encoding')!r}")
    dtype = {"float32": "<f4", "float64": "<f8"}[dv.get("numeric_type", "float32")]
    comp = dv["components"][0]
    amp = np.frombuffer(base64.b64decode(comp), dtype=dtype).astype(float)
    if amp.size != n:
        raise ValueError(f"CSDM component length {amp.size} != count {n}")
    header = {"NP": float(n), "X0": x0, "dX": dx, "Sf": sf, "Sr": 0.0}
    return (DmfitSpectrum(header=header, amplitude=amp,
                          imaginary=np.zeros(n)),
            str(cs.get("description", "")))


def _parse_simp_block(root: ET.Element) -> DmfitSpectrum | None:
    data_el = root.find("ExpData/Data")
    if data_el is None or not data_el.text:
        return None
    header: dict[str, float] = {}
    rows: list[tuple[float, float]] = []
    in_data = False
    for raw in data_el.text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "DATA":
            in_data = True
            continue
        if not in_data:
            if "=" in line:
                key, _, val = line.partition("=")
                key, val = key.strip(), val.strip()
                if key.lower() == "comment":
                    header["_comment"] = val  # type: ignore[assignment]
                else:
                    try:
                        header[key] = float(val)
                    except ValueError:
                        pass
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    if not rows:
        return None
    arr = np.array(rows)
    return DmfitSpectrum(header=header, amplitude=arr[:, 0], imaginary=arr[:, 1])


# --------------------------------------------------------------------------
# dmfit -> LARMOR recipe conversion

#: The Phase 0 empirical convention: mrsimulator sigma = dmfit sCZ_CQ / 2.
SCZ_TO_SIGMA = 0.5

#: dmfit 20230120's CzSimple and Amorphous <amp> are not peak heights. The
#: integral of the line dmfit draws is
#:     C * amp * f(I) * (CQ / nu0)^2 * 1e6     (ppm x intensity)
#: with CQ = dmfit's <CQ> and nu0 in MHz and f(I) = [I(I+1) - 3/4] /
#: [I^2 (2I-1)^2], whatever dCS, lb, gl and, for Amorphous, etaQ and the
#: two distribution widths. Measured on dmfit's own per-line Ascii export
#: and saved parameters, read without LARMOR code
#: (paper/measurements/audit20/fix/m3/m3_amp_law.py/.log): CzSimple
#: 0.03851 over 42 whole lines of 27Al at 130.3 MHz and 11B at 160.5 MHz
#: (0.03848-0.03852), Amorphous 0.04314 over 12 lines of six 11B fits
#: (spread 5e-5). Below a second-order breadth f(I) CQ^2/nu0 of about
#: 100 Hz dmfit's own CzSimple line carries less area (0.0362 at 21 Hz),
#: which no constant follows. Until 0.17 the import used one height ratio
#: (CzSimple amp / 3.92) and one area factor (Amorphous 3.55 x amp), right
#: only near one CQ (audit20 15#1, 15#2).
DMFIT_AREA_C = {"CzSimple": 0.03851, "Amorphous": 0.04314}


def _second_order_factor(nucleus: str) -> float | None:
    """f(I) = [I(I+1) - 3/4] / [I^2 (2I-1)^2] of a half-integer quadrupolar
    nucleus; None otherwise."""
    from larmor.quantitativity import spin_of

    spin = spin_of(nucleus)
    if not spin or spin < 1.0 or abs(2 * spin - round(2 * spin)) > 1e-9 \
            or int(round(2 * spin)) % 2 == 0:
        return None
    return (spin * (spin + 1) - 0.75) / (spin * spin * (2 * spin - 1) ** 2)


def dmfit_line_area(model_name: str, amp: float, cq_khz: float, nucleus: str,
                    nu0_MHz: float) -> float | None:
    """Integral (ppm x intensity) of a dmfit CzSimple / Amorphous line of
    amplitude ``amp`` (see DMFIT_AREA_C); None when it cannot be formed."""
    f = _second_order_factor(nucleus)
    c = DMFIT_AREA_C.get(model_name)
    if f is None or c is None or not nu0_MHz or not cq_khz:
        return None
    return c * amp * f * (cq_khz / 1000.0 / nu0_MHz) ** 2 * 1e6


def unit_peak_area(recipe: Recipe, site: SiteModel) -> float:
    """Area (ppm x intensity) of ``site`` rendered at unit amplitude in
    ``recipe``'s nucleus, field and spin rate, on an axis wide enough for the
    whole line: 150 ppm plus 8 second-order breadths each side (a Czjzek
    line's |C_Q| runs to 10 sigma = 2.5 dmfit CQ), steps of a tenth of the
    narrowest width. The area of the 27Al example's widest line changes by
    6e-5 between 1000 and 3000 ppm half-widths."""
    import numpy as np

    from larmor import engine

    p = {k: v.value for k, v in site.params.items()}
    nu0 = recipe.larmor_frequency_MHz or 1.0
    cq = max(4.0 * float(p.get("sigma_Cq_MHz", 0.0)),
             float(p.get("Cq_MHz", 0.0)) + float(p.get("Cq_fwhm_MHz", 0.0)))
    f = _second_order_factor(recipe.nucleus) or 0.0
    breadth = f * cq ** 2 / nu0 / nu0 * 1e6                 # ppm
    pos = float(p.get("isotropic_chemical_shift_ppm", 0.0))
    half = 150.0 + 8.0 * breadth + 5.0 * float(p.get("shift_fwhm_ppm", 0.0))
    widths = [float(p.get(k, 0.0)) for k in ("shift_fwhm_ppm", "line_fwhm_ppm")]
    narrow = min([w for w in widths if w > 0.0] or [1.0])
    n = int(min(max(2.0 * half / (narrow / 10.0), 4000), 40000))
    x = np.linspace(pos - half, pos + half, n)
    probe = SiteModel(model=site.model, label="_probe",
                      params={k: Param(v.value) for k, v in site.params.items()})
    probe.params["amplitude"] = Param(1.0)
    r = Recipe(nucleus=recipe.nucleus,
               larmor_frequency_MHz=recipe.larmor_frequency_MHz,
               spin_rate_Hz=recipe.spin_rate_Hz, sites=[probe])
    _, _, per = engine.simulate(r, exp_ppm=x)
    return float(np.trapezoid(per[0], x))


def _areas_to_peaks(recipe: Recipe, areas: dict[int, float],
                    warnings: list[str]) -> None:
    """Set the amplitude of each site in ``areas`` (site index -> dmfit line
    area) to the peak height whose LARMOR line has that area."""
    for i, area in areas.items():
        s = recipe.sites[i]
        try:
            unit = unit_peak_area(recipe, s)
        except Exception as exc:  # noqa: BLE001 - import must not fail on a render
            warnings.append(
                f"line {s.label}: amplitude not converted from dmfit's ({exc}); "
                "refit the amplitudes")
            continue
        if unit > 0:
            s.params["amplitude"].value = area / unit


def to_recipe(dm: DmfitFile, dimension: int = 0) -> tuple[Recipe, list[str]]:
    """Convert one dimension of a parsed dmfit file to a LARMOR recipe.

    Returns (recipe, warnings). Lines with models LARMOR does not yet fit
    (spinning sidebands, exotic models) are reported in warnings, not dropped
    silently.
    """
    dim = dm.dimensions[dimension]
    warnings: list[str] = []
    recipe = Recipe(
        sample=dm.comment,
        source_kind="fxmla",
        source_path=dm.path,
        source_sha256=sha256_of(dm.path),
        nucleus=dim.nucleus,
        larmor_frequency_MHz=dim.frequency_MHz,
        spin_rate_Hz=_spin_rate_hz(dim.spin_rate),
    )
    if dm.fit_mode not in ("Fit 1D", ""):
        warnings.append(
            f"fit mode {dm.fit_mode!r}: only the 1D lineshape content is converted; "
            "2D methods (MQMAS, ...) are a Phase 2 feature"
        )

    areas: dict[int, float] = {}          # site index -> dmfit line area

    def _get(par: dict, key: str, default: float = 0.0) -> float:
        # dmfit 20230120 leaves out a parameter whose value is 0 (audit20 15#6)
        return float(par[key].value) if key in par else default

    def _amp(line, i):
        a = _get(line.params, "amp", 0.0)
        if a < 0:
            warnings.append(
                f"line {line.name or i} ({line.model_name}): dmfit amplitude "
                f"{a:g} is negative; LARMOR lines are positive, imported as {-a:g}")
        return abs(a)

    for i, line in enumerate(dim.lines):
        if line.model_name == "CzSimple":
            scz_khz = (_get(line.params, "sCZ_CQ") or _get(line.params, "CQ") / 2.0)
            params = {
                "isotropic_chemical_shift_ppm": Param(_get(line.params, "pos")),
                "sigma_Cq_MHz": Param(scz_khz * SCZ_TO_SIGMA / 1000.0, min=0.05),
                "shift_fwhm_ppm": Param(
                    abs(line.params["dCS"].value) if "dCS" in line.params else 10.0,
                    min=0.1,
                ),
                # dmfit's amp is converted to a peak height through its
                # line area once the site exists (DMFIT_AREA_C)
                "amplitude": Param(_amp(line, i), min=0.0),
            }
            model = "czjzek"
            # dmfit's <d> is Czjzek's dimensionality: d = 5 (the default) is
            # the plain czjzek model; anything else is LARMOR's czjzek_d
            d_par = line.params.get("d")
            if d_par is not None and abs(float(d_par.value) - 5.0) > 1e-6:
                d_val = min(max(float(d_par.value), 1.0), 5.0)
                model = "czjzek_d"
                params["czjzek_d"] = Param(d_val, vary=False, min=1.0, max=5.0)
                warnings.append(
                    f"CzSimple line {line.name or i}: d = {d_par.value:g} "
                    "imported as czjzek_d (general-d Czjzek)")
            site = SiteModel(model=model, label=line.name or f"CzSimple-{i}",
                             params=params)
            area = dmfit_line_area("CzSimple", params["amplitude"].value,
                                   2.0 * scz_khz, dim.nucleus, dim.frequency_MHz)
            if area is not None:
                areas[len(recipe.sites)] = area
                if model == "czjzek_d":
                    warnings.append(
                        f"CzSimple line {line.name or i}: the amplitude law is "
                        "measured at d = 5 only; refit the amplitude")
            recipe.sites.append(site)
        elif line.model_name == "Gaus/Lor":
            site = SiteModel(
                model="gauss_lor",
                label=line.name or f"GausLor-{i}",
                params={
                    "isotropic_chemical_shift_ppm": Param(_get(line.params, "pos")),
                    "shift_fwhm_ppm": Param(max(abs(_get(line.params, "wid", 0.1)), 0.1),
                                            min=0.1),
                    "amplitude": Param(_amp(line, i), min=0.0),
                    "gl": Param(line.params.get("gl", DmfitParam(1.0)).value,
                                vary=False, min=0.0, max=1.0),
                },
            )
            recipe.sites.append(site)
        elif line.model_name == "Amorphous":
            p = line.params
            lb = p.get("lb", DmfitParam(0.0))
            cq_khz = _get(p, "CQ")
            fwhm_khz = _get(p, "FWHM_CQ")
            if cq_khz / 1000.0 > AMORPH_CQ_MAX or fwhm_khz / 1000.0 > 3.0:
                warnings.append(
                    f"line {line.name or i} 'Amorphous': dmfit CQ {cq_khz:g} kHz / "
                    f"FWHM_CQ {fwhm_khz:g} kHz clamped to LARMOR's "
                    f"{AMORPH_CQ_MAX:g} / 3 MHz; refit")
            site = SiteModel(
                model="amorphous",
                label=line.name or f"Amorphous-{i}",
                params={
                    "isotropic_chemical_shift_ppm": Param(_get(p, "pos")),
                    # dmfit stores CQ and FWHM_CQ in kHz; LARMOR uses MHz
                    # bound shared with the model itself (was a bare 6.0
                    # here: raising the model's ceiling would have silently
                    # truncated imported dmfit Amorphous lines)
                    "Cq_MHz": Param(min(max(cq_khz / 1000.0, 0.05),
                                        AMORPH_CQ_MAX),
                                    min=0.05, max=AMORPH_CQ_MAX),
                    "eta": Param(min(max(_get(p, "etaQ"), 0.0), 1.0),
                                 min=0.0, max=1.0),
                    "Cq_fwhm_MHz": Param(min(fwhm_khz / 1000.0, 3.0),
                                         min=0.0, max=3.0),
                    "eta_fwhm": Param(p.get("FWHM_etaQ", DmfitParam(0.0)).value,
                                      min=0.0, max=1.0),
                    "shift_fwhm_ppm": Param(
                        abs(p.get("dCS", DmfitParam(0.0)).value), min=0.0),
                    # a negative dmfit lb narrows the line; LARMOR has no
                    # negative broadening, so it is 0 as the warning says
                    # (abs() turned it into a broadening)
                    "line_fwhm_ppm": Param(max(float(lb.value), 0.0), min=0.0),
                    "gl": Param(p.get("gl", DmfitParam(0.0)).value,
                                vary=False, min=0.0, max=1.0),
                    "amplitude": Param(_amp(line, i), min=0.0),
                },
            )
            area = dmfit_line_area("Amorphous", site.params["amplitude"].value,
                                   cq_khz, dim.nucleus, dim.frequency_MHz)
            if area is not None:
                areas[len(recipe.sites)] = area
            recipe.sites.append(site)
            if lb.value < 0:
                warnings.append(
                    f"line {i} 'Amorphous' at {_get(p, 'pos'):.1f} ppm: dmfit lb "
                    "was negative (resolution enhancement); imported as 0 -- refit "
                    "the line broadening if needed."
                )
        elif line.model_name == "ss band":
            warnings.append(
                f"line {i} ('ss band' at {line.params.get('pos', DmfitParam(0)).value:.1f} ppm) "
                "skipped: explicit sideband lines are handled by the simulation itself in LARMOR"
            )
        else:
            warnings.append(f"line {i} (model {line.model_name!r}) not yet supported, skipped")

    # dmfit's CzSimple / Amorphous amp sets the line's AREA (DMFIT_AREA_C);
    # render each such line once at unit peak and set the peak that gives
    # the same area, so populations match dmfit's own report
    if areas:
        _areas_to_peaks(recipe, areas, warnings)
        recipe.notes.append(
            f"{len(areas)} CzSimple/Amorphous line(s): dmfit amplitudes converted "
            "to peak heights through dmfit's line area "
            "(C x amp x f(I) x (CQ/nu0)^2 x 1e6)."
        )

    recipe.notes.append(
        f"imported from dmfit {dm.version} ({dm.fit_mode}); "
        f"Czjzek sigma = sCZ_CQ x {SCZ_TO_SIGMA} (Phase 0 convention)"
    )
    recipe.notes.extend(warnings)
    return recipe, warnings


def _spin_rate_hz(value: float | None) -> float:
    """dmfit stores spinrate sometimes in Hz, sometimes in kHz. Disambiguate."""
    if value is None:
        return 0.0
    return value * 1000.0 if value < 200 else value
