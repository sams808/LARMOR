# Tutorial 3 — The Plotting studio: publication figures from any experiment

*Time: ~20 minutes. Works with everything LARMOR can read: 1D spectra (zg,
echo), fits, 2D maps (MQMAS, HMQC, SQ-DQ), and series (saturation recovery,
REDOR).*

A LARMOR figure is a small JSON document — a **spec** — that describes what to
draw. Like the fit recipe, it references data by path and can be saved and
re-rendered identically later: when a reviewer asks for the same figure with
different axis limits eight months after submission, you edit two numbers and
re-export, instead of reconstructing a figure click by click.

## 1. Fastest path: the studio in the desktop app

```
larmor desktop
```

Load your data, then open **Plotting > Plotting studio…** (or
**Plot current spectrum…**, which seeds the studio with the loaded spectrum
and its fit if there is one). The **Template** dropdown offers named starting
points — a stacked series, a deconvolution grid, a composition trend, and so
on — each pre-filling the layout so you only add your traces. Edit, click
**Preview**, then **Export…** (one file in the format you pick — PNG at print
resolution, or SVG / PDF as vectors; `figures.export()` below writes all three at once — ready for the
journal). **Save spec…** and **Load spec…** round-trip the JSON. A figure
changed in the studio also stays in the **Workspaces** dock when the studio
closes (Enter or double-click reopens it) and is saved with **File > Save
project…**; a studio previewed and closed untouched leaves nothing behind.

## 2. Anatomy of a 1D spec

```json
{
  "kind": "1d",
  "style": "article-wide",
  "xlim": [150, -80],
  "traces": [
    {"recipe": "examples/pCABS2-4_27Al.recipe.json", "part": "experiment", "label": "experiment", "color": "black"},
    {"recipe": "examples/pCABS2-4_27Al.recipe.json", "part": "total", "label": "fit", "color": "crimson"},
    {"recipe": "examples/pCABS2-4_27Al.recipe.json", "part": "site", "site": 0, "label": "AlO$_4$", "linestyle": "--"},
    {"recipe": "examples/pCABS2-4_27Al.recipe.json", "part": "residual", "label": "residual", "offset": -260}
  ]
}
```

- `style` — `article` (single column), `article-wide`, `presentation`,
  `thesis`. Each is a complete font/linewidth/size bundle; switching styles
  regenerates the same figure for a different medium.
- `traces` pull from a spectrum file (`path`), a saved fit (`recipe` +
  `part`: `experiment`, `total`, `site`, `residual`), or inline arrays
  (`data`). `"part": "experiment"` is the spectrum the fit was made against,
  with the recipe's processing replayed: this recipe removes a constant
  baseline offset (Tutorial 1, §3), so a bare `path` trace of the same EXPNO
  would sit 6.6 % of the peak height below the fit.
- Every trace takes `scale`, `offset` (for stacked comparisons and offset
  residuals), and `normalize` (peak-normalize inside a ppm window, for
  comparing spectra acquired with different gains).
- Labels accept LaTeX: `"AlO$_4$"`, `"$^{27}$Al"`.

## 3. 2D maps (MQMAS, HMQC, SQ-DQ, ...)

```json
{
  "kind": "2d",
  "style": "thesis",
  "path": "examples/pCABS2-4/3620",
  "xlabel": "$^{27}$Al NMR shift (ppm)",
  "ylabel": "Isotropic dimension (ppm)",
  "levels": {"mode": "log", "n": 12},
  "proj_top": true, "proj_right": true,
  "overlay_top": [
    {"path": "examples/pCABS2-4/3616", "label": "zg", "normalize": true}
  ],
  "subproj": [
    {"f1": [55, 90], "label": "AlO$_4$", "scale": 1.0},
    {"f1": [20, 55], "label": "AlO$_5$", "scale": 0.5}
  ],
  "slopes": [{"slope": 1.0, "intercept": 0.0}],
  "annotation": "pCABS glass, 3QMAS"
}
```

The moves that make a 2D figure publishable, all declarative:

- Contour floor from the noise. If you don't set `levels.min_frac`, LARMOR
  measures the noise in the matrix edges and puts the lowest contour at ~8σ,
  so the noise floor is never contoured. `"mode": "log"` spaces the levels
  logarithmically (both weak and strong features visible).
- `overlay_top` draws any external 1D (e.g. the quantitative zg) over the
  2D's top projection — the standard panel for checking that an MQMAS
  projection is representative.
- `subproj` integrates an F1 band and plots it as an extra top trace:
  per-site projections.
- `slopes` draws diagonal/CS/QIS reference lines. `"negative": true` adds
  dashed red negative contours (phase-sensitive experiments, HMQC artifacts).

## 4. Series: saturation recovery and REDOR

```json
{"kind": "series", "mode": "satrec", "path": "C:/data/expno1901", "stretched": true}
```

Reads TopSpin's own `t1ints.txt`, plots the integrals on a log time axis, fits
a (stretched) exponential recovery, and annotates T₁ ± error (and β). If the
error is huge, believe it — it usually means the longest delay didn't reach
the plateau.

```json
{"kind": "series", "mode": "redor", "path": "C:/data/expno1901"}
```

Reads `redor.txt` (S₀/S pairs), converts to ΔS/S₀ against recoupling time from
the spinning speed in the file. Inline `data` with `x`/`y`/`yerr` works too,
for curves computed elsewhere; that hook exists so a SIMPSON simulation can be
overlaid directly.

## 5. From Python, for batch work

```python
from larmor import figures
spec = {...}                                  # same JSON as the app
figures.export(spec, "fig/pCABS2-4_fit")     # writes .png, .svg, .pdf
```

Because specs are plain dicts, a composition series is a for-loop that edits
one path per iteration. Save each spec next to its figure; together they are
what lets anyone regenerate the figure later.
