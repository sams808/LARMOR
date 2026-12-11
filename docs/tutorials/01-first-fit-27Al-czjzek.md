# Tutorial 1 — A first fit: ²⁷Al MAS spectrum of a glass

*Time: ~15 minutes. Everything used here ships with the repository: a ²⁷Al MAS
spectrum of a Ca-aluminoborosilicate glass (`examples/pCABS2-4/3616`, a Bruker
EXPNO) together with the dmfit fit that was originally made for it. Run the
commands from the repository root.*

This tutorial loads a spectrum, inspects an existing dmfit model, runs a fit,
and reads the uncertainties, which dmfit does not report.

## 1. Look before you fit

Open a terminal and activate the environment:

```
conda activate larmor
larmor info examples/pCABS2-4/3616
```

```
EXPNO: examples\pCABS2-4\3616
nucleus: 27Al   SFO1: 130.3230 MHz
pulse program: zg   TD: 2048   SW: 100000 Hz
MASR (acqus): 26000.0 Hz
title: 02/12/21 : conditions OK
```

A single-pulse ²⁷Al acquisition at 26 kHz MAS. The dmfit fit made for this
spectrum sits next to the processed data; LARMOR reads it directly:

```
larmor info examples/pCABS2-4/3616/pdata/1/1r.fxml
```

```
dmfit fit file (version 20200306, mode 'Fit 1D')
dimension F2: 27Al at 130.318 MHz, 3 lines
  [0] CzSimple   pos=64.10 ppm  sCZ_CQ=3508 kHz
  [1] CzSimple   pos=33.80 ppm  sCZ_CQ=3965 kHz
  [2] CzSimple   pos=3.88 ppm  sCZ_CQ=3020 kHz
```

Three `CzSimple` lines — dmfit's simple Czjzek distribution, the standard
model for a distribution of quadrupolar couplings in a disordered material.
The three positions (~64, ~34, ~4 ppm) are the classic AlO₄ / AlO₅ / AlO₆
coordination assignment.

## 2. The recipe

A LARMOR fit lives in a small, readable JSON "recipe": the model only, with
the data referenced by path and SHA-256 hash instead of copied. The shipped
`examples/pCABS2-4_27Al.recipe.json` was produced by importing the dmfit file
above (`larmor import <file.fxml> -o out.recipe.json` does the conversion).
Open it in any text editor; every parameter looks like:

```json
"sigma_Cq_MHz": { "value": 1.754, "stderr": null, "vary": true, "min": 0.05, "max": null, "expr": null }
```

The Czjzek width was converted with `sigma = sCZ_CQ / 2`: dmfit and
mrsimulator use conventions that differ by exactly a factor of two (see the
validation report for the numerical check).

## 3. The baseline, then the fit

This processed spectrum does not sit on zero. Away from the lines and the
spinning sidebands it runs at a constant −6.6 % of the peak height, across
the whole spectral width. A lineshape model has no baseline term, so a fit
of the spectrum as it is can only place its zero above the data and bend the
three lines to make up for it. The offset has to go first, and the recipe
records how:

```json
"processing": [ { "op": "baseline", "order": 0 } ]
```

an automatic polynomial baseline of order 0, that is, a constant (in the
app: **Process > Baseline > Polynomial (order 3)**, with the order set to 0
in the processing panel). The acquired files are not touched: the step is
replayed from the recipe every time the spectrum is loaded — by `larmor
fit`, by the desktop application and by every figure drawn from the recipe.

```
larmor fit examples/pCABS2-4_27Al.recipe.json --window 150 -80 --plot fit.png
```

The window `150 -80` (high ppm, low ppm) covers the central-transition region.
The first run builds the Czjzek simulation kernel (~15 s); after that,
iterations are milliseconds. The output starts with `replayed 1 processing
step(s) from the recipe` and the report ends with:

```
normalized RMSD: 0.0062
```

and `fit.png` shows the experiment (black), total fit (red), and each site's
contribution (dashed). Remove the `processing` step from a copy of the recipe
and fit again to see what the offset costs: RMSD 0.0458, seven times higher,
with every error bar of §4 several times wider.

## 4. Read the uncertainties

Look at each site's `stderr` fields in the updated recipe, or read them from
the fit report. On this dataset:

- The AlO₄ site is determined: δiso = 63.5 ± 0.1 ppm,
  σ(Cq) = 1.61 ± 0.03 MHz.
- The AlO₅ site is not: δiso = 24 ± 21 ppm, σ(Cq) = 0.4 ± 3.9 MHz — the
  errors are as large as the values or larger because this site trades off
  freely against its two neighbours.
- The AlO₆ site looks determined: δiso = 5.7 ± 0.3 ppm, σ(Cq) = 1.59 ±
  0.02 MHz.

<!-- measured 0.17 development (ci-0.17-dev after 11f2ee9, the Czjzek kernel with the sideband count of
the spinning rate, audit20 H1), 2026-12-10: larmor fit on a copy of examples/pCABS2-4_27Al.recipe.json --window 150 -80
(RMSD 0.006221; AlO₄ 63.513 ± 0.141, 1.612 ± 0.032; AlO₅ 23.60 ± 21.1,
0.386 ± 3.93; AlO₆ 5.657 ± 0.275, 1.590 ± 0.017). 2026-12-07 (after 4f62ec8, the narrow-line
Czjzek render): RMSD 0.006232; AlO₄ 63.514 ± 0.143, 1.614 ± 0.033; AlO₅ 23.63 ± 20.6,
0.392 ± 3.78; AlO₆ 5.650 ± 0.281, 1.587 ± 0.017. The shipped recipe removes
the constant baseline offset first (0.15.1 fitted the uncorrected spectrum:
RMSD 0.0458, AlO₄ 62.8 ± 1.0, AlO₅ 28 ± 113, AlO₆ −0.2 ± 4.3 ppm); the same
fit with the processing step removed still gives RMSD 0.0458. v0.16.1, before
the narrow-line render, quoted AlO₄ 63.5 ± 0.2, AlO₅ 24 ± 62 / 0.4 ± 11 -->

The AlO₅ errors are not a failure of the fit — they are the fit telling the
truth about a line the spectrum cannot place: three overlapping Czjzek lines
hold more parameters than one unresolved 1D lineshape can pin. The small
errors on the other two sites need a caution of their own. An error bar from
the fit describes the minimum the fit stopped in, and this spectrum has a
second one of the same quality (RMSD 0.00616 against 0.00622, found by the
multi-start **Fit > Auto fit…**) in which the AlO₅ line is broader (46 ppm)
and no better placed, AlO₄ sits at 62.3 ± 0.1 ppm and AlO₆ at 4.1 ± 0.1 ppm.
The two answers differ by 1.2 and 1.6 ppm, several times either set of error
bars. Tutorial 6 takes this apart.
<!-- measured 0.17 development (ci-0.17-dev at 94b2794), 2026-12-10: autofit.auto_fit(n_starts=12, seed=0) from the fit above, refitted (paper/measurements/audit20/fix/t06_h1_remeasure.py): RMSD 0.006156; AlO₄ 62.286 ± 0.097, AlO₅ 29.45 ± 54.7 (width 45.6), AlO₆ 4.080 ± 0.142 -->

To quantify the minor sites you need more data — an MQMAS spectrum (one
ships in `examples/pCABS2-4/3620`), a second field, or a constraint from
chemistry. dmfit reports the same parameter values with no error bars, so
this degeneracy stays invisible there.

**In the desktop app** the same verdict is on screen without opening anything:
after **F5** on this dataset the fit-health strip under the spectrum reads
`⚠ Fit: check`, with an amber `degenerate ×9: s1.pos↔s1.sigma (+1.00)` chip —
`s1` is the AlO₅ site, whose position and Czjzek width trade off perfectly —
an amber `residual: structure left` chip from the runs test, and an amber
`tail outside window` chip (2 % of the AlO₄ and AlO₆ lines falls outside the
window). Every value is physical, so the pill is never red here. Clicking
the degenerate chip opens the correlation matrix (Fit ▸ Errors ▸ Parameter
correlations); **F7** lists every flag.

Tutorial 2 shows how to add exactly those constraints.

## 5. Same thing, interactively

```
larmor desktop
```

In the desktop application, use **File > Open EXPNO / folder…** and pick
`examples/pCABS2-4/3616` — the explorer also lists the `.fxml` fit under the
proc, and double-clicking it loads the model over the spectrum. Every
parameter edit redraws the model immediately; **Fit** (F5) runs the same
engine and shows `± error` next to each parameter. Fits can be saved next
to the data — LARMOR never modifies the acquired files themselves.
