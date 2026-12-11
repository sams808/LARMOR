# Tutorial 2 — Constraining a fit: fix, bound, link

*Time: ~15 minutes. Follows on from Tutorial 1 (you have fitted
`examples/pCABS2-4_27Al.recipe.json` and know the three-site ²⁷Al model is
degenerate). Work on a copy of the recipe so the shipped example stays
pristine.*

LARMOR supports the three kinds of constraint you know from ssNake, in a more
general algebraic form:

| Constraint | ssNake | LARMOR recipe |
|---|---|---|
| Fix a value | tick the checkbox | `"vary": false` |
| Bound a range | — | `"min": 0.05, "max": 12` |
| Link parameters | `('Amplitude', 0, 0.5, 0)` tuple | `"expr": "0.5 * s0.amplitude"` |

An `expr` is any algebraic expression. Site parameters are addressed as
`s<index>.<parameter>` — site indices are shown in the app (`s0:`, `s1:` …)
and correspond to the order in the recipe file. A linked parameter is no
longer varied independently: its value *and its standard error* are derived
from the parameters it depends on (full error propagation).

## 1. Why constrain?

In Tutorial 1 the fit told you the AlO₅ site was undetermined — the
optimizer can trade its width, position, and amplitude against the
neighboring sites almost freely, and the two outer lines move with it.
Suppose independent information
— an MQMAS spectrum, or a composition argument — gives you an AlO₅/AlO₄
population ratio of about 0.19, and says the two sites, being in the same
glass, share the same chemical-shift-distribution width. Those two facts are
exactly two constraints.

## 2. Add constraints in the recipe file

Copy the recipe, then edit site 1 (the AlO₅ site) in the copy:

```json
"amplitude":      { "value": 740000, "vary": true, "min": 0.0, "expr": "0.19 * s0.amplitude" },
"shift_fwhm_ppm": { "value": 21,     "vary": true, "min": 0.0, "expr": "s0.shift_fwhm_ppm" }
```

(Only the `expr` field matters; `value` becomes the starting point and is then
derived.) The `amplitude` of a Czjzek line is its peak height, not its area, so
this link fixes the ratio of the two heights. The two lines have different
widths, and the populations of the constrained fit (the Report's integrals)
come out at 0.165, not 0.19. To hold a population ratio, read the Report's
populations after the fit and adjust the factor; only `gl_norm` amplitudes are
areas.
<!-- measured 0.17 development (ci-0.17-dev at 418344c), 2026-12-11: the fit of this section, quantify.site_integrals over 150 … -80 ppm: AlO5/AlO4 heights 0.1900, populations 0.1649; with 0.5 * s0.amplitude (§4) heights 0.5000, populations 0.8766; free fit heights 0.2891, populations 0.2735 (paper/measurements/smallcq/m2_t02_population_ratio.py, log paper/measurements/audit20/fix/m2_t02_population_ratio.log) -->

Re-run:

```
larmor fit my_constrained.recipe.json --window 150 -80 --plot fit_constrained.png
```

You should see:

- `s1_amp` reported as linked in the fit report, with a stderr that is
  exactly 0.19 × the stderr of `s0_amp` — that is error propagation through
  the link, not a coincidence of rounding.
- The AlO₅ position error drops from ±21 to ±0.3 ppm (δiso = 31.9 ppm) and
  its σ(Cq) error from ±3.9 to ±0.05 MHz: the constraints removed exactly the
  freedom that made the site undetermined. In the desktop app the
  `degenerate` chip is gone — no parameter pair is correlated above 0.95.
- The RMSD rises from 0.0062 to 0.0065, by 4 %: the price of two fewer free
  parameters, consistent with the constraint. If it had risen sharply, the
  constraint would be fighting the data (§4).
- Nothing finishes at a bound. Had a parameter done so, the fit would have
  said so — §4.
- The other sites moved: AlO₄ to 64.48 ± 0.03 ppm, AlO₆ to 4.4 ± 0.3 ppm.
  Those tight errors are conditional on the two constraints being right.

<!-- measured 0.17 development (ci-0.17-dev at 94b2794, Czjzek kernel sidebands of d95d3a2), 2026-12-10: fit.fit on the shipped recipe with the two
expr of this section, window 150 -80: RMSD 0.006471 (free fit 0.006221),
at_bounds [], no pair with |r| >= 0.95; s1_amp 784516 +/- 888.639 == 0.19 *
s0_amp with s0_amp +/- 4677.05; AlO₅ 31.874 ± 0.289 ppm, σ 1.647 ± 0.047;
AlO₄ 64.479 ± 0.029; AlO₆ 4.433 ± 0.265
(paper/measurements/smallcq/m_tutorials_after.py); the free-fit errors it is
compared with are Tutorial 1, §4 (σ(Cq) of AlO₅ 0.386 ± 3.93 MHz). On
2026-12-07 (after 4f62ec8): RMSD 0.006485, AlO₅ 31.873 ± 0.292, AlO₄ 64.457 ± 0.029 -->

## 3. Or add them in the app

```
larmor desktop
```

Open the file, then click the **⚙** button on a site's card (its tooltip
reads "constraints: link expression / min / max"). Each parameter gains a
constraint row with three fields:

- **link** — type the expression, e.g. `0.29 * s0.amplitude`. The value box
  greys out and the parameter label gains a ⚭ mark; the parameter now follows
  its expression live in the plot.
- **min / max** — box bounds for the fit.
- The plain checkbox next to each value still fixes it outright (checked =
  fitted, unchecked = fixed).

## 4. When a constraint fights the data — and when it hides

When a parameter finishes at a bound, the fit flags it and a note is written
into the recipe so the caveat travels with the result:

```
parameters finished at a bound (check constraints/starting model; uncertainties are conditional on them): s2.sigma_Cq_MHz
```

None did in §2; the note above is what the recipe would carry if the Czjzek
width of site 2 had run to the edge of its allowed range. It happens when
constraining two sites leaves the optimizer one way out through the third.
LARMOR then reports the remaining uncertainties *conditional* on the pinned
value. Parameters at bounds after a constrained fit mean the constraints,
the starting model, and the data disagree somewhere — revisit one of them.

The caveat travels into every table you export from this fit. The pinned
value is marked ‡ in the LaTeX table and the batch report, and the footnote
names the bound (`lower bound 1.2`); the parameter CSV's `at_bound` column
reads `min` or `max` for it. Deliberate constraints are marked too — a held
value †, a linked value § with its expression — so a table never presents a
held value as a fitted one, and a reader can tell at a glance which numbers
the data set and which you did. The status is read from the recipe itself,
so a refit that no longer pins clears both the note and the marker.

The opposite failure is quieter. Refit with a deliberately wrong ratio,
`0.5 * s0.amplitude` (heights 0.5, populations 0.88): nothing finishes at a bound, no pair is flagged
degenerate, and every error bar is small (AlO₅ at 42.0 ± 0.2 ppm, AlO₄ at
59.5 ± 0.1 ppm) — the other lines simply absorb the error by shifting their
own positions and widths. The one sign is the RMSD: 0.0086, 38 % above the
free fit, where the ratio 0.19 cost 4 %. A wrong constraint returns tight,
confident numbers, which is why the ratio should come from independent
information (MQMAS, composition), not from trying values until the fit
looks good — and why the RMSD of a constrained fit is always read against
that of the free one.

<!-- measured 0.17 development (ci-0.17-dev at 94b2794), 2026-12-10: the same fit with 0.5 * s0.amplitude:
RMSD 0.008602, at_bounds [], no pair with |r| >= 0.95; AlO₅ 41.961 ± 0.192,
AlO₄ 59.452 ± 0.081 ppm (2026-12-07, after 4f62ec8: RMSD 0.008670, AlO₅
41.869, AlO₄ 59.437) -->

## 5. Constraint cookbook

| Goal | expr on which parameter | expression |
|---|---|---|
| Peak-height ratio (a population ratio only for `gl_norm` lines, whose amplitude is an area) | site j `amplitude` | `0.19 * s0.amplitude` |
| Shared Gaussian width across sites of one phase | site j `shift_fwhm_ppm` | `s0.shift_fwhm_ppm` |
| Fixed shift difference (e.g. crystallographic pair) | site j `isotropic_chemical_shift_ppm` | `s0.isotropic_chemical_shift_ppm - 12.5` |
| Two sites, equal heights (equal populations for `gl_norm` lines) | site j `amplitude` | `s0.amplitude` |
| Keep Cq width physical | site j `sigma_Cq_MHz` | set `min`/`max` instead of expr |

Anything lmfit accepts is valid — `sin`, `exp`, ratios of other parameters —
but if you find yourself writing something elaborate, consider whether the
model itself should change instead.
