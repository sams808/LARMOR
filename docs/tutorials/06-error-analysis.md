# Tutorial 6 — Error analysis: covariance, Monte-Carlo and the χ² profile

*Time: ~20 minutes plus the Monte-Carlo run. Data: the two shipped recipes,
`examples/pCABS2-4_27Al.recipe.json` (the degenerate three-site ²⁷Al fit of
Tutorial 1) and `examples/pCABS2-4_11B.recipe.json` (a well-converged ¹¹B
fit). Work on copies placed in the repository root, so the shipped files stay
pristine and the recipes' relative data paths resolve. Run the commands from
the repository root.*

Every fit in LARMOR comes with an uncertainty per parameter, which dmfit does
not report. This tutorial shows the three ways LARMOR estimates that
uncertainty, what each assumes, and — on a fit that is genuinely degenerate —
how differently they can answer, and what none of them sees: a second
minimum.

## 1. Three estimators

| Estimator | Where | Cost | Assumes | Fails when |
|---|---|---|---|---|
| Covariance | printed after every **Fit** (F5), `± error` column | none | χ² is locally quadratic and well conditioned | parameters are strongly correlated or pinned at a bound; sometimes unavailable |
| χ² profile | **Fit > Errors > χ² profile…** | 15 refits per parameter | nothing about the shape; one parameter at a time | the scan range is wrong for the parameter |
| Monte-Carlo | **Fit > Errors > Monte-Carlo errors…** | 200 refits | the model is right and the residual is white noise at its measured level | the residual is structured, or a bound truncates the trials |

dmfit's *Errors Analysis* is the χ² profile; its *Monte Carlo* is the third
row. Two further views support them: **Fit > Errors > Parameter
correlations…** shows which pairs the data cannot separate, and
**Fit > Errors > χ² map (parameter pair)…** draws χ² over a plane of two
parameters.

## 2. Covariance — what every fit prints

Copy the ²⁷Al recipe to `copy_27Al.recipe.json` in the repository root and
fit it:

```
larmor fit copy_27Al.recipe.json --window 150 -80
```

The first line of the output, `replayed 1 processing step(s) from the
recipe`, is the constant baseline offset of Tutorial 1, §3 being removed
before the fit. The report ends with the fitted parameters, their standard
errors and the strongest correlations (abridged):

```
[[Variables]]
    s0_pos:    63.5239688 +/- 0.19704915 (0.31%) (init = 63.52397)
    s0_sigma:  1.61678127 +/- 0.05281369 (3.27%) (init = 1.616781)
    s0_dCS:    15.5935322 +/- 0.17424497 (1.12%) (init = 15.59353)
    s0_amp:    4111775.03 +/- 34276.5718 (0.83%) (init = 4111775)
    s1_pos:    23.7367201 +/- 61.5077086 (259.12%) (init = 23.73672)
    s1_sigma:  0.41595295 +/- 10.6026478 (2549.00%) (init = 0.415953)
    s1_dCS:    28.1195158 +/- 13.8067260 (49.10%) (init = 28.11952)
    s1_amp:    1177473.43 +/- 101233.762 (8.60%) (init = 1177473)
    s2_pos:    5.66497968 +/- 0.34618380 (6.11%) (init = 5.66498)
    s2_sigma:  1.58587125 +/- 0.01801984 (1.14%) (init = 1.585871)
    s2_dCS:    13.1207914 +/- 0.49292088 (3.76%) (init = 13.12079)
    s2_amp:    786198.384 +/- 53095.6590 (6.75%) (init = 786198.4)
[[Correlations]] (unreported correlations are < 0.100)
    C(s1_pos, s1_sigma)   = +1.0000
    C(s0_sigma, s1_amp)   = -0.9968
    C(s1_sigma, s1_dCS)   = -0.9961
    C(s1_pos, s1_dCS)     = -0.9958
    …

normalized RMSD: 0.0062
```
<!-- measured v0.16.1, 2026-12-03: `larmor fit copy_27Al.recipe.json --window 150 -80` on a fresh copy of the shipped recipe, which since 0.16.1 removes the spectrum's constant baseline offset before the fit (0.15.1 quoted RMSD 0.0458 on the uncorrected spectrum) -->

These are the covariance errors: the inverse of the curvature of χ² at the
minimum, propagated through the correlations. They are honest about the AlO₅
site (δiso = 24 ± 62 ppm, σ(C_Q) = 0.4 ± 11 MHz) but they say nothing about
*why* — for that, §3. They also look reassuring for the other two sites
(±0.2 ppm on AlO₄, ±0.35 ppm on AlO₆), and §4 shows what that reassurance
is worth. The report is that of a refit of an already converged recipe: the
values are the stored ones, digit for digit.

In the app, load the same copy (**File > Open…**, Ctrl+O) and press **Fit**
(F5). Each parameter shows its `± error` in the *Fit parameters* dock, and the
fit-health strip under the spectrum reads, for this fit:

```
⚠ Fit: check    RMSD 0.0062 · χ²ᵣ 676930850.59    degenerate ×9: s1.pos↔s1.sigma (+1.00)    residual: structure left    tail outside window: AlO$_4$ 2 %, AlO$_6$ 2 %
```
<!-- measured v0.16.1, 2026-12-03: fithealth.assess on the fit result above, called as the main window calls it (chi_text, flags); the Report dock header reads "RMSD 0.0062 · χ²ᵣ 676930850.59 · residual within noise · ⚠ structured residual · ⚠ 9 unidentifiable pairs (see Correlations) · ⚠ tail outside window: AlO4 2 %, AlO6 2 %" (the labels are written AlO4 / AlO6 here: a dollar sign outside a code block is read as an equation) -->

Read it left to right. The pill is the verdict: `✓ Fit OK`, `⚠ Fit: check`
(something to look at — the values are readable as they stand) or `✗ Fit: not
physical` (an impossible value, and only that). χ²ᵣ is in the spectrum's
intensity² units (residuals are not divided by a noise estimate), so only its
change between fits of the same spectrum means anything. `degenerate ×9`
counts parameter pairs with |r| ≥ 0.95 and names the worst one; clicking the
chip opens the correlation matrix of §3. `residual: structure left` is a runs
test on the residual's sign: the misfit is not random noise — its tooltip
names the usual causes (sidebands not modelled, phasing, baseline). The same
chip reads `residual N× noise` when the residual in the signal region exceeds
the noise at the edges of the window. `tail outside window` says that 2 % of
the simulated area of the AlO₄ and AlO₆ lines falls outside 150 … −80 ppm,
so the populations integrated over that window are slightly low for them;
clicking it widens the integration window. Other chips appear when they apply:
`at a bound: A lb at its lower bound 0` when a free parameter finished at its
min/max (Tutorial 2, §4 — the errors are then conditional on the pinned
value, and the recipe carries a note saying so), `frozen` for sites the fit
held outside the window, and the red `unphysical` chip for values such as η
outside [0, 1]. Editing any parameter after the fit dims the strip and
re-labels it "Model … edited since fit" until the next Fit.

## 3. Correlations — where the covariance comes from

**Fit > Errors > Parameter correlations…** opens the correlation matrix of
the last fit (red +1, blue −1). Below it:

```
Strongest: s1.pos↔s1.sigma (+1.00)  ·  s0.sigma↔s1.amp (-1.00)  ·  s1.sigma↔s1.dCS (-1.00)  ·  s1.pos↔s1.dCS (-1.00)  ·  s1.sigma↔s2.amp (-0.98)  ·  s1.pos↔s2.amp (-0.98)
```

and, because nine pairs exceed |r| = 0.95, the red banner (it names the
first six):

```
⚠ Unidentifiable (|r| ≥ 0.95): s1.pos↔s1.sigma (+1.00)  ·  s0.sigma↔s1.amp (-1.00)  ·  s1.sigma↔s1.dCS (-1.00)  ·  s1.pos↔s1.dCS (-1.00)  ·  s1.sigma↔s2.amp (-0.98)  ·  s1.pos↔s2.amp (-0.98). These pairs are degenerate — fix or link one, or add a constraint; don't trust their separate values.
```
<!-- measured v0.16.1, 2026-12-03: correlation matrix of the fit above, formatted as correlation_dialog.py does; the three further pairs are s0.pos↔s0.sigma (+0.98), s1.dCS↔s2.amp (+0.97) and s0.pos↔s1.amp (-0.97) -->

Eight of the nine pairs involve the AlO₅ line. Its position and its Czjzek
width move together with r = +1.000: a larger σ(C_Q) shifts the simulated
centre of gravity to lower ppm, which a higher δiso undoes. The ±62 ppm
error on δiso is the length of that valley, not a measurement of the
position. This is the case Tutorial 2 resolves with a constraint from
independent information.

## 4. The χ² profile

**Fit > Errors > χ² profile…** opens *Errors Analysis —
χ² profile*. Choose site `s1 — AlO$_5$` and parameter
`isotropic_chemical_shift_ppm`, then **Scan**. The parameter is fixed at
`points` values (15) spanning `span` standard errors (3) each way around the
fitted value — here ±185 ppm, from the ±62 ppm error of §2 — and *every
other free parameter is refitted at each point*, so the profile absorbs the
correlations of §3 instead of assuming them away. The progress bar counts the
refits and **Stop** keeps what has been scanned. The curve is χ² against the
scanned value, with dashed lines at the 1σ and 2σ levels and a dotted
vertical at the fitted value. The fit minimises an unweighted sum of squares,
so those levels are χ²min·(1 + 1.00/ν) and χ²min·(1 + 3.84/ν) with
ν = 614 − 12 = 602 degrees of freedom — the residual variance χ²min/ν stands
in for the unknown noise, exactly as it does in the covariance errors of §2;
here the 1σ level sits 0.17 % above the minimum. On this parameter the first
scan gives, relative to its minimum:

```
scanned δiso (ppm):  -161   -134   -108    -82    -55    -29     -3     24     50     76    103    129    156    182    208
χ² / χ²min:          4.213  4.213  4.213  4.213  4.213  4.212  8.346  1.000  1.978  4.205  4.486  4.213  4.213  4.213  4.213
```
<!-- measured v0.16.1, 2026-12-03: autofit.error_profile(recipe, ppm, amp, site=1, param="isotropic_chemical_shift_ppm", window_ppm=(150, -80), n_points=15, span=3.0) on the fit of §2 -->

Every point but the fitted one and its neighbour sits on a plateau at 4.2
times the minimum: pushed anywhere from −161 to +208 ppm, the AlO₅ line
simply leaves the central band and the other two sites absorb what they can
(at −3 ppm, on top of the AlO₆ line, the refit lost its way, 8.3× the
minimum). The readout under the plot says what is wrong with this scan:

```
s1.isotropic_chemical_shift_ppm = 23.74 [1σ: 23.73 … 23.78]   ·   1σ interval narrower than the scan step — rerun with a smaller `span` to resolve it
```

The ±0.03 ppm interval is not a measurement: the crossings are interpolated
inside the first 26 ppm step. The scan range — set from the ±62 ppm
covariance error — is far too wide to resolve the interval it was meant to
bracket. Set `span` to 0.1 (±6 ppm) and **Scan** again:

```
scanned δiso (ppm):   17.6   18.5   19.3   20.2   21.1   22.0   22.9   23.7   24.6   25.5   26.4   27.3   28.1   29.0   29.9
χ² / χ²min:          2.262  1.887  1.553  1.286  1.104  1.015  1.000  1.000  1.000  1.001  1.001  1.003  1.004  1.006  1.006

s1.isotropic_chemical_shift_ppm = 23.74 [1σ: 22.76 … 26.55]
```
<!-- measured v0.16.1, 2026-12-03: the same call with span=0.1 -->

Now the bottom of the valley is visible, and it is lopsided: χ² doubles
within 6 ppm on the low side, while on the high side it is flat to within
0.1 % from 22.9 to 26.4 ppm and has risen by only 0.6 % at 29.9 ppm. The
interval at this minimum is about 23–27 ppm — four ppm wide rather than the
±62 ppm of §2 or the ±0.03 ppm of the first scan. A flat or lopsided profile
is the signature of an undetermined parameter; a determined one gives a
parabola.

Widen the scan once more, `span` 0.3 (±18 ppm):

```
scanned δiso (ppm):    5.3    7.9   10.6   13.2   15.8   18.5   21.1   23.7   26.4   29.0   31.6   34.3   36.9   39.6   42.2
χ² / χ²min:          5.666  5.043  4.538  4.022  3.091  1.922  1.125  1.019  1.020  1.025  1.020  1.002  1.001  1.000  1.013

s1.isotropic_chemical_shift_ppm = 39.55 [1σ: 35.28 … 39.9]   ·   the scan reached a χ² 1.8 % below the fit's own (isotropic_chemical_shift_ppm = 39.55 there): the fit had not converged — Fit again (Auto fit finds it), then rescan
```
<!-- measured v0.16.1, 2026-12-03: the same call with span=0.3; χ² / χ²min is relative to the scan's own lowest point, so the fitted value reads 1.019 -->

The high side never climbs, and beyond 34 ppm the refits find a χ² *below*
that of the fit on screen. The fit of §2 is a local minimum. **Fit > Auto
fit…** (restarts from perturbed starting points) lands on the other
one:

| | plain fit (§2), RMSD 0.00623 | Auto fit, RMSD 0.00617 |
|---|---|---|
| AlO₄ δiso (ppm) | 63.52 ± 0.20 | 62.28 ± 0.10 |
| AlO₅ δiso (ppm) | 24 ± 62 | 29 ± 548 |
| AlO₅ width (ppm) | 28 ± 14 | 45.6 ± 0.5 |
| AlO₆ δiso (ppm) | 5.66 ± 0.35 | 4.06 ± 0.14 |
<!-- measured v0.16.1, 2026-12-03: autofit.auto_fit(recipe, ppm, amp, window_ppm=(150, -80), n_starts=12, seed=0) on the fit of §2: "best RMSD 0.00617 over 13 starts (1 beat the plain fit)"; in that minimum σ(C_Q) of AlO₅ is 0.2 ± 165 MHz and drifts towards its lower bound on further refits -->

Two decompositions, 1 % apart in RMSD. In the second the AlO₅ line is a
46 ppm wide Gaussian with no usable quadrupolar width, and the two outer
lines have moved to make room for it: AlO₄ by 1.2 ppm, six times its
covariance error, AlO₆ by 1.6 ppm, more than four times its own. Scanned on
its own at the default span, the AlO₄ position gives a clean parabola,
`63.52 [1σ: 63.38 … 63.65]`, in line with ±0.20 ppm — and that parabola is
equally blind to the second minimum, as is the AlO₆ one
(`5.665 [1σ: 5.417 … 5.922]`) until its `span` is raised to 10, where the
scan finds a χ² 0.8 % below the fit's at 3.7 ppm. A covariance error, a
narrow profile and (§5) a Monte-Carlo run each describe the minimum they
were run in. The spread between minima is the larger uncertainty here, and
only a wide profile or a multi-start fit shows it. The shipped recipe stays
at the plain-fit minimum because a refit reproduces it exactly; quote
neither set of AlO₅ numbers.
<!-- measured v0.16.1, 2026-12-03: error_profile on site 0 and site 2 positions at span=3.0, and site 2 at span=10.0 ("the scan reached a χ² 0.8 % below the fit's own (isotropic_chemical_shift_ppm = 3.687 there)") -->

Whenever a scan reports *"the scan reached a χ² N % below the fit's own … the
fit had not converged"*, as it did here, the fit on screen had stopped short
of a minimum the refits find: press **Fit** (or **Auto fit**) again before
quoting any of its numbers.

## 5. Monte-Carlo errors

**Fit > Errors > Monte-Carlo errors…** opens *Monte-Carlo errors —
synthetic-noise refits*: `trials` 200 and `seed` 0 by default. **Run** first
refits the recipe to fix the best fit, measures the noise as the standard
deviation of the residual over the window, then refits 200 synthetic spectra
(best-fit model + Gaussian noise at that level), each starting from the best
fit. The table lists every free parameter with its trial mean and standard
deviation; the `histogram` selector draws the distribution of any one of
them. **Use as fit errors** writes the standard deviations into the table's
`± error` column; **Copy report** copies the text below, which the run on the
²⁷Al fit of §2 produced:

```
Monte-Carlo errors from 200/200 synthetic refits · noise σ = 2.572e+04

s0.isotropic_chemical_shift_ppm       63.5355 ± 0.1602   (0.25%)
s0.sigma_Cq_MHz                       1.61998 ± 0.03671   (2.27%)
s0.shift_fwhm_ppm                     15.5805 ± 0.1685   (1.08%)
s0.amplitude                      4.11143e+06 ± 1.545e+04   (0.38%)
s1.isotropic_chemical_shift_ppm       24.2078 ± 2.013   (8.32%)
s1.sigma_Cq_MHz                      0.447218 ± 0.274   (61.26%)
s1.shift_fwhm_ppm                     27.6464 ± 1.968   (7.12%)
s1.amplitude                      1.17091e+06 ± 6.564e+04   (5.61%)
s2.isotropic_chemical_shift_ppm       5.64627 ± 0.2625   (4.65%)
s2.sigma_Cq_MHz                       1.58515 ± 0.0186   (1.17%)
s2.shift_fwhm_ppm                      13.107 ± 0.5745   (4.38%)
s2.amplitude                           776258 ± 3.938e+04   (5.07%)
```
<!-- measured v0.16.1, 2026-12-03: autofit.monte_carlo_errors(recipe, ppm, amp, window_ppm=(150, -80), n_trials=200, seed=0, parallel=True) on the fit of §2 -->

Compare with §2 site by site:

- AlO₄: δiso 63.54 ± 0.16 ppm (Monte-Carlo) against 63.52 ± 0.20 ppm
  (covariance). Same scale; the two estimators agree, the covariance figure
  a little wider because it carries the +0.98 correlation with σ(C_Q) (§3).
  The 200 trials ranged from 63.15 to 64.03 ppm: none came near the
  62.28 ppm of the second minimum of §4.
- AlO₅: ±2.0 ppm against ±62 ppm — thirty times smaller. The trials for this
  site ranged from 22.5 to 33.2 ppm: every trial starts from the best fit
  and is fitted with the same tolerance, so it settles in the flat bottom of
  the valley §4 mapped and rarely walks along it. The Monte-Carlo σ of a
  degenerate parameter is not a confidence interval; look at its histogram,
  which is skewed and far from Gaussian here, before quoting it.
- AlO₆: ±0.26 ppm against ±0.35 ppm; the trials ranged from 4.4 to 6.4 ppm.

Had the fit on screen not been at the minimum, the run's status line would
have said so — *"the refit moved … by more than σ: the fit on screen had not
converged"* — because the trials scatter around the run's own refit, not
around the numbers in the table. That check is local too: the refit started
from the fit on screen and stayed in its minimum.

The noise level also deserves a look: σ = 2.57 × 10⁴ is the residual over the
window, which the strip in §2 flagged as structured (a runs test on its
sign). The Monte-Carlo run treats that misfit as if it were random noise —
it answers "how would the parameters scatter if the model were right", not
"is the model right".

## 6. The χ² map

**Fit > Errors > χ² map (parameter pair)…** draws χ² over a 15 × 15 grid
(`grid:` box) spanning ±25 % of each of two parameters' fitted values; pick
them as `X:` and `Y:` and press **Compute**, **Export figure…** saves the
image. Two maps of the fit above:

- `s1.isotropic_chemical_shift_ppm` against `s1.sigma_Cq_MHz` (±6 ppm,
  ±0.10 MHz): along σ(C_Q) at the fitted δiso, χ² changes by 31 % over the
  whole range; along δiso at the fitted σ(C_Q) it climbs to 24× — yet the
  profile of §4 was flat over the upper half of the same ±6 ppm. The two
  agree: the map holds every other parameter fixed while the profile lets
  them follow, and the valley of §3 runs through the width and amplitude of
  the line as well as through this plane.
- `s0.isotropic_chemical_shift_ppm` against `s0.sigma_Cq_MHz`: a closed
  basin. Along δiso (±16 ppm) χ² climbs to 1600 times its minimum, along
  σ(C_Q) (±0.40 MHz) to 240 times, and the ellipse is visibly tilted along
  the +0.98 correlation of §3.
<!-- measured v0.16.1, 2026-12-03: chi2map.chi2_surface on the fit of §2 for both pairs, n=15, span 0.25 -->

The map is most useful for a pair the correlation table flags: a tilted,
closed ellipse means the pair is correlated but determined; an open valley
running off the grid means it is not. Like the other views it shows one
minimum: the closed AlO₄ basin above does not contain the second
decomposition of §4.

## 7. A control case: the ¹¹B fit

Copy `examples/pCABS2-4_11B.recipe.json` to `copy_11B.recipe.json` and run

```
larmor fit copy_11B.recipe.json --window 30 -30
```

```
[[Fit Statistics]]
    # fitting method   = leastsq
    # function evals   = 17
    # data points      = 663
    # variables        = 13
    chi-square         = 5.4188e+11
    reduced chi-square = 8.3365e+08
    …
[[Variables]]
    s0_pos:   17.2434084 +/- 0.02730425 (0.16%) (init = 17.24341)
    s0_cq:    2.15377356 +/- 0.00822426 (0.38%) (init = 2.153774)
    s0_eta:   0.76552527 +/- 0.02517958 (3.29%) (init = 0.7655253)
    s0_dcq:   0.02130381 (fixed)
    s0_deta:  1 (fixed)
    …
    s2_pos:  -0.32232908 +/- 0.00289432 (0.90%) (init = -0.3223291)
    s2_fwhm:  2.83536594 +/- 0.00506270 (0.18%) (init = 2.835366)
    …
normalized RMSD: 0.0032
finished at a bound (held for the errors): s0.eta_fwhm
no effect on the model (held for the errors, no error of their own): s0.Cq_fwhm_MHz, s0.line_fwhm_ppm, s1.Cq_fwhm_MHz, s1.eta_fwhm, s1.line_fwhm_ppm
```
<!-- measured 0.17 development (ci-0.17-dev after 2619545, with the at-bound hold of the first pass), 2026-12-05: `larmor fit copy_11B.recipe.json --window 30 -30` on a fresh copy of the shipped recipe -->

The recipe leaves 19 parameters free and the report counts 13. The last
two lines say where the other six went, and the recipe records the same
two facts in its notes.

**Five widths have no effect on the model.** They are the line broadening
of both BO₃ lines and three of their four C_Q and η distribution widths,
all below the resolution of the simulation: a broadening narrower than the
spacing of the points (0.09 ppm here), a distribution narrower than the step
of the grid the lineshape is computed on. Changing one of them by the step
the solver uses leaves the simulated spectrum exactly unchanged. A
parameter without effect has no derivative, the covariance matrix cannot be
inverted, and then **no** parameter of the fit gets an error — which is what
this fit returned up to version 0.16.0. Since 0.16.1 the fit looks for such
parameters, holds them, and fits again. They stay free in the recipe and
carry no error. "No effect" is a statement about small changes: made 3 to 5
times larger, each of the five changes the simulated spectrum. From where
they are, the fit cannot refine them.
<!-- measured 0.17 development, 2026-12-05: rms change of the model in the window over the rms of the model, each parameter alone multiplied by 1.5, 2, 3, 5 — s0.Cq_fwhm_MHz 0, 0, 4.1e-4, 1.2e-3; s0.line_fwhm_ppm 0, 3.3e-3, 7.8e-3, 1.8e-2; s1.Cq_fwhm_MHz 2.1e-4, 7.8e-4, 2.4e-3, 7.1e-3; s1.eta_fwhm 0, 0, 8.5e-4, 4.4e-3; s1.line_fwhm_ppm 0, 0, 0, 7.8e-3 -->

**One width finished on its bound.** The η distribution of the first BO₃
line went to 1, the largest value the parameter allows. It is held at 1 for
the errors, so every error printed is conditional on six held values.

### The lowest residual is not the answer

The fit lowered the RMSD from 0.0035 to 0.0032 by changing the first BO₃
line. The shipped recipe starts that line at η = 0.07 with an η distribution
0.16 wide, close to the published fit it was imported from. The fit moved
it to η = 0.77 with a distribution as wide as η itself can go.

This is one of several minima. Fitted from other starts of that η, and with
**Fit > Auto fit** (12 restarts, seed 0) from one of them, the same recipe
ends in three different places:

| | A | B (the fit above) | C |
|---|---|---|---|
| reached from | η start 0 or 0.05 | η start 0.07 (shipped), 0.2, 0.4 | Auto fit from η start 0.05 |
| RMSD | 0.0035 | 0.0032 | 0.0027 |
| χ² | 6.64 × 10¹¹ | 5.42 × 10¹¹ | 3.98 × 10¹¹ |
| first line: δiso, C_Q, η | 16.35 ppm, 2.10 MHz, 0 | 17.24 ppm, 2.15 MHz, 0.77 | 4.68 ppm, 1.48 MHz, 1 (bound) |
| second line: δiso, C_Q, η | 11.59 ppm, 2.60 MHz, 0.34 | 11.44 ppm, 2.57 MHz, 0.26 | 17.58 ppm, 2.66 MHz, 0.46 |
| BO₄ position (ppm) | −0.3140 ± 0.0027 | −0.3223 ± 0.0029 | −0.3461 ± 0.0043 |
<!-- measured 0.17 development (after f6b7a2b, with the stall check of the first pass), 2026-12-05: A = the fit with s0 eta and eta_fwhm fixed at 0 (the free fits started at eta 0 and 0.05 end within 2e-3 of it in eta and at chi2 6.642e11 and 6.641e11); B = the fit above; C = autofit.auto_fit(recipe, ppm, amp, window_ppm=(30, -30), n_starts=12, seed=0) on the shipped recipe with s0.eta = 0.05 ("best RMSD 0.00270 over 13 starts (1 beat the plain fit)"); from the shipped recipe as is, the same call returns B ("0 beat the plain fit"). The start at eta 0.1 lies between the two basins: run after the shipped start in one process (m2k_b11_starts.py) it ends at B, alone in a fresh process at A (6.641e11); before the stall check it stopped at 7.38e11 with the BO4 position at -0.3068, its starting value, and no warning -->

A start between them, η = 0.1, ends in A, in B, or at a third minimum next
to A (χ² 6.69 × 10¹¹), depending on details as small as the rounding of the
model in its last digits.
<!-- measured 0.17 development (after f6b7a2b), 2026-12-05: fit.fit from the shipped recipe with s0.eta = 0.1, window (30, -30): alone in a fresh process 6.641e11 (A); after the shipped start in the same process (m2k_b11_starts.py) 5.419e11 (B); after one unrelated np.linalg.lstsq call in a fresh process 6.694e11, which a refit from the result does not lower -->

Each step down in χ² is large: B is 18 % below A, C 26.5 % below B. On χ²
alone C is the answer. Now compare each line with what is known about
boron in borate and borosilicate glasses: BO₃ at δiso 10–20 ppm with C_Q
2.4–2.8 MHz, η near 0 without non-bridging oxygens and 0.4–0.8 with one or
two; BO₄ near 0 ppm with a small C_Q (Edén 2023, §5.2 and §6.3.1, quoted in
the manual page *Literature shift ranges — data & sources*).

- **C**: the first line is at 4.7 ppm with C_Q 1.5 MHz. That is neither a
  BO₃ nor a BO₄ by those ranges. The lowest residual comes from a line that
  stands for no boron species the model was built to describe. The second
  line moved from 11.4 to 17.6 ppm, and no line is left near 11.4 ppm.
- **B**: the η of the first line fits BO₃ with non-bridging oxygens, but its
  η distribution is spread over the whole range, which describes no single
  kind of site. The same freedom could be absorbing what a two-line model
  misses.
- **A**: the closest to the published fit, with the highest χ².

In A and B, C_Q of the 16–17 ppm line (2.10 and 2.15 MHz) sits below the
BO₃ range. Only C puts it inside (2.66 MHz), at the price of a first line
that is no BO₃.

A smaller residual says that the model reproduces the points better. It
does not say that the parameters describe the glass. Here, the fit with the
lowest residual is the one least like the glass. The BO₄ line, which has no
quadrupolar parameters, moves by 0.032 ppm across the three: 7 to 12 times
the error each of them quotes. No error bar in this tutorial contains that
spread, because every one of them is computed inside one minimum of one
model. The choice of model and minimum is a separate uncertainty.

Settle it with information from outside the spectrum: bounds that keep
each line inside the range of the species it stands for, a ¹¹B MQMAS map
that separates the BO₃ environments, a second magnetic field, or the
composition. Until then, report the fits that remain plausible and the
spread between them.

### The three error estimates on this fit

The χ² profile of the BO₄ position (**Fit > Errors > χ² profile…**, site
`s2 — BO$_4$`, parameter `isotropic_chemical_shift_ppm`, **Scan**) takes its
range from the covariance error, ±3σ:

```
scanned δiso (ppm):  -0.3310  -0.3298  -0.3285  -0.3273  -0.3261  -0.3248  -0.3236  -0.3223  -0.3211  -0.3198  -0.3186  -0.3174  -0.3161  -0.3149  -0.3136
χ² / χ²min:           1.0094   1.0068   1.0047   1.0030   1.0015   1.0006   1.0001   1.0000   1.0001   1.0002   1.0004   1.0005   1.0023   1.0053   1.0105
```
<!-- measured 0.17 development, 2026-12-05: autofit.error_profile(recipe, ppm, amp, site=2, param="isotropic_chemical_shift_ppm", window_ppm=(30, -30)) on the fit above -->

With ν = 663 − 19 = 644 the 1σ level lies 0.16 % above the minimum and the
readout is `-0.3223 [1σ: -0.3261 … -0.3166]`: 0.0038 ppm on the low side
and 0.0057 ppm on the high side, where the curve stays within 0.05 % of
its minimum for 0.005 ppm before rising. Both halves are wider than the
covariance error of 0.0029. The two do not measure the same thing. The
covariance holds the six parameters listed above. Each refit of the profile
fits the recipe as written, and leaves those parameters free, including the
η width held at its bound.

The Monte-Carlo run of §5 measures the same freedom. With all 19
parameters of the recipe free, 200 trials give `-0.322264 ± 0.003095` for
the BO₄ position, 1.07 times the covariance error, and the position moves
in every trial. The first BO₃ line is another matter. The η width leaves
its bound in 119 of the 200 trials, and the errors of that line's position,
C_Q, η and shift width come out 1.7 to 2.9 times the covariance ones
(position 0.059 against 0.027 ppm, C_Q 0.019 against 0.008 MHz, η 0.073
against 0.025). Fix the six held
parameters in the recipe and run it again. The same 200 synthetic spectra
then give errors between 0.98 and 1.10 times the covariance ones, for all
13 parameters.
<!-- measured 0.17 development (after f6b7a2b, with the stall check of the first pass), 2026-12-05: autofit.monte_carlo_errors(recipe, ppm, amp, window_ppm=(30, -30), n_trials=200, seed=0), first on the fitted recipe as is, then with vary = false on the six parameters the fit listed; a trial counts as not moved within 1e-6 of its start; not moved, first run: the five no-effect parameters in 200 of 200, s0.eta_fwhm in 81, every other parameter in at most 1 -->

The covariance error is therefore the error *with those six parameters
where they are*. The η of the first BO₃ line reads 0.766 ± 0.025 there: a
precise number for a value that the previous section could not interpret.
With the η width free, the profile and the Monte-Carlo run give the larger
errors. Quote the larger, and name what was held.

Up to version 0.16.1 this section described a Monte-Carlo run whose trials
did not move: the BO₄ position came back at its starting value in 196 of
200 trials. That was the first pass of the fit stopping before the minimum.
Since 0.17 the fit starts that pass again when the covariance pass finds a
lower point, and the trials move.

## 8. Constraints, bounds and populations

- A linked parameter (Tutorial 2) is not fitted; its error is propagated
  from the parameters it depends on, in all three estimators.
- A parameter that finishes at a bound is reported with the flag of §2 and a
  note in the recipe; every error on that fit is conditional on the pinned
  value, and every exported table marks the value with ‡ (fixed values †,
  linked values §) with a footnote naming the bound. Loosen the bound or fix
  the parameter deliberately, then refit.
- **Fit > Report** (F6) integrates each site over the
  window and reports populations `± error`; those errors are first-order
  propagation of the amplitude covariance and inherit its limitations.
- The Report's family sums and named ratios (the Σ rows and N₄ of lines
  tagged in the `family` column) take their error from the Monte-Carlo
  per-trial integrals once **Use as fit errors** is pressed (the dialog
  lists `s0.population_pct`, `family.BO4`, `ratio.N4` with histograms), from
  the amplitude covariance (lmfit's correlated values) right after a plain
  fit, and are flagged *independent* otherwise — the row tooltip, Copy CSV
  and the Methods sentence state which basis was used.
- The batch-fit dialog of Tutorial 4 has an *Error calculation:* selector
  with the same three estimators — `Covariance (from the fit)`,
  `Monte-Carlo (synthetic-noise refits)`, `χ² profile (error analysis)` —
  applied to every spectrum of a series at once (**Compute errors**, then
  **Export CSV…**).

## 9. From Python

No command-line subcommand exists for the profile, the Monte-Carlo run or the
map; the functions the dialogs call are public:

```python
from larmor import autofit, chi2map
from larmor.loader import load_any
from larmor.recipe import Recipe

ppm, amp, rec, meta, warnings = load_any("copy_27Al.recipe.json")
r = Recipe.from_dict(rec)
prof = autofit.error_profile(r, ppm, amp, site=2,
                             param="isotropic_chemical_shift_ppm",
                             window_ppm=(150, -80), parallel=True)
print(prof.summary)                       # the readout of §4
print(prof.values, prof.chi2 / prof.chi2_min)
mc = autofit.monte_carlo_errors(r, ppm, amp, window_ppm=(150, -80),
                                n_trials=200, seed=0, parallel=True)
print(mc.report())                        # the text of §5
A, B, Z, (a0, b0) = chi2map.chi2_surface(rec, ppm, amp, (150, -80),
                                         (2, "isotropic_chemical_shift_ppm"),
                                         (2, "sigma_Cq_MHz"), n=15)
```

`parallel=True` spreads the refits over a process pool, as the dialogs do.
The same `seed` reproduces the same Monte-Carlo trial set regardless of how
the work is scheduled.

## Where to read more

**Help > User manuals**: *1D spectra — processing & fitting*, §3 (the three
estimators and the results strip) and *Fitting glasses for publication
(Edén 2023)* for what to report.
