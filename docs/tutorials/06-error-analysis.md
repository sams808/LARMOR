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

All three also assume that neighbouring points carry independent noise. A
processed spectrum is zero-filled and apodised, so they do not: for this
spectrum (400 complex points zero-filled to 2048, EM 100 Hz) the errors of
well-determined parameters come out about 2.6 times too small. Every fit
reports the residual's lag-1 autocorrelation and the prediction from the
processing; **Fit > Errors > Correlated noise…** sets the remedies (fit
every 5th point here, or multiply the errors by the predicted factor). The
**Error analysis** manual (Help > User manuals) explains them; the numbers
below are the plain covariance errors.
<!-- measured 0.17 development (worktree branch after 1bca162), 2026-12-09: `larmor fit copy_27Al.recipe.json` on a fresh copy of the shipped recipe prints "processing: 400 of 1024 complex points, zero-filled ×5.12 to SI 2048, window EM 100 Hz: predicted noise lag-1 autocorrelation 0.89, error inflation ×2.64; fitting every 5th point would remove most of it" -->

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
    s0_pos:    63.5134362 +/- 0.14086122 (0.22%) (init = 63.52397)
    s0_sigma:  1.61194335 +/- 0.03240916 (2.01%) (init = 1.616781)
    s0_dCS:    15.6205035 +/- 0.14712527 (0.94%) (init = 15.59353)
    s0_amp:    4108220.57 +/- 15047.8359 (0.37%) (init = 4112180)
    s1_pos:    23.5964047 +/- 21.1142162 (89.48%) (init = 23.73672)
    s1_sigma:  0.38597501 +/- 3.92535134 (1017.00%) (init = 0.415953)
    s1_dCS:    28.3336968 +/- 3.23191531 (11.41%) (init = 28.11952)
    s1_amp:    1187841.80 +/- 58119.5088 (4.89%) (init = 1177590)
    s2_pos:    5.65688302 +/- 0.27450904 (4.85%) (init = 5.66498)
    s2_sigma:  1.58983023 +/- 0.01710734 (1.08%) (init = 1.585871)
    s2_dCS:    13.0755906 +/- 0.50383470 (3.85%) (init = 13.12079)
    s2_amp:    786479.057 +/- 17003.7241 (2.16%) (init = 786275.9)
[[Correlations]] (unreported correlations are < 0.100)
    C(s1_pos, s1_sigma)   = +0.9999
    C(s0_sigma, s1_amp)   = -0.9959
    C(s0_pos, s0_sigma)   = +0.9785
    C(s0_pos, s1_amp)     = -0.9661
    …

normalized RMSD: 0.0062
```
<!-- measured 0.17 development (ci-0.17-dev at 94b2794, the Czjzek kernel with the sideband count of the spinning rate, d95d3a2), 2026-12-10: `larmor fit copy_27Al.recipe.json --window 150 -80` on a fresh copy of the shipped recipe (RMSD 0.006221; on 2026-12-07, after 4f62ec8, RMSD 0.006232 with AlO₄ 63.514 ± 0.143, AlO₅ 23.63 ± 20.6, σ(C_Q) 0.392 ± 3.78, AlO₆ 5.650 ± 0.281), which since 0.16.1 removes the spectrum's constant baseline offset before the fit (0.15.1 quoted RMSD 0.0458 on the uncorrected spectrum); v0.16.1 gave RMSD 0.006234 with AlO₄ 63.52 ± 0.20, AlO₅ 24 ± 62 (σ(C_Q) 0.4 ± 11 MHz), AlO₆ 5.66 ± 0.35 ppm and nine pairs above |r| = 0.95 -->

These are the covariance errors: the inverse of the curvature of χ² at the
minimum, propagated through the correlations. They are honest about the AlO₅
site (δiso = 24 ± 21 ppm, σ(C_Q) = 0.4 ± 3.9 MHz) but they say nothing about
*why* — for that, §3. They also look reassuring for the other two sites
(±0.14 ppm on AlO₄, ±0.27 ppm on AlO₆), and §4 shows what that reassurance
is worth. The `init` values are the ones stored in the shipped recipe, which
was fitted before LARMOR 0.17 changed how a narrow Czjzek line is rendered
(the AlO₅ line, σ(C_Q) ≈ 0.4 MHz, is one); the refit moves every value by
less than its error.

In the app, load the same copy (**File > Open…**, Ctrl+O) and press **Fit**
(F5). Each parameter shows its `± error` in the *Fit parameters* dock, and the
fit-health strip under the spectrum reads, for this fit:

```
⚠ Fit: check    RMSD 0.0062 · χ²ᵣ 674006668.35    degenerate ×4: s1.pos↔s1.sigma (+1.00)    residual: structure left    tail outside window: AlO$_4$ 2 %, AlO$_6$ 2 %
```
<!-- measured 0.17 development (ci-0.17-dev at 94b2794), 2026-12-10: fithealth.assess on the fit result above, called as the main window calls it (quantify rows over the fit window with the fit's amplitude covariance; chi_text, flags; paper/measurements/smallcq/m_tut06_health.py; tails outside the window AlO₄ 1.67 %, AlO₆ 1.96 %); the Report dock header reads "RMSD 0.0062 · χ²ᵣ 674006668.35 · residual within noise · ⚠ structured residual · ⚠ 4 unidentifiable pairs (see Correlations) · ⚠ tail outside window: AlO4 2 %, AlO6 2 %" (the labels are written AlO4 / AlO6 here: a dollar sign outside a code block is read as an equation) -->

Read it left to right. The pill is the verdict: `✓ Fit OK`, `⚠ Fit: check`
(something to look at — the values are readable as they stand) or `✗ Fit: not
physical` (an impossible value, and only that). χ²ᵣ is in the spectrum's
intensity² units (residuals are not divided by a noise estimate), so only its
change between fits of the same spectrum means anything. `degenerate ×4`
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
Strongest: s1.pos↔s1.sigma (+1.00)  ·  s0.sigma↔s1.amp (-1.00)  ·  s0.pos↔s0.sigma (+0.98)  ·  s0.pos↔s1.amp (-0.97)  ·  s1.sigma↔s1.dCS (-0.94)  ·  s1.pos↔s1.dCS (-0.93)
```

and, because four pairs exceed |r| = 0.95, the red banner:

```
⚠ Unidentifiable (|r| ≥ 0.95): s1.pos↔s1.sigma (+1.00)  ·  s0.sigma↔s1.amp (-1.00)  ·  s0.pos↔s0.sigma (+0.98)  ·  s0.pos↔s1.amp (-0.97). These pairs are degenerate — fix or link one, or add a constraint; don't trust their separate values.
```
<!-- measured 0.17 development (ci-0.17-dev at 94b2794), 2026-12-10: correlation matrix of the fit above, formatted as correlation_dialog.py does (paper/measurements/smallcq/m_tutorials_after.py) -->

Three of the four pairs involve the AlO₅ line, two of them through its
amplitude. Its position and its Czjzek width move together with
r = +0.9999: a larger σ(C_Q) shifts the simulated centre of gravity to lower
ppm, which a higher δiso undoes. The ±21 ppm error on δiso is the length of
that valley, not a measurement of the position. The fourth pair,
s0.pos↔s0.sigma, is the same trade-off on the AlO₄ line, where the
spectrum still bounds it (§4, §6). This is the case Tutorial 2 resolves with a constraint from
independent information.

## 4. The χ² profile

**Fit > Errors > χ² profile…** opens *Errors Analysis —
χ² profile*. Choose site `s1 — AlO$_5$` and parameter
`isotropic_chemical_shift_ppm`, then **Scan**. The parameter is fixed at
`points` values (15) spanning `span` standard errors (3) each way around the
fitted value — here ±63 ppm, from the ±21 ppm error of §2 — and *every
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
scanned δiso (ppm):   -40    -31    -22    -13     -4      6     15     24     33     42     51     60     69     78     87
χ² / χ²min:          4.277  4.277  4.220  3.254  8.648  5.534  3.553  1.011  1.010  1.000  1.461  1.368  4.192  4.252  4.277
```
<!-- measured 0.17 development (ci-0.17-dev at 11f2ee9 + the H13 working tree; the 1D fit is the same at 94b2794), 2026-12-10: autofit.error_profile(recipe, ppm, amp, site=1, param="isotropic_chemical_shift_ppm", window_ppm=(150, -80), n_points=15, span=3.0) on the fit of §2 (paper/measurements/scripts/m3_al27_check.py); 2026-12-07, after 4f62ec8: lowest at 41 ppm, 8.5× at -3 ppm -->

Far from the fit the AlO₅ line leaves the central band and the other two
sites absorb what they can: χ² sits at about 4.2 times the minimum (at
−4 ppm, on top of the AlO₆ line, the refit lost its way, 8.6× the minimum).
Near the fit the curve is flat from 24 to 42 ppm, and its lowest point is
not the fitted value. The readout under the plot, and the note below it:

```
s1.isotropic_chemical_shift_ppm = 41.69 [1σ: 40.19 … 41.73]
1σ interval narrower than the scan step: an interpolation inside one step, not a result — rescan finer (span 1, 31 points); if a side then opens, widen the span · the scan reached a χ² 1.1 % below the fit's own (isotropic_chemical_shift_ppm = 41.69 there): the fit had not converged — Fit again (Auto fit finds it), then rescan
```
<!-- measured 0.17 development (ci-0.17-dev at 11f2ee9 + the H13 working tree), 2026-12-10: the same error_profile call as above on a fresh `fit.fit` of the shipped recipe (window 150 … -80, RMSD 0.006221; chi2_fit / chi2_min 1.0108); 2026-12-09 (after 1bca162, RMSD 0.006232): 41.3 [1σ: 40.08 … 41.34], 1.2 % below -->

Two things are wrong. The 1.5 ppm interval is not a measurement: the
crossings are interpolated inside a 9 ppm step, because the scan range —
set from the ±21 ppm covariance error — is far too wide to resolve the
interval it was meant to bracket. And at 42 ppm the refits found a χ²
*below* that of the fit on screen: the fit of §2 is a local minimum. First
resolve the valley around the fit: set `span` to 0.3 (±6 ppm) and **Scan**
again:

```
scanned δiso (ppm):   17.3   18.2   19.1   20.0   20.9   21.8   22.7   23.6   24.5   25.4   26.3   27.2   28.1   29.0   29.9
χ² / χ²min:          2.382  1.988  1.632  1.339  1.133  1.024  1.000  1.000  1.000  1.001  1.001  1.003  1.005  1.006  1.007

s1.isotropic_chemical_shift_ppm = 22.69 [1σ: 22.63 … 26.44]
```
<!-- measured 0.17 development (ci-0.17-dev at 11f2ee9 + the H13 working tree), 2026-12-10: the same call with span=0.3 (m3_al27_check.py; 2026-12-09: 22.75 [1σ: 22.67 … 26.41]); span=0.1 (±2 ppm) stays within 0.1 % of the minimum above 22.4 ppm and reports "s1.isotropic_chemical_shift_ppm = 22.69; 1σ: ≥ 22.36 (upper side not bounded within the scan, which ends at 25.71)" with the note "1σ not bounded on the upper side within the scan: read it as an open bound, not an interval; … rescan wider and finer (span 2, 31 points)" -->

Now the bottom of the valley is visible, and it is lopsided: χ² doubles
within 6 ppm on the low side, while on the high side it is flat to within
0.1 % from 22.7 to 26.3 ppm and has risen by only 0.7 % at 29.9 ppm. The
interval at this minimum is about 23–26 ppm — four ppm wide rather than the
±21 ppm of §2. A flat or lopsided profile is the signature of an
undetermined parameter; a determined one gives a parabola.

**Rescan as suggested** runs the scan the first note proposed instead:
`span` 1 (±21 ppm) with 31 points, 1.4 ppm apart. It covers both minima. It
finds the χ² 2.0 % below the fit's own at 39.08 ppm, reports
`39.08 [1σ: 39.06 … 39.88]` around that point, and again says the fit had not
converged. Two of its 31 refits lost their way (at 6.7 and 37.7 ppm they sit
4 % and 9 % above their neighbours): a single high point in a profile is a
refit that failed, not structure. A narrower scan that leaves a side open
reports an open bound, not an interval, e.g. `1σ: ≥ 22.36 (upper side not
bounded within the scan, which ends at 25.71)` for `span` 0.1.
<!-- measured 0.17 development (ci-0.17-dev at 94b2794), 2026-12-10: error_profile(..., n_points=31, span=1.0) on the fit of §2 (paper/measurements/audit20/fix/t06_h1_remeasure.py); scanned 2.5 … 44.7 ppm; χ²/χ²min 1.0415 at 6.71 ppm between 5.64 and 5.00, 1.0940 at 37.67 ppm between 1.0009 and 1.0000; the note reads "the scan reached a χ² 2.0 % below the fit's own (isotropic_chemical_shift_ppm = 39.08 there): the fit had not converged — Fit again (Auto fit finds it), then rescan"; 2026-12-09 (after 1bca162): 1.8 % below at 38.75, [1σ: 38.72 … 40.2] -->

The wide scan already showed where the valley leads. **Fit > Auto fit…**
(restarts from perturbed starting points) lands on the lower minimum:

| | plain fit (§2), RMSD 0.00622 | Auto fit, RMSD 0.00616 |
|---|---|---|
| AlO₄ δiso (ppm) | 63.51 ± 0.14 | 62.29 ± 0.10 |
| AlO₅ δiso (ppm) | 24 ± 21 | 29 ± 55 |
| AlO₅ σ(C_Q) (MHz) | 0.4 ± 3.9 | 0.3 ± 14 |
| AlO₅ width (ppm) | 28.3 ± 3.2 | 45.6 ± 3.1 |
| AlO₆ δiso (ppm) | 5.66 ± 0.27 | 4.08 ± 0.14 |
<!-- measured 0.17 development (ci-0.17-dev at 11f2ee9 + the H13 working tree; refitted at 94b2794 to the same values, t06_h1_remeasure.py), 2026-12-10: autofit.auto_fit(recipe, ppm, amp, window_ppm=(150, -80), n_starts=12, seed=0) on the fit of §2: "best RMSD 0.00616 over 13 starts (1 beat the plain fit)", best 0.006156, reached by two of the 13 starts (paper/measurements/scripts/m3_al27_check.py); at that minimum s1_pos and s1_sigma correlate at +1.00, s1_dCS with both at -0.99. 2026-12-07 (after 4f62ec8, before the kernel's sideband count followed the spinning rate): RMSD 0.006175 with AlO₅ at 38.9 ± 2.5 ppm, σ(C_Q) 1.23 ± 0.17 MHz; v0.16.1 found RMSD 0.00617 with AlO₅ at 29 ± 548 ppm and σ(C_Q) 0.2 ± 165 MHz -->

Two decompositions, 1 % apart in RMSD. In the second the AlO₅ line is
broader (46 against 28 ppm) and its position is no better known than in the
first: 29 ± 55 ppm, with δiso and σ(C_Q) again correlated at +1.00. The wide
scan above put its lowest χ² at 39 ppm, the multi-start fit at 29 ppm; the
two χ² differ by less than 0.1 %. What the second minimum does fix is the
other two lines, which have moved to make room for the broader AlO₅: AlO₄ by
1.2 ppm, nine times its covariance error, AlO₆ by 1.6 ppm, almost six times
its own. Scanned on its own at the default span, the AlO₄ position gives a
clean parabola, `63.51 [1σ: 63.36 … 63.64]`, in line with ±0.14 ppm — and
that parabola is equally blind to the second minimum, as is the AlO₆ one
(`5.657 [1σ: 5.408 … 5.915]`) until its `span` is raised to 10, where the
scan finds a χ² 0.9 % below the fit's at 3.7 ppm. A covariance error, a
narrow profile and (§5) a Monte-Carlo run each describe the minimum they
were run in. The spread between minima is the larger uncertainty here, and
only a wide profile or a multi-start fit shows it. The shipped recipe stays
at the plain-fit minimum; quote neither set of AlO₅ numbers.
<!-- measured 0.17 development (ci-0.17-dev at 94b2794), 2026-12-10: error_profile on site 0 and site 2 positions at span=3.0, and site 2 at span=10.0 ("the scan reached a χ² 0.9 % below the fit's own (isotropic_chemical_shift_ppm = 3.696 there)"; paper/measurements/smallcq/m_tutorials_after.py); 2026-12-07 (after 4f62ec8): site 2 5.65 [1σ: 5.396 … 5.906], 0.3 % below at 3.646 -->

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
Monte-Carlo errors from 200/200 synthetic refits · noise σ = 2.566e+04

s0.isotropic_chemical_shift_ppm       63.5163 ± 0.1493   (0.23%)
s0.sigma_Cq_MHz                       1.61251 ± 0.03311   (2.05%)
s0.shift_fwhm_ppm                     15.6173 ± 0.1596   (1.02%)
s0.amplitude                      4.10628e+06 ± 1.415e+04   (0.34%)
s1.isotropic_chemical_shift_ppm       23.6397 ± 0.3737   (1.58%)
s1.sigma_Cq_MHz                      0.385726 ± 0.05053   (13.10%)
s1.shift_fwhm_ppm                     28.2555 ± 1.115   (3.95%)
s1.amplitude                      1.18677e+06 ± 5.852e+04   (4.93%)
s2.isotropic_chemical_shift_ppm       5.67663 ± 0.229   (4.03%)
s2.sigma_Cq_MHz                       1.58839 ± 0.01708   (1.08%)
s2.shift_fwhm_ppm                     13.1341 ± 0.4913   (3.74%)
s2.amplitude                           786518 ± 9968   (1.27%)
```
<!-- measured 0.17 development (ci-0.17-dev at 11f2ee9 + the H13 working tree; the 1D fit is the same at 94b2794), 2026-12-10: autofit.monte_carlo_errors(recipe, ppm, amp, window_ppm=(150, -80), n_trials=200, seed=0, parallel=True) on the fit of §2 (paper/measurements/scripts/m3_al27_check.py; trial ranges and skewness from its al27_data.npz, read by audit20/fix/t06_h1_remeasure.py: AlO₄ 63.134 … 63.919, skewness -0.01; AlO₅ 22.587 … 24.738, 0.32; AlO₆ 5.118 … 6.399, 0.27); 2026-12-07 (after 4f62ec8): noise 2.571e+04, AlO₅ ± 0.3971, skewness 0.05 -->

Compare with §2 site by site:

- AlO₄: δiso 63.52 ± 0.15 ppm (Monte-Carlo) against 63.51 ± 0.14 ppm
  (covariance). Same scale; the two estimators agree. The 200 trials ranged
  from 63.13 to 63.92 ppm: none came near the 62.29 ppm of the second
  minimum of §4.
- AlO₅: ±0.37 ppm against ±21 ppm — more than fifty times smaller. The
  trials for this site ranged from 22.6 to 24.7 ppm: every trial starts from
  the best fit and is fitted with the same tolerance, so it settles in the
  flat bottom of the valley §4 mapped and never walks along it to the lower
  χ² that §4 found further up. The Monte-Carlo σ of a degenerate parameter is not a
  confidence interval. Its histogram here is only mildly skewed (skewness
  0.3) and looks roughly Gaussian, so nothing in the run itself warns of
  this; only §4 does.
- AlO₆: ±0.23 ppm against ±0.27 ppm; the trials ranged from 5.1 to 6.4 ppm.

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
  ±0.10 MHz): along σ(C_Q) at the fitted δiso, χ² changes by 24 % over the
  whole range; along δiso at the fitted σ(C_Q) it climbs to 24× — yet the
  profile of §4 was flat over the upper half of the same ±6 ppm. The two
  agree: the map holds every other free parameter fixed while the profile lets
  them follow, and the valley of §3 runs through the width and amplitude of
  the line as well as through this plane.
- `s0.isotropic_chemical_shift_ppm` against `s0.sigma_Cq_MHz`: a closed
  basin. Along δiso (±16 ppm) χ² climbs to 1600 times its minimum, along
  σ(C_Q) (±0.40 MHz) to 240 times, and the ellipse is visibly tilted along
  the +0.98 correlation of §3.
<!-- measured 0.17 development (ci-0.17-dev at 94b2794), 2026-12-10: chi2map.chi2_surface on the fit of §2 for both pairs, n=15, span 0.25 (paper/measurements/smallcq/m_tutorials_after.py: AlO₅ σ 23.5 %, δiso 24.0×; AlO₄ δiso 1601×, σ 238×; 2026-12-07, after 4f62ec8: 24.7 %, 23.8×, 1594×, 237×) -->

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
    # function evals   = 20
    # data points      = 663
    # variables        = 13
    chi-square         = 5.3757e+11
    reduced chi-square = 8.2703e+08
    …
[[Variables]]
    s0_pos:   17.2677535 +/- 0.02220772 (0.13%) (init = 17.26775)
    s0_cq:    2.14850365 +/- 0.00656488 (0.31%) (init = 2.148504)
    s0_eta:   0.78986104 +/- 0.02825563 (3.58%) (init = 0.789861)
    s0_dcq:   0.01772481 (fixed)
    s0_deta:  0.9993746 (fixed)
    …
    s2_pos:  -0.32801458 +/- 0.00304390 (0.93%) (init = -0.3280146)
    s2_fwhm:  2.82609970 +/- 0.00546343 (0.19%) (init = 2.8261)
    …
normalized RMSD: 0.0031
…
finished at a bound (held for the errors): s0.eta_fwhm, s0.line_fwhm_ppm, s1.line_fwhm_ppm
no effect on the model (held for the errors, no error of their own): s0.Cq_fwhm_MHz, s1.Cq_fwhm_MHz, s1.eta_fwhm
```
<!-- measured 0.17 development (ci-0.17-dev at 94b2794, the Czjzek kernel with the sideband count of the spinning rate, d95d3a2), 2026-12-10: `larmor fit copy_11B.recipe.json --window 30 -30` on a fresh copy of the shipped recipe (paper/measurements/scripts/m2_b11_control.py; the `init` column is the start of the last solver pass, not the recipe's stored values); the two elided lines after the RMSD are the residual autocorrelation and processing notes of §2. The same command just before d95d3a2 gave chi2 5.4114e11, eta 0.768 ± 0.026, BO4 -0.3229 ± 0.0029 (paper/measurements/audit20/fix/t06_11b_fit_wt_*.log) -->

The recipe leaves 19 parameters free and the report counts 13. The last
two lines say where the other six went, and the recipe records the same
two facts in its notes.

**Three widths have no effect on the model.** They are the C_Q
distribution widths of both BO₃ lines and the η distribution width of the
second, all narrower than the step of the grid the lineshape is computed
on. Changing one of them by the step the solver uses leaves the simulated
spectrum exactly unchanged. A parameter without effect has no derivative,
the covariance matrix cannot be inverted, and then **no** parameter of the
fit gets an error — which is what this fit returned up to version 0.16.0.
Since 0.16.1 the fit looks for such parameters, holds them, and fits again.
They stay free in the recipe and carry no error. "No effect" is a
statement about small changes: made 3 to 5 times larger, each of the three
changes the simulated spectrum. From where they are, the fit cannot refine
them.
<!-- measured 0.17 development (ci-0.17-dev at 94b2794), 2026-12-10: rms change of the model in the window over the rms of the model, each parameter alone multiplied by 1.5, 2, 3, 5, on the fit above (paper/measurements/scripts/m2j_b11_no_effect_scaled.py) — s0.Cq_fwhm_MHz 0, 0, 3.0e-4, 1.0e-3; s1.Cq_fwhm_MHz 5.9e-4, 1.3e-3, 3.0e-3, 7.8e-3; s1.eta_fwhm 0, 0, 9.6e-4, 4.9e-3 -->

**Three widths finished on a bound.** The η distribution of the first BO₃
line went to 1, the largest value the parameter allows, and the line
broadening of both BO₃ lines went to 0, the smallest. They are held there
for the errors, so every error printed is conditional on six held values.

### The lowest residual is not the answer

The fit lowered the RMSD from 0.0035 to 0.0031 by changing the first BO₃
line. The shipped recipe starts that line at η = 0.07 with an η distribution
0.16 wide, close to the published fit it was imported from. The fit moved
it to η = 0.79 with a distribution as wide as η itself can go.

The recipe bounds η of both BO₃ lines at 0.8. Boron in borate and
borosilicate glasses is known well enough to set that bound from outside
the spectrum: BO₃ at δiso 10–20 ppm with C_Q 2.4–2.8 MHz, η near 0 without
non-bridging oxygens and 0.4–0.8 with one or two; BO₄ near 0 ppm with a
small C_Q (Edén 2023, §5.2 and §6.3.1, quoted in the manual page
*Literature shift ranges — data & sources*). The bound is the top of the
BO₃ range. It excludes η between 0.8 and 1, which no BO₃ site has, and
nothing else; the fit above ends just below it.

The fit above is one of several minima. Fitted from other starts of that η,
and with **Fit > Auto fit** (12 restarts, seed 0), the same recipe ends in
four different places:

| | A | B (the fit above) | C | D |
|---|---|---|---|---|
| reached from | η and its width fixed at 0 | `larmor fit` from the shipped recipe; η start 0, 0.05, 0.1, 0.2, 0.4 | Auto fit from η start 0.05 | Auto fit from the shipped recipe |
| RMSD | 0.0035 | 0.0031 | 0.0022 | 0.0022 |
| χ² | 6.72 × 10¹¹ | 5.38 × 10¹¹ | 2.719 × 10¹¹ | 2.714 × 10¹¹ |
| first line: δiso, C_Q, η | 16.31 ppm, 2.08 MHz, 0 | 17.27 ppm, 2.15 MHz, 0.79 | 17.29 ppm, 2.58 MHz, 0.30 | 17.32 ppm, 2.59 MHz, 0.38 |
| second line: δiso, C_Q, η | 11.65 ppm, 2.61 MHz, 0.34 | 11.53 ppm, 2.60 MHz, 0.26 | 5.18 ppm, 1.65 MHz, 0.8 (bound) | 5.10 ppm, 1.65 MHz, 0.8 (bound) |
| BO₄ position (ppm) | −0.3144 ± 0.0033 | −0.3280 ± 0.0030 | −0.3322 ± 0.0030 | −0.3373 ± 0.0031 |
<!-- measured 0.17 development (ci-0.17-dev at 25521e1, the grey-band stall kick), 2026-12-11: A = fit.fit with s0 eta and eta_fwhm fixed at 0 (chi2 6.7218e11, BO4 -0.31442 +- 0.00334; a refit from its result returns 6.7217e11; paper/measurements/audit20/fix/t06_b11_A.py); B = the fit above; C = autofit.auto_fit(recipe, ppm, amp, window_ppm=(30, -30), n_starts=12, seed=0) with s0.eta = 0.05 ("best RMSD 0.00223 over 13 starts (1 beat the plain fit)", chi2 2.719e11, BO4 -0.33225 +- 0.00299); D = the same call on the shipped recipe ("best RMSD 0.00223 over 13 starts (1 beat the plain fit)", chi2 2.714e11, BO4 -0.33732 +- 0.00307; paper/measurements/scripts/m2l_b11_autofit.py, out/tutorial6/autofit_*.recipe.json). Free fits in one process (m2k_b11_starts.py): shipped start 5.3716e11 (eta 0.784); eta starts 0, 0.05, 0.1, 0.2, 0.4 at 5.3735e11, 5.3711e11, 5.3741e11, 5.3731e11, 5.3750e11 (eta 0.776 to 0.785); eta_fwhm start 0 at 6.715e11 with eta and eta_fwhm 0. At 94b2794 (before the grey kick): A 6.7182e11 (BO4 -0.3142 +- 0.0027); Auto fit from the shipped recipe 2.778e11 with the second line at 5.46 ppm, 1.70 MHz (BO4 -0.3271 +- 0.0026), from eta 0.05 2.719e11 as now. Before d95d3a2 (2026-12-09): A 6.65e11, B 5.41e11 (eta 0.77, BO4 -0.3229), C 2.76e11 (second line 5.24 ppm), D 2.68e11 with the second line at 1.8 ± 2.8 ppm, 0.7 ± 1.8 MHz under the BO4 line (BO4 -0.3897 ± 0.0066), and an eta 0 start ended next to A -->

A free fit started with the η width at 0 ends at A (χ² 6.72 × 10¹¹, η and
its width both 0); started at η = 0, 0.05, 0.1, 0.2 or 0.4 with the
shipped width, it reaches B, the five ends within 0.07 % in χ². During
0.17 development the start at η = 0.05 could also stop at a fifth point
(χ² 5.80 × 10¹¹, η 0.68) when other fits had run before it in the same
process. That point is no minimum: the solver stopped there with a width
on its bound, and refits from nudges of any line position go down to B,
7 % lower. The fit now moves such a stop once and fits again, and every
start above ends at B.
<!-- measured 0.17 development (ci-0.17-dev at 25521e1), 2026-12-11: fit.fit from the shipped recipe with s0.eta set, window (30, -30), after two 27Al fits in the same process (paper/measurements/scripts/m2p_stall_check.py; log paper/measurements/audit20/fix/m2p_stall_check_grey4.log): shipped -> 5.3721e11 (eta 0.785, 1703 evaluations); eta 0 -> 5.3726e11, 0.05 -> 5.3727e11, 0.1 -> 5.3724e11, 0.2 -> 5.3745e11, 0.4 -> 5.3726e11, all reported converged; in m2k_b11_starts.py 5.3711e11 to 5.3750e11. The fifth point, at 94b2794: the same script, eta 0.05 -> 5.798e11 (eta 0.680, RMSD 0.003259) reported converged; refits from +-0.01 ppm nudges of each line position and the two STALL_KICK kicks reach 5.372e11 (paper/measurements/audit20/fix/ci_b11_580_*.log); the same point ended the eta 0.1 start on the hosted macOS runner. 2026-12-09 (before d95d3a2): eta 0 and 0.2 ended at 5.80e11 in this script -->

Each step down in χ² is large but the last: B is 20 % below A, C 49 %
below B, D 0.2 % below C. On χ² alone D is the answer. Now compare each line with the ranges
above.

- **C and D**: the first line is a BO₃ by every range (17.3 ppm, C_Q
  2.6 MHz, η 0.3–0.4). The second line moved from 11.5 ppm to 5.2 ppm in
  C and 5.1 ppm in D, with C_Q 1.65 MHz and η on the bound in both. That is neither a BO₃ nor a BO₄ by those ranges, and no line is
  left near 11.5 ppm. The lowest residuals come from a line that stands for
  no boron species the model was built to describe.
- **B**: the η of the first line fits BO₃ with non-bridging oxygens, but its
  η distribution is spread over the whole range, which describes no single
  kind of site. The same freedom could be absorbing what a two-line model
  misses.
- **A**: the closest to the published fit, with the highest χ².

In A and B, C_Q of the 16–17 ppm line (2.09 and 2.15 MHz) sits below the
BO₃ range. Only C and D put it inside (2.58 and 2.59 MHz), at the price of
a second line that is no BO₃.

A smaller residual says that the model reproduces the points better. It
does not say that the parameters describe the glass. Here, the fits with
the lowest residual are the ones least like the glass. The BO₄ line, which
has no quadrupolar parameters, moves by 0.023 ppm across the four: 7 to 8
times the error each of them quotes. No error bar in this tutorial
contains that spread, because every one of them is computed inside one
minimum of one model. The choice of model and minimum is a separate
uncertainty.

The η bound settles one question and not the other. It removes the η
values no BO₃ site has, and C and D pass it: their second line leaves the
BO₃ range through δiso and C_Q, which the recipe leaves unbounded. Settle
the rest with more information from outside the spectrum: bounds on δiso
and C_Q that keep each line inside the range of its species, a ¹¹B MQMAS
map that separates the BO₃ environments, a second magnetic field, or the
composition. Until then, report the fits that remain plausible and the
spread between them.

### The three error estimates on this fit

The χ² profile of the BO₄ position (**Fit > Errors > χ² profile…**, site
`s2 — BO$_4$`, parameter `isotropic_chemical_shift_ppm`, **Scan**) takes its
range from the covariance error, ±3σ:

```
scanned δiso (ppm):  -0.3371  -0.3358  -0.3345  -0.3332  -0.3319  -0.3306  -0.3293  -0.3280  -0.3267  -0.3254  -0.3241  -0.3228  -0.3215  -0.3202  -0.3189
χ² / χ²min:           1.0421   1.0302   1.0198   1.0114   1.0061   1.0028   1.0007   1.0000   1.0003   1.0033   1.0010   1.0026   1.0047   1.0068   1.0098
```
<!-- measured 0.17 development (ci-0.17-dev at 25521e1), 2026-12-11: autofit.error_profile(recipe, ppm, amp, site=2, param="isotropic_chemical_shift_ppm", window_ppm=(30, -30)) on the fit above (paper/measurements/scripts/m2_b11_control.py, out/b11_control.json); no note; chi2_fit / chi2_min = 1.000000. At 94b2794 the points at -0.3241 and -0.3189 ppm read 1.0026 and 1.0115, the interval the same. 2026-12-09 (before d95d3a2): -0.3229 [1σ: -0.3248 … -0.3191] with one refit stopped before its minimum -->

With ν = 663 − 19 = 644 the 1σ level lies 0.16 % above the minimum and the
readout is `-0.328 [1σ: -0.3299 … -0.3262]`: 0.0019 ppm on the low side
and 0.0018 ppm on the high side. The curve is not quite smooth: the point
at −0.3254 ppm stands above the next one out, a refit that ended a little
high. The high-side crossing is interpolated toward that point, so read
that side as at least 0.0018 ppm. A profile is no better than its refits.

Both halves are narrower than the covariance error of 0.0030. The two do
not measure the same thing. The covariance holds the six parameters listed
above and assumes χ² is a parabola; each refit of the profile fits the
recipe as written, leaves those parameters free, including the three widths
held at their bounds, and follows χ² as it is.

The Monte-Carlo run of §5 measures the same freedom, with one number per
parameter. With all 19 parameters of the recipe free, 200 trials give
`-0.327308 ± 0.003231` for the BO₄ position, 1.06 times the covariance
error. The η width of the first BO₃ line leaves its bound in 199 of the
200 trials, and that line's position, C_Q, η and shift width come out 1.58
to 1.73 times the covariance ones (position 0.036 against 0.022 ppm, C_Q
0.011 against 0.0066 MHz, η 0.045 against 0.028). Fix the six held
parameters in the recipe and run it again. The same 200 synthetic spectra
then give errors between 0.77 and 1.05 times the covariance ones, for all
13 parameters.
<!-- measured 0.17 development (ci-0.17-dev at 418344c with the at-bound rule of the stall prediction, development-notes 38), 2026-12-11: autofit.monte_carlo_errors(recipe, ppm, amp, window_ppm=(30, -30), n_trials=200, seed=0), first on the fitted recipe as is (paper/measurements/scripts/m2_b11_control.py; first line 0.036, 0.01134, 0.04468, 0.08709 against 0.02221, 0.006565, 0.02826, 0.05383), then with vary = false on the six parameters the fit listed (m2h_b11_mc_held.py: BO4 0.002896 against its fit's 0.003044, s0.eta 0.77, s1.shift_fwhm 0.85, the rest 0.86 to 1.05); a trial counts as not moved within 1e-6 of its start; not moved, first run: the three no-effect parameters in 172 of 200, s0.line_fwhm_ppm in 61, s1.line_fwhm_ppm in 21, s0.eta_fwhm and s2.shift_fwhm_ppm in 1, every other parameter in none (m2i_b11_mc_unmoved.py; logs paper/measurements/audit20/fix/remeasure_*_kkt.log). At 25521e1 (before the at-bound rule): BO4 -0.327317 +- 0.003223, first line 1.56 to 1.71, held 0.76 to 1.04. At 90fd391 (first grey kick): first line 1.56 to 1.70, BO4 0.003212. At 94b2794 (before the grey kick, which now also kicks trials that stop with a width on a bound): BO4 0.003137, 1.03 times; first line 1.1 to 1.35 times; no-effect parameters not moved in 197. 2026-12-09 (before d95d3a2): BO4 0.003291, 1.14 times; first line 1.2 to 1.45 times; held 0.95 to 1.15 -->

The covariance error is therefore the error *with those six parameters
where they are*. The η of the first BO₃ line reads 0.790 ± 0.028 there: a
precise number for a value that the previous section could not interpret.
On this fit the three estimates of the BO₄ position agree within a factor
of 1.8 (0.0018 to 0.0032 ppm); on the first BO₃ line the Monte-Carlo errors
are the larger. Quote the larger, and name what was held.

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
  propagation of the fit's full covariance (amplitudes and lineshape
  parameters) and inherit its limitations.
- The Report's family sums and named ratios (the Σ rows and N₄ of lines
  tagged in the `family` column) take their error from the Monte-Carlo
  per-trial integrals once **Use as fit errors** is pressed (the dialog
  lists `s0.population_pct`, `family.BO4`, `ratio.N4` with histograms), from
  the fit's full covariance right after a plain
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
