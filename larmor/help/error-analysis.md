# Error analysis — uncertainties & correlated noise

> How LARMOR estimates the uncertainty of a fitted value, what each estimator
> assumes, and what to do when the assumption fails. The most common failure
> is **correlated noise**: a processed spectrum is apodised and zero-filled, so
> neighbouring points share their noise, and every estimator below assumes they
> do not. The tools are under **Fit ▸ Errors**; the same options exist on the
> command line and in the recipe.

---

## 1 · The estimators

| Tool | What it does | Assumes |
|---|---|---|
| **Covariance** (every fit) | the standard error from the curvature of $\chi^2$ at the minimum, $s^2 (J^\mathsf{T}J)^{-1}$ | a locally quadratic $\chi^2$, independent points |
| **χ² profile** (Fit ▸ Errors ▸ χ² profile…) | steps one parameter, refits all the others at every point, reads the interval where $\chi^2$ crosses $\chi^2_\min (1 + 1/\nu)$ (1σ) and $\chi^2_\min (1 + 3.84/\nu)$ (2σ) | independent points (the levels scale with $\nu$, the number of points minus free parameters) |
| **Monte Carlo** (Fit ▸ Errors ▸ Monte-Carlo errors…) | adds noise at the level of the residual over the fitted points (the zones, or the fit window) to the best-fit model and refits $N$ times; the error is the spread | the model is right; white noise unless **correlated** is chosen |
| **Parameter correlations**, **χ² map** | which pairs the data cannot separate; the map holds the other free parameters at their fitted values, moves a parameter linked to a scanned one with it, and sums over the fitted points (the zones, or the fit window, every k-th point with a fit step) | — |

Use more than one when a number matters. In a degenerate valley (two lines
that trade intensity, a parameter that drifts along a ridge) no estimator
based on a standard error is valid: the profile is the one that shows it.

---

## 2 · χ² profile: intervals, open bounds and rescans

The profile scans **span** error bars each way (25 % of the value when the fit
gave none) with **points** refits. Its result line reads:

- `name [1σ: lo … hi]` — both crossings were found inside the scan.
- `1σ: ≤ hi (lower side not bounded within the scan, which starts at …)` —
  one side did not cross. Read it as an **open bound**, not an interval: the
  parameter may be poorly determined. The same wording for the upper side, and
  `1σ not bounded on either side within the scan` when neither crossed.
- A side that runs into the parameter's own **min** or **max** is reported as
  not bounded by the data up to that limit.
- `1σ interval narrower than the scan step` — both crossings fall inside one
  step: an interpolation, not a result.

When a side is open, or the interval is narrower than a step, the note
proposes a rescan: **wider and finer** for an open side (span at least 2, and
twice the current one; at least 31 points), **finer** for a sub-step interval
(span at most 1, at least 31 points). **Rescan as suggested** in the profile
window runs it. From Python, `prof.rescan` holds the proposed `span` and
`n_points`; `prof.open_side` names the open side.

On synthetic ²⁷Al spectra with a poorly determined five-coordinated line
(the coverage study of 2026-12-08), the default scan (span 3, 15 points)
gave a sub-step interval in 86 of 100 cases, covering the true value 31 % of
the time; a scan of span 1 with 31 points bracketed all 40 cases tried and
covered 88 %. Intervals left open by a narrow scan covered 83–90 % when read
as open bounds.

The profile fits the same points as the fit itself: the fit window or
zones, and every *k*-th point when **fit every** is set (§4).

---

## 3 · Correlated noise in processed spectra

TopSpin transforms the first $n$ = TDeff/2 complex points of the FID,
multiplied by the window $w_j$ (EM, GM, sine, QSINE, TRAF), zero-filled to SI
points. For white noise in the FID, the noise of the real spectrum has the
autocorrelation

$$\rho(k) = \frac{\mathrm{Re}\sum_j w_j^2\, e^{-2\pi i k j / \mathrm{SI}}}{\sum_j w_j^2}$$

(Wiener–Khinchin for windowed white noise). The zero-fill factor SI/$n$ and
the line broadening set its width. A least-squares error that assumes
independent points is then too small by

$$f = \sqrt{1 + 2\sum_{k \geq 1} \rho_k}, \qquad N_\mathrm{eff} = N / f^2,$$

the effective number of independent points. The χ² profile and the white-noise
Monte Carlo are too narrow by about the same factor.

### What every fit reports

Next to the RMSD — in the Report (a **Noise correlation** block), the status
bar, the fit-health tooltip, the command-line output and `recipe.fit_noise`:

- **the residual's lag-1 autocorrelation** $\rho_1$ and $N_\mathrm{eff}$, with
  $f$ summed over the residual's autocorrelation on the fitted points up to
  its first lag at or below zero (at most a quarter of the points; the note
  says when that limit is reached). The residual also holds any misfit
  (sidebands, a missing line, baseline), which this $f$ includes. On noise
  alone its median is 0.87–1.07 of the true $f$, single spectra between
  about 0.75 and 1.2 times it (windows from none to EM 100 Hz at 3 Hz per
  point); up to 0.16 it was
  summed over 10 lags, which caps it at 4.58 and read it 1.1–2.2 times too
  small once the noise correlation spans more than a few points;
- **the prediction from the processing**, for a TopSpin `1r`: the points
  used, the zero fill, the window, the predicted $\rho_1$ and $f$. The
  prediction needs the dataset's `acqus` and `procs` and is not made when
  LARMOR processed the spectrum from the raw FID, when the recipe applies a
  step that changes the noise (apodisation, zero fill, smoothing — baseline,
  phase, referencing and scaling are fine), or when the point spacing does
  not match SW/SI. The reason is stated instead.

The prediction's $f$ is the whole correlation lobe: $\rho$ summed over one
period, minus its constant floor ($\frac{1}{2} w_0^2/\sum w_j^2$ for an
exponential window), which comes from the first FID point and is the same
offset at every spectral point. For an exponential window and every point
this is $\sqrt{\mathrm{SI}\, w_0^2 / (2\sum_j w_j^2)}$.

Correlated noise is a property of the processing, not a fault of the fit.
When the prediction is available, the fit-health check of the residual
(`residual: structure left`) is made against it, on every k-th point, and
the noise alone raises no flag. Without it the check assumes white noise:
a zero fill of three times or more, or any window, then raises that chip
on a fit whose model is right.

### On the shipped ²⁷Al example (`examples/pCABS2-4/3616`)

TD 2048, TDeff 800 (400 complex points), SI 2048 (zero fill ×5.12), EM 100 Hz.

| | $\rho_1$ | $f$ |
|---|---|---|
| predicted from acqus/procs, every point | 0.888 | 2.64 |
| measured on signal-free baseline windows | 0.889 | — |
| fit residual, every point (fit window 150 … −80 ppm) | 0.97 | about 6.1 ($N_\mathrm{eff}$ ≈ 17 of 614) |
| predicted, every 5th point | 0.14 | 1.18 |
| fit residual, every 5th point | 0.72 | about 2.7 ($N_\mathrm{eff}$ ≈ 16 of 123) |

The residual stays more correlated than the noise: it also holds the misfit
of the three-line model (its standard deviation is 1.8 times that of the
baseline noise).

---

## 4 · What to do about it

Both options are off by default, are saved in the recipe, and are set in
**Fit ▸ Errors ▸ Correlated noise…** (a window that also shows the last
fit's report), with `--fit-every` / `--stderr-correction` on the command
line, or in the recipe file.

**Fit every k-th point** (`fit_every`). The fit, the χ² profile, the Monte
Carlo, batch and sequential fits evaluate the residual on every *k*-th point
of the window only (in ppm order). **Suggest** in the window and
`--fit-every auto` take the largest $k$ up to SI / (TDeff/2) that the
processing prediction says costs less than 1 % precision and leaves the
fitted points no negative correlation. On an apodised spectrum that is
round(SI / (TDeff/2)) (5 for the ²⁷Al example); without a window the real
spectrum holds two independent values per complex FID point and $k$ is
about half of it (2 for a fourfold zero fill), since every
SI / (TDeff/2)-th point would leave errors 1.4 times larger. It corrects
every estimator at once and, at that $k$, costs no precision that matters,
because the dropped points carry almost no independent information.

**Corrected error bars** (`stderr_correction`). Every standard error, the
covariance and the uncertainties used by quantification are multiplied by
$f$:

- **× f predicted from the processing** (`"processing"`): the prediction of
  §3 for the fitted points (with `fit_every` set, the $f$ of every *k*-th
  point, which is 1 when those points are independent);
- **× f measured on the residual** (`"residual"`): $f$ of the residual's
  autocorrelation summed to its first zero; it includes misfit.

One factor serves every parameter. It is exact for lines much broader than
the noise correlation. For a line about as narrow as the broadening the window
adds (the matched filter of a crystalline line, EM of the order of the natural
width), the line's information sits at late FID times where the window is
small, and the true inflation is lower: 0.40 to 0.62 of the predicted $f$ for
lines of 120 to 400 Hz processed with EM 100 to 300 Hz, against 0.93 to 0.98
for a 2000 Hz line (exact sandwich with the line's own derivatives). The
corrected errors of such a line are then up to about 2.5 times too large; the
recipe note says so. The correlated Monte Carlo below draws the actual noise
and refits, and holds for any line width.

A recipe note states the factor ("standard errors multiplied by …"); a refit
without the option removes it. When no prediction exists, the errors are
left unchanged and the note says why. The χ² profile is not rescaled by this
option; use `fit_every` or read the profile's interval as too narrow by $f$.

**Correlated Monte Carlo** (the **noise** choice in the Monte-Carlo window,
`noise_model="correlated"` in Python). The synthetic noise is drawn with the
autocorrelation predicted from the processing, or measured on the residual
(to its first zero) when there is no prediction, by circulant embedding. **white**
(the default) draws independent noise, as before.

### Measured effect

Synthetic single lines with noise put through the processing of the ²⁷Al
example (400 complex points, EM 100 Hz, zero-filled to 2048), 300
realisations; ratio of the true scatter of the fitted values to the median
reported error, for δiso, width and amplitude (1 = the errors are right):

| errors | scatter / reported error |
|---|---|
| covariance, every point | 2.55 · 2.66 · 2.73 |
| every 5th point | 1.14 · 1.19 · 1.22 |
| × f measured on the residual | 1.04 · 1.09 · 1.12 |
| × f predicted from the processing | 0.97 · 1.01 · 1.04 |

The remaining ≈ 1.15 with every 5th point is the correlation still present
at lags 5 and 10 (ρ = 0.14 and 0.04).

---

## 5 · Command line and recipe

```
larmor fit RECIPE --fit-every auto --stderr-correction processing
larmor fit RECIPE --fit-every 5
larmor fit RECIPE --stderr-correction none      # back to covariance errors
```

| Recipe field | Meaning |
|---|---|
| `fit_every` | fit every *k*-th point (1, the default, is not written) |
| `stderr_correction` | `""` (default), `"processing"` or `"residual"` |
| `fit_noise` | written by every fit: the residual's `lag1`, `f`, `n_eff`; the processing prediction (or `unavailable` with the reason); the step; the factor applied |

---

## 6 · Limits

- The residual's correlation mixes noise and misfit: a structured residual
  (sidebands not modelled, a phasing or baseline error) raises it well above
  the prediction. Compare the two lines of the report.
- In a degenerate valley (§1) neither the correction nor `fit_every` makes
  a standard error valid. The χ² profile and Auto fit show the valley.
- Co-fits and 2D fits ignore `fit_every`.
- No prediction is made for a spectrum LARMOR transformed from the raw FID,
  or for non-Bruker data; the residual measurement and the correlated Monte
  Carlo (residual autocorrelation) still work there.
