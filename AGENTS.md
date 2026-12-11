# LARMOR — guide for AI agents

This file is written for an AI model that reads this repository, drives
LARMOR for a user, or is asked to interpret a LARMOR result. It states what
the program does, the exact names it uses, how to obtain numbers that can be
trusted, and where its limits are. Everything here is checked against the
code by `tests/test_agents_guide.py`; when this file and the code disagree,
the code is right and this file has a bug.

Human documentation: `README.md`, the seven tutorials in `docs/tutorials/`,
the manuals in `larmor/help/` (shown in the app under Help ▸ User manuals),
`docs/validation.md` (numerical checks against dmfit and published values)
and `docs/architecture.md` (code map).

## 1. What LARMOR is

A solid-state NMR lineshape fitting program: a desktop application
(PySide6), a command line (`larmor …`) and a Python package (`larmor`).
Lineshape physics comes from mrsimulator, least-squares fitting from lmfit.
LARMOR adds readers, processing, constraints, uncertainty estimates,
quantification, batch workflows and figure export.

Three properties to rely on:

1. **Acquired files are never modified.** Readers are read-only. A fit is a
   new file.
2. **A fit is a recipe**: a plain JSON file (`*.recipe.json`) holding the
   model, the processing steps, the fit window and the software versions,
   with the data referenced by path and SHA-256 hash. Loading a recipe
   replays its processing on the source data.
3. **Every fitted number carries an uncertainty**, and the program says when
   that uncertainty cannot be trusted (§7).

## 2. Ways to run it

| Route | When to use | Notes |
|---|---|---|
| Python package | An agent with a Python environment. Preferred. | Qt-free below `larmor/desktop/`; every call in §5 runs headless. |
| Command line | One-off fits, tables, audits. | `larmor <subcommand>`; needs a source install (`pip install -e ".[desktop]"` or the conda `environment.yml`). |
| Desktop app | A human at the screen. | `larmor desktop`, or `LARMOR.exe` from the Windows installer. The installed exe has no `larmor` command; it accepts `--selftest` and `--distcheck [--gui] [--quick]` only. |

Python 3.10–3.12. Paths inside a shipped example recipe are relative to the
repository root: run from there.

## 3. Command line

`larmor <subcommand> -h` prints the options. The subcommands:

| Subcommand | Purpose |
|---|---|
| `info PATH` | Identify a source (Bruker EXPNO, pdata, `1r`, dmfit `.fxml`/`.fxmla`): nucleus, frequency, pulse program, MAS rate, lines of a dmfit fit. Run this first. |
| `import FILE.fxml -o OUT.recipe.json` | Convert a dmfit fit to a recipe (Czjzek `sigma = sCZ_CQ / 2`). |
| `fit RECIPE [--window HI LO] [-o OUT] [--plot PNG] [--fit-every K\|auto] [--stderr-correction none\|processing\|residual]` | Refine a recipe against its source data. Without `-o` the recipe is rewritten **in place**. Prints the residual's lag-1 autocorrelation and, for a TopSpin 1r, the noise correlation predicted from acqus/procs. `--fit-every` fits every K-th window point (`auto`: the largest K up to SI / (TDeff/2) predicted to cost under 1 % precision); `--stderr-correction` multiplies every standard error by the noise-correlation inflation (§9). Both are written into the recipe. |
| `multifit R1 R2 … [--share NAMES] [--weighting max\|equal]` | One simultaneous fit of several datasets (e.g. two fields) sharing physical parameters. `--weighting max` (default) scales each spectrum to its maximum, so it weighs by its number of points; `equal` makes each contribute its mean square residual. Rewrites the recipes in place. |
| `batchfit SPECTRA… [--model R] [--window HI LO] [--release P] [--release-frac F] [--tol T] [-o DIR] [--curves]` | Same model on many spectra, parameters released within ±frac. |
| `seqfit SPECTRA… [--model R] [--passes N] [--start first\|last] [--smooth W] [-o DIR] [--curves]` | Sequential forward–backward fit of an ordered series. |
| `satrec EXPNO [--kind satrec\|invrec\|cpmg\|t1rho\|decay] [--window HI LO] [--lb LB] [--stretched] [--magnitude]` | Relaxation (T1, T2, T1ρ) from an arrayed experiment. |
| `redor EXPNO [--pair ISO1 ISO2] [--regime auto\|short\|pair] [--peak N]` | Dipolar coupling, and a distance when the pair is given. Each row of TopSpin's `redor.txt` is two rotor periods (TopSpin's own time column); `--peak` picks one peak of a file that holds several. |
| `magres FILE [--isotope X] [--model M] [--reference σref \| --calibration CAL] [--no-group] [--lock-multiplicity] [--larmor MHz] [-o OUT]` | Turn CASTEP / Quantum ESPRESSO GIPAW tensors into a starting recipe. |
| `shiftcal --ref NAME PATH DELTA [ERR] … [--isotope X] [-o OUT]` | Fit δ = a·σ + b from reference compounds. |
| `srcheck PATH [--tol T] [--ada PPM] [--csv F] [--all]` | Referencing audit of a session: stored SR against the expected one. |
| `compare P1 P2 … [--all] [--csv F]` | Differences in acquisition and processing parameters. |
| `inventory PATH [--csv F] [--nucleus X] [--picks] [--ns-frac F] [--no-sr] [--all]` | Every EXPNO of a session, with the production picks. |
| `acqtable PATHS… [-o CSV] [--tex] [--paragraph] [--full]` | Table S1 and the Experimental paragraph of a paper. |
| `desktop` | Start the desktop application. |
| `app [--host H] [--port P] [--open]` | Start the browser interface (secondary; the desktop app is the maintained one). |

Window arguments are always **high ppm first, low ppm second**
(`--window 150 -80`).

## 4. The recipe file

Top-level fields of a `*.recipe.json`:

| Field | Meaning |
|---|---|
| `sample` | Free label. |
| `source_kind`, `source_path`, `source_sha256` | Where the data is (`bruker`, `fxmla`, `csv`, …), and the hash of the processed data the fit was made on. A changed hash is reported on load. |
| `nucleus`, `larmor_frequency_MHz`, `spin_rate_Hz` | Experiment facts every lineshape model uses. `spin_rate_Hz` = 0 means static. `mas_uncertain` is true when the acquisition file and the title disagree. |
| `sr_hz` | The spectral reference the data carried when fitted; a later re-referencing is reported on load. |
| `sites` | The model: a list of sites (below). Site *i* is addressed as `s<i>`. |
| `processing` | Ordered list of steps `{"op": name, …}` (§6) replayed on the source before anything else. `processing_from_raw` is true when the chain starts from the raw `fid`. |
| `fit_window_ppm` | `[hi, lo]`. `fit_zones` (list of `[hi, lo]`) replaces it by a union of regions. |
| `fit_rmsd` | Normalized RMSD of the last fit. |
| `fit_every` | Fit every k-th point of the window only (default 1, not written when 1). For a processed spectrum, `--fit-every auto` takes the largest k up to SI / (TDeff/2) that the processing predicts costs under 1 % precision: round(SI / (TDeff/2)) when apodised, about half of it without a window (§9). Used by `fit`, batch, sequential, Monte-Carlo and χ²-profile fits; not by co-fits or 2D fits. |
| `stderr_correction` | `""` (default, not written): covariance errors as computed. `"processing"`: every standard error × the noise-correlation inflation predicted from TopSpin's acqus/procs. `"residual"`: × the inflation measured on the fit residual, its autocorrelation summed to the first zero (includes misfit; `fit_noise.residual.cut` when the sum reached a quarter of the points still positive). A recipe note states the factor. |
| `fit_noise` | Written by every fit: `fit_every`, the residual's `lag1` / `f` / `n_eff`, the processing prediction (`lag1`, `f`, `zero_fill`, `suggested_step`, or `unavailable` with the reason), `stderr_correction` and the `stderr_factor` applied. |
| `notes` | Caveats written by the program (parameters at a bound, frozen sites, Auto-fit findings). **Read them.** |
| `acquisition`, `provenance`, `software` | Acquisition parameters read from the instrument files, and the versions that produced the fit. Cite `software.larmor`. |
| `mqmas_f1_ref_ppm`, `mqmas_f1_scale`, `mqmas_f1_ref_vary` | 2D MQMAS fits only. |
| `engine` | Informational. |

A site: `{"model": name, "label": text, "params": {…}}`, optionally `family`
(a tag used to sum populations, e.g. `BO4`), `func` (the expression of a
`function` line), `ref` (the external spectrum of a `spectrum` line) and
`sideband`.

A parameter: `{"value": v, "stderr": e|null, "vary": bool, "min": m|null,
"max": M|null, "expr": text|null}`.

- `vary: false` fixes the value.
- `min` / `max` bound it. A parameter that finishes on a bound is reported
  and noted in the recipe; every error of that fit is then conditional.
- `expr` links it: any algebraic expression of other parameters, written
  `s<i>.<parameter>`, e.g. `"0.19 * s0.amplitude"`,
  `"s0.isotropic_chemical_shift_ppm - 12.5"`. A linked parameter is not
  fitted; its value and its error are propagated.

## 5. Models and their parameters

All positions and widths are in ppm, all quadrupolar couplings in MHz. Every
width named `*_fwhm_*` is a full width at half maximum. `amplitude` is a
scale in the intensity units of the spectrum, not a population: populations
come from `quantify` (§8). `gl` is the Gaussian fraction of a pseudo-Voigt
(1 = Gaussian, 0 = Lorentzian) and is fixed by default.

| Model | For | Parameters (default bounds) |
|---|---|---|
| `gauss_lor` | Pseudo-Voigt peak (dmfit Gaus/Lor). | `isotropic_chemical_shift_ppm`, `shift_fwhm_ppm` (≥0.1), `amplitude` (≥0), `gl` (0–1, fixed) |
| `gl_norm` | Area-normalized pseudo-Voigt: `amplitude` is the integral. | as `gauss_lor` |
| `voigt` | True Voigt (convolution). | `isotropic_chemical_shift_ppm`, `gauss_fwhm_ppm`, `lorentz_fwhm_ppm`, `amplitude` |
| `jmultiplet` | Binomial multiplet from `n_j` equivalent spin-½ couplings. | `isotropic_chemical_shift_ppm`, `j_hz`, `n_j` (0–12, fixed), `shift_fwhm_ppm`, `amplitude`, `gl` |
| `sidebands` | Empirical MAS sideband manifold with a geometric intensity ratio. | `isotropic_chemical_shift_ppm`, `shift_fwhm_ppm`, `amplitude`, `ssb_ratio` (0–1), `n_ssb` (0–32, fixed), `gl` |
| `exchange2` | Two sites in chemical exchange. | `isotropic_chemical_shift_ppm`, `split_ppm`, `pop_a` (0.01–0.99), `k_ex_hz`, `lorentz_fwhm_ppm`, `amplitude` |
| `czjzek` | Czjzek distribution of quadrupolar tensors: the standard model for a quadrupolar nucleus in a glass (dmfit CzSimple). | `isotropic_chemical_shift_ppm`, `sigma_Cq_MHz` (0.05–40), `shift_fwhm_ppm` (≥0.1), `line_fwhm_ppm` (fixed 0), `amplitude` |
| `czjzek_d` | Czjzek with the dimensionality `czjzek_d` (1–5, fixed at 5 = `czjzek`). | as `czjzek` plus `czjzek_d` |
| `czjzek_corr` | Czjzek with δiso linear in C_Q. | as `czjzek` plus `shift_slope_ppm_per_MHz` (−50–50) |
| `ext_czjzek` | Extended Czjzek: perturbation `eps` around a dominant tensor (partial order). | `isotropic_chemical_shift_ppm`, `Cq_MHz` (0.05–120), `eta` (0–1), `eps` (0.01–3), `shift_fwhm_ppm`, `line_fwhm_ppm`, `amplitude` |
| `amorphous` | dmfit "Amorphous": second-order quadrupolar central transition with independent Gaussian distributions of C_Q and η (e.g. ¹¹B BO₃). | `isotropic_chemical_shift_ppm`, `Cq_MHz` (0.05–6), `eta`, `Cq_fwhm_MHz` (0–3), `eta_fwhm` (0–1), `shift_fwhm_ppm`, `line_fwhm_ppm` (fixed), `gl` (fixed), `amplitude` |
| `quad_ct` | Second-order quadrupolar central transition of one crystalline site, MAS or static. | `isotropic_chemical_shift_ppm`, `Cq_MHz` (0.01–120), `eta`, `shift_fwhm_ppm`, `amplitude` |
| `quad_first` | Full quadrupolar pattern with satellite transitions and their sidebands. | `isotropic_chemical_shift_ppm`, `Cq_MHz` (0.001–120), `eta`, `shift_fwhm_ppm`, `amplitude` |
| `quad_csa` | Central transition with quadrupolar and shielding anisotropy together. | `isotropic_chemical_shift_ppm`, `Cq_MHz`, `eta_q`, `zeta_ppm` (−1000–1000), `eta_cs`, `shift_fwhm_ppm`, `amplitude` |
| `csa_mas` | Shielding-anisotropy pattern with physical sidebands (Herzfeld–Berger); static when the spin rate is 0. | `isotropic_chemical_shift_ppm`, `zeta_ppm`, `eta`, `shift_fwhm_ppm`, `amplitude` |
| `csa_czjzek` | CSA pattern averaged over a Gaussian distribution of ζ, for glasses. | `isotropic_chemical_shift_ppm`, `zeta_ppm`, `sigma_zeta_ppm` (0–500), `eta`, `shift_fwhm_ppm`, `amplitude` |
| `function` | A user expression y(x; a, b, c, d), x in ppm. | `amplitude`, `a`, `b`, `c`, `d` |
| `spectrum` | An external measured spectrum as a component (background, impurity). | `amplitude`, `shift_ppm` |

Conventions that cause errors when missed:

- **Czjzek width**: LARMOR's `sigma_Cq_MHz` is **half** of dmfit's `sCZ_CQ`.
  `larmor import` converts it. Never copy a dmfit value by hand.
- **δiso of a quadrupolar line is not where the line peaks.** The
  second-order shift moves the maximum to lower ppm, by more at lower field
  and larger C_Q. Report `isotropic_chemical_shift_ppm`, not the apex.
- The lineshape models need the correct `nucleus`, `larmor_frequency_MHz`
  and `spin_rate_Hz`. Bruker `acqus` MAS rates are often stale: compare with
  the title, and check the sideband spacing in the spectrum.
- A site whose centre lies outside the fit window is **frozen** for that fit
  (reported, and noted in the recipe).

## 6. Processing steps

`processing` entries are `{"op": name, <arguments>}`. Time-domain steps
need the raw `fid`; frequency-domain steps run on the processed spectrum.

- Apodization and time domain: `em` (`lb_hz`), `gm` (`lb_hz`, `gb`),
  `sine` (`ssb`, `power`), `traf` (`lb_hz`), `tdeff` (`points`),
  `shift_fid` (`points`), `fcor` (`factor`), `zf` (`factor` or `si`),
  `lp` (`n_predict`, `n_coeff`, `mode`, `n_replace`), `swap_echo` (`point`),
  `echo_apodize` (`lb_hz`).
- Transform: `ft` (`offset_ppm`), `ift`.
- Phase: `phase` (`p0`, `p1` in degrees = TopSpin's PHC0 / PHC1 when
  `pivot_frac` is 1.0, the high-frequency end; recipe schema 2; on a spectrum
  transformed from the fid p0 = PHC0 + 180 x GRPDLY, see
  `larmor/help/processing-reference.md`), `autophase`
  (`method`: `scan`, zero order only, the default; `peaks`, zero and first
  order from two or more lines; `acme`), `magnitude`, `hilbert`, `real`,
  `imag`, `conj`.
- Baseline: `baseline` (`order`, automatic polynomial; `order` 0 is a
  constant), `flat_baseline` (`edge_frac`), `subtract_avg` (`hi_ppm`,
  `lo_ppm`), `twopoint_bg` (`x1`, `y1`, `x2`, `y2`), `iterbaseline`
  (dead-time roll), `pybaseline` (`method`, e.g. `arpls`).
- Axis and scale: `sr` (`sr_hz`), `scale_sw` (`factor`), `extract`
  (`hi_ppm`, `lo_ppm`), `scale` (`factor`), `offset` (`value`),
  `normalize`, `wurst_correct` (`centre_ppm`, `sweep_kHz`).

## 7. Python interface

```python
from larmor import loader, fit, autofit, quantify, figures
from larmor.recipe import Recipe

# data + model; a recipe path replays its processing
ppm, amp, rec, meta, warnings = loader.load_any("examples/pCABS2-4_27Al.recipe.json")
r = Recipe.from_dict(rec)                 # or Recipe.load(path)

res = fit.fit(r, ppm, amp, window_ppm=(150, -80))   # modifies r in place
res.rmsd, res.report, res.at_bounds, res.frozen_sites, res.inert_params
res.converged, res.not_converged          # False / why: the fit ended on a slope
res.x_ppm, res.y_exp, res.y_fit           # one axis, ascending, whatever the input order
r.save("my_fit.recipe.json")

best = autofit.auto_fit(r, ppm, amp, window_ppm=(150, -80), n_starts=12, seed=0)
prof = autofit.error_profile(r, ppm, amp, site=0,
                             param="isotropic_chemical_shift_ppm",
                             window_ppm=(150, -80))
mc = autofit.monte_carlo_errors(r, ppm, amp, window_ppm=(150, -80),
                                n_trials=200, seed=0)
table = quantify.quantify(r, (150, -80))  # populations, tails outside the window

figures.export({"kind": "1d", "traces": [
    {"recipe": "my_fit.recipe.json", "part": "experiment"},
    {"recipe": "my_fit.recipe.json", "part": "total"},
    {"recipe": "my_fit.recipe.json", "part": "residual"}]}, "my_fit")
```

`load_any` accepts an EXPNO, a `pdata` folder, a `1r`/`fid` file, a dmfit
file, a CSV or a recipe, and returns `(ppm, amp, recipe_dict, meta,
warnings)`. **Read `warnings`**: changed source data, a re-referenced axis
and a failed processing replay are reported there, not raised.

`autofit.error_profile` and `autofit.monte_carlo_errors` use a process
pool: on Windows, call them under `if __name__ == "__main__":`.

In a figure spec, `"part": "experiment"` is the spectrum the fit was made
against (processing replayed). A bare `{"path": …}` trace is the untouched
processed spectrum and will sit off the fit whenever the recipe corrects a
baseline.

## 8. Procedure for a result that can be trusted

1. **Identify the data** (`larmor info`, `larmor compare`): nucleus, field,
   MAS rate, pulse program, number of scans. Do not trust folder names or
   titles alone.
2. **Check the referencing** (`larmor srcheck`) before comparing shifts
   between spectra.
3. **Look at the baseline before fitting.** No lineshape model has a
   baseline term. Check that the spectrum is at zero away from the lines; if
   it is not, add a processing step and say so. In the shipped ²⁷Al example
   a constant offset of −6.6 % of the peak height raised the RMSD from
   0.0062 to 0.0458 and inflated every error bar.
4. **Choose the window** to cover the whole line including its tails;
   `quantify` reports `tail_outside_pct` per site, and populations are
   biased low when it exceeds about 2 %. Sidebands inside the window must be
   modelled or excluded with `fit_zones`.
5. **Start from a physical model**: as few sites as the chemistry supports,
   the model of §5 that matches the physics, starting values from the
   spectrum or from an existing dmfit file.
6. **Fit, then run a multi-start fit** (`autofit.auto_fit`). If a restart
   reaches a lower RMSD, the first fit was a local minimum. If two minima
   are within a few percent of each other, the decomposition is not unique:
   report that, not one of them.
7. **Read the diagnostics, not only the values**: `res.converged` (False
   when the fit stopped before a minimum it could not reach by itself:
   `res.not_converged` says why; fit again from the result), `res.at_bounds`,
   `res.inert_params`,
   `res.frozen_sites`, the recipe `notes`, and the correlation matrix
   (`res.lmfit_result`). A pair with |r| ≥ 0.95 cannot be separated by the
   data; its two values and their errors are not individually meaningful.
8. **Estimate uncertainty with more than one tool** when a number matters:
   the covariance error (printed by every fit), the χ² profile, the
   Monte-Carlo run. On a processed spectrum read `res.residual_correlation`
   and `res.processing_noise` first (§9, correlated noise): fit every k-th
   point (`fit_every`) or correct the errors (`stderr_correction`), and use
   `noise_model="correlated"` for the Monte Carlo. A profile side reported
   as "not bounded within the scan" is an open bound; rescan with
   `prof.rescan`.
9. **Constrain only with independent information** (MQMAS, a second field,
   composition). Compare the RMSD of the constrained fit with the free one:
   a wrong constraint returns small error bars and a higher RMSD.
10. **Quantify** with `quantify`, over the same window, and report the
    window. For quadrupolar nuclei check the excitation (flip angle) and the
    recycle delay against T1 before calling a population quantitative.
11. **Save the recipe and cite the version** (`software.larmor`), together
    with dmfit and mrsimulator (`CITATION.cff`).

## 9. Limits — state them when they apply

- **Error bars are local.** The covariance error, a narrow χ² profile and
  the Monte-Carlo σ all describe the minimum the fit stopped in. On the
  shipped ²⁷Al example two minima 1 % apart in RMSD put AlO₄ at 63.52 ± 0.20
  and at 62.28 ± 0.10 ppm. Only a multi-start fit or a wide profile shows
  this (Tutorial 6).
- **The fit is unweighted.** χ² and reduced χ² are in intensity² units; they
  compare fits of the same spectrum and mean nothing as absolute numbers.
  The reported "normalized RMSD" is the residual RMS over the fitted points
  divided by the maximum of the experimental spectrum over those points.
- **The covariance can be missing.** A fit pinned at a bound, or one with
  two parameters the data cannot separate, may return no `stderr`. Use the
  profile or the Monte-Carlo run.
- **Free parameters can be without effect.** A line broadening narrower
  than the point spacing, or a distribution width narrower than the step of
  the simulation grid, does not change the model: it has no derivative and
  would leave the whole fit without errors. Since 0.16.1 the fit holds such
  parameters for the error estimate and lists them in `res.inert_params` and
  in the recipe `notes` ("parameters with no effect on the model"). They
  carry no `stderr`; do not report them as fitted, and state that the other
  errors are conditional on them. In the shipped ¹¹B example three of 19 free
  parameters are in that case.
- **Covariance errors are conditional on what the fit held.** A parameter
  on a bound (`res.at_bounds`) or without effect (`res.inert_params`) is held
  for the covariance pass. A χ² profile and a Monte-Carlo run refit the
  recipe as written, with those parameters free, and can give larger
  errors. On the ¹¹B example (Tutorial 6 §7), with three widths held at
  their bounds: BO₄ position 0.0030 ppm from the covariance, 0.0019 below
  and 0.0018 ppm above from the profile, 0.0032 ppm from Monte Carlo;
  for the first BO₃ line, Monte-Carlo errors 1.58 to 1.73 times the
  covariance ones, and 0.77 to 1.05 times them once the six held
  parameters are fixed in the recipe. Quote the larger, and name what
  was held.
- **The lowest residual is not the physical answer by itself.** The ¹¹B
  example has at least four minima (Tutorial 6 §7); its recipe bounds the
  BO₃ η at 0.8, the top of the literature range. The fit from the shipped
  recipe lowers χ² by 20 % from the η = 0 one, with the η distribution of
  the first BO₃ line at its bound 1. **Fit > Auto fit** finds two about
  50 % lower still (RMSD 0.0022) whose second line moves to
  5.1–5.2 ppm with C_Q 1.65 MHz and η on its bound, outside the
  BO₃ and BO₄ ranges: the lowest residual is the least physical fit, and
  the η bound does not exclude it. The BO₄ position spreads over 0.023 ppm
  across the four, 7 to 8 times each quoted error; no error bar contains
  the choice of minimum. Check fitted
  parameters against what is known of the material (literature ranges in
  `larmor/help/shift-ranges.md`, other experiments such as MQMAS), bound
  each line to its species' range, say when the spectrum cannot decide, and
  report the plausible fits and their spread.
- **Processed spectra have correlated noise; every estimator assumes it
  does not.** TopSpin transforms TDeff/2 complex points zero-filled to SI,
  so neighbouring points share their noise (lag-1 autocorrelation 0.86–0.99
  on the spectra checked). The covariance error, the χ² profile and the
  white-noise Monte Carlo then come out too small by
  f = √(1 + 2 Σ ρ_k): about 2.5 on the shipped ²⁷Al example (measured
  2.45–2.76 over 500 synthetic fits, 2026-12-08), 3.6 predicted from
  acqus/procs for a spectrum zero-filled about ×26. Every fit reports the
  residual's ρ(1) and, for a TopSpin 1r, the prediction from acqus/procs
  (`res.processing_noise`, `recipe.fit_noise`).
  Remedies: `fit_every` from `--fit-every auto` (5 on the ²⁷Al example,
  1.1–1.3 left), `stderr_correction`, `noise_model="correlated"` in
  `monte_carlo_errors`. The residual's own ρ also holds model misfit; in a
  degenerate valley no stderr-based number is valid.
- **Monte-Carlo errors assume the model is right** and treat a structured
  residual as noise. For a degenerate parameter the Monte-Carlo σ is not a
  confidence interval.
- **One-dimensional spectra of glasses are often under-determined.** Three
  overlapping Czjzek lines cannot all be pinned from one MAS spectrum. Say
  so; do not report the middle site's parameters as measured.
- **Second-order quadrupolar models assume the central transition** and a
  spin rate that is either 0 or large enough for the model used; satellite
  transitions under the central band are not removed by `czjzek`,
  `amorphous` or `quad_ct`.
- **Automatic baseline and automatic phasing are estimates.** Inspect the
  result; a baseline fitted under a broad line removes real intensity.
- **`larmor fit` and `larmor multifit` rewrite the recipe in place** unless
  `-o` is given. Work on a copy.
- **Before version 0.16.1**, `larmor fit` and `larmor multifit` ignored the
  recipe's `processing` steps and fitted the uncorrected spectrum, the
  simultaneous multi-dataset fit could stop on a slope well before its
  minimum (a high RMSD was the sign), and all
  versions before 0.16.0 returned REDOR distances 26 % too long from
  `redor.analyze` on real recoupling times. From 0.16.0 until 0.17 the
  distances from a TopSpin `redor.txt` (`larmor redor`, Tools > REDOR) were
  21 % short: each row was taken as one rotor period where TopSpin's table
  counts two. Check
  `software.larmor` in a recipe before relying on an old result.
- **Not covered**: solution-state NMR workflows, spin-dynamics simulation
  beyond what mrsimulator provides (SIMPSON input can be exported, not run
  without SIMPSON), and automatic assignment of lines to chemical species.
  The program never assigns a site; labels are the user's.

## 10. Reporting a LARMOR result

State: the LARMOR version; the nucleus, field and MAS rate; the processing
steps of the recipe; the fit window; the model of each line; which
parameters were fixed, bounded or linked; the RMSD; the uncertainty of each
reported value and the estimator it came from; and every caveat of §9 that
applies (degenerate pairs, parameters at bounds, a second minimum). A table
exported by LARMOR marks fixed values †, linked values § and values at a
bound ‡; keep the marks.

## 11. Working on the code

- Core (`larmor/*.py`, `larmor/io/`, `larmor/models/`) is Qt-free and holds
  all the science; `larmor/desktop/` is the interface and holds none. Put
  new logic in the core with a test.
- Tests: `pytest tests/` (about an hour in full). Run the test file of the
  module changed, and the full suite before a release. Tests must not touch
  the user's settings: `tests/conftest.py` redirects them.
- The example fits in `examples/` are pinned by tests and quoted in the
  tutorials with the date they were measured. Changing a fit means
  re-measuring and rewriting those numbers.
- Never commit instrument data; `examples/pCABS2-4/` is the one published
  dataset.
