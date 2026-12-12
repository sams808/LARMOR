# Development notes

What a contributor needs to know that reading the code does not tell you: the
conventions the numbers depend on, the bugs that have already been fixed and
must not come back, and the places where a plausible-looking change breaks
something silently.

Every claim here was checked against the source at the version in
`larmor/__init__.py`. File references are `path:line` at the time of writing;
treat the line numbers as hints and the file names as reliable.

---

## 1 · Orientation

**What it is.** A desktop application for fitting solid-state NMR lineshapes,
an open successor to dmfit. The physics comes from mrsimulator, the
optimisation from lmfit; LARMOR adds ingestion, the interactive UI, batch and
series workflows, uncertainties, and reproducible figures.

**Size.** ~165 Python modules, ~63k lines under `larmor/`: the Qt-free core
(69 top-level modules, ~27.5k lines, plus `io/` and `models/`), 72 modules /
~34.5k lines of desktop, plus `larmor/xfact/` (13 modules, an easter egg).
Tests: 135 files (counts as of 0.15.0; the collected count is in
`docs/workplan-status.md` next to the last full run).

**The split.** Everything outside `larmor/desktop/` and `larmor/xfact/` is
Qt-free — `tests/test_core_qt_free.py` imports every core module and fails if
PySide6 or pyqtgraph appears in `sys.modules`. The dependency direction is
clean: no core module imports from `larmor.desktop`.

**The biggest files**, where most trouble lives: `desktop/batchfit_dialog.py`
(1,765), `desktop/plotting_studio.py` (1,449), `desktop/qcpmg_dialog.py`
(1,411), `figures.py` (1,134), `qcpmg.py` (992). The main window is no
longer one file: `desktop/app.py` is a 387-line facade and its behaviour
lives in eleven `desktop/mw_*.py` mixin modules of 207–920 lines each plus
`desktop/workers.py` (see the Desktop shell row below and §11).

### Module map

| Group | Modules |
|---|---|
| Ingestion | `io/bruker.py` (1r/2rr/fid/ser, EXPNO or pdata, self-identifies 1D/2D and raw/processed), `io/varian.py`, `io/fxmla.py` (dmfit), `io/spectra.py` (CSV with a metadata header), `io/scan.py`, `io/export.py`, `io/bundle.py` (series publication bundle); `masrate.py` — the MAS rate from three sources (acqus MASR / title / NMRFAM booking sidecar `experiment_addenda.xml`) by majority rule, the 1–150 kHz plausibility window with the unit-typo re-read, and the per-session confirmation store `%LOCALAPPDATA%/LARMOR/mas_confirmations.jsonl` (`LARMOR_MAS_LOG` overrides) applied by `loader.py`; `loader.py` is the single entry point (`load_any`, `apply_processing`), `fourier.py` handles States/TPPI/echo-antiecho |
| Model | `recipe.py` — `Param` / `SiteModel` / `Recipe`, the diffable JSON format; data referenced by path + SHA-256, never inlined; `acquisition` (the flat acqus / procs / title block, filled by `loader.load_any`), `software` (stamped by `fit.fit` through `provenance.software_stamp`) and `source_sha256` (the hash of the exact data file) ride along, additive at `RECIPE_VERSION` 1. `project.py` — the `.larproj.json` bundle: schema version, the v1 → v2 migration (through `recipe.run_migrations`), the per-kind entry builders (1D embedded; 2D maps and batch spectra by reference), path relocation |
| Processing | `processing.py` (the replayable op pipeline; `autophase_angles` / `resolve_autophase` turn an autophase into the explicit p0 / p1 the controls show), `baseline.py` (Yon 2020), `pybaseline.py` (the pybaselines `METHODS` registry — Whittaker / polynomial / SNIP / morphological — with `compute`, `suggest_lam`, preview decimation; the `pybaseline` op), `qcpmg.py`, `qcpmg_fields.py`, `sidebands.py` (autocorrelation νrot / sideband-manifold detector; mirrors qcpmg's period finder), `phasedrag.py` (drag-to-phase gesture arithmetic + pivot re-expression, Qt-free) |
| Session tools | `inventory.py` (a month folder as a sample × nucleus grid: roles, title flags, the SR join and `fixes_for` — the remedies the inventory window offers), `referencing.py` (the Ξ referencing audit, the TopSpin `sr` list, the append-only log and the per-EXPNO **SR override store** `%LOCALAPPDATA%/LARMOR/sr_overrides.json` (`LARMOR_SR_OVERRIDES`) that `loader._load_any` applies to a 1D Bruker spectrum while the file's SR still matches the recorded old value), `aliases.py` (display names and logged folder renames), `pulseprog.py` (Bruker `pulseprogram` parser, acqus value resolution with a safe expression evaluator, the not-to-scale timeline the viewer draws, `describe`) |
| Simulation | `models/` (the registry), `engine.py` (Czjzek kernel + `simulate`), `twod.py` (MQMAS), `estimate.py` (starting values measured from data) |
| Fitting | `fit.py`, `batchfit.py`, `seqfit.py` (the forward–backward sweep: `seed_from`, `run_sequential` with its `fixed` kept members, `smooth_trajectories`; the CLI `larmor seqfit` and the series mode's Auto sweep run it), `components.py` (which line of one spectrum is which line of another: `pair_sites` by label, by index only where a label cannot identify its line; `component_map` of a whole series — the carry, the sweep and the Series plot all pair through it), `seriesmode.py` (the series mode's Qt-free half: `SeriesSpec` / members / options and their `ws["series"]` tags, `member_records`, `carry_into` — a copy with scaled amplitudes into an empty member, carried values into one that has its own lines —, `member_status`, `entries_for_sweep` / `apply_sweep_result`), `multifit.py`, `autofit.py`, `parallel.py` |
| Interpretation | `quantify.py` (populations, the tail outside the window, the window containing every tail, the family block through `families.py`), `families.py` (family presets, the `RatioDef` catalogue, `summarize` / `trial_series` on the three stated error bases), `sanity.py`, `identifiability.py`, `diagnostics.py`, `quantitativity.py` (acquisition facts, the sibling-T1 search and the recycle-delay / flip-angle judgement feeding `fithealth`; its readers are `satrec.read_ct1t2`, `scan.find_sibling_t1` and `bruker.read_acqus_meta`), `fithealth.py` (one verdict from the previous five, rendered by the desktop strip), `chi2map.py`, `czjzek_dist.py`, `convert.py`, `nuclei.py`, `refranges.py`, `dft.py` (magres → sites, the `[calculation]` header, equivalent-atom grouping, the `_SEED_KEYS` partition), `shiftcal.py` (σ → δ calibration line with covariance) |
| Output | `figures.py` (spec-driven renderers), `methods.py` (auto-written Methods text and the full Experimental paragraph), `acquisition.py` (the acquisition record of an EXPNO, the Experimental sentences under the never-state-what-the-files-do-not-support rules, Table S1 with cross-series variation), `provenance.py` (software stamp, file-read git commit, source hash and reload verification, recorded read-out changes, per-spectrum source carry-over), `paramstatus.py` (derived fixed / linked / at-bound status of every parameter and the † ‡ § marker vocabulary every table shares), `fittable.py` (`PARAM_COLUMNS` — the parameter order every table uses, moved here from `desktop/table.py` — and the fit parameter table: `FitEntry` from a recipe or a saved fit file, `build_wide` / `build_long`, CSV / TSV), `series_grid.py`, `series_table.py` (a batch / sequential series' identity: the names `io/scan` derived, unique after a rename, replicate groups, order, composition columns joined from a CSV, replicate statistics and OLS, the `_series.csv` sidecar and the DUST export; Qt-free, edited by `desktop/series_table_dialog.py`) |
| Desktop shell | `desktop/app.py` is the `MainWindow` facade (construction, the two Qt event overrides, `main()`); every other method is defined on one mixin in `desktop/mw_*.py` — `mw_menus`, `mw_chrome`, `mw_files`, `mw_session`, `mw_overlays`, `mw_editing`, `mw_sidebands`, `mw_fitting`, `mw_processing`, `mw_cofit`, `mw_tools` — and the QThreads are in `desktop/workers.py`. The layout and its rules are in §11. Tool windows added in 0.15: `desktop/workspaces.py` (multi-select + right-click: switch / rename / close / send to the studio / fit table / overlay), `desktop/fittable_dialog.py`, `desktop/pybaseline_dialog.py`, `desktop/pulseprog_dialog.py`; the inventory window's remedies live in `desktop/inventory_dialog.py` (`fix_menu` returns the QMenu so tests can read it). **Series mode (0.15.2)**: `mw_series` (the twelfth mixin: `run_seq_fit` / `start_series` / `series_go` / `series_fit_then_next` / `series_auto_sweep` / table / plot / save / bundle / `end_series`) drives `desktop/series_bar.py`, a bar above the spectrum that lists the members with status dots; every member is an ordinary workspace, so the lines table, Add line, right-click, processing, paddles, undo and the fit-health strip all apply per spectrum. The old `seqfit_dialog.py` is gone; its sweep worker is `workers.SeqWorker`. 0.15.3: a move copies the model only into an EMPTY member (`_series_carry`), the value carry is the explicit `series_seed` (by label), `series_set_locked` keeps a member out of every carry and sweep, `series_remove_member`, and the bar's member right-click menu is `SeriesBar.build_member_menu` |
| Distribution check (0.16) | `distcheck/` — `LARMOR.exe --distcheck [--gui] [--quick]` and `python -m larmor.distcheck`: `__init__` (the orchestrator: the sandbox for the user's stores, one child process per GUI group, the log and its JSON twin), `manifest.py` (every module the source imports anywhere plus the ones reached only through strings, every resource file; `larmor/static/import_manifest.json`, kept current by `tests/test_distcheck.py`), `core_stages.py` (environment, imports, resources, exports, pool, CLI), `engines.py` + `engine_records.py` / `engine_specialty.py` / `engine_figures.py` (every Qt-free capability against an independent reference), `gui_common.py` (the offscreen app, `SettingsGuard`, `ExceptionTrap`, `ModalDismisser`, the between-stage clean-up), `gui_tools.py` (workflows), `gui_workflows.py` (tool dialogs), `gui_menus.py` (every menu action, theme, text size, manual). `desktop/prefs.py` is the one factory for the saved preferences (`settings()`, honouring `LARMOR_SETTINGS_FILE`) and their tolerant readers |

**Data flow.** `loader.load_any(path)` → `(ppm, amp, recipe, meta, warnings)`
→ `engine.make_context(recipe, exp_ppm)` builds a `SimContext` →
`engine.simulate_site` dispatches through the registry → `fit.fit()` returns a
`FitResult` carrying the updated `Recipe` → `Recipe.save()` → `figures.render(spec)`.

---

## 2 · Running it

```
larmor desktop                     # the app
pytest -q                          # the suite: ~1300 tests, ~15 min with the real data
pytest tests/test_qcpmg.py -q      # one file
python -m pyflakes larmor tests    # the linter; must print nothing
```

There is **no linter config** (no ruff/flake8/black/pre-commit).

**Continuous integration** (`.github/workflows/ci.yml`, since 0.16.1) runs on
every push to master, on pull requests, and on any branch named `ci-*` (the
way to try a change on the hosted machines before it reaches master). Three
jobs: the suite on Windows, Linux and macOS with Python 3.11 and the versions
of `packaging/ci-constraints.txt`, and on Linux with Python 3.10 and 3.12
unpinned, each in four shards (`LARMOR_TEST_SHARD=k/n`, `tests/conftest.py`:
whole test files, every n-th of the sorted list); `python -m larmor.distcheck
--gui --quick` from source on the three platforms; and `packaging/build.bat`
in a clean environment followed by the frozen exe's `--selftest` and
`--distcheck --gui --quick`. The hosted machines have none of the instrument
data: the real-data layer skips there and still has to run here before a
release. `LARMOR_QT_FATAL_LOG=<file>` makes the suite record Qt's critical
and fatal messages, which otherwise die with the interpreter. What its first
runs found is entry 26 of section 8.
pyflakes must report nothing: `tests/test_pyflakes_gate.py` runs it over both
trees and fails on the first finding (the sixty cosmetic findings were curated
once in 0.12.x, and two of them were real). Deliberate re-exports are declared
through `__all__`, side-effect imports go through `importlib.import_module`.
A test that runs longer than 10 minutes dumps every thread's stack
(`faulthandler_timeout` in `pyproject.toml`).

**Environment**: Python 3.11.15, mrsimulator 1.0.0, lmfit 1.3.4, numpy 2.4.6,
scipy 1.17.1, PySide6 6.11.1, pyqtgraph 0.14.0. `pyproject.toml` pins
`>=3.10,<3.13`; mrsimulator has no wheels above that.

### Testing traps

- **Never restyle the QApplication from a test.** `QApplication.setStyleSheet`
  (what `theme.apply(app, name)` does) re-polishes **every live widget**:
  measured 0.05 ms each — 0.3 s at 8 000 widgets, 0.6 s for the aesthetic
  styles whose QSS carries gradients. The suite never destroys the windows it
  builds, so by its last fifth the count is in the millions and one such call
  takes minutes: six parametrised cases of `test_theme_identity` blew the
  10-minute `faulthandler_timeout` three times and killed the run at 83 %
  (2026-09-24). A test that only needs the active theme calls
  `theme.apply(None, name)` — same `set_active` and same pyqtgraph defaults,
  no restyle — and restores it the same way. The app itself is fine: one
  window is ~2 000 widgets, so a user's theme switch costs ~0.1 s.
- **`QT_QPA_PLATFORM=offscreen` and `LARMOR_NO_SESSION=1`** are set by each Qt
  test module with `os.environ.setdefault`, so they do not need exporting —
  but `setdefault` means an **inherited value wins**. If either is already
  exported in your shell, tests will use it and may open real windows or read
  your real session.
- **`LARMOR_NO_SESSION` guards the session read AND write paths**
  (`_restore_session`, `_persist_session`/`_flush_session` — the write
  side was unguarded until 0.11.1, so every test that called `snapshot()`
  polluted the developer's real session), plus
  `paths.remembered_dir`/`remember_dir`, `_remember_site_defaults`, and
  the QCPMG dialog geometry. It does **not** protect anything a test
  writes to `QSettings` directly. The session itself now lives in
  `%LOCALAPPDATA%/LARMOR/session.json` (debounced 5 s), not the registry.
- **QSettings hygiene is the recurring test bug.** Copy the pattern in
  `test_desktop.py:847`, `test_ui_extras.py:766` or `test_qcpmg_dialog.py:288`:
  read the old value, write, restore in a `finally`, and `remove()` the key if
  it was absent. A test that writes `QSettings` without restoring destroys real
  user state — `test_fit_diagnostics.py::test_per_nucleus_seed` did exactly
  that to the learned `siteDefaults` until it was wrapped.
- **Patch a module global on the module whose code reads it.** After the
  G5 split a `MainWindow` method reads its globals from the `mw_*.py`
  module that defines it, not from `larmor.desktop.app`:
  `test_kernel_warm_worker_spin_gate_and_dedup` patches `KernelWarmWorker`
  on `larmor.desktop.mw_files` (the module of `_warm_kernel`). A patch on
  `larmor.desktop.app` is silently ignored and the real worker thread runs.

### Test data lives outside the repo

`tests/conftest.py` roots every real dataset at **`LARMOR_TEST_DATA`**
(default: the original dev machine's home) and keeps the full manifest in
`ALL_DATASETS`; the MagLab 35Cl set rides the same root. `require()` **skips**
rather than fails when data is missing, so:

- on the development machine: 663 passed, 15 skipped
- on a machine with none of that data: 639 passed, 39 skipped, **still green**

The real-data integration layer — including the reference-value
acceptance tests — vanishes elsewhere, but no longer silently: a
`pytest_terminal_summary` hook prints a red **"LARMOR real-data layer:
INCOMPLETE"** banner naming each missing dataset (and a green "complete" line
when all are present). The banner earned its keep the day it landed: both
CaAlGlass fxmla acceptance files had been moved to `Desktop/larmor_tests/`
and their tests had been skipping silently on the dev machine itself. When
judging whether a change is safe, check the banner.

---

## 3 · Conventions the numbers depend on

These are decided once and relied on everywhere. Changing one without changing
every consumer produces plausible, wrong numbers.

| Quantity | Convention | Where |
|---|---|---|
| ppm ↔ Hz | ν[Hz] = δ[ppm] · SFO[MHz] | `convert.ppm_to_Hz` |
| Quadrupolar product | P_Q = C_Q·√(1+η²/3) | `convert.pq_from_cq_eta` |
| CT second-order shift | δ₂ = −(3/40)·[I(I+1)−¾]/[I²(2I−1)²]·(P_Q/ν₀)²·10⁶, **always negative** | `convert.ct_second_order_shift_ppm` |
| Czjzek width | LARMOR stores **σ** (mrsimulator's: the std of each EFG component); the width in Czjzek's formula is **σ_Cz = dmfit `sCZ_CQ` = 2σ**; dmfit's displayed C_Q = **4σ** ≈ the mode of \|C_Q\| (3.73σ, exactly the mode of P_Q); √⟨P_Q²⟩ = **2√5·σ** = √5·σ_Cz (general d: √d·σ_Cz) | `czjzek_dist.py`, `desktop/table.py` (`CZJZEK_DISPLAYS`); pinned to mrsimulator's weights in `tests/test_physics_validation.py` |
| EFG → C_Q | C_Q[MHz] = 234.9647·Q[barn]·V_zz[a.u.] | `convert.cq_from_efg` |
| Axis | IUPAC δ, increasing to the left | `figures.py`, plot widgets |
| Processing replay source | raw fid only when a time-domain op precedes the first `ift` (`processing.chain_start_domain`, `loader.apply_processing`); the Processing panel emits the ABSOLUTE chain from its widgets, so it is synced from `recipe["processing"]` (`ProcessingPanel.sync_from_ops`, unrepresentable frequency-domain steps carried) before a forced re-apply | `processing.py`, `loader.py`, `desktop/panels.py` |
| MAS rate | three candidates — acqus `MASR` > 0, the title `MASR?\s*[=:]?\s*N\s*(k?Hz)` (unit mandatory, `0 kHz` = static declaration, outside 1–150 kHz re-read in the other unit and marked *repaired*, never settling alone), the NMRFAM sidecar `experiment_addenda.xml` `<magic_angle_spinning_rate>` in **kHz** (its `false` flag is informational, never static evidence: 214 of 684 files, incl. spinning MQMAS) — any two within 2 % settle the rate (the non-repaired title supplies the number, else the booking, else acqus), all disagreeing → `max()` + `mas_uncertain`; the confirmation store matches on (session month folder, rotor ID, nucleus) **and** the exact source triplet, because one 2026-05 rotor was booked at 20 and 22 kHz under a constant 20 kHz title; `recipe.provenance["mas_rate"]` carries the outcome, no schema bump | `masrate.py`, `io/bruker.py` (`_resolve_mas`, `_meta_1d`, `_conflicts`), `loader.py`, `desktop/dialogs.py` (`ExperimentDialog`) |
| Parameter status († fixed · ‡ at a bound · § linked) | **DERIVED, never stored**: linked = `expr` set; fixed = `vary` False; at a bound = a FREE value within `AT_BOUND_REL_TOL` = 1e-3·max(1, \|v\|) of an *effective* bound (an amplitude, `INTENSITY_PARAMS`: `AMPLITUDE_AT_BOUND_REL_TOL` = 1e-6·max(largest amplitude of the recipe, \|v\|) since 0.17, the fit's own collapsed-line criterion, so a change of intensity units changes no status; 1e-3 of the largest amplitude held a real weak line, 0.08 % of the strongest and 0.25σ above 0, `tests/test_error_tools_noise.py`; with max(1, \|v\|) every amplitude below 1e-3 sat on its bound 0 and lost its error, findings 08#8 / 09#6 / 10#4, `tests/test_fit_scale_invariance.py`) (recipe min/max, else the registry `ParamDef.min/max` — the same fallback `fit._make_params` applies), tested by the one `paramstatus.bound_side` that `fit._at_bounds` also calls, so fit and tables cannot disagree; no `Param`/`Recipe` field and no `RECIPE_VERSION` bump (`Param(**p)` raises on unknown keys in every released LARMOR), hence retroactive on saved recipes and self-clearing on edit. Verified read-only on the 32 PBi Final2 recipes: derived at-bound set == the fit's own note in 32/32 (504 free, 246 of them at a bound; 190 fixed; 0 linked). fit() prunes its previous `parameters finished at a bound` note before rewriting it. CSV vocabulary is words (`vary` True/False, `at_bound` min/max/'', `<col> flag` fixed/linked/at_min/at_max/''), glyphs only on screen / LaTeX / Markdown | `paramstatus.py`, `fit._at_bounds` / `_make_params`, `methods.latex_table`, `io/export.export_csv_params`, `batch.py`, `batchfit._status_fields`, `tests/test_paramstatus.py` |

The Czjzek factor of two is the single most dangerous number in the project:
a value copied from dmfit and stored without dividing by two makes every
lineshape twice as broad, and the fit will happily absorb it elsewhere.

**`fwhm_hz` has a units contract**: it returns `ppm_span * sfo_MHz`. The QCPMG
dialog passes the real Larmor frequency and gets Hz; both infinite-field
dialogs deliberately pass `1.0` to get a width in **ppm**, which is what
Sandland Eq. 2 needs. Changing that contract silently corrupts the width split.

---

## 4 · Validation anchors

`docs/validation.md` is the evidence document; only three of its checks are
automated, in `tests/test_physics_validation.py`:

1. **CT centroid vs analytic δ₂** — a simulated `quad_ct` ²⁷Al site's
   intensity-weighted centroid must match `ct_second_order_shift_ppm` to
   **0.5 ppm** for (C_Q, η) = (4.0, 0.3), (2.5, 0.0), (3.0, 0.8). (The document
   claims < 0.03 ppm from a finer sweep; the test is deliberately looser.)
2. **Czjzek convention relations** — mode of the C_Q marginal within
   3.5σ–4.0σ (≈ 3.73σ), √⟨P_Q²⟩ = 2√5·σ exactly, and
   `czjzek_dist.czjzek_weights(σ, d = 5)` ≡ `CzjzekKernel.weights(σ)` on the
   kernel grid to 1e-6 (the pin that ties every read-out to the distribution
   the fit actually uses).
3. **Physical constants** — ¹H–¹H dipolar at 1.5 Å ≈ 35.6 kHz; the EFG
   constant 234.9647.

**Documented but not automated** — reproduced by hand with
`docs/figures/make_report_figures.py`, and easy to invalidate without noticing:
CT centroid vs δ₂ to < 0.03 ppm; Czjzek kernel vs a direct ensemble ≤ 0.64 %
RMSD; MQMAS δiso recovery 60.0 vs 60.0 ppm; two-field extrapolation recovering
δiso 57.8 ± 0.5 (true 58.0) and C_Q 4.16 (true 4.2); pCABS2-4 ²⁷Al 3QMAS
(`examples/pCABS2-4/3620`, `twod.fit_2d` from dmfit's 2022 fit through
`fxmla.to_recipe`, wid 4 ppm fixed) 62.69 / 30.05 / −0.18 ppm at RMSD 0.016826
(2026-12-10, the 0.17 2D fit at the map's own points; 2026-12-08 on the kernel grid
62.67 / 30.04 / −0.19 at 0.016884; 0.014653 over the padded grid),
vs dmfit 20230120 refitting the same file 62.7 / 29.9 / −0.3; a start 2 ppm
higher ends at the same minimum (2026-12-07, scaled-unit-pattern 2D czjzek
render; before it, commit 6eff40f: 63.0 / 30.0 / −0.2 at 0.017042, and the
second start 63.0 / 31.2 / +0.4 at 0.017073). 2D czjzek render vs a direct
ensemble: ≤ 0.1 % RMSD at σ 0.1–2.4 MHz with a round width (the reference's
own grid error dominates below σ 0.4 MHz), where the C_Q-basis render was
1–6.6 % (paper/measurements/smallcq2). The dmfit
file is not shipped, so this check needs the author's data archive. (The
62.2 / 29.7 / −1.1 quoted before 0.17 came from a fit no script reproduced.)

**The strongest regression net is real data.** `tests/test_qcpmg.py` reproduces
the maintainer's ssNake T₂ values (unpublished) for **12 ³⁵Cl samples within 7 %**, with period 293
and echo top 147 on every one. `examples/pCABS2-4/` ships a real ²⁷Al and ¹¹B
dataset whose fits must stay at RMSD 0.00623 and 0.00372 (the stored fits;
a refit of the ²⁷Al recipe gives 0.00622 since the 0.17 Czjzek kernel; since 0.16.1 the
²⁷Al recipe first removes the spectrum's constant baseline offset, −6.6 % of
the peak height; the same model on the uncorrected spectrum sat at 0.04580,
the Jacobian-scaled solver's minimum since 0.15.1, and at 0.04676 before
that. The corrected fit gives 63.5 / 23.7 / 5.7 ppm and a 12-start Auto fit
a second minimum at RMSD 0.00616 (0.17), 62.3 / 29 / 4.1 ppm, against the 2D MQMAS
fit's 62.7 / 30.1 / −0.2 (0.17): the 1D decomposition is not unique, and the
shipped recipe keeps the minimum a plain refit returns to). Run
these before believing any change to the engine, the kernel or the fit is
harmless.

---

## 5 · Do not reintroduce

Each of these was a real bug that produced confident wrong numbers. The
comments in the source explain them; this is the index.

| Trap | Where | What happens |
|---|---|---|
| **Whole-echo transform** — zero-fill must be **mid-array**, split at `m − top`, and apodization must be **circularly symmetric** about the top | `qcpmg.py:871` ("the single place the convention lives") | Appending zeros made the "absorption" spectrum 60 % dispersive; a one-sided window discarded 44 % of the echo |
| **`coadd_spectrum` must delegate to `whole_echo_ft`** | `qcpmg.py:398` | Its own copy disagreed by +53 % on a known width |
| **Two time axes** — ssNake's Split copies the acquisition SW onto the echo dimension: `T2_physical = T2_ssNake × points_per_echo` | `qcpmg.py` module docstring | A T₂ copied between programs is wrong by the echo length; never write a bare `T2` |
| **`fit_t2` needs `t_s` explicitly** when points are excluded | `qcpmg.py:685`, `qcpmg_dialog.py:794` | Survivors get re-timed onto 0, τ, 2τ…; excluding one echo shifted T₂ by −36 % |
| **`detect_period`** must blank the autocorrelation lobe by its **own measured width** | `qcpmg.py:39` | A true period of 293 came back as 8 |
| **`noise_floor` from the two edges**, never the global median | `qcpmg.py:164` | Once a wide pattern fills the window the median ran 6.2× the true floor and moved δ_CG by 44 ppm |
| **Kernel window is a floor, Cq ceiling is a ladder** | `engine.py:113–130` | A fixed 150 kHz window is only 696 ppm at 216 MHz, so a wide site renders as **all zeros**; a fixed 25 MHz grid makes Czjzek saturate |
| **A Czjzek line narrower than ~1 MHz in σ is placed off-grid, never sampled on the kernel axis** | `models/quadrupolar.py` `_render_narrow` / `_place`; `engine.make_context` | The full-window kernel bins every crystallite frequency to its nearest point (~0.6 ppm for ²⁷Al); at σ ≤ 0.5 MHz the line is a few points wide and came out 2–18 % (RMSD) and up to 0.26 ppm (centroid) off a direct ensemble. `make_context` also returned the kernel axis, so `_kernel_for` built a second, 1.25× wider kernel on a shifted grid for every render. Keep the data axis in `make_context` and the narrow window below the 10 MHz step |
| **`SIMULATED_DIFF_STEP = 1e-3`** for every model not in `_ANALYTIC_MODELS` | `fit.py:52–73` | At scipy's ~1.5e-8 step the Jacobian of a grid model is quantisation noise: the optimiser "converges" without moving a shape parameter |
| **`_lorentz_convolve` kernel clamp** | `quadrupolar.py:62` | `np.convolve(mode="same")` returns `max(len(a), len(v))`; an unbounded FWHM grew the array and crashed downstream |
| **`fit_2d` must refuse an all-zero model** | `twod.py:669` | Zero gradient → instant "perfect" fit of nothing with β pinned |
| **Constraint expressions must be remapped on site delete** | `constraints_util.py`, `desktop/mw_editing.py` `_remap_exprs_after_delete` | `E = D + 5.3` silently becomes `E = E + 5.3` and recurses forever |
| **Excluded batch sites are zeroed placeholders, not omitted** | `series_grid.py:116` | Omitting shifts every later site index; index-based figure specs then colour the wrong component |
| **`setMenuEnabled(False)` destroys the pyqtgraph menu** | `plot.py:269`, `batchfit_dialog.py:559` | Custom context-menu items vanish after the first toggle; re-attach every time |
| **`keyboardTracking(False)` on every spinbox** in the QCPMG dialog | `qcpmg_dialog.py:161` | Typing "293" acts on "29" and clamps the echo top; one point of top moved T₂ by up to 7400 % |
| **`PARAM_COLUMNS` must keep its automatic fallback column** | `table.py:102` | Without it a model's parameters become fitted-but-invisible, as Amorphous ΔC_Q was |
| **`load_any` returns `(ppm, amp, recipe, meta, warnings)`** | `desktop/mw_files.py` `_load_source_body`, `mw_overlays.py` `_read_overlay_source`, `mw_editing.py` `add_background_spectrum`, `mw_cofit.py` `_cofit_load` | It was once unpacked as `(recipe, ppm, amp, …)`; every overlay format except raw Bruker silently failed. The same slip survived in `add_background_spectrum` until it was found in use: the recipe dict landed in `amp`, `np.asarray(..., float)` raised a `TypeError` out of the Qt slot, and no background/reference spectrum could ever be added. Grep every `_load_any(` call site when this shape changes |
| **Never embed 2D arrays in a project bundle** — a 2D entry is a source path (+ project-relative path) plus the view's op log | `project.py` (`entry_2d`, `view2d_persisted`), `twod_view.py` (`_ops`) | A 2rr is 10⁵–10⁶ points, four quadrants when hypercomplex; the bundle would dwarf the data it references, and the recorded ops replay exactly (`twod.replay_ops` dispatches to the same functions the view calls live) |
| **Every `Contour2DView` method that replaces `_orig` / `_committed` must append to `_ops`**; the phase-Reset rule lives in one place (`_ops_after_reset`: drop phases after the last rebasing op, keep shifts) | `twod_view.py` | `replay_ops` raises on an unknown op, but an operation that never logs itself reopens as a map that silently differs from what was saved. `_shift_axes` relabels `_orig` and `_committed` without rebasing, so a phase before a calibrate is still undone by Reset while the shift survives |
| **v2 2D / figure / batch bundle entries carry no `exp_ppm`** | `batch.py` (`load_entries`), `project.py` | The batch report's bundle reader skips them through its existing `not ppm` guard; giving them arrays would turn them into phantom fits. `load_bundle` refuses a JSON object without a `workspaces` list so a recipe file never migrates into an empty project |
| **Phase pivot fraction is computed on the frequency axis** (`SpectrumView._freq_x`), never on the displayed trace | `plot.py` `phase_pivot_frac` / `show_phase_pivot` / `_snap_peak` | With the FID or the imaginary channel shown, `_exp.xData` is milliseconds or the wrong channel: every live tick would phase about a garbage pivot |
| **`op_ift` derives `sw_Hz` and parks the axis in `x_ppm_hold`; `op_ft` anchors on `hold[n//2]`** (the fftshift zero bin), not the mid-span | `processing.py` `op_ift` / `op_ft` | A `from_processed` spectrum has `sw_Hz = 0` (every window then divides by zero, silently — numpy gives inf/NaN) and the ift→ft round trip landed at 0 ppm; the mid-span centre is half a bin off for even n |
| **Capturing a pipeline stage needs `dataclasses.replace(s, y=s.y.copy())`** | `desktop/mw_processing.py` `apply_processing` | Ops mutate the `Spectrum1D` in place and `op_ft` reassigns `y` / `x_ppm` / `domain` on the same object — a plain reference to the "FID" becomes the spectrum |
| **`hilbert` must precede `ift` before any window** on a real-only spectrum | `desktop/panels.py` `_emit` (forced and locked in re-apodize mode) | The IFT of a real spectrum is two-sided (hermitian); a one-sided EM window damps the mirrored half, loses ~half the signal and distorts the line — the whole-echo trap in a new guise |
| **`FidDialog` puts `ft` BEFORE the `phase` step** | `fid_dialog.py` `_chain` | `fourier.ft1d` appends `ft` at the END when none is given; with the phase op ahead of it every non-zero p0 / p1 made the preview fail on time-domain data |
| **A reopened `.json` recipe seeds `_proc_base` from `load_any(path, replay=False)`** | `desktop/mw_files.py` `_load_source_body` | The exp arrays arrive ALREADY replayed; seeding the live pipeline's base from them compounds the recorded chain on the first panel touch (p0 40 became 80) |
| **The magres import routes tensor components by ROLE through `dft._SEED_KEYS`**, never by the shared parameter name `eta` | `dft.py` `to_site_dict` | The quadrupolar η landed in `csa_mas`'s shielding `eta` and a spin-1/2 nucleus got C_Q = 3 MHz; guarded by `tests/test_dft_simpson.py::test_to_site_dict_routes_shielding_and_quadrupolar_eta_by_model` and the fifth partition test |
| **Per-spectrum recipes built by the batch / sequential / CLI paths must copy `source_path` / `source_kind` / `source_sha256` / `acquisition` from the loaded record** (`provenance.carry_source`) | `batchfit_dialog._entries`, `seriesmode.member_records` (the series mode, 0.15.2; the sequential-fit dialog is gone), `cli._series_entries` | 32 published Final2 recipes were written with an empty `source_kind` and `source_sha256` while the README promised path + hash; sequential recipes carried no source at all |
| **The completion threshold is the solver's `ftol` only** — never an `iter_cb` rule, never a matched `xtol` | `desktop/workers.py` `_emit_progress`, `fit.py` `_tol_kws` | lmfit calls `iter_cb` on every residual EVALUATION, and most are Jacobian probes whose residual differs by 1e-8 (analytic) to 1e-4 (kernel models), so a "stdev changed by < 0.1 %" callback aborted every Fit-button fit after ~5 evaluations in 0.14.0–0.14.4 ("visibly not fitting": nfev 5, RMSD 0.082 on the shipped 27Al example against nfev 273, RMSD 0.0536) while Auto fit, which passes no threshold, converged. scipy's `xtol` tests the whole parameter vector, whose norm is the amplitude (1e5–1e7): a matched 0.002 stopped a synthetic line 1.1 ppm short as soon as the amplitude settled |
| **A processed 1r is loaded WITH its 1i; a real-only spectrum gets `hilbert` inserted before its first phase step** | `io/bruker.py` `read_imag`, `desktop/mw_files.py` `_imag_for`, `desktop/mw_processing.py` `_complex_for_phase` | `y·e^{iφ}` taken real is `y·cos φ`: on the real-only 1r that `_read_1r` returned, Autophase changed nothing and a typed p0 merely scaled the spectrum (only Drag to phase worked, because it armed Hilbert itself). With the 1i a 90° p0 turns the real channel into exactly −1i; the CSV / dmfit fallback is the Hilbert reconstruction |
| **`SSB_OFFER_KEY` (`ssbOfferOnLoad`, default off) is a fresh settings key**, not a new default on `ssbAutoOffer` | `desktop/mw_sidebands.py` | The old key defaulted to True and had been WRITTEN as True on every install that never touched the toggle, so changing its default would have silenced the banner for nobody; a behaviour change of a persisted boolean needs a new key |
| **The solver scales its parameters by their Jacobian columns** (`fit.X_SCALE = "jac"`) | `fit.py` `_scale_kws` | With scipy's default (raw units) the amplitude, 1e5–1e7 counts, dominated the trust region and the `xtol` step test: a single-line ²³Na Czjzek fit "converged" at RMSD 0.116 with the position 60 ppm off (a second fit from that point walked on; the χ² profile then found a χ² 35–59 % lower than the fit's and disagreed with the table), and the shipped ²⁷Al example sat in a shallow minimum (0.0468 against 0.0458). With "jac" the 23Na fit reaches 0.073 at a sensible −9.8 ppm and the ²⁷Al fit the deeper minimum the multi-start finds |
| **`parallel="auto"`, a heartbeat, and a sequential fallback for the error tools** | `autofit._map_items`, `parallel.parallel_map` | The χ² profile and Monte-Carlo dialogs used the process pool unconditionally: its ~15 s start-up (a spawned interpreter per worker importing mrsimulator) blocked a modal dialog with nothing on screen, on a single-line fit whose whole scan takes 2 s ("could not calculate error"). The first item is timed in-process and the pool used only when the rest outlasts `POOL_BREAKEVEN_S`; `heartbeat` pumps the event loop while a pool starts; a broken pool finishes the work sequentially with a warning instead of returning holes |
| **A χ² profile or Monte-Carlo run says when the fit was not at the minimum** | `autofit.error_profile` (`fit_at_minimum`, `_chi2_at`), `monte_carlo_errors` (`moved`) | Both tools REFIT: the profile at every scan point, Monte-Carlo once for its best fit. When that refit goes lower than the fit on screen, the reported best value and interval belong to the deeper minimum and disagreed with the table in silence |
| **A single line's population error is 0, and every fraction error goes through the normalisation** | `quantify.fraction_err_pct` | `100·σ_i/T` reported 100 ± 18 % for ONE line — the integral's error dressed up as the error of a share that cannot vary; the derivative of `I_i/ΣI` has a `−I_i/T²` term for every other line |
| **An opened spectrum stays open: `_register_ws` reuses only a workspace that holds no spectrum** (plus the explicit `"reuse"` mode of Reset to original / Make active) | `desktop/mw_session.py` `_register_ws` | The old rule reused the active 1D workspace whenever it had no fit, so double-clicking through a sample folder replaced the previous spectrum each time and only fitted ones accumulated ("I cannot open more than 4-5 spectra"); the series mode relies on every member being its own workspace |
| **Moving along a series never changes a spectrum that has lines: only an empty member takes a copy of the model you leave, and the value carry (`series_seed`, onto lines that share a label) is an explicit action** | `desktop/mw_series.py` `_series_carry` | The first series mode re-seeded the member you landed on from the one you left, fitted or not, so walking back to a finished sample overwrote its fit ("it is never well fitting the previous one … keep the fit of the sample 1 good when changing to sample 2") |
| **Lines pair across spectra by LABEL (`components.pair_sites`), by index only where a label cannot identify its line (empty or repeated)** | `components.py`; `seqfit.seed_from` / `smooth_trajectories`, `seriesmode.carry_into`, `desktop/series_plot.py` | Index pairing scrambled every trajectory the moment one member had a line removed or added: the Series plot drew component C's values on B's curve, and the sweep seeded a Q4 line from a Q3 one |
| **`SeqWorker` passes the carry tuple as given: `()` carries nothing, only `None` means all-but-amplitude** | `desktop/workers.py` `SeqWorker` | `propagate or None` turned an all-unticked Carry list into "carry everything" |
| **No style sheet made of bare declarations on a container widget** — `w.setStyleSheet("background: transparent")` is `* { … }` for the widget and every descendant, with precedence over the application sheet; give the widget an object name and write `#name { … }` | `desktop/series_bar.py` `apply_theme` | On the member strip's body it stripped the accent background off the checked member button (white name on white, only the colour-emoji ⚠ visible) and gave the members' tool tips a transparent background on a top-level window, painted black on Windows: the "black box with a ⚠ over the plot" of the 0.15.2 screenshot |
| **A module reached through a string must be named in `packaging/larmor.spec` and in `distcheck/manifest.py` `DYNAMIC`** (matplotlib's file-format backends, pyqtgraph's exporters, Pillow's plugins) | `packaging/larmor.spec`, `larmor/distcheck/manifest.py` | PyInstaller follows imports, not `savefig(format="svg")`: the 0.15.3 exe died on the Plotting studio's first SVG export with "No module named 'matplotlib.backends.backend_svg'"; `LARMOR.exe --distcheck` imports every name in the manifest inside the frozen app |
| **Every saved preference goes through `desktop/prefs.settings()`; never `QSettings("LARMOR", "app")` directly** | `larmor/desktop/*` | `QSettings(org, app)` always means the registry on Windows, whatever `setDefaultFormat` says; the factory honours `LARMOR_SETTINGS_FILE`, which `tests/conftest.py` and the distribution check point at a scratch `.ini`. A test that wrote garbage into the registry and then hung lost the developer's real preferences (2026-10-05) |
| **Tests and the distribution check run with their own `LOCALAPPDATA`** | `tests/conftest.py`, `distcheck._run` | The crash-recovery session, the kernel cache, aliases, the logs, MAS confirmations and SR overrides all live under `%LOCALAPPDATA%\LARMOR`; a window an earlier test left alive autosaved a synthetic spectrum as the developer's real crash-recovery session |
| **A registry value is parsed through `prefs.json_setting` / `list_setting` / `font_pt_setting`, never a bare `json.loads` / `int()`** | `desktop/prefs.py` | A corrupt font size stopped the application before its window existed; three bare `json.loads` broke Add line, the constraint library and the batch templates (`tests/test_startup_robustness.py` feeds garbage to every key) |
| **Qt modules LARMOR does not load stay out of the bundle** (the spec's `_DROP` filter) | `packaging/larmor.spec` | PyInstaller's PySide6 hook collects every plugin; the virtual-keyboard input context dragged in `Qt6VirtualKeyboard` (GPL-3.0-only, not LGPL) and the QML stack |
| **`LICENSE`, `THIRD_PARTY_LICENSES.txt` and `LICENSES\` ship next to the exe** | `packaging/build.bat` step 3, `packaging/third_party_licenses.py` | The LGPL terms of Qt / PySide6 require the notice and the texts; the 0.15 binary shipped no licence file at all |
| **REDOR: the isolated-pair phase is 2√2·λ·sin2β·sinγ (λ = N·Tr·D, D the coupling constant in Hz); short-time ΔS/S0 = (16/15)λ², M2 = (2πD)²/5** | `larmor/redor.py` | With 4√2 the curve ran twice too fast in λ: every fitted D was half the true one and every distance 26 % long. Held to Mueller's closed form `1 − (√2π/4) J₁/₄(√2λ) J₋₁/₄(√2λ)` (half-height at λ = 0.766, first maximum 1.043 at 1.671) |
| **The Experimental paragraph states the power the pulse program plays p1 at** (`acquisition._p1_power`), never PLW1 blindly | `larmor/acquisition.py` | mp3qdfsz plays p1 at pl11; the 3QMAS example read "a 3.1 µs pulse at 0 W" |
| **`processEvents()` does not perform `deleteLater` deletions** | `distcheck/gui_common.destroy_all_windows` | Only a return to an event loop or `sendPostedEvents(None, DeferredDelete)` does; closed windows otherwise stay alive and every theme switch restyles them |
| **The crash log is appended to, under one name (`LARMOR_crash.log`)** | `desktop/app._install_faulthandler` | faulthandler opened it with "w" at every start and wiped the previous crash's traceback before a user could send it |
| **Long scans tick their progress per EXPNO, not per sample folder** | `inventory.build`, `referencing.scan_session` | A folder of thirty experiments read for seconds between two ticks; the window could not pump its events and Windows showed it "(Not Responding)" |

---

## 6 · Adding a lineshape model

The registry makes this look like a one-file change. It is not — there are
**six hand-maintained tables** outside the registry, none of which cross-check
each other, and omission from each degrades behaviour silently.

1. Write `def _render(v: dict, ctx: SimContext) -> np.ndarray` and
   `register(Model(name=…, params=(ParamDef(…),…), render=_render))` in one of
   `models/{analytic,quadrupolar,csa,external}.py` — or a new module added to
   the import list in `models/__init__.py:5`, or it never registers.
2. `engine._GRID_RESTRICTABLE` (`engine.py:182`) — an **allowlist**; omission
   means full-grid simulation on every Jacobian probe (correct, just slow).
3. `fit._ANALYTIC_MODELS` (`fit.py:52`) — omission means the coarse
   `diff_step` is applied. Adding a *grid-based* model here is the dangerous
   direction: it returns the optimiser to measuring quantisation noise.
4. `estimate._WIDTH_KEY` (`estimate.py:23`) — omission means no data-driven
   starting values.
5. `desktop/table.py:PARAM_COLUMNS` — for column order (the fallback covers
   omission, but the ordering will be arbitrary).
6. `constraints_util._PEAK_FWHM_MODELS` (`:144`) — only for peak-FWHM-aware
   constraints.

**There are hard test gates**:
`tests/test_lineshapes_help.py::test_lineshapes_manual_covers_every_model`
fails unless the model's name appears in backticks in
`larmor/help/lineshapes.md` — and since 0.11.2, `tests/test_model_tables.py`
fails unless the model is explicitly placed in BOTH sides of four of the
tables above (`fit._ANALYTIC_MODELS`/`_SIMULATED_MODELS`,
`engine._GRID_RESTRICTABLE`/`_GRID_FULL_REQUIRED`,
`estimate._WIDTH_KEY`/`_NO_WIDTH_SEED`,
`constraints_util._PEAK_FWHM_MODELS`/`_NOT_PEAK_FWHM_MODELS`), so the silent
omissions in items 2–4 and 6 of the list above are no longer possible. A
fifth partition, `dft._SEED_KEYS` / `dft._NOT_SEEDABLE`, decides what the
DFT tensor import seeds — a new model must declare which of its parameters
take the shielding ζ / η_CS and C_Q / η_Q (or that a computed tensor cannot
seed it) before Tools ▸ Import DFT tensors offers it.

7. **Model-name tuples NOT covered by the partition tests** — each is a
   hand-maintained allowlist that degrades silently when a new model is
   left out: `desktop/mw_editing.py` `_seed_nucleus_defaults` (per-nucleus σ/dCS seeds),
   `_sim_busy_on` (kernel-build wait message), `show_czjzek_dist` and the
   `czjzek_dist_dialog.py` site filter (P(C_Q) dialog), `_MODELS_2D` (2D
   fit refusal list); `engine._KERNEL_AXIS_MODELS` (`needs_kernel`);
   `methods.py` `_MODEL_PHRASE` / `_COLS` / the Czjzek-sentence gate;
   `batch._site_columns`; `multifit.DEFAULT_SHARE`; `io/fxmla.py` +
   `io/export.py` (dmfit mapping); `panels.PARAM_LABELS`; cofit `_SHORT` and
   `app._COFIT_LABEL`; `help/spectra-1d.md` "Which lineshape?" table;
   `docs/validation.md` §6. Grep for an existing model name (`"ext_czjzek"`)
   before declaring a new model finished.

**Parameter names must be unique across models.** `table.PARAM_COLUMNS`,
`panels.PARAM_LABELS`, `multifit.DEFAULT_SHARE` and the cofit tie bar are
keyed by parameter NAME across all models, so two models using the same name
for different quantities share a column, a label and a tie. The `function`
model owns `a`, `b`, `c`, `d` — which is why the general-d Czjzek parameter is
`czjzek_d` (lmfit key `d` is fine: keys are prefixed per site).

---

## 7 · Limits enforced in code

Worth knowing before concluding "the model cannot fit this".

- **Kernel**: `KERNEL_MIN_SW_HZ = 150000` (a floor), `KERNEL_SPAN_MARGIN = 1.25`,
  `CQ_MAX_LADDER = (2.5, 5, 10, 25, 50, 100, 200, 400)` MHz, npts hard-capped
  at 16384 in four places. The Czjzek family requests the ladder step covering
  `CZJZEK_KERNEL_HEADROOM = 10` × σ (`models/quadrupolar.py`; 21 % of the
  d = 5 mass lies beyond 5σ, 4.5e-5 beyond 10σ) — the app prewarm uses the
  same rule. The full-window kernel keeps a 25 MHz floor
  (`STANDARD_CQ_FLOOR_MHZ`); the 2.5–10 MHz steps serve only the narrow path
  (`NARROW_CQ_MAX_MHZ = 10`): a 4096-point kernel over the second-order range
  of its ceiling (MAS −5…+3 × the quadrupolar-induced shift at C_Q max,
  static −12…+8), 0 Hz on a grid point, whose (C_Q, η) components are placed
  at their exact frequencies on an auxiliary grid of σ_dCS/20 and broadened
  there. It falls back to the full-window kernel when more than
  `NARROW_MAX_LOST = 1e-3` of the line lies outside that window (spinning
  sidebands: ²⁷Al at 26 kHz from σ ≈ 0.9 MHz). Measured against a direct
  mrsimulator ensemble in `tests/test_czjzek_small_cq.py`. 2D MQMAS is separate: since 0.17 every 2D site is a unit pattern scaled by (C_Q/1 MHz)² on both axes (every frequency ∝ C_Q² at infinite spinning): `twod._site_unit_2d` (one mrsimulator pattern per η step of 0.001), `_czjzek_unit_2d` (σ0 = 1 MHz), and `_ext_nodes_2d` for ext. Czjzek (nodes over its own ensemble draws); `_render_levels_2d` deposits the scaled levels with a quadratic B-spline, applies the shift/line Gaussians and the cell box in Fourier space with the deposit's sinc³ divided out, and reads the map at the data's own points with cubic `map_coordinates`. `twod.MQMAS_SETTINGS` is read by nothing since 0.17.
- **Parameter bounds**: `CQ_MAX_MHZ = 120` (quad_ct, quad_first, quad_csa,
  ext_czjzek); `AMORPH_CQ_MAX = 6.0`; CSA ζ ±1000 ppm; ≤32 sidebands per side;
  J-multiplicity ≤12. `czjzek.sigma_Cq_MHz` ≤ **40 MHz** (10σ against the
  400 MHz ladder top; `tests/test_models_v2.py` pins the product for every
  model carrying a `sigma_Cq_MHz`) — at the bound the at-bounds diagnosis
  fires instead of the lineshape saturating into a plain Gaussian.
  `czjzek_d`/`czjzek_corr`: σ ≤ 40 MHz likewise; `czjzek_d` ∈ [1, 5]
  (pinned by default); `shift_slope_ppm_per_MHz` ±50 ppm/MHz; `exchange2`
  `k_ex_hz` ∈ [0, 1e8] s⁻¹, `pop_a` ∈ [0.01, 0.99], `split_ppm` ≥ 0.
  `czjzek_d`, `czjzek_corr` and `exchange2` have no 2D (MQMAS)
  implementation — `app._MODELS_2D` refuses them with the supported list.
- **Interop**: `io/fxmla.py` converts only three dmfit line models (CzSimple,
  Gaus/Lor, Amorphous) and skips the rest with a warning.
  `refranges.py` covers exactly 8 nuclei and gives a status hint, never a guess,
  for anything else.
- **Save protection**: `desktop/paths.py:20` blocks only *replacing* an
  existing acquired file by exact name. New files anywhere, including inside
  EXPNO folders, are allowed by design.

---

## 8 · Known defects and loose ends

Ordered by how likely they are to mislead someone.

1. **Two Computing-parameters controls do nothing.** "Cq max (MHz)"
   (`desktop/dialogs.py:227`) writes `KERNEL_SETTINGS["cq_max_MHz"]`, whose
   only reader is `make_context` — which then *discards* that kernel and keeps
   just its axis. The real render paths compute their own ceiling via
   `kernel_cq_max`. "eta steps" (`:229`) is never passed to the Czjzek render
   at all, so `build_kernel`'s default `n_eta = 11` always wins. Both look
   like working controls.
2. ~~`make_context` builds a full kernel just to get an axis~~ **fixed in
   0.11.1**: `engine.kernel_axis_ppm` derives the axis arithmetically
   (against `Isotope.B0_to_ref_freq`, NOT `larmor_MHz` — 0.08 % apart),
   and a test asserts `make_context` never calls `build_kernel`.
3. **QCPMG provenance is dropped on "Send to fit".** The dialog emits 21
   `qcpmg_*` keys; the only receiver (`mw_files._fid_to_workbench`) reads five of
   them and `Recipe` has no field to hold the rest. The processing record
   survives only through "Copy CSV" — which itself omits `p2_deg`, the split
   offset and the realign flag.
4. ~~Two dmfit amplitude constants point in opposite directions~~ **fixed in
   0.17**: both directions use dmfit's line-area law (item 43).
5. ~~Version fields are write-only~~ **fixed in 0.11.2**:
   `recipe._MIGRATIONS` runs on load with a note per hop. The migrations
   dict is no longer empty: the project bundle's v1 → v2 hop
   (`project._MIGRATIONS`, `kind` defaults on every entry) is the first
   real migration, and both tables run through `recipe.run_migrations`;
   the recipe schema itself is still v1. A bundle newer than
   `project.PROJECT_BUNDLE_VERSION` opens with a note in the "Project
   opened" box rather than a refusal.
6. **`AMORPH_CQ_MAX` is duplicated as a literal** in `io/fxmla.py:385`;
   raising the model's bound would leave imported dmfit Amorphous lines
   truncated at 6 MHz.
7. **η = 0.7 is written three times** with no shared constant
   (`qcpmg_fields.py:39`, both field dialogs). The dialogs pass their spinbox
   explicitly, so behaviour follows the UI — but the three can desynchronise.
8. **`figures.py` does not close figure handles**, triggering matplotlib's
   ">20 figures" warning in the studio tests; a memory-growth risk in long
   sessions.
9. ~~`docs/validation.md:452` still advises raising `cq_max` for large σ in
   1D~~ **fixed with G4**: the row now states the 1D rule (ladder at 10σ,
   σ ≤ 40 MHz).
10. ~~README test count stale~~ kept current (README says ~700; 712
    collected at 0.11.2).
11. ~~**Czjzek read-outs were a factor 2 low.**~~ **fixed with G4** (first
    commit). The kernel weights are mrsimulator's, whose formula carries
    `sigma_ = 2*sigma`: the stored σ is HALF the width in Czjzek's formula
    (σ_Cz = dmfit sCZ_CQ = 2σ). `czjzek_dist.py`, the P(C_Q) dialog
    ("mode 2σ"), `batch.py`'s √⟨P_Q²⟩ column, `methods.py`, the table's
    P_Q display (√5·σ) and `docs/validation.md` all described a distribution
    half as wide as the one the fit used. Measured against mrsimulator's own
    density: marginal mode 3.73σ (not 2σ), √⟨P_Q²⟩ = 4.472σ = 2√5·σ (not
    √5·σ), 21.3 % of the mass beyond 5σ, 4.5e-5 beyond 10σ; for d = 2..5 the
    rms equals √d·σ_Cz exactly (chi law). Fits, stored σ, recipes and the
    dmfit relations (sCZ_CQ = 2σ, CQ = 4σ) were right throughout; only the
    interpretation changed. `czjzek_weights(σ, 5)` is now pinned to
    `CzjzekKernel.weights(σ)` to 1e-6.
12. ~~**Czjzek kernel headroom truncated the distribution.**~~ **fixed with
    G4** (first commit). `_render_czjzek` requested a (C_Q, η) grid to 5σ,
    beyond which 21.3 % of the d = 5 mass lies; whenever 5σ sat just under a
    ladder step (σ ≈ 4–5, 8–10, 16–20 MHz — the heavy-halide range) a fifth
    of the distribution was dropped and renormalised away, biasing σ upward
    there. Requests are now 10σ (`CZJZEK_KERNEL_HEADROOM`), σ max 80 → 40,
    and the app prewarm follows the same rule. The pCABS anchors
    (²⁷Al σ ≈ 1.5, ¹¹B σ ≈ 1: 10σ ≤ 25) keep their kernel and their RMSDs.
13. ~~`_last_lmfit` survived load / workspace switch / 2D~~ **fixed with the
    fit-health strip (F7)**: the covariance of the previous fit was only ever
    written by `_fit_done`, so Fit ▸ Errors ▸ Parameter correlations could
    show another spectrum's matrix. `_health_reset()` now drops verdict and
    covariance together in `_update_sn` (the active-1D-document funnel),
    `_show_2d` and `_apply_doc`'s 2D branch; workspace snapshots carry them
    in memory so a switch back restores the right ones.
14. ~~Auto Fit bypassed the diagnostics~~ **fixed with the fit-health strip**:
    `run_auto_fit` wrote only an RMSD; the winning `FitResult`
    (`AutoFitResult.result`) now goes through `_health_from_result` like a
    plain fit, so it gets the same verdict, chi text and correlations.
15. ~~Residual diagnostics never ran for kernel-model fits~~ **fixed with the
    fit-health strip**: `_fit_done` subtracted `y_fit` (on the model axis,
    16k points for a Czjzek recipe) from `y_exp` (the data axis) and swallowed
    the shape error, so the residual/noise ratio and the runs test were
    silently absent from every Czjzek / Amorphous fit's Report header.
    `fithealth.assess` interpolates the model onto the data axis first
    (`x_fit` + `ppm`). `MainWindow._residual_noise_ratio` is now a two-line
    delegate to `fithealth.residual_noise_ratio`; it stayed on
    `desktop/mw_fitting.py` through the G5 split because tests call it on the
    class, and removing it is a separate small item.
16. **`MainWindow._data2d` (what `run_fit_2d` fits) is the as-loaded map**
    and does not follow the view's phase / shear / calibrate; the 2D page's
    footer Compute is a no-op (`_simulate_now` returns early for the 2D
    view) and only `_fit2d_done` draws a 2D model. This is also why a
    reopened project restores a 2D map's fit parameters but not its model
    overlay — the first 2D render at a field takes seconds (its unit
    patterns are memory-cached only), so the notes box says to run Fit.
17. ~~**Held values exported as `1.00 ± 0.00`; at-bound and linked status
    reached no export.**~~ **fixed with N5** (`paramstatus.py`): every
    table marks † fixed (printed without its error), ‡ finished at a bound
    (its stderr is None after the covariance retry, so the glyph is its
    explanation), § linked, with a footnote naming the bound or the
    expression; the CSVs carry `vary` / `at_bound` (single fit),
    `<col> flag` (batch report) or `vary, min, max, expr, at_bound` (batch
    dialog, CLI). Two accepted divergences from the fit's own `at_bounds`
    list, both documented rather than special-cased: (a) a **frozen site**
    (`fit.py` sets `vary=False` and amplitude 0 on the lmfit side only, so
    the recipe Param stays free at 0 with registry min 0) derives as ‡ at
    min 0 while `result.at_bounds` omits it — the `sites frozen` note and
    the strip's frozen chip cover it; (b) a value typed exactly on its bound
    before any fit, or a bound widened after the fit without refitting, is
    marked from the recipe's literal state (the same staleness stderr
    already has; `edited since fit` covers the interactive case).
18. ~~**Menu processing entries replaced the recorded chain, and the panel's
    next live tick dropped anything it had no widget for.**~~ **fixed in
    0.15.0**: the Process menu entries (Autophase, Polynomial, Subtract
    averages, Iterative, pybaselines) go through
    `MainWindow.append_processing_step`, and `apply_processing` ends with
    `proc_panel.sync_from_ops(ops)` so the panel mirrors the recorded chain
    (widgets for phase / window / SR, carried steps for the rest). Left as
    is: `_emit` puts the widget steps BEFORE the carried steps, so a chain
    recorded as `[baseline, phase]` re-emits as `[phase, baseline]` — a small
    numerical difference for a baseline fitted before phasing.
19. **The batch-fit dialog's `BASELINE_OPS` (Polynomial / Iterative / Flat)
    has no pybaselines entry** — a batch cannot yet use arPLS & co. without
    a parameter UI there. `asPLS` on a 64k-point spectrum is slow (5–13 s)
    and poor whatever λ; the pybaselines dialog previews spectra above
    8192 points decimated (parameters rescaled) and applies full length.
20. **The SR override store is applied only by `loader._load_any`'s 1D
    Bruker branch.** A spectrum processed from the fid (Open FID,
    `_fid_to_workbench`) and the 2D path are not corrected; 2D rows the
    audit flags get only the TopSpin command and the reference. An override
    whose recorded old SR no longer matches the file (TopSpin fixed it) is
    reported stale and applied to nothing.
21. **The pulse-program timeline draws a QCPMG train as the `adc`
    acquisition block followed by the `[d6 – p2 – d6] × l22` loop**, not
    as one acquisition spanning the train; `help/pulse-programs.md`
    explains that reading. Statement kinds extend the brief's set by
    `group` (composites / `(center …)`); gradients are pulses on channel
    `grad`.
23. **The series mode has no RMSD-per-spectrum or trajectory plot of its
    own** (the old dialog had both): the RMSDs sit in the member tooltips
    and the sweep's status line, trajectories are the Series plot (which
    pairs components by label since 0.15.3 and draws a gap / 0 % where a
    member lacks one). After an Auto sweep `_remember_site_defaults` is not
    called (plain fits only). A kept member (`SeriesMember.locked`) is
    honoured by the sweep through `run_sequential(fixed=…)`; a move onto a
    member with lines changes nothing, by design (see §5).
    The sweep's progress is per spectrum; a single slow member looks like a
    pause.
22. **`tests/test_app_split.py`'s `SURFACE` only checks that the listed
    names still exist**; the 0.15 batch added `append_processing_step`,
    `open_fid_path`, `_on_inventory_renamed`, `send_workspaces_to_studio`,
    `open_fit_table`, `open_fit_table_files`, `overlay_workspaces`,
    `close_workspaces`, `rename_workspace`, `set_workspace_title`,
    `workspace_fit_entries`, `apply_pybaseline`, `open_pulse_program` to
    MainWindow, only some of them to the tuple.

24. **The distribution check runs each GUI group in a child process.** In one process, after the thirty GUI stages before it, the menu sweep's text-size switch died in `QApplication.setFont` (access violation), and deleting the main window a dialog stage had shown made Qt warn "shared QObject was deleted directly" and abort. Neither reproduces outside the harness: a realistic session (one window, the error tools opened and closed, every text size and four themes, twice), a shown main window deleted mid-session, and LARMOR's own exit through `app.main()` all go through cleanly. The cause inside the harness (dozens of closed windows kept alive in one process) is not pinned down; the isolation makes it irrelevant to the check, and a crash in a group is reported as that group's failure.
25. **Known limitations the 0.16 audit measured and left**: window integration loses up to one grid step at each edge that cuts a line (−1.6 % of a line cut at 20 ppm; a fix would shift every windowed integral); `redor.GAMMA_MHZ_T` differs from the nuclide table (mrsimulator's) for ²⁰⁷Pb by 2.5 % and ³¹P by 0.1 % (published compilations disagree at that level for ²⁰⁷Pb; < 1 % on a distance); DFT-derived C_Q uses mrsimulator's quadrupole moments (²⁷Al 0.150 b, 2.3 % above Pyykkö 2018's 0.1466 b); `twod.fit_2d` with β free can stall when started far from the peaks (the code asks for δiso near the ridges first).

26. **What the first hosted runs found (0.16.1)**, none of it visible on the development machine: `staticct` returned sampling ripples as the eta = 0 horns, different ones on a different processor (the end bins of the histogram, where the singularities are, were never candidates); `multifit.fit_cofit` lacked the single fit's `diff_step` and `x_scale` and stopped on slopes (C_Q left at its start value at RMSD 0.106), so whether the two-field test converged depended on the processor; `seriesmode.proc_number` did not read a Windows path on POSIX; the import manifest's resource order was the platform's; and six tests assumed Windows shortcuts or case-insensitive paths, compared a float with `==`, or depended on a process pool or a covariance an earlier test or the processor's rounding left behind. One crash was seen once and not again: "Fatal Python error: Aborted" on the Windows runner during garbage collection in `test_series_mode_ui`, a fit thread running; `LARMOR_QT_FATAL_LOG` is there for the next occurrence. `twod.fit_2d` has the same missing solver settings as the multi-dataset fit had and was left alone: changing it moves the Tutorial 5 numbers.

27. **Free parameters without effect left the whole fit without errors (0.16.1).** Found while re-measuring Tutorial 6 on the shipped 11B example: four of its 19 free parameters (the line broadening of both BO3 lines, the C_Q and eta distribution widths of the second) changed the simulated spectrum by exactly zero for relative steps from 1e-4 to 5e-2 -- a broadening below the point spacing, widths below the step of the kernel grid. Zero Jacobian columns, singular covariance, no stderr for any parameter, and a Monte-Carlo run that could not move them either. `fit._inert_parameters` now probes every free parameter with the solver's own step when the covariance does not come out, and the covariance pass holds what it finds (`FitResult.inert_params`, a recipe note, no stderr on them). The pass also became a loop (`COVARIANCE_ROUNDS`): a round that returns no covariance but a lower residual is diagnosed again from its new point. On the 11B example round 1 walks from RMSD 0.00372 to 0.00349, where eta of the first BO3 line is on its lower bound and two more widths are inert; round 2 holds those and returns errors for 12 parameters. The shipped recipe was NOT refitted (its stored fit is still the 0.00372 one, and the tests that pin it are unchanged): Tutorial 6 section 7 describes what `larmor fit` does from it. Two things this exposed and did not fix: the first `least_squares` pass stops (`xtol`) well before the minimum on this example, and the chi-square profile, whose refits use that pass alone, returned the conditional error of the BO4 position (0.0014 ppm) and not the marginal one (0.0027 ppm). Measured afterwards, same day, and also left unfixed: the Monte-Carlo run of that fit is far too small for the same reason. With the 19 recipe parameters free, the three line positions came back at their starting value in 197, 197 and 196 of 200 trials (the three shift widths in 82, 91 and 75), the errors are 2.7 to 116 times below the covariance ones, and nothing in the result says so (`moved` is empty). Refitting the first eight synthetic spectra three ways showed the cause: as a trial does (first pass, 19 free) the positions do not move in 8 of 8; with the seven held parameters fixed by hand the same first pass lands on the full fit's answer in every trial, in a third of the time. The 200-trial run with those seven fixed agrees with the covariance (0.85 to 1.23 times it; BO4 position 0.0027 ppm both). Not separated: whether the six parameters without effect, the one on its bound, or both stall the pass; and fixing the seven does not cure the profile near its minimum (half-width 0.0016 ppm). The natural fix, holding parameters without effect in the first pass as well, changes where existing fits converge and was kept out of 0.16.1. Scripts: `paper/measurements/scripts/m2g_b11_mc_refit_arms.py`, `m2h_b11_mc_held.py`, `m2i_b11_mc_unmoved.py` (not in the repository).

28. **The first pass stopped early, errors were taken with a parameter on a bound, and kernels were cached under a rounded key (0.17).** Two changes to `fit.fit` and one to the kernel cache, all found on the shipped 11B example. (a) When the covariance pass (Levenberg-Marquardt) ends lower than the first `least_squares` pass, that pass had not converged: it now starts again from the lower point with the user's free parameters free (`CONVERGENCE_RESTARTS = 2`). On the 11B example the RMSD goes from 0.003502 to 0.003151 and the chi2 profiles stop being jagged; the 27Al example makes the same solver calls as before (nfev 23 and 138), so the M1 timings stand. (b) When `least_squares` already returned errors with a parameter on a bound, those errors were reported as they came, with that parameter free at a one-sided minimum, while the at-bound note said it had been held. The covariance pass now runs in that case too, holding it (`tests/test_fit_inert.py::test_first_pass_errors_with_a_parameter_on_a_bound_are_taken_again_with_it_held`, checked against a fit with the parameter fixed by hand). On the 11B example this is s0.eta_fwhm at its bound 1; the BO4 position error goes from 0.00299 to 0.00289, the error the 200-trial Monte Carlo with the held parameters fixed gives (0.00307). (c) `engine.build_kernel` cached kernels under a rounded key (Larmor frequency to 1e-3 MHz, sw to 1 Hz, reference to 0.1 ppm) but built each from the first caller's exact values, so a fit could use a kernel built for a slightly different spectrum and its result depended on what had been simulated before in the same process. Found when the new test in (b) failed in a group and passed alone; on the 11B example, which is ill-conditioned, a 2.4e-7 MHz difference moved the fit to another minimum. The key is now exact, in `twod.py` too (`tests/test_engine_fit.py::test_a_kernel_does_not_depend_on_what_was_built_before`); a first attempt that built from the rounded values instead changed the 27Al solver path (nfev 23 -> 42) and was reverted. The 11B example has at least three minima, depending on where eta of the first BO3 line starts: A (eta ~ 0, chi2 6.64e11), B (eta 0.77 with its distribution at the bound 1, 5.42e11, the fit from the shipped recipe), and C (Fit > Auto fit from eta 0.05: first line at 4.68 ppm, C_Q 1.48 MHz, eta at its bound 1, 3.98e11), whose first line matches neither BO3 nor BO4 literature ranges. The BO4 position spreads over 0.032 ppm across them, 7 to 12 times each quoted error. Tutorial 6 section 7 was rewritten around that (the lowest residual is not by itself the physical answer; errors are conditional on what was held), and AGENTS.md section 9 with it. Started at eta 0.1 the fit stopped at chi2 7.38e11, in none of the three, with the BO4 position at its starting value, and nothing in the result said so: see item 29.

29. **A first pass could stop on a slope, and nothing said so (0.17).** Started at s0.eta = 0.1, the 11B example's first `least_squares` pass ended after 54 evaluations on scipy's step test (status 3) with the three line positions unmoved (relative change below 1e-7), at chi2 7.38e11; it had returned errors and nothing sat on a bound, so neither the covariance pass nor the restart of item 28 ran. The cause is scipy's trf `xtol` test, `|step| < xtol * (xtol + |x|)` on the raw parameter vector, checked on every trial step, rejected ones included: |x| is the amplitudes (~9e6 here), so once a few rejected steps on the grid-simulated model have shrunk the trust region to ~0.1 count the pass "converges". Turning the test off everywhere fixes that start but doubles the evaluations of the 27Al stored-start fit (23 -> 44, same result; M1 item a), which also ends on the step test, at its minimum. The two are told apart, at no cost, by the Jacobian scipy returns at the end point: one Gauss-Newton step predicts removing 51 % of chi2 at the stall and 3e-8 at the 27Al minimum (`fit._predicted_decrease`, free parameters on a bound left out: at the eta ~ 0 minima a step through the eta bound predicts 34 %). A residual at the rounding level (norm at most `RESIDUAL_FLOOR`, 1e-6, of the data's: noise-free synthetic data) counts as a minimum whatever the prediction says (on an exact Gaussian the first pass ends at chi2 3e-19 with 72 % "predicted"). At or above `STALL_PREDICTED_DECREASE` (1 %; at most 6.1e-3 measured at the end of 20 Monte-Carlo trials of the 27Al example) the pass goes on with the step test off, capped at `CONTINUATION_JACOBIANS` (20) Jacobians' worth of evaluations, and the result goes through the covariance pass as well, which feeds the restart. What the fit could not finish it reports: `FitResult.not_converged`, a recipe note (`paramstatus.NOT_CONVERGED_NOTE_PREFIX`), a `stopped before a minimum` chip, a CLI warning, and counts in the chi2 profile's notes and the Monte-Carlo summary. Auto fit runs its scattered starts with `follow_stalls=False` (the path before 0.17, plus the verdict) and finishes the winner if it stalled: following every start made its 12 starts on the 27Al example 3.4 times slower (35 124 evaluations, not 7 857) for the same winner. Measured: from eta 0.1 the fit now reaches the eta ~ 0 minimum (6.641e11); the shipped start ends at the same B, bit for bit; the 27Al stored and perturbed fits make the same 23 and 138 evaluations. Two things this exposed. (i) Which nearby minimum an 11B fit reaches can depend on rounding: in a process where one unrelated `np.linalg.lstsq` call had run first (OpenBLAS), the same eta 0.1 start ended at 6.694e11, a fixed point next to A, and the eta 0 start took 105 first-pass evaluations, not 89; `tests/test_fit_stall.py` therefore checks a fixed point, not a value. (ii) The 27Al chi2 profile timed as M1 item c scans s1.isotropic_chemical_shift_ppm over +-185 ppm because its covariance error is 61.5 ppm; an independent central-difference covariance gives the same (61.4 and 65.2 ppm at relative steps 1e-3 and 1e-2): the AlO5 position and its sigma_Cq are degenerate (correlation +1.0000, cond(J'J) 1e16), which the `degenerate pair` chip reports. Scripts: `paper/measurements/scripts/m2m_b11_stall.py` to `m2t_al27_stderr.py` (not in the repository). The Monte-Carlo stall described in item 27 no longer occurs on this fit: with all 19 parameters free the BO4 position moves in 200 of 200 trials. Measurement logs: `paper/measurements/out/t6s7_logs/` (not in the repository).

30. **A stall scipy ended with status 4 was reported as converged, the covariance pass could creep for 34 000 evaluations, and the 11B example's BO3 eta is bounded at 0.8 (0.17).** The eta bound in `examples/pCABS2-4_11B.recipe.json` is the top of the BO3 range with non-bridging oxygens (Edén 2023, §5.2 and §6.3.1, quoted in `larmor/help/shift-ranges.md`): it removes eta 0.8-1, which no BO3 site has. A first bound at 0.4 (author's decision, revised the same day to 0.8 because 0.4 cut into that range) exposed a stall the check of item 29 missed: restarted from the error pass's lower point, scipy stopped with status 4 (ftol and xtol) and 37 % still predicted, at chi2 7.13e11, and the fit reported convergence; refits from nudges of 0.01 ppm on one position reached 6.12e11. The predicted-decrease test now applies to every status scipy ends on as converged (1-4, `fit.CONVERGED_STATUSES`), and a pass still stalled after the continuations and the error pass is fitted again from its end point moved by `STALL_KICK` (3e-3) of each free value not on a bound, once each way (`STALL_KICKS`), keeping the lower end only if it lowers chi2 (`tests/test_fit_stall.py::test_the_kick_alone_finishes_a_stall`, which fails with the kick off). With the bound at 0.8 the shipped start ends at eta 0.768, below it (chi2 5.4114e11, RMSD 0.0031, BO4 -0.3229 +- 0.0029 ppm), where the fit without the bound ended (0.766 on 2026-12-05); Auto fit then moves the second BO3 line to 5.2 or 1.8 ppm with its eta on the bound (RMSD 0.0023 and 0.0022). Tutorial 6 section 7 and AGENTS.md section 9 quote these. The same measurements found the covariance pass creeping: where the first pass stalls, that Levenberg-Marquardt pass is the descent itself, and its only limit was lmfit's, 2000 x (free + 1) evaluations. From the eta 0.1 start one pass took 15 711 evaluations and 473 s (chi2 7.24e11 to 5.57e11); in a process where two 27Al fits had run first, the shipped start took one of 34 000 (the limit, 27 min) to the minimum `larmor fit` reaches in 36 s, and the slow tests of the example passed faulthandler's 10 min. The pass now gets `COVARIANCE_JACOBIANS` (50) Jacobians' worth, 2.7 times the longest pass that ended at a minimum (317 of 24-317); a pass cut there hands the lowest point it evaluated to the restart like any lower point it finds, where before an aborted pass's point was dropped. The lowest, not lmfit's result: a pass cut at its limit ends on the last point it evaluated, a Jacobian probe or a rejected trial step (on the hosted Linux runner chi2 282 at the cut against 12.7 at the start of the pass, so the first version of this change, which used that point, restarted nothing there; on this machine the last point happened to be the lowest). `tests/test_fit_stall.py::test_an_error_pass_cut_at_its_cap_hands_its_lowest_point_to_the_restart` makes the last evaluation a bad one on every platform and fails without the tracking. From eta 0.1 in a fresh process: 63 s, chi2 5.41161e11 against 5.41158e11, a fixed point; `larmor fit` from the shipped recipe makes the same solver calls as before, and Tutorial 6's profile and Monte-Carlo numbers are unchanged. In the process where two 27Al fits ran first, the shipped start now reaches the same minimum (5.411e11) in 1708 evaluations and 56 s, where it took 35 322 and 27 min. (Handing over the last point instead, the first version, it stopped there at 5.80e11 and reported a stall, and the eta 0.1 start of `m2k_b11_starts.py` ended at 5.807e11; with the lowest point both reach the minimum.) Scripts: `paper/measurements/scripts/m2q_b11_stall_probe.py`, `m2p_stall_check.py`, `m2u_b11_call_log.py`; logs `paper/measurements/out/t6s7_logs/` (not in the repository).

31. **The QIS slope was 1 % off at 130 MHz and NaN at low field (0.17).** `twod.qis_slope` measures the slope from the centres of gravity of two simulated single sites. Its fixed probes, C_Q 1 and 6 MHz on 384 points over 400 ppm, gave -0.5820 for 27Al at 130 MHz, against the -10/17 = -0.5882 that the second-order coefficients C0(m) = 2m[I(I+1) - 3m^2] and C4(m) = 2m[18I(I+1) - 34m^2 - 5] give in the δ1-isotropic convention for every spin and coherence order: the 1 MHz pattern (0.35 ppm wide) sat inside one 1-ppm point. At low field the 6 MHz probe fell outside the window and the slope was NaN (11B at 64.2 MHz, 25Mg at 30.6 MHz), so the drawn QIS line disappeared. The probes are now sized from the analytic central-transition shift (`QIS_PROBE_PPM`, the larger 15 ppm off δiso, the smaller at half its C_Q) on 1024 points: -0.58813 for 27Al, 11B, 17O, 23Na, 51V and 25Mg, 3QMAS, 5QMAS and ST1, in 0.02-0.3 s, cached. The slope only draws guide lines (2D view, Plotting studio), so no fitted number moved. `tests/test_twod.py::test_qis_slope_matches_the_second_order_coefficients`; the distcheck tolerance is now 1e-3 (was 0.02). Found while re-measuring validation Fig. 4, whose graphical δiso is 60.0 ppm (the text said 59.8; the ridge maximum is a kernel-grid point, so the construction is good to about +-0.5 ppm). Scripts: `paper/measurements/scripts/m2v_mqmas_placement.py` (not in the repository).

32. **`quad_first` sideband count without margin (0.17).** The sizing introduced in aff1539 kept the outer satellite, 3 C_Q / (4I) (1 + eta) from the centre, inside the half-span the sidebands cover, rounded up to a power of two, so the reach could be 97 % of it. Against the analytic whole-manifold centre of gravity (the transition-weighted mean of the isotropic second-order shifts, -(3/40)[I(I+1) - 9m(m-1) - 3]/[I^2(2I-1)^2](P_Q/nu0)^2, weights I(I+1) - m(m-1)), 64 sidebands hold to 0.006 ppm up to a reach of 75 % and then fail fast: -0.04 ppm at 85 %, -0.17 at 90 %, -0.57 (27Al) and -1.59 ppm (23Na) at 95 %. 27Al at 208.5 MHz, 10 kHz, C_Q 1 MHz got 64 and -0.32 ppm against +0.110. The reach now stays within `SSB_REACH_FRACTION` (0.7) of the half-span; that case gets 128 sidebands and +0.118 ppm, and the five cases of the script are within 0.007 ppm. `tests/test_models_v2.py::test_quad_first_centre_of_gravity_matches_the_second_order_shifts` fails on the two near-edge cases with the old sizing. Still open: a line narrower than about three points of the capped single-site simulation (`SIM_POINTS_MAX`, 32 768 points: 0.18 ppm on a +-3000 ppm axis) moves its centre of gravity when interpolated onto the axis (+0.257 instead of +0.072 ppm at 0.5 ppm FWHM, +0.093 at 1 ppm, exact at 3 ppm); the simulation and the broadening keep it. Script: `paper/measurements/scripts/m2w_quad_first_cog.py` (not in the repository).

33. **2D discrete sites were a staircase in C_Q and eta (0.17).** `simulate_site_2d` drew a `quad_ct` or `quad_csa` site from the nearest (C_Q, eta) pattern of the kernel basis (0.41 MHz and 0.2 apart by default): the map did not change between grid points, the fit's finite-difference step never reached the next one, and every 2D fit returned the start C_Q and eta exactly, with no error. A discrete site is now simulated at its own (C_Q, eta) on the kernel's grid (`twod.discrete_pattern_2d`, about 6 ms a pattern), cached on 1 kHz / 0.001 keys in an LRU of `DISCRETE2D_CACHE_SIZE` (512) patterns and interpolated linearly between neighbouring keys, as in 1D; the kernel records the grid it was simulated on (`Kernel2D.grid`) and the basis simulation is shared (`_simulate_2d_basis`). A bilinear blend of the four neighbouring basis patterns (`discrete_site_weights`) was tried first and is kept only for kernels built without `grid`: two patterns 0.1 MHz apart blended are not the pattern in between, and a real 11B map then gave a local minimum in every grid cell (starts 2.4 / 2.6 / 2.8 MHz ended at 2.58 / 2.63 / 2.68). `tests/test_twod.py::test_2d_discrete_site_fit_recovers_an_off_grid_cq_and_eta` fits mrsimulator's own 3QMAS map of a 27Al site at C_Q 4.37 MHz, eta 0.37 (between grid points; F1 converted with the analytic -17/31, broadened with scipy) from two starts 0.4 MHz and 0.27 away: both end at 4.366 / 0.3695 with the F1 reference held at 0; with the old render the C_Q stays at 4.0 and 4.8. With the reference free the farther start stops at 4.625 MHz, beta -1.54 ppm: beta is placed once by a coarse search at the start values (open). Consequence for docs/validation.md section 5.8, re-measured on the eight 11B 3QMAS maps: its "C_Q stays within +-0.2 MHz of where it started" was the staircase; with beta held at 0 three starts now end at the same C_Q (within 0.02 MHz) 0.00-0.14 MHz from the published values, and with beta free three of the four Ca-glass maps reach C_Q 1.85-1.94 MHz with beta +2.1 to +2.7 ppm at a slightly lower RMSD. Scripts: `paper/measurements/scripts/m2x_b11_mqmas_bo3.py` (not in the repository).

34. **Population errors ignored the lineshape parameters (0.17).** An integral is height × shape, and with overlapping lines a width or position error moves a population as much as an amplitude error does, correlated with it. The Report rows took each integral's error from its own amplitude's standard error, the lines independent; the families' covariance basis used the amplitude covariance with integral/amplitude frozen. `quantify.integral_uvars` now differentiates every site integral with respect to every free parameter of the fit (central differences of 1e-3 σ, on the best fit's integration axis, re-simulating only the sites a parameter moves; the same errors at 1e-2 σ on both shipped examples), forms C_I = G C Gᵀ and propagates the rows' populations and the family sums and ratios through it (`uncertainties.correlated_values`). A covariance older than the recipe's values is not used: the rows fall back to the independent statement and say so. On three overlapping lines (`tests/test_population_covariance.py`, 120 noise realisations) the quoted errors are 0.92 to 0.97 times the scatter of the fitted populations, against 0.44 to 4.6 before; on the shipped 27Al example a 100-trial Monte Carlo spreads the populations 1.07, 1.09 and 0.67 times the new errors (2.66, 2.37 and 0.73 times the old; AlO₄ ± 0.67 → ± 1.66 %). Cost 0.03 s (27Al) and 1.7 s (11B) per fit, cached per fit result. Audit finding 08#1. Scripts and logs: `paper/measurements/audit20/fix/m1c_*` (not in the repository).

35. **A stall the slope test could not see, and a slope test the kicks refute (0.17).** On the hosted macOS runner the 11B example started at s0.eta = 0.1 ended at chi2 5.79e11 reported converged, and a refit went to 5.37e11 (`tests/test_fit_stall.py`, CI run 48717025648). The same point is reached here from eta 0.05 after two 27Al fits in the same process (5.798e11, eta 0.68). It is no minimum: refits from +-0.01 ppm nudges of any line position, and the two `STALL_KICK` kicks, reach 5.372e11 (7 % lower). One Gauss-Newton step predicted 0.83 % there, under `STALL_PREDICTED_DECREASE` (1 %), while the minimum B ends passes at 0.37 to 0.61 % (1.1 % with the bound parameters' steps allowed inward): with parameters on a bound, the prediction does not separate the two. A pass ending between `STALL_GREY_DECREASE` (0.1 %) and 1 % now gets the kick once, without using one of the `CONVERGENCE_RESTARTS`, and the kick's end replaces the pass's only when it is lower by more than `STALL_GREY_GAIN` (0.1 %); the 27Al fits (minima predicting 6.7e-5 and 3.9e-4) make the same 76 and 139 evaluations. The first version (90fd391) asked for a parameter on a bound and kept any lower kick: on CI run 48740746924 the hosted macOS runner still ended the eta 0.1 start at 5.79e11 'converged', and refits of B fits went 0.02-0.04 % lower again (fixed-point checks of `tests/test_fit_inert.py` on macOS and `tests/test_fit_stall.py` on Linux py3.12), where B fits from six starts spread over 0.07 %; with the band alone and the 0.1 % gain every start still ends at B (5.3721e11 to 5.3745e11, `m2p_stall_check_grey4.log`). The other way round, a pass at B predicted 9 % while refits from nudges came within 0.017 %: the fit then said "not converged, fit again from here", and fitting again said the same. A stall whose kicked fits realise less than `STALL_REFUTED` (0.02) of the predicted decrease is now not reported (the real stalls realise 0.11 of it at the least), and a stall left without a kick to spend is kicked once as a check. Measured with `paper/measurements/scripts/m2p_stall_check.py`: every 11B start (shipped, eta 0 to 0.4) ends at B, 5.3721e11 to 5.3745e11, all reported converged; the shipped start takes 1703 evaluations instead of 793 (timings not re-measured). Tests: `tests/test_fit_stall.py::test_a_stall_the_kicks_refute_is_not_reported`, `::test_a_grey_prediction_gets_one_kick`. Tutorial 6 section 7, re-measured: the fit and its profile are unchanged; the Monte-Carlo errors of the first BO3 line rise from 1.1-1.35 to 1.56-1.71 times the covariance ones (BO4 1.03 to 1.06), because trials that stop in the grey band are now kicked on; Auto fit from the shipped recipe ends at 2.714e11 (second line 5.10 ppm) instead of 2.778e11 (5.46 ppm), and the eta-fixed minimum A at 6.7218e11 instead of 6.7182e11; the 27Al numbers of Tutorials 1, 2 and 6 are unchanged. Logs: `paper/measurements/audit20/fix/ci_b11_580_*.log`, `m2p_stall_check_grey3.log` and `_grey4.log`, `remeasure_*_grey.log` and `_grey2.log` (not in the repository).
36. **The processing correction at a fit step subtracted a floor the sampled points do not have, and the suggested step dropped half the information without a window (0.17).** `ProcessingNoise.inflation(step)` took the constant part of the noise ACF (the first FID point's share, the mean over the middle half of the period) from every lag and subtracted it at each sampled lag. Without a window the ACF is exactly 0 at every multiple of SI/n (the Dirichlet zeros), so at the suggested step round(SI/n) the points are independent and f must be 1, but the subtraction removed 0.5 and gave 0.71: `--fit-every auto --stderr-correction processing` shrank correct errors by 29 % (audit20 08#3, confirmed against the exact sandwich). The floor is now taken on the sampled lags themselves; at step 1 nothing changes. And the real part of a spectrum zero-filled from n complex points holds 2n independent values, so without a window round(SI/n) kept half of them (errors x1.41). The suggested step is now the largest k up to round(SI/n) whose predicted precision cost, sqrt(k f(k)^2 / f(1)^2), stays at or below `STEP_COST_LIMIT` (1.01) with f(k) >= `STEP_MIN_F` (0.95): 5 for the 27Al example as before, 2 for a fourfold zero fill without a window. Against the exact sandwich (`paper/measurements/audit20/fix/m1d/m1d_proto.py`, which imports the audit's `v04_noise_sandwich.py` functions): f(k) within 0.98-1.02 of the true inflation at every step 1-16 for no window x2 and x4, EM 20 Hz x8, the 27Al-like EM 100 Hz x5, EM 50 Hz x4 and a broad Lorentzian (0.89 for EM 300 Hz on a 3000 Hz line and 0.93 for a 2000 Hz Lorentzian with EM 100 Hz at every step: the line-width effect of 08#6, not the step); the predicted cost within 0.01 of the true one. Tests: `tests/test_noisecorr.py::test_a_step_on_the_dirichlet_zeros_leaves_independent_points`, `::test_inflation_and_cost_at_every_step_match_the_sandwich` (ACF by a direct cosine sum, not the FFT of the module).
37. **The residual's error factor was summed over 10 lags (0.17).** f = sqrt(1 + 2 sum rho_k) over a fixed 10 lags is at most sqrt(21) = 4.58 and reads low as soon as the noise ACF spans more than a few points: on noise made by the processing model (no misfit) 0.45-0.91 of the exact f for EM 20-300 Hz, and the correlated Monte Carlo of a recipe without a processing record, which draws noise with that ACF, came out 1.5-2.9 times too narrow (audit20 08#4); the manual called the factor an upper estimate. `noisecorr.residual_correlation` now sums the lags before the first one at or below 0, at most a quarter of the longest run of fitted points (`RESIDUAL_MAX_LAG_FRACTION`), flags a sum that reaches that limit (`cut`, in `fit_noise.residual` and the recipe note), and keeps an explicit `max_lag` for callers that fix the count. On processing-model noise the median of f is 0.87-1.07 of the exact one, 10th-90th percentile 0.73-1.19, white noise to EM 100 Hz at 3 Hz per point (paper/measurements/audit20/fix/m1e/m1e_proto.py/.log; a variant corrected for the mean removed per run moved the medians to 0.94-1.07 but stretched the upper tail to 1.5 and was not kept). The audit's own check of the Monte-Carlo drawer (audit20/08-uncertainties/verify/v05_mc_fallback.py, rerun: m1e/v05_mc_fallback_after_m1e.log): true scatter over Monte-Carlo scatter 0.92-0.97 (was 1.50-1.53), 1.08-1.14 (was 2.77-2.92) and 1.08-1.17 for the 27Al-like processing (was 1.17-1.27); with the processing record, unchanged at 0.97-1.04. On the 27Al example (paper/measurements/scripts/m1e_al27_residual_f.py, window 150 to -80 ppm) the residual f is 6.06 over 57 lags every point and 2.74 over 11 lags every 5th point, where 10 lags gave 3.92 and 2.71: the residual holds the three-line model's misfit, which the factor includes; the Error analysis manual's table quotes the new values. Tests: `tests/test_noisecorr.py::test_residual_factor_follows_a_wide_noise_correlation` (exact f from sqrt(SI w0^2 / 2 sum w^2); 10 lags read 0.45 of it there), `::test_a_residual_still_correlated_at_the_limit_is_flagged`.
38. **The stall prediction left out every parameter on a bound, also one the bound did not hold (0.17).** `_predicted_decrease` took the Gauss-Newton step over the free parameters not on a bound, so a parameter sitting at its bound with chi2 falling INTO its range was held there by the prediction, not by the bound. On CI run 48792348695 (418344c) the hosted macOS runner ended the 11B example started at s0.eta = 0.1 at chi2 5.7908e11 'converged' again; the test printed the end recipe, whose chi2 this machine reproduces to 7 digits (`paper/measurements/audit20/fix/ci_macos_579_end.recipe.json`). There s0.eta_fwhm sat at 0.99929 (bound 1, so 'on the bound' by the 1e-3 rule) with J^T f > 0, i.e. chi2 falling as it decreases; the two line widths at 0 had the slope outward. With all three left out the prediction was 2.4e-4, under the grey band, and nothing was tried; with s0.eta_fwhm kept it is 3.4e-2, a stall. A replay of the stall kick from that exact point (the fit's residual, diff_step, x_scale and held inert parameters) reached 5.378e11 and 5.436e11 (7.1 % and 6.1 % lower), against 0.67 % for a pass from the unkicked end (`ci_macos_579_pred.log`, `ci_macos_579_kick.log`). A parameter on a bound now stays in the prediction when J^T f points into its range (< 0 at a lower bound, > 0 at an upper one), as the docstring always said. 25 starts with the data multiplied by 1 + 1e-9 N(0,1) (`grey_ensemble.py`, logs `grey_ens_*.log`) ended at B in 24 and at a separate minimum 6.505e11 in one, which a refit does not lower; 14 of them refitted with the new rule (`kkt_ensemble.py`, `kkt_ens_*.log`) end at the same chi2 to 7 digits. One of the 25 refitted 0.09 % lower inside B, so `test_the_11b_example_started_at_eta_01_reaches_a_minimum` compares the refit with `STALL_GREY_GAIN` instead of 1e-4 and prints the end recipe when it fails. Tutorial 6 section 7, re-measured (`remeasure_*_kkt.log`): the fit, its profile, the minima A to D and Auto fit are unchanged; the Monte-Carlo run, whose refits stop with widths on bounds, gives BO4 0.003231 (was 0.003223), the first BO3 line 1.58-1.73 times the covariance (was 1.56-1.71), held 0.77-1.05 (was 0.76-1.04). Test: `tests/test_fit_stall.py::test_a_bound_that_does_not_hold_its_parameter_is_not_skipped` (a linear problem: unconstrained decrease at a lower bound, held decrease at an upper one, both by lstsq).
39. **The chi2 map was not the fit's objective (0.17).** `chi2map.chi2_surface` set the two scanned values on the recipe and summed the squares over the whole window: a parameter linked to a scanned one by an expression kept its fitted value, and the recipe's fit zones and fit step were ignored. With s1.amplitude = 0.5 s0.amplitude the map read 0.67 of the linked chi2 at +-10 % of s0.amplitude; with zones leaving out an unmodelled peak its minimum was 70 times the fit's chi2 (audit20 08#9, `paper/measurements/audit20/08-uncertainties/verify/v08_small_checks.log`). The map now sets the values on the fit's lmfit parameters (`fit._make_params`, constraints evaluated, values only written back, the recipe's errors untouched) and sums over `fit.fit_points`; the two scanned parameters keep the +-span grid whatever their bounds, as before. Tutorial 6 section 6 (no links, no zones) is unchanged (`paper/measurements/audit20/fix/remeasure_m_tutorials_after_m1h.log`). Tests: `tests/test_chi2map.py::test_a_linked_parameter_follows_the_scanned_one`, `::test_the_map_sums_over_the_fit_zones_and_step` (expected values simulated by hand, the link applied and the points chosen directly).
40. **The residual-structure chip fired on every correct fit of a processed spectrum (0.17).** `diagnostics.residual_structure` tested the residual against white noise (runs test |z| > 3 or lag-1 > 0.4). A zero fill of three times or more, or any window, gives the noise alone a lag-1 above 0.4 (0.41 for x3, 0.64 for x4, 0.95 for the 27Al example's processing), so `residual: structure left` appeared on 100 of 100 perfect-model fits (audit20 08#7, `paper/measurements/audit20/08-uncertainties/e12_fithealth_residual.log`), while the Error analysis manual said correlated noise raised no flag. When the last fit recorded the processing (`recipe.fit_noise["processing"]`, a TopSpin 1r), `fithealth.assess` now passes the predicted noise at its suggested step k to the check, which runs on every k-th point: the runs test with the sign-change probability of correlated Gaussian noise, 1/2 - arcsin(rho1)/pi, and its spread widened by f; the lag-1 test on (rho1 - rho1_noise)/(1 - rho1_noise) > 0.4. Without a record the white-noise rule is unchanged. Through `fithealth.assess`, 200 fits per case (`paper/measurements/audit20/fix/m1g/m1g_assess.py/.log`): perfect model flagged 0-2 of 200 for white noise, zero fill x2-x4, EM 20 Hz x4 and EM 100 Hz x5; a line of 6 % of the main one left out of the model flagged in 192 (white), 200, 197, 188, 163 and 125 of 200. The first prototype ran the corrected tests on every point and lost most of the power on processed noise (9-21 of 40 for the 6 % line at x4 against 36 for white noise; `m1g/m1g_proto.log`): the points one step apart carry little new information. The 27Al example keeps its chip, now from runs z = -9.1 and lag-1 0.92 against the noise's 0.14 on every 5th point (`remeasure_m_tut06_health_m1g.log`), so Tutorials 1 and 6 stand. Tests: `tests/test_residual_structure_noise.py` (perfect-model fits with zero-fill noise: the white-noise test flags them, the check against the processing does not; a missing line is still found; the correlated runs expectation against an AR(1) series of 200 000 points).
41. **One processing factor for every parameter overstates the errors of narrow lines (0.17, documented).** `stderr_correction = "processing"` multiplies every standard error by the f of `noisecorr.ProcessingNoise`, the inflation for Jacobian columns that vary slowly over the noise correlation. For a line about as narrow as the window's broadening the exact sandwich (J^T J)^-1 J^T C J (J^T J)^-1 is lower: 0.40-0.62 of f for Lorentzians of 120-400 Hz with EM 100-300 Hz, 0.93-0.98 for 2000 Hz (audit20 08#6, `paper/measurements/audit20/08-uncertainties/verify/v04_noise_sandwich.log`; 300 noise realisations in `e06_correlated_noise.log`: scatter / corrected error 0.48-0.75). A per-parameter sandwich from the fit's Jacobian and the predicted ACF would remove it; it is not done here, because the factor is also the one number the recipe note, `stderr_factor` and quantification carry. The Error analysis manual (section 4) and the recipe note now state the limit, and point to the correlated Monte Carlo, which draws the predicted noise and refits.
42. **Conventions written one way and used another (0.17, audit20 M2).** (a) `simpson.spinsys_block` wrote LARMOR's `zeta_ppm`, a shielding anisotropy (delta_zz = delta_iso - zeta), as SIMPSON's shift anisotropy delta_zz - delta_iso (Bak, Rasmussen & Nielsen 2000), which mirrors the pattern; the line now carries -zeta (18#16). `simpson.redor_input` wrote a 400 MHz proton frequency whatever the recipe's field; it now derives it from the Larmor frequency and the IUPAC frequency ratio (`referencing.xi_ratio`) and refuses a recipe without one. Tests in `tests/test_dft_simpson.py`: the exported anisotropy against the sign of the rendered pattern, and the 1H frequency against Xi(13C) = 25.145020 %. (b) The MQMAS manual gave c = -(p - R)/(1 + R) with R = |r|, right only for r > 0 (-5/4 instead of 17/8 for I = 3/2 3QMAS); the code (`twod.f1_cs_scale`, measured on mrsimulator) was right throughout. The page now gives c = (k - s p)/(1 + k) and a table that matches the code to 1e-5 for 23Na, 27Al (3Q and 5Q), 59Co and 93Nb (`paper/measurements/audit20/fix/m2_mqmas_scale_check.log`; 11#4, 12#10, 19#5). (c) The pseudo-Voigt mixing, the zeta sign and the Czjzek amplitude were documented the wrong way round in the manual and Tutorial 2: a Czjzek amplitude is a peak height, and only a `gl_norm` amplitude is an area, so a height ratio linked to 0.5 between Al(V) and Al(IV) of the 27Al example is a population ratio of 0.88 (`paper/measurements/smallcq/m2_t02_population_ratio.py`; 15#5, 07#6, 07#7, 14#4, 19#1-3). (d) The fit table's P_Q display and the generated Methods sentence used 2 sqrt5 sigma for every Czjzek-family line. P_Q is chi-distributed with d degrees of freedom and scale 2 sigma, so its rms is 2 sqrt(d) sigma (`czjzek_dist.rms_pq`): a `czjzek_d` cell now applies its own d, the Methods text names d when it is not 5, and `ext_czjzek` / `csa_czjzek`, which have no width sigma, no longer get the sentence (13#3). Tests: `tests/test_ui_extras.py::test_the_pq_display_uses_the_line_own_d` (against a Monte Carlo of the chi law at d = 3) and `tests/test_methods.py::test_the_czjzek_sentence_follows_the_lines_that_carry_a_width`.
43. **dmfit amplitudes and the .fxmla layout (0.17, audit20 M3).** The import divided a CzSimple amp by one ratio (3.92) and multiplied an Amorphous amp by one area factor (3.55); the export multiplied every Czjzek-family amplitude by 3.92, ext_czjzek included although it went out as Gaus/Lor. dmfit 20230120's own per-line output says neither amp is a height or an area: the area of the line dmfit draws is C amp f(I) (CQ/nu0)^2 1e6 (ppm x intensity, CQ = dmfit's <CQ> and nu0 in MHz, f(I) = [I(I+1) - 3/4]/[I^2 (2I-1)^2]), with C = 0.03851 for CzSimple (42 whole lines of 27Al at 130.3 MHz and 11B at 160.5 MHz, 0.03848-0.03852) and 0.04314 for Amorphous (12 lines of six 11B fits, spread 5e-5), independent of dCS, lb, gl, etaQ and the distribution widths (`paper/measurements/audit20/fix/m3/m3_amp_law.py/.log`, parameters read with xml.etree, no LARMOR code; the audit's (1 + eta^2/3) factor for Amorphous spread the constant to 1.9 %, without it the spread is 5e-5). Below a second-order breadth of about 100 Hz dmfit's own CzSimple line carries less area (0.0362 at 21 Hz), which no constant follows. `fxmla.to_recipe` now sets each imported CzSimple / Amorphous line's peak so that LARMOR's line has dmfit's area (`fxmla.unit_peak_area`, a render at unit peak over 150 ppm plus 8 second-order breadths each side), and `export_fxmla` inverts it. Imported populations of seven dmfit fits against dmfit's own report: within 0.09 points (`m3_import_check.log`; before, up to 57 points, `m3_import_check_before.log`: 21.3 / 74.9 / 3.8 % for dmfit's 69.6 / 17.9 / 12.6 % on the 27Al example, BO3:BO4 25 % off on the 11B example). The export now follows the layout dmfit 20230120 writes (`paper/measurements/dmfit_runs/al27_example.fxmla`): parameters flat under <line> and without units, the spin rate in Hz (dmfit read the old kHz value as 26 Hz), the spectrum as CSDM JSON with coordinates_offset = the first point's frequency (dmfit ignored the SIMP block's X0: 41 ppm off), values to 10 significant digits (amplitudes were written with 6 decimals, 4.4e-7 became 0); `amorphous` goes out as Amorphous, `gl_norm` as Gaus/Lor with its area and area fraction turned into a height and a height fraction; dmfit 20230120 itself, given the export of its own 27Al fit, shows the written amp, CQ (no x 1.0583) and spin rate, re-saves the same coordinates_offset, and with its own baseline, window and spin rate scores Sdev 3.43935 against its own fit's 3.438296 (`paper/measurements/audit20/fix/m3/m3_dmfit_check.md`). That check also showed that dmfit's own fit of the 27Al example (paper/measurements/dmfit_runs, case 1) ran at ro = 26 Hz, read from the old export's kHz value: at 26000 Hz the same lines score 7.40. `export.fxmla_losses` names what dmfit cannot draw (other models as Gaus/Lor envelopes, a Czjzek or Amorphous line_fwhm, which dmfit derives from em_au) and Save fit as shows it in the status bar. Import: parameters dmfit leaves out at 0 (pos, etaQ, lb) read as 0 instead of a KeyError, a well-formed file with a CSDM spectrum reads on the strict path (it ended in an IndexError), a negative amp and an Amorphous CQ / FWHM_CQ beyond LARMOR's range are reported, and a negative Amorphous lb is 0 as the warning said (abs() made it a broadening). Tutorial 5's second MQMAS start moves from -0.182 / F1 ref 0.074 to -0.184 / 0.073 (`m3/remeasure_t05_m3.log`). Tests: `tests/test_dmfit_amp_law.py` (dmfit's own al27 and b11 parameter blocks against dmfit's report populations; the export layout against dmfit's own file; the gl_norm curve; round trips; files dmfit writes).
44. **The exchange line's peak height was the largest sample of the axis (0.17, audit20 15#4).** `exchange2` divided its closed form by `y.max()` on the axis it was drawn on, so "amplitude = peak height" held only when a sample fell on the maximum: up to x 1.0625 at 4 points per FWHM, and Quantify, drawing the line again on its own coarser axis, read up to 56 % for a line that holds 50 % (`paper/measurements/audit20/15-lineshapes-dmfit-parity/e13_exchange_peak_norm.log`). `analytic.exchange_peak` takes the maximum of the closed form itself (a 2001-point grid between the two sites, with the site frequencies and the weighted mean added, then a bounded Brent step), so the scale no longer depends on the axis. Test: `tests/test_exchange.py::test_amplitude_is_the_peak_height_whatever_the_grid` (fast limit against the closed-form Lorentzian at three grid phases; intermediate exchange: the same scale on two differently sampled axes).
45. **A sweep overwrote held parameters with the neighbour's value (0.17, audit20 17#6).** `seqfit.seed_from` and `seriesmode.carry_into` copied every carried value from the source spectrum, held ones included, so a width or C_Q fixed per member (known per temperature or composition) took the neighbour's value and stayed held there: widths fixed at 4.0-6.5 all ended at 4.0, and the last member's area proxy was 26 % low (`paper/measurements/audit20/17-multi-dataset/e4_seqfit.log`). A held parameter (vary False) is now this spectrum's own: seed, carry and the trajectory smoother (`seqfit.smooth_trajectories`) leave it alone, as they already did for a linked one. Tests: `tests/test_seqfit.py::test_a_held_parameter_keeps_this_spectrum_value_through_a_sweep` (three passes with smoothing over a synthetic series whose widths are known: each held width survives and the amplitudes fit to the truth within 1e-3) and `tests/test_seriesmode.py::test_carry_into_leaves_a_held_parameter_at_this_spectrum_value`.
46. **Xi for nuclei mrsimulator has no reference entry for (0.17, audit20 03#5 / 05#4).** `referencing.xi_ratio` divided mrsimulator's reference frequencies, and mrsimulator falls back without a word to gamma x B0 when its table has no entry: 195Pt came out 1.5 % high (the audit then flagged a correctly referenced 195Pt spectrum as 15 038 ppm off and proposed sr = 1 313 334 Hz), 171Yb 1.0 % high, 101Ru and 235U negative. Two entries that do exist differ from IUPAC: 127I by 18.7 ppm and 3H by 9 375 ppm (105.663974 for 106.663974). The two PDFs of the IUPAC 2001 recommendations (Harris et al., Pure Appl. Chem. 73, 1795 (2001); Magn. Reson. Chem. 40, 489 (2002)) were read independently and compared with mrsimulator for every Xi of Tables 1-3 (`paper/measurements/audit20/fix/m4/M4_DATA.md`, `parse_xi.py/.log`): nine differ (also 3He by 6 ppm, 115Sn by the literature-reference digit mrsimulator appended, 103Rh unknown to mrsimulator), the rest agree to the 6th decimal. `referencing.XI_IUPAC_2001` holds those nine with the citation; a nucleus with no measured Xi (IUPAC prints only gamma-derived values in parentheses for 177Hf, 179Hf, 191Ir, 193Ir, 197Au and most lanthanides, and those disagree with mrsimulator's by up to 2 %) now raises ValueError. The audit gives such a spectrum 'no reference' with the reason, the QCPMG field check skips its deviation, and the magnet of an acquisition (BF1 to 1H frequency, a 0.2 % match) uses `xi_ratio(..., approximate=True)`, the gamma ratio, which is enough to tell two magnets apart. Tests: `tests/test_referencing.py::test_xi_ratio_is_the_iupac_2001_value` (nine values typed from the paper, six of which failed before) and `::test_a_nucleus_without_a_measured_xi_is_refused_not_guessed`.
47. **Quadrupole moments from IUPAC 2001 (0.17, audit20 03#4 / 14#7).** The DFT import turned an EFG into C_Q with mrsimulator's quadrupole moments, which differ from the IUPAC table by up to 28 % (209Bi -0.37 b against -0.516 b; 39K -16 %, 43Ca +20 %, 85Rb -17 %, 33S +12 %, 127I +11 %, 27Al +2.3 %), and the NMR table showed the same values. Q now comes from `nuclei.Q_IUPAC_2001_FM2`, Tables 2-3 of Harris et al., Pure Appl. Chem. 73, 1795 (2001) (choice of Sami Soudani, 2026-12-11), read from both printings of the table and compared (`paper/measurements/audit20/fix/m4/parse_q.py`, `M4_DATA.md`); mrsimulator's value is used only for an isotope IUPAC does not list. `dft.ComputedSite.quadrupolar` goes through `convert.cq_from_efg`, whose constant is now e E_h/(e a0^2) 1e-28 / h from CODATA 2018 (234.964778 MHz per barn per atomic unit). A DFT C_Q of 27Al moves by -2.3 %, of 209Bi by +39 %. Tests: `tests/test_dft_simpson.py::test_quadrupole_moments_are_the_iupac_2001_values` (six values typed from the paper and C_Q = e Q Vzz / h with CODATA constants) and `::test_quadrupolar_scales_with_efg` (the 17O / 27Al ratio of the IUPAC moments).
48. **The grey band reaches down to 1e-4 (0.17, audit20 macOS stall).** The hosted macOS runner ended the 11B example started at s0.eta = 0.1 at chi2 5.790717e11 'converged' on 568db94 and 2cc4f7b (CI runs 48830752687, 48840860020), 7 % above minimum B: with the bound rule of note 38 its stall prediction is 2.2e-4 (s0.eta_fwhm 8.9e-4 from its bound with the slope towards it), below STALL_GREY_DECREASE = 1e-3, so the pass was not kicked; minimum B predicts 1.8e-5 (`paper/measurements/audit20/fix/ci_macos_568_pred.log`). The band now starts at 1e-4 (choice of Sami Soudani, 2026-12-11). That end cannot be reached on Windows: started at its exact values, the first pass here moves to 5.790259e11 and predicts 3.8 %, an ordinary stall, which reaches minimum B with either level (`grey1e4_macos_replay_*.log`). Cost, measured on the shipped 11B and 27Al recipes and on 9 eta 0.1 starts with the data multiplied by 1 + 1e-9 N(0,1) (`grey1e4_cost.py`, `grey1e4_cost_1e3_*.log` / `_1e4_*.log`): every end the same to 7 digits; the fits took 17 781 evaluations against 15 129 (+17.5 %), and a refit from a converged end 400 to 1 100 instead of 50 to 100 when its end predicts between 1e-4 and 1e-3 (5 of the 9); the 27Al example (76) is unchanged. The stuck start (seed 6, 6.5047e11, prediction 1.24e-4) is kicked now and stays: the kicks end no lower. Test: `tests/test_fit_stall.py::test_a_grey_prediction_gets_one_kick[0.0005-True]` (fails with 1e-3).
49. **Natural abundances from IUPAC 2001 (0.17, audit20 03#10).** The NMR table showed mrsimulator's abundances, and its receptivity column with them; 19 differ from IUPAC 2001 (Harris et al., Pure Appl. Chem. 73, 1795 (2001), Tables 1-3, read from both printings and compared in `paper/measurements/audit20/fix/m4/parse_abund.py/.log`): 2H 0.015 % for 0.0115 % (receptivity +30 %), 13C 1.11 % for 1.07 % (+3.9 %), 187Os 1.6 % for 1.96 %, and 16 more by less than 1 %. `nuclei.ABUNDANCE_IUPAC_2001` holds those 19; the other 93 agree, and an isotope IUPAC does not list keeps mrsimulator's value. Test: `tests/test_convert_nuclei.py::test_receptivity_is_the_iupac_2001_value` (D^p as printed by IUPAC for 2H, 13C, 14N, 11B, 17O, 27Al and 33S; 2H, 13C and 33S fail on the old values). The gyromagnetic ratios differ as well (207Pb +1.7 %, 197Au -1.6 %, 165Ho -1.0 %, 155/157Gd +0.7 %, 55Mn -0.45 %; `parse_gamma.log`); LARMOR's own gamma feeds only the NMR table and the field helpers of audit20 03#6, which should move to Xi, so it is left for that change. The engine converts a Larmor frequency to B0 with mrsimulator's gamma and must keep doing so.

Genuinely open work is in `docs/roadmap.md`. A "suite green" claim now has two
halves: the hosted runs (clean machines, three platforms, no instrument data)
and the development machine (one environment, the real-data tests present).
(The 6.7k-line `app.py` monolith was split in G5; see §11.)

---

## 9 · The QCPMG / wide-line subsystem

The most actively developed area, and where most of the recent bug fixes came
from. Three core modules — `qcpmg.py` (992 lines), `qcpmg_fields.py` (253) —
and three dialogs: `qcpmg_dialog.py` (six stages, 1,408 lines),
`qcpmg_fields_dialog.py`, `qcpmg_batch_dialog.py`.

**The chain**: `echo_period_from_meta` → (`find_period_by_correlation` if the
period was guessed) → `centre_offset` → `split_echoes` → `echo_top_point` →
`echo_decay` → `fit_t2` → `sum_echoes` → `whole_echo_ft` → `autophase_best` →
`phase_spectrum` → `cg_window` → `centre_of_gravity` / `fwhm_hz`.

**What the dialog decides for you on load**, and how to override each:

| Decision | Rule | Override |
|---|---|---|
| Period | `CNST7 → CNST8 → CNST11 → CNST15 → CNST14 → MASR`, each range-checked to 8…n/2. If the source was MASR or none, the period is **measured** from echo-repeat correlation and replaces the guess when the data disagrees | type it, or **Find period** |
| Split offset | `centre_offset` returns the points to skip so each block holds one *centred* echo; 0 when the top is already within 25 % of centre | the offset field, or **Centre echo** |
| Echo top | `argmax\|mean(echoes)\|` — the **coherent** average, not the mean of magnitudes | drag the marker, or **Auto** |
| Phase | `autophase_best` fits p0/p1, then p0/p1/p2, keeping the quadratic only if it cuts the negative area by >25 % | type p0/p1/p2, or tick **magnitude (mc)** |
| δ_CG window | re-seeded from `cg_window` on every recompute **until you drag it**, after which the latch holds for that dataset | drag the region; **Auto window** re-seeds without clearing the latch |

**A trap in that table**: changing the period resets the split offset to 0,
clears exclusions and resets the echo counts. Because **Find period** goes
through `period.setValue()`, pressing it also wipes the offset — press
**Centre echo** afterwards.

**Measured vs fitted.** Measured (no model): period, echo top, split offset,
δ_CG and its σ (spread over nine jittered window-edge combinations), FWHM,
noise floor. Fitted: T₂ (`C + B·exp(−t/T₂)`), the phase, and the
infinite-field line. `fit_t2.ok` means **usable**, not "curve_fit returned" —
it is False for too few points, no dynamic range, a pinned bound, r² ≤ 0.5, or
err ≥ 0.5·T₂.

**What is defensible to publish**, per the help file: for a broad,
distribution-dominated pattern at a *single field*, a lineshape fit cannot
separate δiso from the second-order quadrupolar shift, so quote **δ_CG and the
central-band width** as primary and treat a fit as supporting information. For
the multi-field route, C_Q depends on the **assumed η** — quote P_Q when η is
unknown.

**Two cross-checks that make results trustworthy**: the sum-echo envelope must
trace the spikelet tops (stage 5 overlays both), and the magnitude and
p2-phased δ_CG must agree (−310 vs −314 ppm on the real ⁸¹Br WCPMG dataset).

**Documentation gaps** in `larmor/help/qcpmg.md` (accurate on all substantive
numerics, but incomplete): it does not mention the stage-2 "realign echo tops"
checkbox, stage 6's "→ infinite-field δiso" button (the primary route into the
extrapolation), the "Export figure package" button, the automatic autophase on
load, or that changing the period resets the offset. Its "all echoes overlaid"
plots actually draw the first 60.

---

## 10 · Working conventions

- **Version lives in two places** — `larmor/__init__.py` and `pyproject.toml`.
  Bump both.
- **Commits** are `vX.Y.Z: <summary>` with a body that reads as a post-mortem:
  what was wrong, how it was found, what the measured effect was. That history
  is the project's real bug documentation — `git log` is worth reading before
  touching an area.
- **Push** to `origin master` (github.com/sams808/LARMOR).
- **Before believing a change is safe**: run the full suite, and separately
  confirm the real-data tests ran rather than skipped. For anything touching
  the engine, kernel, fit or QCPMG paths, re-check the 12-sample ³⁵Cl
  acceptance test and the two shipped example fits.

---

## 11 · Main-window layout (after G5)

`MainWindow` is assembled from mixins:
`class MainWindow(_MenusMixin, _ChromeMixin, _FilesMixin, _SessionMixin,
_OverlaysMixin, _EditingMixin, _SidebandsMixin, _FittingMixin,
_ProcessingMixin, _CofitMixin, _ToolsMixin, QMainWindow)`. Every method was
moved verbatim from the pre-split `app.py`; nothing user-visible changed, and
`win.<method>` / `MainWindow.<staticmethod>` / `from larmor.desktop.app import
…` all resolve as before.

| Module (lines) | Owns |
|---|---|
| `desktop/app.py` (387) | the facade: `MainWindow.__init__` (window state and build order), `keyPressEvent`, `closeEvent`, `ClickableLabel`, `asset_path`, `main()`; re-exports through `__all__` |
| `desktop/workers.py` (226) | `FitWorker`, `Fit2DWorker`, `SimWorker`, `KernelWarmWorker`, `_emit_progress`, `humanize_error`, `_fit_tol` |
| `desktop/mw_menus.py` (920) | menu bar, toolbar, sidebar, `_add()`, recent / apply-recipe rebuilders, theme / text-size / axis-unit / Czjzek-display submenus and setters, `_update_enabled`, Help slots, `TUTORIALS` |
| `desktop/mw_chrome.py` (392) | dock builders, `_fit_to_screen`, progress bar with Stop / Cancel, experiment and MAS status labels, zoom / autoscale / toggles, copy and save plot |
| `desktop/mw_files.py` (772) | open dialogs, `load_source`, explorer and 2D navigation, File > Watch, `_warm_kernel`, save recipe / fit / spectrum / figure; module functions `_load_any`, `_nmrdata_to_data2d` |
| `desktop/mw_session.py` (597) | workspaces, `.larproj.json` save / open, figure and batch session rows, the crash-recovery session file |
| `desktop/mw_overlays.py` (207) | Datasets-dock overlays, 1D-on-2D projections, `PROJ_COLOR` |
| `desktop/mw_editing.py` (704) | undo / redo, add-line mode, `_NUCLEUS_START` seeding, every `add_*`, site structure edits, paddles, static-CT and Herzfeld-Berger seeds |
| `desktop/mw_sidebands.py` (423) | manual `add_sidebands` and the F3 auto-detect offer (`_ssb_*`, `detect_sidebands`, the banner) |
| `desktop/mw_fitting.py` (552) | simulation debounce, 1D / 2D fit runs and completions, `_health_*`, quantify, CSV / LaTeX / Methods, publication bundle, auto fit |
| `desktop/mw_processing.py` (737) | `apply_processing`, FID / channel display refresh, drag-to-phase, calibrate / measure / reset, baseline tools, zones, experiment parameters, WURST, subtract |
| `desktop/mw_cofit.py` (471) | the co-fit page and its state machine |
| `desktop/mw_tools.py` (624) | dialog launchers of the Tools / Analysis menus and the small recipe edits they hand back (`_magres_add_sites` applies a DFT import: sites, note, `provenance['dft_import']`); the two-tab magres dialog itself is `desktop/magres_dialog.py` |

**Where a new `MainWindow` method goes.** In the mixin that owns the state it
reads or writes (the module docstrings list the owned attributes); a slot that
only opens a dialog goes in `mw_tools.py`; a new QThread goes in
`workers.py`. `app.py` receives nothing but construction — a "quick fix"
landed there fails `test_facade_holds_only_construction_and_qt_overrides`.

**Mixin rules** (PySide6 multiple inheritance), enforced by
`tests/test_app_split.py`: a mixin defines no `__init__`, no `Signal` and no
Qt event override (`keyPressEvent` / `closeEvent` stay in `app.py`); mixin
method names are pairwise disjoint (a duplicate would be shadowed silently by
MRO order); a mixin never imports `larmor.desktop.app` (app imports the mixins
at module level); module-level names live where they are used and `app.py`
re-exports them through `__all__` (`_load_any` in `mw_files.py`, `TUTORIALS`
in `mw_menus.py`, the workers). The same test file freezes the member
surface, checks that every `self.X(` call resolves, and pins the menu tree,
the shortcut set and the toolbar action count of an offscreen window. When a
label or shortcut changes on purpose, paste the fresh `GOLDEN_MENU` /
`SHORTCUTS` that the failure message prints.

**Noticed during the split, deliberately not changed** (every G5 commit is a
provable move): `apply_manual_baseline` takes no `snapshot()` while
`apply_twopoint_bg` does, so a manual baseline is not undoable; `save_recipe`
emits two status-bar messages back to back; the new-site `params` literal
(`{p.name: {"value": p.default, "stderr": None, "vary": p.vary, …} for p in
model_registry.get(name).params}`) is written out six times in
`mw_editing.py` although `mw_sidebands.py` already has it as
`_fresh_params(model_name)`.
