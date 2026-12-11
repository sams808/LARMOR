"""LARMOR command line.

    larmor info PATH                     identify + summarize a data source
    larmor import PATH -o recipe.json    convert a dmfit .fxmla to a recipe
    larmor fit recipe.json [-o out.json] [--plot out.png]
    larmor batchfit SPECTRA... --model m.recipe.json [-o out] [--curves]
    larmor seqfit SPECTRA... --model m.recipe.json [-o out] [--curves]
    larmor shiftcal --ref NAME a.magres DELTA [ERR] ... -o f19.shiftcal.json
    larmor magres FILE.magres --isotope 19F --calibration f19.shiftcal.json
    larmor compare SPECTRA... [--all] [--csv out.csv]
    larmor inventory MONTH [--csv out.csv] [--nucleus 31P] [--picks]
    larmor acqtable PATHS... [-o acquisition.csv] [--tex] [--paragraph] [--full]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _say(text: str, file=None) -> None:
    """print() that survives a console codec without the report's glyphs
    (a Windows cp1252 terminal cannot encode the warning sign or the
    en dash): unencodable characters degrade to '?' instead of a crash."""
    f = file if file is not None else sys.stdout
    try:
        print(text, file=f)
    except UnicodeEncodeError:
        enc = getattr(f, "encoding", None) or "utf-8"
        print(text.encode(enc, "replace").decode(enc, "replace"), file=f)


def cmd_info(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.suffix.lower() in (".fxmla", ".fxml"):
        from larmor.io import fxmla

        dm = fxmla.read(path)
        print(f"dmfit fit file (version {dm.version}, mode {dm.fit_mode!r})")
        if dm.comment:
            print(f"comment: {dm.comment}")
        for dim in dm.dimensions:
            print(f"dimension {dim.label}: {dim.nucleus} at {dim.frequency_MHz:.3f} MHz, "
                  f"{len(dim.lines)} lines")
            for i, line in enumerate(dim.lines):
                pos = line.params.get("pos")
                extras = []
                if "sCZ_CQ" in line.params:
                    extras.append(f"sCZ_CQ={line.params['sCZ_CQ'].value:.0f} kHz")
                if "wid" in line.params:
                    extras.append(f"wid={line.params['wid'].value:.2f} ppm")
                print(f"  [{i}] {line.model_name:<10} "
                      f"pos={pos.value if pos else float('nan'):.2f} ppm  "
                      + "  ".join(extras))
        if dm.spectrum is not None:
            h = dm.spectrum.header
            kind = "2D" if dm.is_2d else "1D"
            print(f"embedded spectrum: {kind}, NP={int(h.get('NP', 0))}"
                  + (f" x NI={int(h['NI'])}" if "NI" in h else ""))
        return 0

    from larmor.io import bruker

    if bruker.is_expno(path):
        exp = bruker.read_expno(path)
        print(exp.summary)
        # the acquisition record (acqus / procs / title / uxnmr.info / booking)
        from larmor import acquisition

        for line in acquisition.summary_lines(acquisition.read_block(path)):
            _say(line)
        return 0

    print(f"unrecognized data source: {path}", file=sys.stderr)
    return 1


def cmd_acqtable(args: argparse.Namespace) -> int:
    """Table S1 + the Experimental paragraph of a set of spectra (EXPNO /
    pdata / 1r paths, .recipe.json files, or a sample / month folder), from
    acqus / procs / title -- no fit needed (see larmor.acquisition)."""
    from larmor import acquisition
    from larmor.recipe import Recipe

    blocks, spin = [], {}
    for raw in args.paths:
        p = Path(raw)
        found = []
        if p.suffix.lower() == ".json" and p.is_file():
            try:
                rec = Recipe.load(p).to_dict()
            except Exception as exc:                     # noqa: BLE001
                _say(f"skipped {raw}: {exc}", file=sys.stderr)
                continue
            b = acquisition.block_for_recipe(rec)
            if b:
                spin[b.get("expno_path")] = (rec.get("spin_rate_Hz"), rec.get("mas_uncertain"))
                found.append(b)
        elif p.is_dir() and not (p / "acqus").exists() and p.parent.name != "pdata":
            found = [b for b in (acquisition.read_block(e)
                                 for e in acquisition.folder_expnos(p)) if b]
        else:
            b = acquisition.read_block(p)
            if b:
                found.append(b)
        if not found:
            _say(f"skipped {raw}: no readable acqus", file=sys.stderr)
        blocks.extend(found)
    if not blocks:
        _say("no acquisition record found", file=sys.stderr)
        return 1
    t = acquisition.table(blocks, spin_rates=spin or None)
    out = Path(args.output or "acquisition.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(acquisition.table_csv(t), encoding="utf-8")
    written = [out.name]
    if getattr(args, "tex", False):
        tex = out.with_suffix(".tex")
        tex.write_text(acquisition.table_latex(t, caption="Acquisition parameters.",
                                               compact=not getattr(args, "full", False)),
                       encoding="utf-8")
        written.append(tex.name)
    if getattr(args, "paragraph", False):
        _say(acquisition.paragraph(blocks, spin_rates=spin or None))
        _say("")
    var = t.varying_headers()
    _say("varying: " + (", ".join(var) if var else "none"))
    _say(f"wrote {' + '.join(written)} ({len(t.rows)} spectra) to {out.parent}")
    return 0


def cmd_srcheck(args: argparse.Namespace) -> int:
    """Referencing audit of one session folder (see larmor.referencing)."""
    from larmor import referencing as R

    root = R.session_root(args.path)
    acqs = R.scan_session(root)
    if not acqs:
        print(f"no EXPNO found under {root} -- give the month folder that holds "
              "the sample folders", file=sys.stderr)
        return 1
    rows = R.audit(acqs, tol_ppm=args.tol, ada_ppm=args.ada)
    refs = R.find_references(acqs)
    print(f"session {root}: {len(acqs)} acquisitions, {len(refs)} referenced 1H "
          "spectrum(s)")
    for r in refs:
        chk = R.check_reference(r, args.ada)
        print(f"  1H reference {r.label}  SF {r.sf_MHz:.6f} MHz  SR {r.sr_hz:.2f} Hz"
              f"  -- {chk.status}")
    for r in rows:
        if r.acq.is_1h:
            continue
        if not args.all and not r.flagged and r.verdict not in ("no reference",):
            continue
        d = f"{r.delta_ppm:+.3f} ppm" if r.delta_ppm is not None else "-"
        exp = f"{r.expected_sr_hz:.2f}" if r.expected_sr_hz is not None else "-"
        stored = f"{r.acq.sr_hz:.2f}" if r.acq.sr_hz is not None else "-"
        print(f"  {r.acq.label:<28} {r.acq.nucleus:<6} SR {stored:>10} expected {exp:>10}"
              f"  {d:>12}  {r.verdict}" + (f"  ({r.note})" if r.note else ""))
    counts = R.summary(rows)
    print("summary: " + ", ".join(f"{k} {n}" for k, n in sorted(counts.items())))
    if args.csv:
        R.to_csv(rows, args.csv)
        txt = Path(args.csv).with_suffix("").as_posix() + "_topspin.txt"
        Path(txt).write_text(R.topspin_list(rows, only_flagged=not args.all,
                                            session=str(root)), encoding="utf-8")
        log = R.append_log(rows, root, ada_ppm=args.ada, tol_ppm=args.tol, action="export")
        print(f"wrote {args.csv} and {txt}; old/new values appended to {log}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Comparability of a series: acqus / procs / auditp of every spectrum
    against the series majority (see larmor.comparability). Exit 0; 1 when
    fewer than two Bruker spectra are readable; 2 when the series mixes
    nuclei or fields (a shared model is meaningless)."""
    from larmor import comparability as C

    paths = [str(p) for p in args.paths]
    params = [C.read_params(p) for p in paths]
    labels = [p.sample if p is not None else Path(q).name
              for p, q in zip(params, paths)]
    if len(set(labels)) < len(labels):        # two EXPNOs of one sample
        labels = [f"{lab}/{Path(p.expno).name}" if p is not None else lab
                  for lab, p in zip(labels, params)]
    cmp = C.compare(params, labels)
    if cmp.level == "none":
        print(f"need two or more Bruker spectra (EXPNO / pdata / 1r): "
              f"{cmp.n_bruker} of {len(paths)} readable", file=sys.stderr)
        return 1
    _say(cmp.summary())
    _say(cmp.to_text(only_differences=not args.all))
    if args.csv:
        cmp.to_csv(args.csv)
        _say(f"wrote {args.csv}")
    return 2 if cmp.level == "bad" else 0


def cmd_inventory(args: argparse.Namespace) -> int:
    """Session inventory of one month folder (see larmor.inventory): the
    sample x nucleus grid of production picks, the demoted / flagged rows,
    a CSV; ``--picks`` prints the picks' paths only, one per line, so
    ``larmor batchfit $(larmor inventory MONTH --picks --nucleus 31P)`` composes."""
    from larmor import inventory as I

    inv = I.build(args.path, ns_frac=args.ns_frac, sr_audit=not args.no_sr)
    if not inv.rows:
        print(f"no EXPNO found under {inv.root} -- give the month folder that holds "
              "the sample folders", file=sys.stderr)
        return 1
    if args.picks:
        for r in inv.picks(args.nucleus):
            print(r.openable or r.path)
        return 0
    print(f"session {inv.root}: {len(inv.rows)} EXPNOs in {inv.n_folders()} sample "
          f"folder(s), {len(inv.samples())} sample(s), nuclei "
          f"{' '.join(inv.nuclei())}, {len(inv.picks())} production pick(s), "
          f"{inv.n_flags()} flagged EXPNO(s)")
    print(I.grid_text(inv))
    print(I.text_report(inv, all_rows=args.all))
    counts = inv.counts()
    print("summary: " + ", ".join(f"{k} {n}" for k, n in sorted(counts.items())))
    if args.csv:
        I.to_csv(inv, args.csv)
        txt = Path(args.csv).with_suffix("").as_posix() + "_picks.txt"
        Path(txt).write_text(I.picks_text(inv, args.nucleus), encoding="utf-8")
        print(f"wrote {args.csv} and {txt}")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    from larmor.io import fxmla

    dm = fxmla.read(args.path)
    recipe, warnings = fxmla.to_recipe(dm)
    for w in warnings:
        print(f"note: {w}")
    out = Path(args.output or Path(args.path).with_suffix(".recipe.json").name)
    recipe.save(out)
    print(f"recipe written: {out}  ({len(recipe.sites)} sites, "
          f"{recipe.nucleus} at {recipe.larmor_frequency_MHz:.3f} MHz)")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    from larmor.recipe import Recipe
    from larmor import fit as fitmod

    recipe = Recipe.load(args.recipe)

    # experimental data comes from the recipe's source reference
    if recipe.source_kind == "fxmla":
        from larmor.io import fxmla

        dm = fxmla.read(recipe.source_path)
        if dm.spectrum is None:
            print("source fxmla holds no experimental data", file=sys.stderr)
            return 1
        exp_ppm, exp_amp = dm.spectrum.ppm, dm.spectrum.amplitude
    elif recipe.source_kind == "bruker":
        from larmor.io import bruker

        exp = bruker.read_expno(recipe.source_path)
        if exp.processed is None:
            print("EXPNO has no processed pdata to fit", file=sys.stderr)
            return 1
        exp_ppm, exp_amp = exp.processed_ppm, exp.processed.astype(float)
    else:
        print(f"unknown source kind {recipe.source_kind!r}", file=sys.stderr)
        return 1

    # the recipe's own processing (a baseline correction, a re-apodization)
    # is part of what the fit was made against: replay it, exactly as the
    # desktop and the figure renderer do, or this command would silently fit
    # a different spectrum than the one the recipe describes
    if recipe.processing:
        from larmor.loader import apply_processing

        try:
            exp_ppm, exp_amp, notes = apply_processing(
                recipe, exp_ppm, exp_amp, recipe.source_path)
        except Exception as exc:
            print(f"cannot replay the recipe's processing: {exc}", file=sys.stderr)
            return 1
        for note in notes:
            print(note)

    window = tuple(args.window) if args.window else None
    # noise-correlation options: written into the recipe, so the saved fit
    # says how it was made (and a later `fit` without the flags repeats it)
    every = getattr(args, "fit_every", None)
    if every is not None:
        if str(every).strip().lower() == "auto":
            from larmor import noisecorr

            pn, why = noisecorr.predict_for_recipe(recipe, exp_ppm)
            if pn is None:
                print(f"--fit-every auto: no prediction ({why}); fitting every point")
                recipe.fit_every = 1
            else:
                recipe.fit_every = pn.suggested_step
                print(f"--fit-every auto: every {pn.suggested_step}th point "
                      f"(SI {pn.si} / {pn.n_complex} complex points = "
                      f"{pn.zero_fill:.2f}; predicted error inflation "
                      f"×{pn.inflation(pn.suggested_step) or float('nan'):.2f}, "
                      f"precision cost "
                      f"×{pn.precision_cost(pn.suggested_step) or float('nan'):.3f})")
        else:
            try:
                recipe.fit_every = max(1, int(every))
            except ValueError:
                print(f"--fit-every: {every!r} is neither a whole number nor 'auto'",
                      file=sys.stderr)
                return 1
    corr = getattr(args, "stderr_correction", None)
    if corr is not None:
        recipe.stderr_correction = "" if corr == "none" else corr
    print("building kernel (one-time, cached per session)...")
    result = fitmod.fit(recipe, exp_ppm, exp_amp, window_ppm=window)

    print(result.report)
    print(f"\nnormalized RMSD: {result.rmsd:.4f}")
    # noise correlation, next to the RMSD: the residual's lag-1
    # autocorrelation, the processing prediction, any error factor applied
    for line in result.noise_lines():
        print(line)
    # why some parameters read "(fixed)" in the report above although the
    # recipe leaves them free: the same facts the recipe's notes record
    if result.at_bounds:
        print("finished at a bound (held for the errors): "
              + ", ".join(result.at_bounds))
    if result.inert_params:
        print("no effect on the model (held for the errors, no error of their own): "
              + ", ".join(result.inert_params))
    if result.not_converged:
        print("WARNING: " + fitmod.NOT_CONVERGED_NOTE_PREFIX + ": " + result.not_converged)

    out = Path(args.output or args.recipe)
    recipe.save(out)
    print(f"updated recipe written: {out}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        hi, lo = recipe.fit_window_ppm
        sel = (exp_ppm >= lo) & (exp_ppm <= hi)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(exp_ppm[sel], exp_amp[sel], "k", lw=0.9, label="experiment")
        ax.plot(result.x_ppm, result.y_fit, "r", lw=1.2, alpha=0.9,
                label=f"LARMOR fit (RMSD {result.rmsd:.3f})")
        for site, ys in zip(recipe.sites, result.per_site):
            ax.plot(result.x_ppm, ys, lw=0.8, alpha=0.6, ls="--", label=site.label)
        ax.set_xlim(hi, lo)
        ax.set_xlabel(f"{recipe.nucleus} shift / ppm")
        ax.legend(fontsize=8)
        ax.set_title(recipe.sample or Path(recipe.source_path).name)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=130)
        print(f"overlay written: {args.plot}")
    return 0


def cmd_app(args: argparse.Namespace) -> int:
    from larmor.app import serve

    serve(host=args.host, port=args.port, open_browser=args.open)
    return 0


def cmd_desktop(args: argparse.Namespace) -> int:
    try:
        from larmor.desktop.app import main as desktop_main
    except ImportError as exc:
        missing = getattr(exc, "name", "") or str(exc)
        print(
            f"\nLARMOR's desktop application needs an extra package that isn't "
            f"installed ({missing}).\n\n"
            "Install the desktop dependencies with:\n\n"
            "    pip install -e \".[desktop]\"\n\n"
            "or recreate the conda environment:\n\n"
            "    conda env update -f environment.yml\n\n"
            "See INSTALL.md for full instructions.\n",
            file=sys.stderr)
        return 1
    return desktop_main()


def cmd_satrec(args: argparse.Namespace) -> int:
    from larmor import series

    window = tuple(args.window) if args.window else None
    result = series.analyze(args.expno, kind=args.kind, window_ppm=window,
                            lb_hz=args.lb, stretched=args.stretched,
                            mode="magnitude" if args.magnitude else "phase")
    print(result.summary)
    for note in result.notes:
        print("note:", note)
    print("delay/count\tintegral_norm")
    for d, i in zip(result.x, result.y):
        print(f"{d:g}\t{i:.5f}")
    return 0


def cmd_redor(args: argparse.Namespace) -> int:
    from larmor import redor

    pair = tuple(args.pair) if args.pair else None
    res = redor.analyze_expno(args.expno, pair=pair, regime=args.regime,
                              peak=args.peak)
    print(res.summary)
    print(f"M2 = {res.m2:.4g} rad^2 s^-2")
    for n in res.notes:
        print("note:", n)
    return 0


def cmd_magres(args: argparse.Namespace) -> int:
    from larmor import dft, shiftcal
    from larmor.recipe import Param, Recipe, SiteModel

    mf = dft.read_magres_file(args.file)
    warnings = dft.assign_isotopes(mf.sites)
    for w in warnings:
        print("note:", w)
    print(f"[calculation] {mf.calc.describe()}")
    chosen = (dft.sites_for_isotope(mf.sites, args.isotope)
              if args.isotope else mf.sites)
    spin = dft.spin_of(args.isotope) if args.isotope else None
    model = args.model
    if model == "auto":
        model = dft.default_model(spin)
    if args.isotope and model not in dft.seedable_models(spin):
        if model in dft._NOT_SEEDABLE:
            print(f"{model} cannot be seeded from a computed tensor")
        else:
            print(f"{model} needs a quadrupolar nucleus; {args.isotope} is "
                  f"spin-1/2 (choose one of: "
                  f"{', '.join(dft.seedable_models(spin))})")
        return 2
    cal = None
    override: list[str] = []
    if args.calibration:
        cal = shiftcal.ShiftCalibration.load(args.calibration)
        diff = shiftcal.compatible(cal.calc, mf.calc,
                                   dft.element_of(args.isotope or ""))
        if diff:
            if not args.calc_override:
                print("the calibration line was computed with different "
                      "[calculation] settings than this file: "
                      + ", ".join(diff) + " -- pass --calc-override to apply "
                      "it anyway (recorded in provenance)")
                return 2
            override = diff
            print("note: [calculation] mismatch overridden: " + ", ".join(diff))
    elif args.reference is not None:
        cal = shiftcal.from_sigma_ref(args.reference, args.isotope or "")
    groups = chosen if args.no_group else dft.group_equivalent(chosen)
    print(f"{len(groups)} site(s)" +
          (f" for {args.isotope}" if args.isotope else "") +
          (f" ({len(chosen)} atoms)" if len(groups) != len(chosen) else ""))
    for s in groups:
        q = s.quadrupolar()
        sh = s.shielding()
        bits = [s.label, s.isotope or "?"]
        if s.multiplicity > 1:
            bits.append(f"x{s.multiplicity}")
        if q:
            bits.append(f"Cq={q['Cq_MHz']:.3f} MHz eta={q['eta']:.2f}")
        if sh:
            bits.append(f"sigma_iso={sh['iso_ppm']:.1f} ppm")
            if cal is not None:
                e = cal.delta_err(sh["iso_ppm"])
                bits.append(f"delta_pred={cal.delta(sh['iso_ppm']):.1f}"
                            + (f"+-{e:.1f}" if e is not None else "") + " ppm")
        print("  " + "  ".join(bits))
    if args.output and args.isotope:
        recipe = Recipe(nucleus=args.isotope,
                        larmor_frequency_MHz=args.larmor or 100.0)
        dicts, notes = dft.sites_to_recipe_dicts(
            groups, model, calibration=cal,
            lock_amplitude=args.lock_multiplicity,
            share_width=args.lock_multiplicity)
        for sd in dicts:
            recipe.sites.append(SiteModel(
                model=sd["model"], label=sd["label"],
                params={k: Param(**v) for k, v in sd["params"].items()}))
        recipe.notes.extend(notes)
        recipe.provenance["dft_import"] = dft.import_provenance(
            mf, args.isotope, model, groups, cal, calc_override=override,
            lock_amplitude=args.lock_multiplicity,
            share_width=args.lock_multiplicity)
        recipe.save(args.output)
        print(f"recipe written: {args.output} ({len(recipe.sites)} sites, "
              f"{model})")
    return 0


def cmd_shiftcal(args: argparse.Namespace) -> int:
    """Fit delta = a*sigma + b over reference magres files + measured shifts."""
    from larmor import dft, shiftcal

    refs = args.ref or []
    if len(refs) < 2:
        print("give at least two --ref NAME PATH DELTA [ERR]")
        return 2
    files = []
    for r in refs:
        if len(r) not in (3, 4):
            print(f"--ref takes NAME PATH DELTA [ERR], got {r!r}")
            return 2
        try:
            delta = float(r[2])
            err = float(r[3]) if len(r) == 4 else None
        except ValueError:
            print(f"--ref {r[0]}: DELTA and ERR must be numbers")
            return 2
        mf = dft.read_magres_file(r[1])
        dft.assign_isotopes(mf.sites)
        files.append((r[0], mf, delta, err))
    isotope = args.isotope
    if not isotope:
        common = None
        for _n, mf, _d, _e in files:
            isos = {s.isotope for s in mf.sites if s.isotope}
            common = isos if common is None else common & isos
        if not common or len(common) != 1:
            print("give --isotope: the files share "
                  + (", ".join(sorted(common)) if common else "no isotope"))
            return 2
        isotope = common.pop()
    points = []
    for name, mf, delta, err in files:
        try:
            points.append(shiftcal.point_from_magres(mf, isotope, name, delta,
                                                     err, source="cli"))
        except ValueError as exc:
            print(f"{name}: {exc}")
            return 2
    try:
        cal = shiftcal.fit_calibration(points, isotope,
                                       allow_mismatch=args.calc_override)
    except ValueError as exc:
        print(str(exc))
        return 2
    print(cal.describe())
    for p, r in zip(cal.points, cal.residuals):
        e = "" if p.delta_err is None else f" +- {p.delta_err:.2f}"
        print(f"  {p.name}: sigma_iso={p.sigma_iso:.4f}  delta_exp="
              f"{p.delta_exp:.2f}{e}  residual={r:+.3f} ppm  ({p.n_atoms} atoms)")
    for f in cal.flags:
        print("flag:", f)
    if args.output:
        cal.save(args.output)
        print(f"calibration written: {args.output}")
    return 0


def cmd_multifit(args: argparse.Namespace) -> int:
    from larmor.io import fxmla  # noqa: F401  (recipe sources may be fxmla)
    from larmor.multifit import DEFAULT_SHARE, fit_multi
    from larmor.recipe import Recipe

    entries = []
    for rp in args.recipes:
        recipe = Recipe.load(rp)
        if recipe.source_kind == "fxmla":
            dm = fxmla.read(recipe.source_path)
            ppm, amp = dm.spectrum.ppm, dm.spectrum.amplitude
        else:
            from larmor.io import bruker

            exp = bruker.read_expno(recipe.source_path)
            ppm, amp = exp.processed_ppm, exp.processed.astype(float)
        if recipe.processing:       # each dataset as its own recipe describes it
            from larmor.loader import apply_processing

            try:
                ppm, amp, _notes = apply_processing(recipe, ppm, amp, recipe.source_path)
            except Exception as exc:
                print(f"{rp}: cannot replay the recipe's processing: {exc}",
                      file=sys.stderr)
                return 1
        order = ppm.argsort()
        entries.append((recipe, ppm[order], amp[order]))

    share = tuple(args.share.split(",")) if args.share else DEFAULT_SHARE
    weighting = getattr(args, "weighting", "max") or "max"
    print(f"fitting {len(entries)} datasets, sharing: {', '.join(share)}; "
          f"weighting: {weighting}")
    result = fit_multi(entries, share=share, weighting=weighting)
    print("residual points per dataset: " + " / ".join(f"{n:.0f}" for n in result.points))
    print(result.report)
    for k, (recipe, rp) in enumerate(zip(result.recipes, args.recipes)):
        print(f"dataset {k}: RMSD {result.rmsd[k]:.4f}  "
              f"({recipe.nucleus} @ {recipe.larmor_frequency_MHz:.1f} MHz)")
        recipe.save(rp)
        print(f"  updated recipe written: {rp}")
    return 0


def _series_entries(spectra, model_path, window_arg):
    """Load spectra + a shared model into ``(recipe, ppm, amp, window)`` entries
    for the batch / sequential engines. Model = --model recipe, else the first
    spectrum that carries sites."""
    import copy
    import numpy as np
    from larmor.io import scan
    from larmor.loader import load_any
    from larmor.recipe import Recipe

    loaded = []
    model_sites = None
    win = None
    if model_path:
        md = Recipe.load(model_path).to_dict()
        model_sites = md.get("sites")
        win = md.get("fit_window_ppm")
    for p in spectra:
        ppm, amp, rec, meta, warns = load_any(p)
        loaded.append((np.asarray(ppm, float), np.asarray(amp, float), rec, p))
        if model_sites is None and rec.get("sites"):
            model_sites = rec["sites"]
    # one line when the series was not acquired / processed alike (CSV and
    # fxmla series have no acqus/procs to compare: nothing printed)
    from larmor import comparability

    cmp = comparability.compare(
        [comparability.read_params(p) for p in spectra],
        [rec.get("sample") or Path(p).stem for _ppm, _amp, rec, p in loaded])
    if cmp.any_flagged:
        _say("warning: " + cmp.summary(), file=sys.stderr)
    if not model_sites:
        return None, "no model — pass --model recipe.json (or a spectrum with a fit)"
    if window_arg:
        win = tuple(window_arg)
    # the same sample names (and the same collision rule) as the desktop
    # dialogs, so CSV scopes and recipe slugs match between the two routes
    labels = scan.disambiguate([scan.sample_label(p, rec) for _, _, rec, p in loaded],
                               [str(p) for _, _, _, p in loaded])
    from larmor import provenance

    entries = []
    for (ppm, amp, rec, p), label in zip(loaded, labels):
        r = Recipe.from_dict({
            "nucleus": rec.get("nucleus", ""),
            "larmor_frequency_MHz": rec.get("larmor_frequency_MHz", 0.0),
            "spin_rate_Hz": rec.get("spin_rate_Hz", 0.0),
            "sample": label,
            # load_any fills both for Bruker / csv / fxmla sources; the saved
            # recipes and the publication bundle then reopen with their data
            "source_path": rec.get("source_path") or str(p),
            "source_kind": rec.get("source_kind", ""),
            # the source hash and acquisition block ride along (N4)
            **provenance.carry_source(rec),
            "fit_window_ppm": win,
            "sites": copy.deepcopy(model_sites)})
        entries.append((r, ppm, amp, win))
    return entries, None


def _write_recipes_and_table(recipes, outdir, table_rows, tag) -> list[str]:
    """Write ``<slug>_<tag>.recipe.json`` per recipe and ``<tag>_table.csv``
    (batchfit.SHARED_HEADER: the same columns the batch dialog's Save
    table… writes, so the Plotting studio's CSV loader finds model and
    source_path, plus the vary / min / max / expr / at_bound status
    columns). Returns the recipe stems, in order."""
    import csv
    from larmor import batchfit, paramstatus
    outdir = Path(outdir or "."); outdir.mkdir(parents=True, exist_ok=True)
    stems = []
    for rec in recipes:
        slug = "".join(c if c.isalnum() or c in "-_" else "_"
                       for c in (rec.sample or "fit"))[:60] or "fit"
        stems.append(f"{slug}_{tag}")
        rec.save(outdir / f"{slug}_{tag}.recipe.json")
    with open(outdir / f"{tag}_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(batchfit.SHARED_HEADER)
        for r in table_rows:
            w.writerow([r["scope"], r["site"], r["label"], r["param"],
                        f"{r['value']:.6g}",
                        "" if r["stderr"] is None else f"{r['stderr']:.4g}",
                        r.get("model", ""), r.get("source_path", ""),
                        *paramstatus.csv_fields(r)])
    print(f"wrote {len(recipes)} recipe(s) + {tag}_table.csv to {outdir}")
    return stems


def cmd_batchfit(args: argparse.Namespace) -> int:
    from larmor import batchfit

    entries, err = _series_entries(args.spectra, args.model, args.window)
    if err:
        print(err, file=sys.stderr); return 1
    release = tuple(args.release.split(",")) if args.release else ()
    res = batchfit.batch_fit(entries, release=release,
                             release_frac=args.release_frac, tol=args.tol)
    print(res.summary)
    stems = _write_recipes_and_table(res.recipes, args.outdir,
                                     batchfit.shared_table(res), "batch")
    if getattr(args, "curves", False):
        _write_curves_bundle(res, entries, args.outdir, "batch", stems, args.spectra)
    return 0


def _write_curves_bundle(res, entries, outdir, tag, stems, spectra):
    """``--curves``: the publication bundle (per-spectrum curves, manifest.csv,
    README.txt) next to the recipes and table already written, reusing their
    stems so curves and recipes pair by name and no recipe is written twice."""
    from larmor.io import bundle

    out = bundle.write_bundle(res, [(e[1], e[2], e[3]) for e in entries],
                              outdir or ".", kind=tag, names=stems,
                              source_paths=[str(p) for p in spectra],
                              write_recipes=False, write_tables=False)
    print(f"wrote {len(entries)} curve file(s) + manifest.csv + README.txt to "
          f"{Path(outdir or '.')}")
    for w in out.warnings:
        print(f"  warning: {w}", file=sys.stderr)


def cmd_seqfit(args: argparse.Namespace) -> int:
    from larmor import batchfit, seqfit

    entries, err = _series_entries(args.spectra, args.model, args.window)
    if err:
        print(err, file=sys.stderr); return 1

    def prog(p, k, r):
        print(f"  pass {p + 1} · spectrum {k + 1}: RMSD {r:.4f}")

    res = seqfit.run_sequential(
        entries, passes=args.passes, start=args.start, smooth=args.smooth,
        tol=args.tol, progress=prog if args.verbose else None)
    print(res.summary)
    # sequential fits are independent per spectrum → tabulate every parameter
    wrapped = batchfit.BatchFitResult(
        recipes=res.recipes, labels=res.labels, rmsd=res.rmsd,
        per_dataset=res.per_dataset, shared=(),
        released=batchfit.all_but_amplitude(res.recipes))
    stems = _write_recipes_and_table(res.recipes, args.outdir,
                                     batchfit.shared_table(wrapped), "seq")
    if getattr(args, "curves", False):
        _write_curves_bundle(wrapped, entries, args.outdir, "seq", stems, args.spectra)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="larmor", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="identify and summarize a data source")
    p_info.add_argument("path")
    p_info.set_defaults(func=cmd_info)

    p_sc = sub.add_parser("srcheck", help="referencing audit: every SR of a session "
                          "folder against its 1H adamantane reference (indirect Xi)")
    p_sc.add_argument("path", help="month/session folder (or any EXPNO inside it)")
    p_sc.add_argument("--tol", type=float, default=0.05,
                      help="flag |stored - expected| above this (ppm, default 0.05)")
    p_sc.add_argument("--ada", type=float, default=1.82,
                      help="adamantane 1H shift the reference was set to (ppm)")
    p_sc.add_argument("--csv", help="write the audit table (and a *_topspin.txt list) "
                      "here and append old/new values to the log")
    p_sc.add_argument("--all", action="store_true", help="list every EXPNO, not "
                      "only the flagged ones")
    p_sc.set_defaults(func=cmd_srcheck)

    p_cmp = sub.add_parser("compare", help="compare acquisition (acqus) and "
                           "processing (procs) parameters of several spectra; "
                           "flags what differs from the majority")
    p_cmp.add_argument("paths", nargs="+", help="two or more spectra (EXPNO / "
                                                "pdata/N / 1r)")
    p_cmp.add_argument("--all", action="store_true",
                       help="list every parameter, not only the differences")
    p_cmp.add_argument("--csv", help="write the full parameter table here")
    p_cmp.set_defaults(func=cmd_compare)

    p_inv = sub.add_parser("inventory", help="session inventory: every EXPNO of a "
                           "month folder as a sample x nucleus grid with the production "
                           "pick per block, roles (setup/short/failed/arrayed) and "
                           "title-vs-folder flags")
    p_inv.add_argument("path", help="month/session folder (or any EXPNO inside it)")
    p_inv.add_argument("--csv", help="write the inventory table here (and a "
                       "*_picks.txt list of the production picks)")
    p_inv.add_argument("--nucleus", help="restrict --picks / the picks list to one "
                       "nucleus, e.g. 31P")
    p_inv.add_argument("--picks", action="store_true",
                       help="print only the picks' openable paths, one per line")
    p_inv.add_argument("--ns-frac", dest="ns_frac", type=float, default=0.25,
                       help="a spectrum whose NS is below this fraction of the "
                            "block's maximum is a short shot (default 0.25)")
    p_inv.add_argument("--no-sr", dest="no_sr", action="store_true",
                       help="skip the referencing-audit column (faster)")
    p_inv.add_argument("--all", action="store_true",
                       help="list every EXPNO, not only the demoted / flagged ones")
    p_inv.set_defaults(func=cmd_inventory)

    p_acq = sub.add_parser("acqtable", help="Table S1 + Experimental paragraph of a "
                           "set of spectra from acqus / procs / title (no fit needed); "
                           "columns that vary across the series are flagged")
    p_acq.add_argument("paths", nargs="+", help="EXPNO / pdata/N / 1r paths, "
                       ".recipe.json files, or a sample / month folder")
    p_acq.add_argument("-o", "--output", default="acquisition.csv",
                       help="CSV to write (default acquisition.csv)")
    p_acq.add_argument("--tex", action="store_true",
                       help="also write the LaTeX table next to the CSV")
    p_acq.add_argument("--paragraph", action="store_true",
                       help="print the Experimental paragraph (ranges for varying "
                            "parameters)")
    p_acq.add_argument("--full", action="store_true",
                       help="every column in the LaTeX table (default: constant "
                            "parameters go to the caption)")
    p_acq.set_defaults(func=cmd_acqtable)

    p_imp = sub.add_parser("import", help="convert a dmfit .fxmla to a LARMOR recipe")
    p_imp.add_argument("path")
    p_imp.add_argument("-o", "--output", help="output recipe path")
    p_imp.set_defaults(func=cmd_import)

    p_fit = sub.add_parser("fit", help="refine a recipe against its source data")
    p_fit.add_argument("recipe")
    p_fit.add_argument("-o", "--output", help="output recipe path (default: in place)")
    p_fit.add_argument("--window", nargs=2, type=float, metavar=("HI_PPM", "LO_PPM"))
    p_fit.add_argument("--plot", help="write an overlay PNG")
    p_fit.add_argument("--fit-every", dest="fit_every", metavar="K|auto",
                       help="fit every K-th point of the window only; 'auto' "
                            "takes the largest K up to SI / (TDeff/2) that the "
                            "Bruker processing predicts costs under 1 %% "
                            "precision (written into the recipe)")
    p_fit.add_argument("--stderr-correction", dest="stderr_correction",
                       choices=["none", "processing", "residual"],
                       help="multiply the standard errors by the noise-"
                            "correlation inflation predicted from the "
                            "processing or measured on the residual (written "
                            "into the recipe; 'none' = covariance errors)")
    p_fit.set_defaults(func=cmd_fit)

    p_desk = sub.add_parser("desktop", help="launch the desktop application")
    p_desk.set_defaults(func=cmd_desktop)

    p_sr = sub.add_parser("satrec", help="relaxation T1/T2 from an arrayed "
                                         "EXPNO (satrec/invrec/cpmg/t1rho)")
    p_sr.add_argument("expno")
    p_sr.add_argument("--kind", choices=["satrec", "invrec", "cpmg", "t1rho",
                                         "decay"],
                      help="series kind (default: auto-detect from PULPROG)")
    p_sr.add_argument("--window", nargs=2, type=float, metavar=("HI", "LO"))
    p_sr.add_argument("--lb", type=float, default=100.0)
    p_sr.add_argument("--stretched", action="store_true")
    p_sr.add_argument("--magnitude", action="store_true")
    p_sr.set_defaults(func=cmd_satrec)

    p_rd = sub.add_parser("redor", help="dipolar coupling / distance from a "
                                        "REDOR EXPNO (redor.txt)")
    p_rd.add_argument("expno")
    p_rd.add_argument("--pair", nargs=2, metavar=("ISO1", "ISO2"),
                      help="e.g. 13C 15N, to also report a distance")
    p_rd.add_argument("--regime", choices=["auto", "short", "pair"],
                      default="auto")
    p_rd.add_argument("--peak", type=int, default=None,
                      help="TopSpin peak number, when redor.txt holds several")
    p_rd.set_defaults(func=cmd_redor)

    p_mg = sub.add_parser("magres", help="import DFT tensors (CASTEP/QE "
                                         ".magres) as fittable sites")
    p_mg.add_argument("file")
    p_mg.add_argument("--isotope", help="filter to one isotope, e.g. 27Al")
    p_mg.add_argument("--model", default="auto",
                      help="registry model to seed (default auto: gl_norm for "
                           "spin-1/2, quad_ct otherwise; a quadrupolar model "
                           "on a spin-1/2 isotope is refused)")
    p_mg.add_argument("--reference", type=float,
                      help="sigma_ref (ppm) to convert shielding -> shift "
                           "(delta = sigma_ref - sigma, slope -1)")
    p_mg.add_argument("--calibration",
                      help="a .shiftcal.json line delta = a*sigma + b from "
                           "`larmor shiftcal` (preferred over --reference)")
    p_mg.add_argument("--calc-override", action="store_true",
                      help="apply a calibration whose [calculation] settings "
                           "differ from this file's (recorded in provenance)")
    p_mg.add_argument("--no-group", action="store_true",
                      help="one site per atom instead of one per "
                           "crystallographic position")
    p_mg.add_argument("--lock-multiplicity", action="store_true",
                      help="link amplitudes to the site multiplicities and "
                           "share one linewidth")
    p_mg.add_argument("--larmor", type=float, help="Larmor MHz for the recipe")
    p_mg.add_argument("-o", "--output", help="write a .recipe.json")
    p_mg.set_defaults(func=cmd_magres)

    p_sc2 = sub.add_parser("shiftcal", help="fit delta = a*sigma + b from "
                           "reference magres files and measured shifts")
    p_sc2.add_argument("--ref", nargs="+", action="append", metavar="X",
                       help="NAME PATH DELTA [ERR] -- repeat for every "
                            "reference compound (>= 2)")
    p_sc2.add_argument("--isotope", help="e.g. 19F (default: the one isotope "
                                         "common to all files)")
    p_sc2.add_argument("--calc-override", action="store_true",
                       help="fit even when the references' [calculation] "
                            "settings differ (recorded as a flag)")
    p_sc2.add_argument("-o", "--output", help="write a .shiftcal.json")
    p_sc2.set_defaults(func=cmd_shiftcal)

    p_mf = sub.add_parser("multifit", help="simultaneous multi-dataset fit "
                                           "(e.g. multi-field 1D)")
    p_mf.add_argument("recipes", nargs="+", help="two or more .recipe.json")
    p_mf.add_argument("--share", help="comma-separated parameter names "
                                      "(default: physical set)")
    p_mf.add_argument("--weighting", choices=["max", "equal"], default="max",
                      help="max: each spectrum scaled to its maximum, so it weighs "
                           "by its number of points (default); equal: every "
                           "spectrum contributes its mean square residual")
    p_mf.set_defaults(func=cmd_multifit)

    p_bf = sub.add_parser("batchfit", help="batch fit many 1D spectra with one "
                                           "shared model (amplitudes free)")
    p_bf.add_argument("spectra", nargs="+", help="two or more spectra "
                                                 "(EXPNO / 1r / .fxmla / .csv)")
    p_bf.add_argument("--model", help="recipe.json used as the shared model "
                                      "(default: a spectrum that carries a fit)")
    p_bf.add_argument("--window", nargs=2, type=float, metavar=("HI", "LO"))
    p_bf.add_argument("--release", help="comma-separated params to release ±frac")
    p_bf.add_argument("--release-frac", dest="release_frac", type=float, default=0.1)
    p_bf.add_argument("--tol", type=float, default=None,
                      help="completion threshold: %% change in stdev (0=full)")
    p_bf.add_argument("-o", "--outdir", help="output folder (default: .)")
    p_bf.add_argument("--curves", action="store_true",
                      help="also write <name>_curves.csv per spectrum (experiment "
                           "as fitted, model, residual, components), manifest.csv "
                           "and README.txt -- the publication bundle")
    p_bf.set_defaults(func=cmd_batchfit)

    p_sf = sub.add_parser("seqfit", help="sequential forward-backward fit of a "
                                         "series (warm-start each from its neighbour)")
    p_sf.add_argument("spectra", nargs="+", help="spectra in series order")
    p_sf.add_argument("--model", help="recipe.json used as the starting model")
    p_sf.add_argument("--window", nargs=2, type=float, metavar=("HI", "LO"))
    p_sf.add_argument("--passes", type=int, default=2,
                      help="sweeps (each alternates direction; default 2)")
    p_sf.add_argument("--start", choices=["first", "last"], default="first")
    p_sf.add_argument("--smooth", type=int, default=0,
                      help="trajectory smoothing window between passes (0=off)")
    p_sf.add_argument("--tol", type=float, default=None)
    p_sf.add_argument("-v", "--verbose", action="store_true",
                      help="print each spectrum's RMSD as it fits")
    p_sf.add_argument("-o", "--outdir", help="output folder (default: .)")
    p_sf.add_argument("--curves", action="store_true",
                      help="also write <name>_curves.csv per spectrum (experiment "
                           "as fitted, model, residual, components), manifest.csv "
                           "and README.txt -- the publication bundle")
    p_sf.set_defaults(func=cmd_seqfit)

    p_app = sub.add_parser("app", help="launch the interactive web app")
    p_app.add_argument("--host", default="127.0.0.1")
    p_app.add_argument("--port", type=int, default=8642)
    p_app.add_argument("--open", action="store_true",
                       help="open the browser automatically")
    p_app.set_defaults(func=cmd_app)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
