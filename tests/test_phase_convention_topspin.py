"""Phase steps mean TopSpin's PHC0 / PHC1 on every source (LARMOR 0.17).

Outside reference: TopSpin's own processed spectrum. examples/pCABS2-4/3616
ships its fid, the 1r / 1i TopSpin wrote, and the procs with the PHC0 /
PHC1 that produced them; TopSpin's pk is (R + iI) exp(+i a), a = PHC0 +
(i - 1) PHC1 / SI from the high-frequency end (TopSpin 4.5 Commands and
Parameters). So:

* the fid processed with TopSpin's own window / SI / PHC0 / PHC1, typed
  unchanged into a phase step pivoted at the high-frequency end, must give
  the 1r;
* one extra phase step (p0, p1) must turn the same way whether it is applied
  to the fid-derived spectrum, to the 1r with its 1i, or to a Hilbert
  reconstruction of the 1r (before 0.17 the sign of p0 depended on the
  source, and the QCPMG dialog's p1 ran the other way);
* a recipe replayed from the 1r keeps the 1i (before 0.17 it came back as
  1r x cos(theta): bug 5 of paper/measurements/ssnake_compare);
* 2D phasing on TopSpin's quadrants and the 2D raw-transform phase agree
  with the 1D step on the same data;
* v1 recipes and v2 project bundles migrate to the same spectra.
"""
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
E3616 = REPO / "examples" / "pCABS2-4" / "3616"


def _corr(a, b):
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))


@pytest.fixture(scope="module")
def topspin():
    from larmor import comparability as C
    from larmor.io import bruker

    params = C.read_params(str(E3616))
    one_r = bruker.read(str(E3616 / "pdata" / "1" / "1r"))
    ppm = np.asarray(one_r.axes[0].values, float)
    re = np.asarray(one_r.data, float)
    im = bruker.read_imag(str(E3616 / "pdata" / "1" / "1r"))
    assert im is not None and im.size == re.size
    return params, ppm, re, im


def _raw(params, dp0=0.0, dp1=0.0):
    """The fid through TopSpin's own processing, phase offset by (dp0, dp1)."""
    from larmor import comparability as C

    ops = C.ops_for(params)
    ph = [o for o in ops if o["op"] == "phase"]
    assert len(ph) == 1
    ph[0]["p0"] += dp0
    ph[0]["p1"] += dp1
    ppm, amp, _ = C.reprocess(params, ops)
    return ppm, amp


def _from_1r(ppm, re, ops, source=E3616):
    """A processed-source recipe replayed through loader.apply_processing."""
    from larmor.loader import apply_processing
    from larmor.recipe import Recipe

    rec = Recipe.from_dict({"processing": ops, "source_kind": "bruker",
                            "source_path": str(source),
                            "larmor_frequency_MHz": 130.3})
    x, y, notes = apply_processing(rec, ppm, re, str(source / "pdata" / "1"))
    return x, y, notes


def test_topspin_phc0_phc1_typed_unchanged_reproduce_the_1r(topspin):
    params, ppm, re, _ = topspin
    from larmor import comparability as C

    ph = [o for o in C.ops_for(params) if o["op"] == "phase"][0]
    # PHC1 typed unchanged; the zero order is PHC0 + 180 GRPDLY: LARMOR
    # removes the whole group delay (fraction included) by a time shift,
    # whose linear phase, pivoted at the spectrum edge like PHC1, leaves that
    # constant (measured, real-part rms 0.00 % against TopSpin's 1r:
    # paper/measurements/audit20/fix/h10_phase_probe_after.log)
    g = float(params.acq["GRPDLY"])
    want = (float(params.proc["PHC0"]) + 180.0 * g + 180.0) % 360.0 - 180.0
    assert ph["p0"] == pytest.approx(want, abs=1e-9)
    assert ph["p1"] == pytest.approx(float(params.proc["PHC1"]))
    assert ph["pivot_frac"] == 1.0
    x, y = _raw(params)
    assert _corr(np.interp(ppm, x, y), re) > 0.999


@pytest.mark.parametrize("dp0,dp1", [(30.0, 0.0), (0.0, 40.0), (-55.0, 25.0)])
def test_one_phase_step_turns_the_1r_and_the_fid_the_same_way(topspin, dp0, dp1):
    params, ppm, re, _ = topspin
    xr, yr = _raw(params, dp0, dp1)
    ref = np.interp(ppm, xr, yr)
    x, y, notes = _from_1r(ppm, re, [{"op": "phase", "p0": dp0, "p1": dp1,
                                      "pivot_frac": 1.0}])
    assert any("1i" in n for n in notes)
    # measured 0.9977 / 0.9986 / 0.9981 (0.9943 at 90 deg): TopSpin's 1i is
    # not exactly the dispersion LARMOR's fid transform gives (0.4-5 % RMSD
    # on 7 datasets, ssnake_compare); the 1r alone reaches 0.9998
    assert _corr(y, ref) > 0.99
    # the opposite rotation, what a sign error gives: measured 0.49 / 0.76 / 0.09
    xo, yo = _raw(params, -dp0, -dp1)
    assert _corr(y, np.interp(ppm, xo, yo)) < 0.9


def test_replay_from_the_1r_keeps_the_1i(topspin):
    params, ppm, re, _ = topspin
    x, y, _ = _from_1r(ppm, re, [{"op": "phase", "p0": 30.0, "p1": 0.0,
                                  "pivot_frac": 1.0}])
    xr, yr = _raw(params, 30.0, 0.0)
    ref = np.interp(ppm, xr, yr)
    assert _corr(y, ref) > 0.99
    real_only = re * np.cos(np.deg2rad(30.0))
    off_real_only = np.sqrt(np.mean((y - real_only) ** 2)) / np.abs(re).max()
    assert off_real_only > 0.05          # not 1r x cos(30) (bug 5): measured 9.6 %


def test_hilbert_reconstruction_turns_the_same_way(topspin):
    params, ppm, re, _ = topspin
    x, y, _ = _from_1r(ppm, re, [{"op": "hilbert"},
                                  {"op": "phase", "p0": 30.0, "p1": 0.0,
                                   "pivot_frac": 1.0}],
                       source=REPO / "no_such_source")
    xr, yr = _raw(params, 30.0, 0.0)
    assert _corr(y, np.interp(ppm, xr, yr)) > 0.99


def test_qcpmg_and_2d_raw_transform_phase_like_op_phase():
    from larmor import fourier, processing, qcpmg

    rng = np.random.default_rng(7)
    n = 257
    y = rng.normal(size=n) + 1j * rng.normal(size=n)
    for p0, p1, piv in [(30.0, 0.0, 0.5), (-70.0, 120.0, 1.0), (10.0, -45.0, 0.2)]:
        s = processing.from_processed(np.linspace(-10, 10, n), y.copy(), 100.0)
        a = processing.op_phase(s, p0, p1, piv).y
        b = qcpmg.phase_spectrum(y, p0, p1, pivot_frac=piv)
        assert np.allclose(a, b, atol=1e-12)
    s = processing.from_processed(np.linspace(-10, 10, n), y.copy(), 100.0)
    a = processing.op_phase(s, 25.0, 60.0, 0.5).y
    b = fourier._phase_axis(y[None, :], 25.0, 60.0, axis=1)[0]
    assert np.allclose(a, b, atol=1e-12)


def test_2d_phasing_of_topspin_quadrants_matches_the_1d_step(topspin):
    from larmor import processing
    from larmor.twod import Data2D, phase_1d

    _, ppm, re, im = topspin
    d = Data2D(f2_ppm=ppm, f1_ppm=np.array([0.0]), z=re[None, :], ri=im[None, :])
    # the pivot at point j is op_phase's pivot_frac j / n (the index of
    # processing.phase_angles_rad): the last point is (n - 1) / n
    fl = (ppm.size - 1) / ppm.size
    for p0, p1 in [(30.0, 0.0), (-20.0, 50.0)]:
        two = d.phase_line("f2", 0, p0, p1, pivot_ppm=float(ppm[-1]))
        s = processing.from_processed(ppm, re - 1j * im, 130.3)
        one = processing.op_phase(s, p0, p1, fl).y.real
        assert np.allclose(two, one, atol=1e-9 * np.abs(re).max())
    # the Hilbert fallback of a real-only 2D trace turns the same way
    h = phase_1d(re, ppm, 30.0, 0.0, pivot_ppm=float(ppm[-1]))
    s = processing.op_hilbert(processing.from_processed(ppm, re.astype(complex), 130.3))
    one = processing.op_phase(s, 30.0, 0.0, fl).y.real
    assert _corr(h, one) > 0.999


def test_v1_recipe_migration_keeps_the_replayed_spectrum(topspin):
    params, ppm, re, _ = topspin
    from larmor.recipe import Recipe, migrate_phase_ops_v1

    # a v1 fid chain carried p0 = -PHC0 (comparability.ops_for before 0.17)
    from larmor import comparability as C
    ops = C.ops_for(params)
    for o in ops:
        if o["op"] == "phase":
            o["p0"] = -float(params.proc["PHC0"])
    rec = Recipe.from_dict({"processing": ops, "processing_from_raw": True,
                            "larmor_recipe_version": 1})
    ph = [o for o in rec.processing if o["op"] == "phase"][0]
    assert ph["p0"] == pytest.approx(float(params.proc["PHC0"]))
    # processed-source rules: TopSpin's convention -> p1 flips; after hilbert
    # (LARMOR's convention) -> p0 flips
    got = migrate_phase_ops_v1([{"op": "phase", "p0": 12.0, "p1": 34.0},
                                {"op": "hilbert"},
                                {"op": "phase", "p0": 12.0, "p1": 34.0}])
    assert (got[0]["p0"], got[0]["p1"]) == (12.0, -34.0)
    assert (got[2]["p0"], got[2]["p1"]) == (-12.0, 34.0)
    # the migration is noted; a v1 recipe without a phase step passes silently
    assert any("v1 to v2" in n for n in rec.notes)
    quiet = Recipe.from_dict({"processing": [{"op": "baseline", "order": 2}],
                              "larmor_recipe_version": 1})
    assert quiet.notes == [] and quiet.processing == [{"op": "baseline", "order": 2}]


def test_v1_qcpmg_phase_record_migrates_to_the_same_spectrum():
    """The QCPMG dialog's v1 phase, written out: exp(-i(p0 + p1 (idx - f)
    + p2 (2 (idx - f))^2)). The migrated record through today's
    phase_spectrum must give the same complex spectrum."""
    from larmor import qcpmg
    from larmor.recipe import Recipe

    rng = np.random.default_rng(3)
    spec = rng.standard_normal(301) + 1j * rng.standard_normal(301)
    p0, p1, p2 = 23.0, -140.0, 65.0
    idx = np.arange(spec.size) / (spec.size - 1)
    ramp_v1 = idx - 0.5
    old = spec * np.exp(-1j * np.deg2rad(p0 + p1 * ramp_v1 + p2 * (2 * ramp_v1) ** 2))
    rec = Recipe.from_dict({"larmor_recipe_version": 1, "provenance": {
        "qcpmg_p0_deg": p0, "qcpmg_p1_deg": p1, "qcpmg_p2_deg": p2}})
    pv = rec.provenance
    new = qcpmg.phase_spectrum(spec, pv["qcpmg_p0_deg"], pv["qcpmg_p1_deg"], 0.5,
                               p2_deg=pv["qcpmg_p2_deg"])
    # v1's index was j / (n - 1), today's j / n (processing.phase_angles_rad,
    # TopSpin's i / SI): the ramps differ by at most 1 / n, so the angles by
    # at most (|p1| + 4 |p2|) / n degrees (|ramp| <= 1/2 on both)
    n = spec.size
    bound = np.deg2rad((abs(p1) + 4.0 * abs(p2)) / n)
    assert np.allclose(new, old, atol=1.01 * bound * np.abs(spec).max())
    # a sign error is not within that bound: measured against the same record
    wrong = qcpmg.phase_spectrum(spec, -p0, pv["qcpmg_p1_deg"], 0.5,
                                 p2_deg=pv["qcpmg_p2_deg"])
    assert not np.allclose(wrong, old, atol=1.01 * bound * np.abs(spec).max())
    assert pv["qcpmg_p1_deg"] == 140.0 and pv["qcpmg_p0_deg"] == p0


def test_v1_processed_phase_replays_what_the_v1_panel_showed(topspin):
    """v1 applied exp(+i(p0 + p1 (idx - f))) to 1r + i 1i; the migrated step
    on 1r - i 1i must give the same real spectrum."""
    _, ppm, re, im = topspin
    from larmor.recipe import migrate_phase_ops_v1

    p0, p1, f = 40.0, -30.0, 0.5
    n = re.size
    idx = np.arange(n) / (n - 1)
    v1 = ((re + 1j * im) * np.exp(1j * np.deg2rad(p0 + p1 * (idx - f)))).real
    step = migrate_phase_ops_v1([{"op": "phase", "p0": p0, "p1": p1,
                                  "pivot_frac": f}])
    _, y, _ = _from_1r(ppm, re, step)
    # v1's index was j / (n - 1), today's j / n (TopSpin's i / SI): the two
    # ramps differ by at most |p1| / n degrees, which bounds the difference
    dtheta = np.deg2rad(abs(p1) / n)
    assert np.allclose(y, v1, atol=1.01 * dtheta * np.abs(re + 1j * im).max())


def test_project_bundle_v2_migrates_2d_phase_and_embedded_recipes():
    from larmor import project
    from larmor.recipe import RECIPE_VERSION

    b = {"larmor_project_version": 2, "workspaces": [
        {"kind": "2d", "view": {"ops": [{"op": "phase", "axis": "f2", "p0": 20.0,
                                         "p1": 5.0, "pivot": None},
                                        {"op": "shear", "factor": 1.0}]},
         "recipe": None},
        {"kind": "1d", "recipe": {"larmor_recipe_version": 1, "processing_from_raw": True,
                                  "processing": [{"op": "ft"},
                                                 {"op": "phase", "p0": 7.0, "p1": 3.0}]}}]}
    out, notes = project.migrate_bundle(b)
    ops2d = out["workspaces"][0]["view"]["ops"]
    assert (ops2d[0]["p0"], ops2d[0]["p1"]) == (-20.0, 5.0) and ops2d[1]["op"] == "shear"
    r = out["workspaces"][1]["recipe"]
    assert r["larmor_recipe_version"] == RECIPE_VERSION
    assert (r["processing"][1]["p0"], r["processing"][1]["p1"]) == (-7.0, 3.0)
