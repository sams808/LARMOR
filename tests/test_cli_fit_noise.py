"""`larmor fit --fit-every auto --stderr-correction processing` on the
shipped 27Al example.

The expected step and factor come from the example's own procs/acqus, read
here with nmrglue: TDeff 800 (400 complex points), SI 2048, EM 100 Hz at
SW 100 kHz, so k = round(2048 / 400) = 5, and for an exponential window
the local inflation is f^2 = SI w0^2 / (2 sum w^2) / k with w_j^2 = q^j,
q = exp(-2 pi LB / SW) (no aliasing while k < SI / n).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("LARMOR_NO_SESSION", "1")

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "examples" / "pCABS2-4_27Al.recipe.json"
EXPNO = ROOT / "examples" / "pCABS2-4" / "3616"


def test_fit_every_auto_and_processing_errors(tmp_path, monkeypatch, capsys):
    if not RECIPE.exists():
        pytest.skip("shipped example not present")
    import nmrglue as ng

    from larmor import cli

    procs = ng.fileio.bruker.read_jcamp(str(EXPNO / "pdata" / "1" / "procs"))
    acqus = ng.fileio.bruker.read_jcamp(str(EXPNO / "acqus"))
    n = int(procs["TDeff"]) // 2
    si, lb, sw = int(procs["SI"]), float(procs["LB"]), float(acqus["SW_h"])
    k = int(round(si / n))
    q = np.exp(-2 * np.pi * lb / sw)
    f_expect = np.sqrt(si * 0.5 * (1 - q) / (1 - q ** n) / k)

    monkeypatch.chdir(ROOT)      # the recipe names its data relative to the repository
    out = tmp_path / "al.recipe.json"
    rc = cli.main(["fit", str(RECIPE), "--window", "150", "-80", "--fit-every", "auto",
                   "--stderr-correction", "processing", "-o", str(out)])
    assert rc == 0
    text = capsys.readouterr().out
    assert f"every {k}th point" in text
    assert "residual lag-1 autocorrelation" in text
    assert "predicted noise lag-1 autocorrelation" in text
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["fit_every"] == k == 5
    assert d["stderr_correction"] == "processing"
    assert d["fit_noise"]["stderr_factor"] == pytest.approx(f_expect, rel=0.01)
    assert d["fit_noise"]["processing"]["suggested_step"] == 5
    assert any(nt.startswith("standard errors multiplied by") for nt in d["notes"])

    # 'none' switches the correction off again, in the recipe too
    out2 = tmp_path / "al2.recipe.json"
    assert cli.main(["fit", str(out), "--stderr-correction", "none", "-o", str(out2)]) == 0
    d2 = json.loads(out2.read_text(encoding="utf-8"))
    assert "stderr_correction" not in d2 and d2["fit_noise"]["stderr_factor"] is None
    assert d2["fit_every"] == 5                       # kept from the recipe
    assert cli.main(["fit", str(out), "--fit-every", "five", "-o", str(out2)]) == 1
