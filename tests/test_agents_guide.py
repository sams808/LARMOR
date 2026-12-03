"""AGENTS.md is the guide an AI model reads before driving LARMOR: it must
name only things that exist and leave out none of the things it tabulates --
every registry model with every one of its parameters, every processing
step, every command-line subcommand, every recipe field, and the Python
calls of its example."""
import dataclasses
import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "AGENTS.md").read_text(encoding="utf-8")


def _ticked() -> set:
    return set(re.findall(r"`([^`\n]+)`", GUIDE))


def test_every_model_and_parameter_is_tabulated():
    from larmor import models

    rows = {m.group(1): m.group(0) for m in
            re.finditer(r"^\| `([a-z0-9_]+)` \|.*$", GUIDE, re.M)}
    for name in models.REGISTRY:
        assert name in rows, f"model {name} missing from the models table"
    inherit = {"gl_norm": "gauss_lor", "czjzek_d": "czjzek", "czjzek_corr": "czjzek"}
    for name in models.REGISTRY:
        text = rows[name] + rows.get(inherit.get(name, ""), "")
        for pname in models.get(name).defaults():
            assert f"`{pname}`" in text, f"{name}.{pname} missing from the models table"


def test_every_processing_step_is_listed_and_none_is_invented():
    from larmor import processing

    section = GUIDE.split("## 6. Processing steps")[1].split("## 7.")[0]
    named = set(re.findall(r"`([a-z_0-9]+)`", section))
    for op in processing.OPS:
        assert op in named, f"processing step {op} missing"
    import inspect
    for line in re.finditer(r"`([a-z_0-9]+)` \(([^)]*)\)", section):
        op, args = line.group(1), line.group(2)
        if op not in processing.OPS:
            continue
        params = inspect.signature(processing.OPS[op]).parameters
        for a in re.findall(r"`([a-z_0-9]+)`", args):
            assert a in params or any(p.kind is p.VAR_KEYWORD for p in params.values()), (op, a)


def test_every_cli_subcommand_is_listed_with_real_flags():
    import argparse

    from larmor import cli

    captured = {}
    real_add = argparse._SubParsersAction.add_parser

    def spy(self, name, **kw):
        p = real_add(self, name, **kw)
        captured[name] = p
        return p

    mp = pytest.MonkeyPatch()
    mp.setattr(argparse._SubParsersAction, "add_parser", spy)
    try:
        with pytest.raises(SystemExit):
            cli.main(["--help"])
    finally:
        mp.undo()
    assert captured
    section = GUIDE.split("## 3. Command line")[1].split("## 4.")[0]
    rows = {m.group(1): m.group(0) for m in re.finditer(r"^\| `([a-z]+)[ `].*$", section, re.M)}
    for name, parser in captured.items():
        assert name in rows, f"subcommand {name} missing"
        flags = {s for a in parser._actions for s in a.option_strings}
        for flag in re.findall(r"(--[a-z][a-z-]*|(?<![\w-])-[a-z])\b", rows[name]):
            assert flag in flags, (name, flag)


def test_every_recipe_field_is_described():
    from larmor.recipe import Param, Recipe, SiteModel

    ticked = _ticked()
    words = set(re.findall(r"[A-Za-z_0-9]+", " ".join(ticked)))
    for cls in (Recipe, SiteModel, Param):
        for f in dataclasses.fields(cls):
            assert f.name in words, f"{cls.__name__}.{f.name} not described"


def test_the_python_example_names_real_things():
    code = GUIDE.split("```python")[1].split("```")[0]
    for mod, attr in re.findall(r"\b(loader|fit|autofit|quantify|figures)\.([a-z_]+)\(", code):
        assert hasattr(importlib.import_module(f"larmor.{mod}"), attr), (mod, attr)
    from larmor.fit import FitResult
    for attr in re.findall(r"\bres\.([a-z_]+)", code):
        assert attr in {f.name for f in dataclasses.fields(FitResult)} or hasattr(FitResult, attr), attr
    from larmor import figures
    assert set(re.findall(r'"part": "([a-z]+)"', code)) <= {"experiment", "total", "site", "residual"}
    assert "experiment" in figures.load_trace.__doc__


def test_guide_cites_the_shipped_example_numbers():
    """The two figures the guide quotes from the shipped 27Al example."""
    import json
    rec = json.loads((ROOT / "examples" / "pCABS2-4_27Al.recipe.json").read_text(encoding="utf-8"))
    assert f"{rec['fit_rmsd']:.4f}" in GUIDE                       # 0.0062
    assert rec["processing"] == [{"op": "baseline", "order": 0}]
    pos = rec["sites"][0]["params"]["isotropic_chemical_shift_ppm"]
    assert f"{pos['value']:.2f} ± {pos['stderr']:.2f}" in GUIDE     # 63.52 ± 0.20
