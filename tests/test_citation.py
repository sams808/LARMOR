"""CITATION.cff is what GitHub's "Cite this repository" button reads: it must
name the version that pyproject.toml ships.  The Zenodo archive reads
.zenodo.json instead when that file exists (it carries contributor roles,
which CITATION.cff cannot express), so the two must name the same title,
licence and authors, in the same order, with the same ORCIDs.
Also here: `larmor fit` fits the spectrum the recipe describes, processing
included -- the property a cited fit is reproduced by."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _field(text: str, key: str) -> str:
    m = re.search(rf'^{key}:[ \t]*"?([^"\r\n]+?)"?[ \t]*$', text, re.M)
    assert m, key
    return m.group(1).strip()


def test_citation_file_names_the_shipped_version():
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M).group(1)
    assert _field(cff, "version") == version
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", _field(cff, "date-released"))
    assert f"version {version};" in (ROOT / "README.md").read_text(encoding="utf-8")


def _cff_authors(cff: str) -> list[tuple[str, str]]:
    """(name as "Family, Given", ORCID id or "") of each entry under `authors:`."""
    block = re.search(r"^authors:\r?\n((?:[ \t]+.*\r?\n|\r?\n)+)", cff, re.M)
    assert block, "authors"
    out = []
    for entry in re.split(r"^[ \t]*-[ \t]+", block.group(1), flags=re.M)[1:]:
        fam = re.search(r'family-names:[ \t]*"?([^"\r\n]+?)"?[ \t]*$', entry, re.M)
        giv = re.search(r'given-names:[ \t]*"?([^"\r\n]+?)"?[ \t]*$', entry, re.M)
        orc = re.search(r"orcid:[ \t]*\"?(?:https://orcid\.org/)?([0-9X-]+)", entry)
        assert fam and giv, entry
        out.append((f"{fam.group(1)}, {giv.group(1)}", orc.group(1) if orc else ""))
    return out


def test_zenodo_metadata_agrees_with_the_citation_file():
    zpath = ROOT / ".zenodo.json"
    if not zpath.exists():
        pytest.skip("no .zenodo.json: Zenodo reads CITATION.cff")
    z = json.loads(zpath.read_text(encoding="utf-8"))
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert z["title"] == _field(cff, "title")
    assert z["license"] == _field(cff, "license")
    # the version comes from the GitHub release on Zenodo; a stale one here would override it
    assert "version" not in z
    zen = [(c["name"], c.get("orcid", "")) for c in z["creators"]]
    assert zen == _cff_authors(cff)


def test_cff_author_parser_reads_a_known_block():
    """The parser above, on a block written out by hand."""
    cff = ("title: T\nauthors:\n  - family-names: A\n    given-names: B\n"
           '    orcid: "https://orcid.org/0000-0001-2345-678X"\n'
           "  - family-names: C\n    given-names: D E.\n    affiliation: >-\n      X\nversion: 1\n")
    assert _cff_authors(cff) == [("A, B", "0000-0001-2345-678X"), ("C, D E.", "")]


def test_cli_fit_replays_the_recipes_processing(tmp_path, monkeypatch):
    """A recipe that carries a processing step (a baseline correction) used
    to be fitted by `larmor fit` against the uncorrected spectrum, while the
    desktop and the figures replayed the step."""
    from larmor import cli, fit as fitmod

    src = ROOT / "examples" / "pCABS2-4_11B.recipe.json"
    if not src.exists():
        pytest.skip("example recipe not present")
    monkeypatch.chdir(ROOT)      # the recipe names its data relative to the repository
    seen = {}

    class Stop(Exception):
        pass

    def fake_fit(recipe, ppm, amp, window_ppm=None, **kw):
        seen["amp"] = np.asarray(amp, float).copy()
        raise Stop

    monkeypatch.setattr(fitmod, "fit", fake_fit)
    amps = []
    for ops in ([], [{"op": "offset", "value": 1.0e6}]):
        d = json.loads(src.read_text(encoding="utf-8"))
        d["processing"] = ops
        p = tmp_path / f"r{len(ops)}.recipe.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(Stop):
            cli.main(["fit", str(p), "-o", str(tmp_path / "out.recipe.json")])
        amps.append(seen["amp"])
    assert np.allclose(np.sort(amps[1]) - np.sort(amps[0]), 1.0e6)


def test_cli_multifit_replays_each_recipes_processing(tmp_path, monkeypatch):
    """`larmor multifit` had the same gap as `larmor fit`."""
    from larmor import cli, multifit

    src = ROOT / "examples" / "pCABS2-4_11B.recipe.json"
    if not src.exists():
        pytest.skip("example recipe not present")
    monkeypatch.chdir(ROOT)
    seen = {}

    class Stop(Exception):
        pass

    def fake(entries, share=None, **kw):
        seen["amps"] = [np.asarray(a, float).copy() for _r, _p, a in entries]
        raise Stop

    monkeypatch.setattr(multifit, "fit_multi", fake)
    paths = []
    for k, ops in enumerate(([], [{"op": "offset", "value": 1.0e6}])):
        d = json.loads(src.read_text(encoding="utf-8"))
        d["processing"] = ops
        p = tmp_path / f"m{k}.recipe.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        paths.append(str(p))
    with pytest.raises(Stop):
        cli.main(["multifit", *paths])
    assert np.allclose(seen["amps"][1] - seen["amps"][0], 1.0e6)
