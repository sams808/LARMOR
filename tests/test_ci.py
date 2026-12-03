"""Continuous integration runs the suite in shards (LARMOR_TEST_SHARD=k/n,
tests/conftest.py): the shards must cover every test file exactly once, and
the workflow must ask for all of them and pin versions that exist in the
constraints file."""
import re
from pathlib import Path

import pytest

from conftest import shard_of

ROOT = Path(__file__).resolve().parents[1]


def test_shards_cover_every_file_exactly_once():
    files = sorted(p.name for p in (ROOT / "tests").glob("test_*.py"))
    assert len(files) > 100
    for n in (1, 3, 4, 7):
        parts = [shard_of(files, f"{k}/{n}") for k in range(1, n + 1)]
        assert sum(len(p) for p in parts) == len(files)
        assert set().union(*parts) == set(files)
        assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1


@pytest.mark.parametrize("spec", ["0/4", "5/4", "2", "a/b", "1/0"])
def test_a_wrong_shard_is_refused(spec):
    with pytest.raises(pytest.UsageError):
        shard_of(["a.py", "b.py"], spec)


def test_workflow_runs_every_shard_it_declares():
    wf = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    n = int(re.search(r"LARMOR_TEST_SHARD: \$\{\{ matrix\.shard \}\}/(\d+)", wf).group(1))
    assert re.search(r"shard: \[([\d, ]+)\]", wf).group(1).replace(" ", "") == \
        ",".join(str(k) for k in range(1, n + 1))
    for py in re.findall(r'python: "(3\.\d+)", shard: 1,', wf):
        got = sorted(int(k) for k in re.findall(rf'python: "{re.escape(py)}", shard: (\d+),', wf))
        assert got == list(range(1, n + 1)), py


def test_workflow_tests_every_python_the_package_declares():
    wf = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    declared = set(re.findall(r'"Programming Language :: Python :: (3\.\d+)"', pyproject))
    assert declared and declared <= set(re.findall(r'"(3\.\d+)"', wf))


def test_constraints_pin_exact_versions_of_declared_dependencies():
    text = (ROOT / "packaging" / "ci-constraints.txt").read_text(encoding="utf-8")
    pins = dict(re.findall(r"^([A-Za-z0-9_.-]+)==([\w.]+)$", text, re.M))
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    assert len(pins) == len(lines), "every constraint is name==version"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    core = re.search(r"^dependencies = \[(.*?)^\]", pyproject, re.M | re.S).group(1)
    for name in re.findall(r'"([A-Za-z0-9_-]+)', core):
        assert name in pins, f"{name} is a dependency without a pinned CI version"
