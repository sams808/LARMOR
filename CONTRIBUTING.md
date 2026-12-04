# Contributing to LARMOR

Contributions arrive as pull requests against `master`. This page says how to
set up, what a change needs before it is opened, and what CI checks. If an AI
coding assistant does the work, it reads `CLAUDE.md` (Claude Code) or this
page and `AGENTS.md` §11; the rules are the same.

## Setup

1. Fork `sams808/LARMOR` on GitHub and clone the fork.
2. Create an environment with Python 3.11 (3.10 and 3.12 also work; 3.13 does
   not, see `INSTALL.md`) and install the package in editable mode with the
   test and desktop extras:

   ```
   python -m pip install -e ".[desktop,dev,app]" -c packaging/ci-constraints.txt
   ```

   The constraints file pins the dependency versions CI tests against.
3. Work on a branch of the fork (any name), one topic per branch.

## Before opening a pull request

- **Run the tests of what changed**, not the whole suite (about an hour):
  `python -m pytest tests/test_<module>.py -q`. CI runs everything.
- **A change in behaviour comes with a test**, and the test checks against
  something outside LARMOR's own code: an analytic result, a published value
  (cite it in the test), an independent program (dmfit, SIMPSON, TopSpin,
  ssNake), a physical invariance, or a hand computation written out in the
  test. A test that only freezes what the code returns today is not enough.
- **Keep the core Qt-free.** Science goes in `larmor/` (outside
  `larmor/desktop/`) with a headless test; the desktop layer only calls it.
  `docs/architecture.md` is the code map and states the rules
  `tests/test_app_split.py` enforces for the main window.
- **Update the documents the change touches.** These are checked by tests and
  fail CI when they drift:
  - `AGENTS.md` tabulates every model, parameter, processing step, CLI flag
    and recipe field (`tests/test_agents_guide.py`). A new model, parameter or
    step must be added there.
  - The tutorials in `docs/tutorials/` quote numbers measured on the shipped
    examples (`tests/test_tutorials.py`, and each number carries a
    `<!-- measured vX.Y.Z, date: how -->` comment). A change that moves a fit
    result means re-measuring and rewriting those numbers and their comments.
  - The user manuals are in `larmor/help/`; the numerical checks against other
    programs in `docs/validation.md`.
- **Documentation voice:** neutral and factual, no first person.

## Data

- No instrument data in the repository (`data/README.md`). The single shipped
  dataset is `examples/pCABS2-4/`, which must not be modified (its files are
  byte-identical copies, see `.gitattributes`).
- A test that needs a small new dataset may add one under `tests/` only if
  its licence or the owner's permission allows redistribution; say which in
  the pull request. Larger data stay outside the repository: the test then
  reads it from `LARMOR_TEST_DATA` and skips when it is absent (see
  `tests/conftest.py`).
- Tests must not write to the user's real settings. Settings are always
  obtained from `larmor.desktop.prefs.settings()`, which `tests/conftest.py`
  redirects to a temporary file; do not construct `QSettings(...)` directly.

## What CI does

Every pull request runs `.github/workflows/ci.yml`: the test suite on
Windows, Linux and macOS (Python 3.10–3.12), the distribution check, and a
Windows build whose frozen executable checks itself. The pull request can be
merged when the check **all checks pass** is green. The first pull request
of a new contributor waits for the maintainer to approve the CI run.

If one job fails, its log names the failing test. A job that is cancelled
without running any step is a runner problem, not the change: ask for a
re-run in the pull request.

## Left to the maintainer

Version numbers, `CITATION.cff`, release notes, tags, GitHub releases and the
Zenodo record are changed only by the maintainer; a pull request leaves them
alone. So do the shipped recipes in `examples/` unless the pull request is
about them.

## Licence

LARMOR is MIT-licensed (`LICENSE`). By opening a pull request you agree that
the contribution is released under the same licence. Do not copy code from
programs under incompatible licences (for example GPL); reimplementing a
method from its published description is fine, with the reference cited.
