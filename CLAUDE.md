# Instructions for AI coding assistants working on LARMOR

Read `CONTRIBUTING.md` before the first change and `docs/architecture.md`
before touching code you have not read. `AGENTS.md` describes how to *use*
LARMOR (models, parameters, CLI, limits); its §11 is about the code.

## Git

- Contributions go through a pull request against `master` of
  `sams808/LARMOR`, from a branch of a fork. Never push to `master` of the
  upstream repository and never force-push a branch someone else uses.
- Stage files by name. Never `git add -A` or `git add .`: working copies
  often hold data, notebooks and scratch files that must not be committed.
- Leave the version number (`pyproject.toml`, `larmor/__init__.py`),
  `CITATION.cff`, release notes and tags alone; the maintainer changes them.
- Never modify `examples/` (shipped dataset and recipes) unless the task is
  about them. Never commit instrument data.

## Tests

- The full suite takes about an hour. Run the test files of the modules you
  changed: `python -m pytest tests/test_<name>.py -q`. CI runs the rest on
  three platforms.
- `tests/test_agents_guide.py` fails when a model, parameter, processing
  step, CLI flag or recipe field is added without its row in `AGENTS.md`.
  `tests/test_tutorials.py` and `tests/test_app_split.py` pin the tutorials
  and the main-window structure. Run these three after such changes.
- A new test checks against something independent of the code under test
  (analytic result, published value with its reference, another program,
  an invariance). Do not write a test that only records today's output, and
  do not adjust a tolerance until a failing test passes without finding out
  why it failed.
- Tests never write the user's real settings or files. Every settings
  object comes from `larmor.desktop.prefs.settings()`, which
  `tests/conftest.py` points at a temporary file; never construct
  `QSettings(...)` directly, in tests or in code. Per-user files go under
  `LOCALAPPDATA`, which `conftest.py` also redirects.

## Code

- Python 3.10–3.12 (not 3.13). Install with
  `python -m pip install -e ".[desktop,dev,app]" -c packaging/ci-constraints.txt`.
- The command line is the `larmor` entry point, or `python -m larmor.cli`
  (`python -m larmor` does not exist).
- Physics and numerics live in the Qt-free core (`larmor/`, `larmor/io/`,
  `larmor/models/`); `larmor/desktop/` only calls the core. A new main-window
  method goes in the `mw_*.py` mixin that owns its state, never in `app.py`.
- PySide6: a signal connected to a plain function or lambda runs it on the
  emitting thread. Results of a worker `QThread` must reach the interface
  through a slot of a `QObject` living in the GUI thread; never build a
  dialog or widget from a worker callback.
- Never invent a numerical value (a constant, a reference shift, a
  published number). Take it from a cited source or measure it, and say
  which in a comment.

## Documents

- Public documents are in a neutral, factual voice without first person.
- A change that moves a fitted number quoted in `docs/tutorials/` means
  re-running the command in that number's `<!-- measured ... -->` comment
  and rewriting both the number and the comment.
- User-facing behaviour changes go in the manual page concerned in
  `larmor/help/`.
