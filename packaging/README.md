# Packaging LARMOR as a standalone Windows app

Produces `dist/LARMOR/LARMOR.exe`, which runs without conda or Python on the
target machine. Users launch it by double-clicking the exe.

## Build

**Build from a pip venv on a python.org Python — NOT from the conda env.**
Two hard-won findings (2026-09-02):

1. conda-forge PySide6 keeps its C++ runtime (`shiboken6*.dll`,
   `pyside6*.dll`, the Qt DLLs) in `Library/bin/`, outside site-packages —
   PyInstaller's PySide6 hooks expect the pip wheel layout and collect
   NOTHING, so the frozen exe dies at `import Shiboken` on any machine.
2. A venv whose base is the conda python does not help: conda's Python
   registers `Library/bin` on the DLL search path, so pip-PySide6's pyds
   bind conda's (different-version) Qt DLLs — "specified procedure could
   not be found" at import, inside the venv itself.

```
py -3.11 -m venv packaging/.buildenv
packaging\.buildenv\Scripts\python -m pip install ".[desktop]" pyinstaller
packaging\.buildenv\Scripts\python -m PyInstaller packaging/larmor.spec --noconfirm
```

(`.[desktop]` matters: PySide6/pyqtgraph are an optional extra, and a bare
`pip install .` builds a 241 MB bundle with no Qt in it at all.)

The result is `dist/LARMOR/` (~350 MB from the pip stack). Smoke-tested by
launching `LARMOR.exe` with `QT_QPA_PLATFORM=offscreen`: the event loop must
run and `~/LARMOR_crash.log` must stay absent/empty. Before a rebuild,
reinstall the package into the venv (`python -m pip install --no-deps
".[desktop]"`) so the bundled version matches `larmor/__init__.py`; after it,
list the archive (`python -m PyInstaller.utils.cliutils.archive_viewer -l -r
dist/LARMOR/LARMOR.exe`) and check that every new module is present.

## Distribute

`packaging/build.bat` runs the whole chain (reinstall into the venv,
PyInstaller, `INSTALL.txt`, Inno Setup, zip) and leaves two files in `dist/`:

- **`LARMOR-<version>-setup.exe`** (~100 MB) — the installer for people
  without Python. Built by Inno Setup 6 from `packaging/larmor.iss`; the
  version is passed on the command line (`/DMyAppVersion=…`), never stored in
  the script. Installs per user by default (`PrivilegesRequired=lowest`, into
  `%LOCALAPPDATA%\Programs\LARMOR`, no administrator rights), offers the
  all-users install when the account can elevate, adds a Start-menu entry,
  an optional desktop icon and an uninstaller under Settings ▸ Apps; the
  wizard shows `INSTALL.txt` and the MIT licence. Inno Setup itself comes
  from `winget install --id JRSoftware.InnoSetup -e --scope user`
  (installed 2026-09-23, 6.7.3, `%LOCALAPPDATA%\Programs\Inno Setup 6`).
- **`LARMOR-<version>-win64.zip`** (~154 MB) — the same folder for people who
  prefer no installer: unzip anywhere, double-click `LARMOR.exe`.

Both carry `packaging/INSTALL.txt` next to the exe (first start 10–30 s,
SmartScreen "Run anyway", where the crash log is, how to update).

Upgrading over an older version is the normal path and needs no uninstall: the
`AppId` is fixed, so Setup finds the previous install, offers its folder, replaces
it, and leaves one entry under Settings > Apps. `[InstallDelete]` wipes the old
`_internal` first, so a compiled module the new version no longer ships cannot
linger and shadow the new one (verified: a planted file is gone after the upgrade,
file count back to the shipped 1993). The user's recipes, projects, settings
(`HKCU\Software\LARMOR`) and logs (`%LOCALAPPDATA%\LARMOR`) live outside `{app}`
and are never touched, by either an upgrade or an uninstall.

**Close the app before updating.** `CloseApplications=yes` lets the wizard close a
running LARMOR itself, but a silent install over a running copy aborts with exit
code 5, because `/SUPPRESSMSGBOXES` answers the file-in-use prompt with Abort.

Test the installer once per build, silently:

```
dist\LARMOR-<v>-setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /NOICONS /DIR="%TEMP%\larmor_test"
set QT_QPA_PLATFORM=offscreen && "%TEMP%\larmor_test\LARMOR.exe"        (must stay alive; crash log empty)
"%TEMP%\larmor_test\unins000.exe" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART  (folder and HKCU uninstall key gone)
```

A GitHub release (`gh release create v<version> dist/LARMOR-<version>-setup.exe
dist/LARMOR-<version>-win64.zip`) is the place to publish both once a run on a
machine without a development setup has confirmed them. The build is not
code-signed, so SmartScreen warns on the first launch.

## Self-test on a user's machine

`LARMOR.exe --selftest` (or `--selftest <path to a 1r / EXPNO / recipe>`)
fits a Gauss/Lorentz and a Czjzek line on a synthetic ²⁷Al spectrum (or on
the given file) twice — through the Qt-free core and through the window's
own Fit path (add a line, run the FitWorker thread, wait) — and appends every
step, timing and traceback to `%USERPROFILE%\LARMOR_selftest.log`, exit code
0/1. It is the diagnostic for "the app opens but Fit does nothing": the log
says which stage fails and why (a module missing from the bundle, a thread
that never finishes, a dialog the user did not see). `python -m
larmor.selftest` runs the same from a development install; the frozen
0.14.1 build passes it on the build machine (core fits 0.1 s / 23 s, desktop
fits 1 s / 10 s).

A build cannot overwrite `dist\LARMOR\` while a copy of it is running
(`PermissionError` on `LARMOR.exe` and the build silently ends with the OLD
exe in place — check the timestamp). Close the app, or build to a side folder
with `--distpath dist_test` and wrap that with `/DSourceDir=..\dist_test\LARMOR`.

## First run

- Kernel caches (the one-time Czjzek simulation per field/spin rate) are held
  in memory per session; nothing is written outside the user's own folders.
- If the app fails to start, a `LARMOR_crash.log` appears in the user's home
  directory with the full traceback (the launcher installs this handler).

## Notes

- `larmor.spec` collects mrsimulator/csdmpy/nmrglue data files and compiled
  libraries, and lists lmfit's dynamic dependencies (asteval, uncertainties)
  as hidden imports — PyInstaller cannot infer these.
- Jupyter, tkinter, the other Qt bindings and test tooling are excluded to
  keep the folder size near 500 MB rather than over 1 GB.
- The exe icon comes from `assets/larmor.ico` (generated by `make_logo.py`);
  the spec uses it if the file exists and builds without an icon otherwise.

## CI

The `build-windows` job of `.github/workflows/ci.yml` runs `build.bat` on
`windows-latest` in a new build environment on every push, then
`LARMOR.exe --selftest` and `LARMOR.exe --distcheck --gui --quick`, and keeps
the installer and the zip as artifacts of the run. The files attached to a
release are still the ones built and checked on the development machine;
`ci-constraints.txt` holds the versions both builds install.
