"""A worker thread must survive the loss of its owner while it runs.

The series-mode tests crashed CI intermittently ("Fatal Python error:
Aborted" on Windows, "Segmentation fault" on Linux, main thread
"Garbage-collecting"): a closed window went to the cyclic garbage collector
with a worker whose thread was still running, and freeing a running QThread
destroys it under its own thread. The same collection of a running plain
QThread, outside LARMOR, gives "QThread: Destroyed while thread is still
running" and the same abort. ``WorkerThread`` keeps every started worker
until its thread has ended; these tests drop the owner of a running worker,
collect it, and require the process to live and the thread to finish.

The scenario runs in a subprocess, so a regression is a failed test and
not a dead test session."""
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("PySide6")

SCRIPT = textwrap.dedent(r"""
    import gc, os, sys, time
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import QApplication
    from larmor.desktop.workers import WorkerThread, live_threads

    app = QApplication.instance() or QApplication([])
    gc.disable()
    finished = []

    class Slow(WorkerThread):
        done = Signal(int)

        def run(self):
            time.sleep(0.4)
            finished.append(1)
            self.done.emit(1)

    class Owner:                       # a window: holds the worker, in a cycle
        pass

    for _ in range(4):
        o = Owner()
        o.me = o
        o.worker = Slow()
        o.worker.done.connect(lambda v: None)
        o.worker.start()
    del o
    gc.collect()                       # frees the owners while the threads run
    t0 = time.perf_counter()
    while live_threads() and time.perf_counter() - t0 < 30:
        app.processEvents()
        time.sleep(0.01)
    gc.collect()
    print("finished", len(finished), "live", len(live_threads()))
""")


def test_a_running_worker_survives_its_owner_being_collected(tmp_path):
    script = tmp_path / "drop_owner.py"
    script.write_text(SCRIPT, encoding="utf-8")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONFAULTHANDLER="1")
    p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                       env=env, timeout=120)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "finished 4 live 0" in p.stdout, p.stdout + p.stderr


def test_every_larmor_worker_is_a_worker_thread():
    from PySide6.QtCore import QThread

    from larmor.desktop import batchfit_dialog, workers

    found = []
    for mod in (workers, batchfit_dialog):
        for name in dir(mod):
            obj = getattr(mod, name)
            if (isinstance(obj, type) and issubclass(obj, QThread)
                    and obj.__module__ == mod.__name__ and obj is not workers.WorkerThread):
                found.append(obj)
    assert len(found) >= 7, found
    assert all(issubclass(c, workers.WorkerThread) for c in found), \
        [c.__name__ for c in found if not issubclass(c, workers.WorkerThread)]
