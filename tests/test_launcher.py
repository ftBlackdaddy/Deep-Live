"""launcher.pyw: loading card, log capture, crash dialog. Fake app scripts
stand in for run.py, so no model or camera is touched."""
import importlib.machinery
import importlib.util
import os
import tempfile
import textwrap
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtWidgets import QApplication  # noqa: E402


def _load_launcher():
    path = os.path.join(ROOT, "launcher.pyw")
    loader = importlib.machinery.SourceFileLoader("dlc_launcher", path)
    spec = importlib.util.spec_from_loader("dlc_launcher", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


launcher = _load_launcher()
_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


def _spin_until(predicate, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        _APP.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return False


class LauncherTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        saved = {k: getattr(launcher, k) for k in ("LOG_DIR", "LOG_FILE", "PREVIOUS_LOG", "RUN_SCRIPT")}
        self.addCleanup(lambda: [setattr(launcher, k, v) for k, v in saved.items()])
        launcher.LOG_DIR = os.path.join(self.dir, "logs")
        launcher.LOG_FILE = os.path.join(launcher.LOG_DIR, "latest.log")
        launcher.PREVIOUS_LOG = os.path.join(launcher.LOG_DIR, "previous.log")
        self.exited = []

    def _run(self, body: str):
        script = os.path.join(self.dir, "fake_app.py")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write("import sys, time\n" + textwrap.dedent(body))
        launcher.RUN_SCRIPT = script
        runner = launcher.Launcher(lambda: self.exited.append(True), args=[])
        runner.start()
        self.addCleanup(lambda: runner.proc.poll() is None and runner.proc.kill())
        return runner

    def test_normal_start_and_exit(self):
        runner = self._run("""
            print("[startup] Loading AI libraries…")
            time.sleep(0.4)
            print("[startup] ready")
            time.sleep(0.6)
        """)
        self.assertIsNotNone(runner.splash, "no loading card shown")
        self.assertTrue(_spin_until(lambda: "Loading AI" in runner.splash.status.text()
                                    if runner.splash else False, 10))
        self.assertTrue(_spin_until(lambda: runner.ready), "ready marker not seen")
        self.assertIsNone(runner.splash, "loading card stayed up after the window appeared")
        self.assertTrue(_spin_until(lambda: self.exited), "launcher didn't quit after a clean exit")
        self.assertIsNone(runner.dialog)
        with open(launcher.LOG_FILE, encoding="utf-8") as handle:
            log = handle.read()
        self.assertIn("Loading AI libraries…", log, "child output (utf-8) not captured")

    def test_crash_after_start_shows_log(self):
        runner = self._run("""
            print("[startup] ready")
            time.sleep(0.3)
            raise RuntimeError("CUDA went away")
        """)
        self.assertTrue(_spin_until(lambda: runner.dialog is not None), "no crash dialog")
        self.assertIn("stopped unexpectedly", runner.dialog.heading.text())
        self.assertIn("RuntimeError: CUDA went away", runner.dialog.summary)
        self.assertFalse(self.exited, "launcher quit instead of showing the crash")
        runner.dialog.reject()  # Close
        self.assertTrue(self.exited)

    def test_exit_before_window_is_a_failed_start(self):
        runner = self._run("""
            print("[DLC.CORE] ffmpeg is not installed.")
        """)
        self.assertTrue(_spin_until(lambda: runner.dialog is not None), "no dialog for failed start")
        self.assertIn("couldn't start", runner.dialog.heading.text())
        self.assertIn("ffmpeg is not installed", runner.dialog.summary)

    def test_cancel_kills_startup(self):
        runner = self._run("""
            print("[startup] Checking models…")
            time.sleep(30)
        """)
        _spin_until(lambda: False, 0.5)
        runner.cancel()
        self.assertTrue(_spin_until(lambda: self.exited), "cancel didn't end the launcher")
        self.assertIsNotNone(runner.proc.poll(), "child still running after cancel")
        self.assertIsNone(runner.dialog)

    def test_previous_log_is_kept(self):
        os.makedirs(launcher.LOG_DIR, exist_ok=True)
        with open(launcher.LOG_FILE, "w") as handle:
            handle.write("old run\n")
        runner = self._run('print("[startup] ready")\n')
        _spin_until(lambda: self.exited)
        with open(launcher.PREVIOUS_LOG) as handle:
            self.assertEqual(handle.read(), "old run\n")


class SummaryTest(unittest.TestCase):
    def test_picks_the_error_line(self):
        lines = ["[startup] ready", "Traceback (most recent call last):",
                 '  File "x.py", line 1', "ValueError: bad thing"]
        self.assertEqual(launcher.error_summary(lines), "ValueError: bad thing")

    def test_windows_crash_code_in_hex(self):
        self.assertIn("0xC0000005", launcher.exit_code_text(3221225477))
        self.assertEqual(launcher.exit_code_text(1), "Exit code 1")


if __name__ == "__main__":
    unittest.main()
