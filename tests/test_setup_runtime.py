"""installer/setup_runtime.py: pip output parsing and progress lines (the
full install is exercised by installing the built installer)."""
import importlib.util
import io
import os
import unittest
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "dlc_setup_runtime", os.path.join(ROOT, "installer", "setup_runtime.py")
)
setup_runtime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(setup_runtime)


class PipOutputTests(unittest.TestCase):
    def test_counts_bytes_across_files(self):
        out = setup_runtime.PipOutput()
        for line in [
            "Collecting numpy==2.5.5",
            "  Downloading numpy-2.5.5-cp312-cp312-win_amd64.whl.metadata (60 kB)",
            "Downloading numpy-2.5.5-cp312-cp312-win_amd64.whl (12.6 MB)",
            "Progress 0 of 12600000",
            "Progress 6000000 of 12600000",
        ]:
            out.feed(line)
        self.assertEqual(out.current_name, "numpy")
        self.assertEqual(out.downloaded, 6_000_000)
        out.feed("Progress 12600000 of 12600000")
        out.feed("Downloading six-1.16.0-py2.py3-none-any.whl (11 kB)")  # small: no Progress lines
        self.assertEqual(out.downloaded, 12_600_000)
        self.assertEqual(out.current_name, "six")
        out.feed("Installing collected packages: six, numpy")
        self.assertTrue(out.installing)
        self.assertEqual(out.downloaded, 12_611_000)
        self.assertEqual(out.files, 2)

    def test_package_name(self):
        self.assertEqual(setup_runtime.package_name("nvidia_cudnn_cu12-9.10.2.21-py3-none-win_amd64.whl"),
                         "nvidia_cudnn_cu12")
        self.assertEqual(setup_runtime.package_name("https://x/y/PySide6_Addons-6.12.0-cp310-abi3-win_amd64.whl"),
                         "PySide6_Addons")


class ProgressTests(unittest.TestCase):
    def test_lines_are_deduplicated_and_ascii(self):
        progress = setup_runtime.Progress()
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            progress.pct(10)
            progress.pct(10)
            progress.within((100, 200), 0.5)
            progress.step("Downloading … models")
        lines = buffer.getvalue().splitlines()
        self.assertEqual(lines[:2], ["@@PCT 10", "@@PCT 150"])
        self.assertEqual(lines[2], "@@STEP Downloading ? models")
        buffer.getvalue().encode("ascii")


if __name__ == "__main__":
    unittest.main()
