"""modules/updater.py: version compare, release parsing, the check against a
releases/latest document, and the verified installer download. A local
HTTP server stands in for GitHub."""
import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import updater  # noqa: E402

INSTALLER_BYTES = b"MZ" + os.urandom(300_000)


def release_json(tag="v9.9.9", body="* Faster", data=INSTALLER_BYTES, base="https://example.invalid",
                 digest=True, **extra):
    asset = {
        "name": f"DeepLiveCam-Setup-{tag.lstrip('v')}.exe",
        "size": len(data),
        "browser_download_url": f"{base}/DeepLiveCam-Setup-{tag.lstrip('v')}.exe",
    }
    if digest:
        asset["digest"] = "sha256:" + hashlib.sha256(data).hexdigest()
    doc = {
        "tag_name": tag, "body": body, "draft": False, "prerelease": False,
        "html_url": "https://github.com/ftBlackdaddy/Deep-Live/releases/tag/" + tag,
        "assets": [{"name": "source.zip", "size": 1, "browser_download_url": base + "/s.zip"}, asset],
    }
    doc.update(extra)
    return doc


class _Server:
    """Serves /latest.json and the installer; counts requests."""

    def __init__(self):
        self.latest = None
        self.payload = INSTALLER_BYTES
        self.status = 200
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if server.status != 200:
                    self.send_error(server.status)
                    return
                if self.path == "/latest.json":
                    body = json.dumps(server.latest).encode()
                elif self.path.endswith(".exe"):
                    body = server.payload
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class VersionTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(updater.parse_version("v2.8.1"), (2, 8, 1))
        self.assertEqual(updater.parse_version("2.8.0"), (2, 8))
        self.assertEqual(updater.parse_version("2.10"), (2, 10))
        self.assertEqual(updater.parse_version("3.0.0-beta"), (3,))
        self.assertEqual(updater.parse_version("nonsense"), ())

    def test_is_newer(self):
        self.assertTrue(updater.is_newer("2.8.1", "2.8.0"))
        self.assertTrue(updater.is_newer("v2.10.0", "2.9.9"))
        self.assertFalse(updater.is_newer("2.8.0", "2.8"))
        self.assertFalse(updater.is_newer("2.7.9", "2.8.0"))
        self.assertFalse(updater.is_newer("garbage", "2.8.0"))


class ReleaseParsingTests(unittest.TestCase):
    def test_picks_installer_and_digest(self):
        release = updater.release_from_json(release_json("v2.9.0"))
        self.assertEqual(release.version, "2.9.0")
        self.assertEqual(release.asset_name, "DeepLiveCam-Setup-2.9.0.exe")
        self.assertEqual(release.sha256, hashlib.sha256(INSTALLER_BYTES).hexdigest())
        self.assertEqual(release.asset_size, len(INSTALLER_BYTES))

    def test_ignores_drafts_prereleases_and_missing_installer(self):
        self.assertIsNone(updater.release_from_json(release_json(draft=True)))
        self.assertIsNone(updater.release_from_json(release_json(prerelease=True)))
        doc = release_json()
        doc["assets"] = doc["assets"][:1]
        self.assertIsNone(updater.release_from_json(doc))
        self.assertIsNone(updater.release_from_json({"tag_name": "latest", "assets": []}))

    def test_no_digest_is_allowed(self):
        self.assertIsNone(updater.release_from_json(release_json(digest=False)).sha256)


class CheckAndDownloadTests(unittest.TestCase):
    def setUp(self):
        self.server = _Server()
        self.env = mock.patch.dict(os.environ, {"DLC_UPDATE_URL": self.server.base + "/latest.json"})
        self.env.start()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.env.stop()
        self.server.close()
        self.tmp.cleanup()

    def test_newer_release_is_offered(self):
        self.server.latest = release_json("v99.0.0", base=self.server.base)
        release = updater.check_for_update("2.8.0")
        self.assertIsNotNone(release)
        self.assertEqual(release.version, "99.0.0")

    def test_same_or_older_release_is_not_offered(self):
        self.server.latest = release_json("v2.8.0", base=self.server.base)
        self.assertIsNone(updater.check_for_update("2.8.0"))
        self.assertIsNone(updater.check_for_update("3.0.0"))

    def test_no_releases_yet(self):
        self.server.status = 404
        self.assertIsNone(updater.check_for_update("2.8.0"))

    def test_server_error_raises(self):
        self.server.status = 500
        with self.assertRaises(updater.UpdateError):
            updater.check_for_update("2.8.0")

    def test_download_verifies_and_reports_progress(self):
        self.server.latest = release_json("v99.0.0", base=self.server.base)
        release = updater.check_for_update("2.8.0")
        seen = []
        path = updater.download_installer(release, on_progress=lambda d, t: seen.append((d, t)),
                                          dest_dir=self.tmp.name)
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), INSTALLER_BYTES)
        self.assertEqual(seen[-1], (len(INSTALLER_BYTES), len(INSTALLER_BYTES)))
        self.assertFalse(os.path.exists(path + ".part"))
        # A second call reuses the verified file without downloading again.
        self.server.payload = b"different"
        self.assertEqual(updater.download_installer(release, dest_dir=self.tmp.name), path)

    def test_checksum_mismatch_is_rejected(self):
        self.server.latest = release_json("v99.0.0", base=self.server.base)
        release = updater.check_for_update("2.8.0")
        self.server.payload = b"MZ" + b"x" * (len(INSTALLER_BYTES) - 2)  # same size, wrong bytes
        with self.assertRaises(updater.UpdateError):
            updater.download_installer(release, dest_dir=self.tmp.name)
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_truncated_download_is_rejected(self):
        self.server.latest = release_json("v99.0.0", base=self.server.base)
        release = updater.check_for_update("2.8.0")
        self.server.payload = INSTALLER_BYTES[:1000]
        with self.assertRaises(updater.UpdateError):
            updater.download_installer(release, dest_dir=self.tmp.name)

    def test_cancel(self):
        self.server.latest = release_json("v99.0.0", base=self.server.base)
        release = updater.check_for_update("2.8.0")
        with self.assertRaises(updater.UpdateCancelled):
            updater.download_installer(release, cancelled=lambda: True, dest_dir=self.tmp.name)


class InstallTests(unittest.TestCase):
    def test_installer_command(self):
        command = updater.installer_command(r"C:\t\DeepLiveCam-Setup-9.exe", [11, 22], root=r"D:\My Apps\DLC")
        self.assertEqual(command[0], r"C:\t\DeepLiveCam-Setup-9.exe")
        for flag in ("/SILENT", "/UPDATE", "/NORESTART", "/WAITPID=11,22", r"/DIR=D:\My Apps\DLC"):
            self.assertIn(flag, command)

    def test_only_installed_copies_update(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(updater.is_installed_copy(folder))
            open(os.path.join(folder, "unins000.exe"), "wb").close()
            self.assertTrue(updater.is_installed_copy(folder))
            with mock.patch.dict(os.environ, {"DLC_NO_UPDATE_CHECK": "1"}):
                self.assertFalse(updater.updates_supported(folder))

    def test_clean_environment_drops_python_and_app_vars(self):
        with mock.patch.dict(os.environ, {"__PYVENV_LAUNCHER__": "x", "PYTHONIOENCODING": "utf-8",
                                          "DLC_LOG_FILE": "x", "KEEP_ME": "1"}):
            env = updater._clean_environment()
        self.assertIn("KEEP_ME", env)
        for key in ("__PYVENV_LAUNCHER__", "PYTHONIOENCODING", "DLC_LOG_FILE"):
            self.assertNotIn(key, env)

    def test_waits_for_self(self):
        self.assertIn(os.getpid(), updater._processes_to_wait_for())


if __name__ == "__main__":
    unittest.main()
