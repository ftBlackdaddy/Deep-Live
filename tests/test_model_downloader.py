"""Model downloads survive dropped connections (resume + retry)."""
import os
import tempfile
import unittest
from unittest.mock import patch

from modules import model_downloader as md

PAYLOAD = bytes(range(256)) * 40  # 10240 bytes


class _Response:
    """Serves PAYLOAD from the request's Range offset; stops after `cut` bytes
    the way http.client does when the server hangs up (read returns b"")."""

    def __init__(self, offset: int, cut=None):
        body = PAYLOAD[offset:]
        self._body = body if cut is None else body[:cut]
        self.status = 206 if offset else 200
        self.headers = {"Content-Length": str(len(body))}

    def read(self, size=-1):
        chunk, self._body = self._body[:size], self._body[size:]
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Server:
    def __init__(self, cuts):
        self.cuts = list(cuts)  # bytes served per call before hanging up; None = all
        self.ranges = []

    def urlopen(self, request, context=None, timeout=None):
        header = request.get_header("Range") or ""
        offset = int(header[len("bytes="):-1]) if header else 0
        self.ranges.append(offset)
        return _Response(offset, self.cuts.pop(0) if self.cuts else None)


class ModelDownloadResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.target = os.path.join(self.tmp.name, "m.onnx")
        sizes = patch.dict(md.MODEL_SIZES, {"m.onnx": len(PAYLOAD)})
        sleep = patch.object(md.time, "sleep")
        for p in (sizes, sleep):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)

    def _ensure(self, server):
        with patch("urllib.request.urlopen", side_effect=server.urlopen):
            return md.ensure_model("m.onnx", quiet=True, dest_dir=self.tmp.name)

    def _content(self):
        with open(self.target, "rb") as handle:
            return handle.read()

    def test_dropped_connection_is_resumed(self):
        # The friend's failure: the connection drops at ~90% of the file.
        server = _Server([9000])
        self.assertEqual(self._ensure(server), self.target)
        self.assertEqual(server.ranges, [0, 9000])
        self.assertEqual(self._content(), PAYLOAD)
        self.assertFalse(os.path.exists(self.target + ".part"))

    def test_several_drops_still_finish(self):
        server = _Server([3000, 0, 2500, 4000])
        self.assertEqual(self._ensure(server), self.target)
        self.assertEqual(server.ranges, [0, 3000, 3000, 5500, 9500])
        self.assertEqual(self._content(), PAYLOAD)

    def test_gives_up_after_all_attempts_but_keeps_partial(self):
        server = _Server([1000] + [0] * md.DOWNLOAD_ATTEMPTS)
        self.assertIsNone(self._ensure(server))
        self.assertEqual(len(server.ranges), md.DOWNLOAD_ATTEMPTS)
        self.assertEqual(os.path.getsize(self.target + ".part"), 1000)
        # "Try again" in the installer continues from there.
        self.assertEqual(self._ensure(_Server([])), self.target)
        self.assertEqual(self._content(), PAYLOAD)

    def test_complete_partial_is_finalised_without_downloading(self):
        with open(self.target + ".part", "wb") as handle:
            handle.write(PAYLOAD)
        server = _Server([])
        self.assertEqual(self._ensure(server), self.target)
        self.assertEqual(server.ranges, [])

    def test_oversized_partial_is_discarded_and_restarted(self):
        with open(self.target + ".part", "wb") as handle:
            handle.write(PAYLOAD + b"junk")
        server = _Server([])
        self.assertEqual(self._ensure(server), self.target)
        self.assertEqual(server.ranges, [0])
        self.assertEqual(self._content(), PAYLOAD)

    def test_server_ignoring_range_restarts_cleanly(self):
        with open(self.target + ".part", "wb") as handle:
            handle.write(PAYLOAD[:4000])

        def no_range(request, context=None, timeout=None):
            return _Response(0)  # 200 with the whole file

        with patch("urllib.request.urlopen", side_effect=no_range):
            path = md.ensure_model("m.onnx", quiet=True, dest_dir=self.tmp.name)
        self.assertEqual(path, self.target)
        self.assertEqual(self._content(), PAYLOAD)


if __name__ == "__main__":
    unittest.main()
