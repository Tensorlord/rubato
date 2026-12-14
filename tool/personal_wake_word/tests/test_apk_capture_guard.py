"""The APK guard on synthetic APKs: a dex with a capture marker fails, a clean one passes, markers elsewhere do not count.

An APK here is a zip with the entries the test names; dex bytes are arbitrary text around the marker.
"""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from .. import apk_capture_guard as guard

CLEAN_DEX = b"dex\n035\0Lio/github/tensorlord/rubato/WakeStreamTap;\0Lio/github/tensorlord/rubato/OpenWakeWordChannel;"


class ApkGuardTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def apk(self, entries):
        path = self.directory / "app.apk"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in entries.items():
                archive.writestr(name, data)
        return path

    def run_guard(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = guard.main([str(argument) for argument in argv])
        return status, out.getvalue(), err.getvalue()

    def test_a_clean_release_apk_passes_although_it_keeps_the_no_op_object(self):
        apk = self.apk({"classes.dex": CLEAN_DEX, "classes2.dex": CLEAN_DEX})

        status, out, _ = self.run_guard(apk)

        self.assertEqual(0, status)
        self.assertIn("no wake-stream capture marker", out)

    def test_each_marker_in_any_dex_fails_the_apk(self):
        for marker in (b"Lio/github/tensorlord/rubato/WakeStreamCaptureService;", b"wake_stream_capture", b"pcm_sha256"):
            with self.subTest(marker=marker):
                apk = self.apk({"classes.dex": CLEAN_DEX, "classes3.dex": CLEAN_DEX + b"\0" + marker})

                status, out, err = self.run_guard(apk)

                self.assertEqual(1, status)
                self.assertIn("classes3.dex", out)
                self.assertIn("contains wake-stream capture code", err)

    def test_a_marker_outside_the_dex_files_is_not_capture_code(self):
        apk = self.apk({"classes.dex": CLEAN_DEX, "assets/notes.txt": b"wake_stream_capture"})

        status, _, _ = self.run_guard(apk)

        self.assertEqual(0, status)

    def test_an_archive_without_dex_is_not_judged(self):
        apk = self.apk({"assets/notes.txt": b"nothing"})

        status, _, err = self.run_guard(apk)

        self.assertEqual(2, status)
        self.assertIn("no classes*.dex", err)

    def test_the_positive_control_needs_the_markers_to_be_present(self):
        debug = self.apk({"classes.dex": CLEAN_DEX + b"WakeStreamCaptureService"})
        self.assertEqual(0, self.run_guard("--require-markers", debug)[0])

        blind = self.apk({"classes.dex": CLEAN_DEX})
        status, _, err = self.run_guard("--require-markers", blind)
        self.assertEqual(1, status)
        self.assertIn("cannot tell", err)


if __name__ == "__main__":
    unittest.main()
