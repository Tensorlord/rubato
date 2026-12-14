"""The PCM format every manifest declares follows the configured sample rate; the layout is fixed."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from . import frontend_geometry_test_config as CONFIG

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import acquire_public_negatives  # noqa: E402
from prepared_runtime.geometry import frontend_geometry, geometry_from_profiles  # noqa: E402

PACKAGED_PROFILES = PACKAGE / "intake" / "profiles.json"

# Prints `dataset.FORMAT` of a module tree that was imported while the profiles document was another one.
READ_FORMAT = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import prepared_runtime.geometry as geometry
geometry.PROFILES_PATH = Path(sys.argv[2])
if sys.argv[3] == "root":
    import dataset
else:
    import prepared_runtime.dataset as dataset
print(json.dumps(dataset.FORMAT))
"""


def other_rate_document():
    document = json.loads(PACKAGED_PROFILES.read_text(encoding="utf-8"))
    document["frontend"]["sample_rate_hz"] = CONFIG.NON_DEFAULT_SAMPLE_RATE_HZ
    return document


class ConfiguredAudioFormatTest(unittest.TestCase):
    def test_packaged_format_is_the_packaged_frontend_members(self):
        frontend = json.loads(PACKAGED_PROFILES.read_text(encoding="utf-8"))["frontend"]
        self.assertEqual({"encoding": CONFIG.NON_DEFAULT_AUDIO_FORMAT["encoding"],
                          "sample_rate": frontend["sample_rate_hz"], "channels": frontend["channels"],
                          "sample_width_bytes": frontend["sample_width_bytes"]},
                         frontend_geometry().audio_format)

    def test_another_configured_sample_rate_changes_only_the_rate(self):
        self.assertEqual(CONFIG.NON_DEFAULT_AUDIO_FORMAT,
                         geometry_from_profiles(other_rate_document()).audio_format)

    def test_both_dataset_modules_declare_the_configured_format(self):
        with tempfile.TemporaryDirectory() as directory:
            profiles = Path(directory) / "profiles.json"
            profiles.write_text(json.dumps(other_rate_document()), encoding="utf-8")
            for tree in ("root", "prepared"):
                with self.subTest(tree=tree):
                    run = subprocess.run([sys.executable, "-B", "-c", READ_FORMAT, str(PACKAGE), str(profiles), tree],
                                         capture_output=True, text=True, check=False)
                    self.assertEqual(0, run.returncode, run.stderr)
                    self.assertEqual(CONFIG.NON_DEFAULT_AUDIO_FORMAT, json.loads(run.stdout))

    def test_acquisition_converts_to_the_configured_format(self):
        commands = []
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(acquire_public_negatives, "FORMAT", CONFIG.NON_DEFAULT_AUDIO_FORMAT), \
                mock.patch.object(acquire_public_negatives, "run", lambda *command: commands.append(command)):
            acquire_public_negatives.convert(Path("source.flac"), Path(directory) / "converted.wav")
        (command,) = commands
        arguments = list(command)
        for flag, expected in (("-ac", "1"), ("-ar", str(CONFIG.NON_DEFAULT_SAMPLE_RATE_HZ)),
                               ("-c:a", CONFIG.NON_DEFAULT_AUDIO_FORMAT["encoding"])):
            with self.subTest(flag=flag):
                self.assertEqual(expected, arguments[arguments.index(flag) + 1])


if __name__ == "__main__":
    unittest.main()
