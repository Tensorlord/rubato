"""Source custody within one process: each source file is read whole and hashed once, and a changed one is refused."""
import hashlib
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock
import wave

import numpy as np

from tool.dataset_batch import custody
from tool.dataset_batch.runtime import verify_inputs
from tool.dataset_batch.sources import prepare_source, verify_catalog_bindings


MONO_16K_PARAMS = (1, 2, 16000, 0, "NONE", "not compressed")
STEREO_48K_PARAMS = (2, 2, 48000, 0, "NONE", "not compressed")
HASH_READ_BYTES = 64
# Long before any check: a file last written then has settled.
SETTLED_SECONDS = 3600
RESAMPLING = {"window": "kaiser", "beta": 5.0, "padtype": "constant", "cval": 0.0}


def recording(directory, name, params, pcm, settled=True):
    path = Path(directory) / name
    with wave.open(str(path), "wb") as stream:
        stream.setparams(params)
        stream.writeframes(np.array(pcm, dtype="<i2").tobytes())
    if settled:
        past = time.time() - SETTLED_SECONDS
        os.utime(path, (past, past))
    content = path.read_bytes()
    return path, {"path": str(path), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def interval_row(binding, start, end):
    """The row of the reviewed interval [start, end) of a mono 16 kHz recording."""
    name = "interval-%d-%d" % (start, end)
    return {"id": name, "base_id": name, "role": "positive", "provider": "owner", "lineage": [], "aliases": [],
            "source": binding,
            "preparation": {"operation": "native_interval", "native_interval": [start, end], "max_source_bytes": 4096}}


def segment_row(binding, start, end):
    """The row of a background segment [start, end) of a stereo 48 kHz recording, resampled to 16 kHz."""
    name = "segment-%d-%d" % (start, end)
    return {"id": name, "base_id": name, "role": "background", "lineage": [], "aliases": [], "source": binding,
            "preparation": {"operation": "native_level_mono_resample", "native_interval": [start, end],
                            "max_source_bytes": 4096, "conversion": {"sample_rate": 16000, "resampling": RESAMPLING},
                            "channel_policy": "float64_arithmetic_mean", "gain_db": 0}}


def catalog_of(binding):
    return {"policy": {"limits": {"hash_read_bytes": HASH_READ_BYTES}}, "authority_bindings": [],
            "source_bindings": [binding]}


class SourceCustodyTests(unittest.TestCase):
    PCM = list(range(-400, 400, 8))
    STARTS = (0, 10, 30, 60)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def counted_hashes(self):
        """The SHA-256 hashers custody makes from now on (the hashing of the prepared audio is not custody's)."""
        patcher = mock.patch.object(custody, "hashlib", wraps=hashlib)
        self.addCleanup(patcher.stop)
        return patcher.start().sha256

    def test_each_source_is_read_and_hashed_once_per_process(self):
        _, binding = recording(self.directory, "reviewed.wav", MONO_16K_PARAMS, self.PCM)
        rows = [interval_row(binding, start, start + 20) for start in self.STARTS]
        hashes = self.counted_hashes()
        verify_catalog_bindings(catalog_of(binding))
        for _ in range(2):
            for row in rows:
                start, end = row["preparation"]["native_interval"]
                np.testing.assert_array_equal(prepare_source(row).pcm16, self.PCM[start:end])
        verify_catalog_bindings(catalog_of(binding))
        verify_inputs({"sources": [binding]}, {"limits": {"hash_read_bytes": HASH_READ_BYTES}})
        self.assertEqual(hashes.call_count, 1)

    def test_a_segment_read_from_a_checked_recording_equals_the_one_read_with_the_check(self):
        native = [[value, -value // 2] for value in range(-3000, 3000, 25)]
        _, binding = recording(self.directory, "background.wav", STEREO_48K_PARAMS, native)
        hashes = self.counted_hashes()
        # The first preparation reads the recording whole to check it; the second reads its interval only.
        checked, interval = (prepare_source(segment_row(binding, 48, 144)) for _ in range(2))
        self.assertEqual(hashes.call_count, 1)
        np.testing.assert_array_equal(interval.samples, checked.samples)
        self.assertEqual(interval.metadata, checked.metadata)

    def test_a_source_changed_after_its_check_is_refused_by_name(self):
        path, binding = recording(self.directory, "reviewed.wav", MONO_16K_PARAMS, self.PCM)
        rows = [interval_row(binding, start, start + 20) for start in self.STARTS]
        for row in rows:
            prepare_source(row)
        verify_catalog_bindings(catalog_of(binding))
        content = path.read_bytes()
        path.write_bytes(content[:-2] + b"\x01\x00")
        for row in rows:
            with self.subTest(row["id"]), self.assertRaisesRegex(ValueError, "^binding_hash_changed$"):
                prepare_source(row)
        with self.assertRaisesRegex(ValueError, "^catalog_source_or_authority_changed_replan$"):
            verify_catalog_bindings(catalog_of(binding))
        with self.assertRaisesRegex(ValueError, "^source_or_authority_changed: "):
            verify_inputs({"sources": [binding]}, {"limits": {"hash_read_bytes": HASH_READ_BYTES}})

    def test_a_source_written_just_before_its_check_is_hashed_on_every_use(self):
        _, binding = recording(self.directory, "reviewed.wav", MONO_16K_PARAMS, self.PCM, settled=False)
        hashes = self.counted_hashes()
        for row in [interval_row(binding, start, start + 20) for start in self.STARTS]:
            prepare_source(row)
        verify_catalog_bindings(catalog_of(binding))
        self.assertEqual(hashes.call_count, len(self.STARTS) + 1)


if __name__ == "__main__":
    unittest.main()
