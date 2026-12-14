"""Layout of the per-hop store on synthetic frontend output, including windows near the start of a row.

The expected ranges are written from the layout's definition (a window ends at its step and reaches
back `FRAMES` steps; before the first step the history is zero), not derived from the module.
"""

import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from .. import hop_layout
from ..feature_identity import HOP_STORAGE_PROJECTION, STORAGE_PROJECTION
from ..intake.profile import IntakeError

FRAMES = 25
DIMENSIONS = 4


def step_vectors(count):
    """A distinct nonzero vector per step, so a wrong or shifted step shows in every value."""
    return (np.arange(1, count + 1, dtype=np.float32)[:, None] * 10
            + np.arange(DIMENSIONS, dtype=np.float32)[None, :])


def frontend_windows(vectors):
    """The windows the frontend emits: window `k` is steps `k - FRAMES + 1 .. k`, zero rows before step 0."""
    padded = np.concatenate((np.zeros((FRAMES - 1, DIMENSIONS), np.float32), vectors))
    return np.stack([padded[k:k + FRAMES] for k in range(len(vectors))])


class StoredRangeTest(unittest.TestCase):
    CASES = {
        "windows far from the start": ([66, 67], (42, 68)),
        "one window far from the start": ([40], (16, 41)),
        "window whose history starts exactly at step 0": ([FRAMES - 1], (0, FRAMES)),
        "window reaching before step 0": ([3, 5], (0, 6)),
        "first step": ([0], (0, 1)),
        "indices not sorted": ([70, 66, 68], (42, 71)),
    }

    def test_range_of_the_steps_a_row_stores(self):
        for name, (indices, expected) in self.CASES.items():
            with self.subTest(name):
                self.assertEqual(hop_layout.stored_hop_range(indices, FRAMES), expected)

    def test_a_row_without_eligible_windows_is_refused(self):
        with self.assertRaises(IntakeError) as raised:
            hop_layout.stored_hop_range([], FRAMES)
        self.assertEqual(str(raised.exception), "hop_layout_row")

    def test_payload_bytes_are_the_stored_float32_vectors(self):
        self.assertEqual(hop_layout.stored_hop_bytes([66, 67], FRAMES, DIMENSIONS), 26 * DIMENSIONS * 4)


class RowHopsTest(unittest.TestCase):
    def test_hops_are_the_step_vectors_of_the_stored_range_in_float32(self):
        vectors = step_vectors(80)
        for name, (indices, (first, stop)) in StoredRangeTest.CASES.items():
            with self.subTest(name):
                stored = hop_layout.row_hops(frontend_windows(vectors), indices, FRAMES)
                self.assertEqual(stored.dtype, np.float32)
                self.assertTrue(np.array_equal(stored, vectors[first:stop]))

    def test_stored_hops_rebuild_the_windows_including_zero_history(self):
        vectors = step_vectors(80)
        windows = frontend_windows(vectors)
        for indices in ([3, 5], [0], [FRAMES - 1], [30, 31, 32]):
            with self.subTest(indices=indices):
                stored = hop_layout.row_hops(windows, indices, FRAMES)
                first, _ = hop_layout.stored_hop_range(indices, FRAMES)
                for index in indices:
                    rebuilt = np.zeros((FRAMES, DIMENSIONS), np.float32)
                    for slot in range(FRAMES):
                        step = index - (FRAMES - 1) + slot
                        if step >= first:
                            rebuilt[slot] = stored[step - first]
                    self.assertTrue(np.array_equal(rebuilt, windows[index]))

    def test_an_eligible_step_past_the_emitted_windows_is_refused(self):
        with self.assertRaises(IntakeError) as raised:
            hop_layout.row_hops(frontend_windows(step_vectors(10)), [10], FRAMES)
        self.assertEqual(str(raised.exception), "hop_layout_row")


LAYOUT = {"projection": HOP_STORAGE_PROJECTION, "dtype": "float32", "hop_dimensions": DIMENSIONS,
          "window_hops": FRAMES}


def origin_of(projection, layout=None):
    origin = {"receipt_identity": {"implementation": {"storage_projection": projection}}}
    if layout is not None:
        origin["store_layout"] = layout
    return origin


class StoredArrayBytesTest(unittest.TestCase):
    def test_the_size_is_that_of_the_npy_file_numpy_writes_for_the_stored_hops(self):
        for name, (indices, _) in StoredRangeTest.CASES.items():
            with self.subTest(name):
                stream = io.BytesIO()
                np.save(stream, hop_layout.row_hops(frontend_windows(step_vectors(80)), indices, FRAMES),
                        allow_pickle=False)
                self.assertEqual(hop_layout.stored_array_bytes(indices, FRAMES, DIMENSIONS), len(stream.getvalue()))

    def test_the_size_is_the_payload_plus_a_header_of_a_multiple_of_64_bytes(self):
        header = hop_layout.stored_array_bytes([66, 67], FRAMES, DIMENSIONS) - 26 * DIMENSIONS * 4
        self.assertEqual((header % 64, header > 0), (0, True))


class DeclaredLayoutTest(unittest.TestCase):
    def declared(self, origin):
        return hop_layout.declared_layout(origin, "declared")

    def test_a_per_hop_origin_declares_its_layout(self):
        self.assertEqual(self.declared(origin_of(HOP_STORAGE_PROJECTION, dict(LAYOUT))), LAYOUT)

    def test_a_packed_origin_declares_none(self):
        self.assertIsNone(self.declared(origin_of(STORAGE_PROJECTION)))
        self.assertEqual(hop_layout.layout_description(None), {"projection": STORAGE_PROJECTION})
        self.assertEqual(hop_layout.layout_description(LAYOUT), LAYOUT)

    def test_every_other_combination_is_refused_with_the_callers_reason(self):
        cases = {
            "per-hop without a layout": origin_of(HOP_STORAGE_PROJECTION),
            "packed with a layout": origin_of(STORAGE_PROJECTION, dict(LAYOUT)),
            "unknown projection": origin_of("foreign_layout", dict(LAYOUT)),
            "layout of the other projection": origin_of(HOP_STORAGE_PROJECTION, {**LAYOUT, "projection": STORAGE_PROJECTION}),
            "float64": origin_of(HOP_STORAGE_PROJECTION, {**LAYOUT, "dtype": "float64"}),
            "zero vector length": origin_of(HOP_STORAGE_PROJECTION, {**LAYOUT, "hop_dimensions": 0}),
            "boolean window length": origin_of(HOP_STORAGE_PROJECTION, {**LAYOUT, "window_hops": True}),
            "extra member": origin_of(HOP_STORAGE_PROJECTION, {**LAYOUT, "note": "x"}),
            "missing member": origin_of(HOP_STORAGE_PROJECTION, {"projection": HOP_STORAGE_PROJECTION}),
            "no implementation": {"receipt_identity": {}},
            "not a document": None,
        }
        for name, origin in cases.items():
            with self.subTest(name), self.assertRaises(IntakeError) as raised:
                self.declared(origin)
            self.assertEqual(str(raised.exception), "declared")

    def test_the_layout_must_be_the_profiles_window_of_its_embedding_vectors(self):
        profile = SimpleNamespace(frames=FRAMES, dimensions=DIMENSIONS)
        hop_layout.require_profile_layout(None, profile, "profile")
        hop_layout.require_profile_layout(dict(LAYOUT), profile, "profile")
        for other in ({**LAYOUT, "hop_dimensions": DIMENSIONS + 1}, {**LAYOUT, "window_hops": FRAMES - 1}):
            with self.subTest(other), self.assertRaises(IntakeError) as raised:
                hop_layout.require_profile_layout(other, profile, "profile")
            self.assertEqual(str(raised.exception), "profile")


class RowArrayTest(unittest.TestCase):
    INDICES = [30, 31, 32]

    def row(self, array):
        stream = io.BytesIO()
        np.save(stream, array, allow_pickle=False)
        return {"indices": self.INDICES, "array": {"bytes": len(stream.getvalue())}}

    def hops(self):
        return hop_layout.row_hops(frontend_windows(step_vectors(80)), self.INDICES, FRAMES)

    def test_a_row_pins_the_size_of_its_per_hop_array(self):
        hop_layout.require_row_array_sizes(dict(LAYOUT), [self.row(self.hops())], "size")
        windows = np.zeros((3, FRAMES, DIMENSIONS), np.float32)
        with self.assertRaises(IntakeError) as raised:
            hop_layout.require_row_array_sizes(dict(LAYOUT), [self.row(windows)], "size")
        self.assertEqual(str(raised.exception), "size")

    def test_a_packed_store_pins_nothing_by_layout(self):
        hop_layout.require_row_array_sizes(None, [{"indices": self.INDICES, "array": {"bytes": 1}}], "size")

    def test_the_header_of_a_stored_array_is_read_without_its_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hops.npy"
            np.save(path, self.hops(), allow_pickle=False)
            self.assertEqual(hop_layout.array_header(path), ((27, DIMENSIONS), np.dtype(np.float32), False))
            hop_layout.require_array_layout(dict(LAYOUT), path, self.INDICES, "header")

    def test_an_array_of_another_shape_dtype_or_order_than_the_layout_gives_is_refused(self):
        hops = self.hops()
        cases = {
            "windows": np.zeros((3, FRAMES, DIMENSIONS), np.float32),
            "one vector short": hops[:-1],
            "float64": hops.astype(np.float64),
            "column-major": np.asfortranarray(hops),
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, array in cases.items():
                path = Path(directory) / (name + ".npy")
                np.save(path, array, allow_pickle=False)
                with self.subTest(name), self.assertRaises(IntakeError) as raised:
                    hop_layout.require_array_layout(dict(LAYOUT), path, self.INDICES, "header")
                self.assertEqual(str(raised.exception), "header")

    def test_a_file_that_is_not_an_npy_array_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not-an-array.npy"
            path.write_bytes(b"not an array" * 20)
            with self.assertRaises(IntakeError) as raised:
                hop_layout.array_header(path)
            self.assertEqual(str(raised.exception), "hop_layout_array")
            with self.assertRaises(IntakeError) as raised:
                hop_layout.array_header(Path(directory) / "missing.npy")
            self.assertEqual(str(raised.exception), "hop_layout_array")

    def test_a_packed_store_has_no_per_hop_header_to_check(self):
        hop_layout.require_array_layout(None, "/nonexistent/array.npy", self.INDICES, "header")


if __name__ == "__main__":
    unittest.main()
