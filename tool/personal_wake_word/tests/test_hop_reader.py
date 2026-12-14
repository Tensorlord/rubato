"""The reader assembles a window from consecutive hops, equal bit for bit to the stored window of the other layout.

The expected windows are the frontend's (`frontend_windows` in `test_hop_layout`): window `k` is steps
`k - 24 .. k`, with zero rows before step 0. The reader is run on the arrays the two layouts store for the
same row and must deliver the same bytes. The opt-in test does the same on real stores.
"""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from .. import hop_layout
from ..feature_identity import HOP_STORAGE_PROJECTION, STORAGE_PROJECTION
from ..intake.profile import IntakeError
from ..training_sample import array_geometry, copy_window
from .test_hop_layout import DIMENSIONS, FRAMES, frontend_windows, step_vectors

ROW_STEPS = 80
# Where a row's eligible windows can end: at the row start (zero history), inside the history span, exactly
# one full window in, in the middle, and at the last emitted step.
EDGE_CASES = {
    "row start": [0, 1, 2],
    "inside the history span": [3, 5, 23],
    "first full window": [FRAMES - 1, FRAMES, FRAMES + 1],
    "middle": [30, 31, 40, 55],
    "row end": [ROW_STEPS - 3, ROW_STEPS - 2, ROW_STEPS - 1],
    "row start to row end": list(range(ROW_STEPS)),
    "only the last step": [ROW_STEPS - 1],
}


def plan_of(projection, frames=FRAMES, dimensions=DIMENSIONS):
    """What the reader reads of a plan: the origin's storage layout, the head input and the profile."""
    origin = {"receipt_identity": {"implementation": {"storage_projection": projection}}}
    return SimpleNamespace(config={"origin": origin}, head=SimpleNamespace(input_shape=(1, frames, dimensions)),
                           profile=SimpleNamespace(frames=frames, dimensions=dimensions))


def stored_windows(vectors, indices):
    """The row's array in today's layout: the frontend window of every eligible step."""
    return np.ascontiguousarray(frontend_windows(vectors)[indices])


def stored_hops(vectors, indices):
    """The row's array in the per-hop layout, written the way the producer writes it."""
    return hop_layout.row_hops(frontend_windows(vectors), indices, FRAMES)


class AssembledWindowTest(unittest.TestCase):
    def deliver(self, projection, array, indices, position):
        destination = np.full((FRAMES, DIMENSIONS), np.nan, np.float32)
        copy_window(plan_of(projection), {"indices": indices}, array, position, destination)
        return destination

    def test_assembled_windows_equal_stored_windows_bit_for_bit(self):
        vectors = step_vectors(ROW_STEPS)
        for name, indices in EDGE_CASES.items():
            windows, hops = stored_windows(vectors, indices), stored_hops(vectors, indices)
            for position in range(len(indices)):
                with self.subTest(name, step=indices[position]):
                    stored = self.deliver(STORAGE_PROJECTION, windows, indices, position)
                    assembled = self.deliver(HOP_STORAGE_PROJECTION, hops, indices, position)
                    self.assertEqual(assembled.tobytes(), stored.tobytes())
                    self.assertEqual(stored.tobytes(), frontend_windows(vectors)[indices[position]].tobytes())

    def test_assembly_from_mapped_arrays_equals_the_stored_windows(self):
        vectors = step_vectors(ROW_STEPS)
        indices = EDGE_CASES["row start"] + EDGE_CASES["middle"] + EDGE_CASES["row end"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hops.npy"
            np.save(path, stored_hops(vectors, indices), allow_pickle=False)
            mapped = np.load(path, mmap_mode="r", allow_pickle=False)
            try:
                for position, step in enumerate(indices):
                    assembled = self.deliver(HOP_STORAGE_PROJECTION, mapped, indices, position)
                    self.assertEqual(assembled.tobytes(), frontend_windows(vectors)[step].tobytes())
            finally:
                mapped._mmap.close()

    def test_a_window_reads_only_its_own_hops_in_one_slice(self):
        class Recording(np.ndarray):
            reads = []

            def __getitem__(self, key):
                Recording.reads.append(key)
                return super().__getitem__(key)

        vectors = step_vectors(ROW_STEPS)
        indices = [10, 40, 41]
        hops = stored_hops(vectors, indices).view(Recording)
        Recording.reads.clear()
        self.deliver(HOP_STORAGE_PROJECTION, hops, indices, 1)
        self.assertEqual(len(Recording.reads), 1)
        selected = range(*Recording.reads[0].indices(len(hops)))
        first, _ = hop_layout.stored_hop_range(indices, FRAMES)
        self.assertEqual([first + offset for offset in selected], list(range(40 - (FRAMES - 1), 41)))

    def test_history_before_the_row_start_is_zero_and_never_another_rows_hops(self):
        other_row = step_vectors(ROW_STEPS) + 1000
        row = step_vectors(ROW_STEPS)
        indices = [0, 4]
        window = self.deliver(HOP_STORAGE_PROJECTION, stored_hops(row, indices), indices, 1)
        self.assertTrue((window[:FRAMES - 5] == 0).all())
        self.assertTrue(np.array_equal(window[FRAMES - 5:], row[:5]))
        self.assertFalse(np.isin(window, other_row).any())

    def test_arrays_of_another_extent_are_refused(self):
        vectors = step_vectors(ROW_STEPS)
        indices = [30, 31, 32]
        hops = stored_hops(vectors, indices)
        for name, array in {"one hop short": hops[:-1], "one hop more": np.concatenate((hops, hops[:1])),
                            "whole row": vectors}.items():
            with self.subTest(name), self.assertRaises(IntakeError) as raised:
                self.deliver(HOP_STORAGE_PROJECTION, array, indices, 0)
            self.assertEqual(str(raised.exception), "hop_layout_window")

    def test_positions_outside_the_eligible_windows_are_refused(self):
        vectors = step_vectors(ROW_STEPS)
        indices = [30, 31, 32]
        hops = stored_hops(vectors, indices)
        for position in (-1, 3):
            with self.subTest(position), self.assertRaises(IntakeError) as raised:
                self.deliver(HOP_STORAGE_PROJECTION, hops, indices, position)
            self.assertEqual(str(raised.exception), "hop_layout_window")


class ArrayGeometryTest(unittest.TestCase):
    def test_stored_windows_have_one_window_per_eligible_step(self):
        row = {"indices": [30, 31, 32]}
        self.assertEqual(array_geometry(plan_of(STORAGE_PROJECTION), row), (3, FRAMES, DIMENSIONS))

    def test_per_hop_arrays_have_one_vector_per_stored_step(self):
        for name, indices in EDGE_CASES.items():
            with self.subTest(name):
                shape = array_geometry(plan_of(HOP_STORAGE_PROJECTION), {"indices": indices})
                self.assertEqual(shape, stored_hops(step_vectors(ROW_STEPS), indices).shape)

    def test_an_unknown_storage_layout_is_refused(self):
        with self.assertRaises(IntakeError) as raised:
            array_geometry(plan_of("foreign_layout"), {"indices": [30]})
        self.assertEqual(str(raised.exception), "sample_storage_projection")

    def test_a_head_input_that_is_not_the_profiles_window_is_refused_for_per_hop_arrays(self):
        plan = plan_of(HOP_STORAGE_PROJECTION)
        plan.head = SimpleNamespace(input_shape=(1, FRAMES - 1, DIMENSIONS))
        with self.assertRaises(IntakeError) as raised:
            array_geometry(plan, {"indices": [30]})
        self.assertEqual(str(raised.exception), "sample_feature_tensor")


PARITY_STORE_VARIABLE = "PER_HOP_PARITY_STORE_DIRECTORY"
PARITY_WINDOWS = 1000
PARITY_SEED = 20261122


def receipts_by_row(directory):
    """`{row_id: (receipt, array path)}` of the pairs in one store directory."""
    rows = {}
    for path in sorted(Path(directory).glob("*.json")):
        receipt = json.loads(path.read_bytes())
        rows[receipt["metadata"]["row_id"]] = (receipt, path.with_suffix(".npy"))
    return rows


@unittest.skipUnless(os.environ.get(PARITY_STORE_VARIABLE),
                     "set " + PARITY_STORE_VARIABLE + " to a directory with windows/ and hops/ stores of the same rows")
class RealStoreParityTest(unittest.TestCase):
    """Windows assembled from a real per-hop store equal the stored windows of the packed-window store of the same rows."""

    def test_sampled_windows_equal_the_packed_windows_bit_for_bit(self):
        root = Path(os.environ[PARITY_STORE_VARIABLE])
        windows, hops = receipts_by_row(root / "windows"), receipts_by_row(root / "hops")
        self.assertTrue(hops, "the per-hop store holds no rows")
        self.assertEqual(set(hops) - set(windows), set(), "per-hop rows missing from the packed-window store")
        population = [(row_id, position) for row_id in sorted(hops)
                      for position in range(len(hops[row_id][0]["stored_indices"]))]
        self.assertGreaterEqual(len(population), PARITY_WINDOWS)
        rng = np.random.Generator(np.random.PCG64(PARITY_SEED))
        sample = [population[int(i)] for i in rng.choice(len(population), PARITY_WINDOWS, replace=False)]
        for row_id, position in sample:
            hop_receipt, hop_path = hops[row_id]
            window_receipt, window_path = windows[row_id]
            indices = hop_receipt["stored_indices"]
            self.assertEqual(indices, window_receipt["stored_indices"], row_id)
            stored = np.load(window_path, mmap_mode="r", allow_pickle=False)
            mapped = np.load(hop_path, mmap_mode="r", allow_pickle=False)
            try:
                frames, dimensions = stored.shape[1:]
                plan = plan_of(HOP_STORAGE_PROJECTION, frames, dimensions)
                self.assertEqual(mapped.shape, array_geometry(plan, {"indices": indices}), row_id)
                assembled = np.empty((frames, dimensions), np.float32)
                copy_window(plan, {"indices": indices}, mapped, position, assembled)
                self.assertEqual(assembled.tobytes(), np.asarray(stored[position]).tobytes(), (row_id, position))
            finally:
                stored._mmap.close()
                mapped._mmap.close()


if __name__ == "__main__":
    unittest.main()
