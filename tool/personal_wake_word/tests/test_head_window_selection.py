"""Window selection for head export: the lowest-margin eligible windows of an issued store.

Expected windows are worked out from ``head_export_cases.reference_score`` (the head's arithmetic in
float64), not from the module. No TensorFlow is needed.
"""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import unittest.mock

import numpy as np

from tool.personal_wake_word.prepared_runtime import (head_export, head_score_distribution,
                                                        head_window_selection as selection)
from tool.personal_wake_word.prepared_runtime.container_admission import PrivatePathPolicy
from tool.personal_wake_word.prepared_runtime.contract import ContractError
from . import head_export_cases as cases
from . import head_export_test_config as CONFIG
from . import head_store_cases as stores
from .head_store_cases import NEGATIVE, POSITIVE, record

UNGUARDED = PrivatePathPolicy(lambda path: path, lambda path: path)
WARMUP = 2


class SelectionCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        self.arrays = stores.varied_weights(self.profile)
        candidates = stores.varied_windows(self.profile, 12)
        margins = [abs(stores.reference_logit(self.profile, self.arrays, window)) for window in candidates]
        order = np.argsort(margins)
        self.ordered = [candidates[position] for position in order]
        self.ordered_margins = [margins[position] for position in order]
        self.assertEqual(len(set(self.ordered_margins)), len(self.ordered_margins), "closed form must not tie")
        self.zero_window = np.zeros_like(self.ordered[0])
        # The globally lowest margin sits in a negative warmup window and the all-zero window is
        # a positive one: both must be skipped. Names are record id and stored window index.
        o = self.ordered
        self.records = [
            record("n1", NEGATIVE, [o[0], o[5], o[7], o[9]]),
            record("p1", POSITIVE, [o[1], o[3], o[6], o[8]]),
            record("p2", POSITIVE, [o[2], self.zero_window, o[10]]),
            record("n2", NEGATIVE, [o[4], o[11]], first_index=5),
        ]
        # every eligible window, in ascending margin order
        self.expected = [("p1", 0, o[1]), ("p2", 0, o[2]), ("p1", 1, o[3]), ("n2", 5, o[4]), ("p1", 2, o[6]),
                         ("n1", 2, o[7]), ("p1", 3, o[8]), ("n1", 3, o[9]), ("p2", 2, o[10]), ("n2", 6, o[11])]

    def write_store(self):
        """The valid store, written once per test."""
        if not hasattr(self, "_store"):
            self._store = stores.write_store(self.directory, self.records)
        return self._store

    def rows(self, dataset_root):
        return self.rows_and_layout(dataset_root)[0]

    def rows_and_layout(self, dataset_root):
        return head_score_distribution.issued_rows_and_layout((dataset_root / "index.json").read_bytes())


class LowestMarginWindowsTest(SelectionCase):
    def select(self, **changes):
        store_root, dataset_root = self.write_store()
        arguments = {"count": 1, "warmup_steps": WARMUP}
        arguments.update(changes)
        return selection.lowest_margin_windows(self.profile, self.arrays, store_root, *self.rows_and_layout(dataset_root),
                                               **arguments)

    def test_keeps_the_lowest_margin_eligible_windows_in_ascending_order(self):
        for count in (1, 4, len(self.expected)):
            with self.subTest(count=count):
                windows, chosen = self.select(count=count)
                wanted = self.expected[:count]
                self.assertEqual([(row["record_id"], row["index"]) for row in chosen],
                                 [(name, index) for name, index, _ in wanted])
                np.testing.assert_array_equal(windows, np.stack([window for _, _, window in wanted]))
                self.assertEqual([row["label"] for row in chosen],
                                 [POSITIVE if name.startswith("p") else NEGATIVE for name, _, _ in wanted])
                for row, (_, _, window) in zip(chosen, wanted):
                    self.assertAlmostEqual(row["logit"], stores.reference_logit(self.profile, self.arrays, window), places=9)

    def test_negative_warmup_windows_and_all_zero_windows_are_not_chosen(self):
        windows, chosen = self.select(count=len(self.expected))
        self.assertNotIn(("n1", 0), [(row["record_id"], row["index"]) for row in chosen])
        self.assertNotIn(("p2", 1), [(row["record_id"], row["index"]) for row in chosen])
        self.assertTrue(np.all(np.any(windows != 0, axis=(1, 2))))

    def test_a_shorter_warmup_lets_the_lowest_margin_negative_window_in(self):
        _, chosen = self.select(warmup_steps=0)
        self.assertEqual((chosen[0]["record_id"], chosen[0]["index"]), ("n1", 0))

    def test_refusals_change_one_thing(self):
        eligible = len(self.expected)
        _, valid = self.select(count=eligible)  # the valid counterpart: every eligible window
        self.assertEqual(len(valid), eligible)
        for name, changes, reason in (("not enough eligible windows", {"count": eligible + 1}, "head_window_selection_too_few"),
                                      ("zero count", {"count": 0}, "head_window_selection_count"),
                                      ("over the export bound", {"count": head_export.MAXIMUM_REPRESENTATIVE_WINDOWS + 1},
                                       "head_window_selection_count"),
                                      ("negative warmup", {"warmup_steps": -1}, "head_window_selection_count")):
            with self.subTest(name), self.assertRaisesRegex(ContractError, reason):
                self.select(**changes)


class StoreWindowScoresTest(SelectionCase):
    def scored(self, **changes):
        store_root, dataset_root = self.write_store()
        arguments = {"warmup_steps": WARMUP}
        arguments.update(changes)
        return list(selection.store_window_scores(self.profile, self.arrays, store_root,
                                                  *self.rows_and_layout(dataset_root), **arguments))

    def test_yields_one_entry_per_row_in_id_order_with_the_reference_logits_of_the_eligible_windows(self):
        entries = self.scored()
        self.assertEqual([entry.row["id"] for entry in entries], ["n1", "n2", "p1", "p2"])
        # eligible: positives all but the zero window, negatives from the warmup step on (n2 starts at stored index 5)
        self.assertEqual([entry.indices.tolist() for entry in entries], [[2, 3], [5, 6], [0, 1, 2, 3], [0, 2]])
        for entry in entries:
            self.assertEqual(entry.windows.shape, (len(entry.indices), *self.profile.input_shape[1:]))
            np.testing.assert_array_equal(entry.logits, head_export.reference_logits(self.profile, self.arrays, entry.windows))
            for logit, window in zip(entry.logits, entry.windows):
                self.assertAlmostEqual(logit, stores.reference_logit(self.profile, self.arrays, window), places=9)

    def test_a_row_without_an_eligible_window_is_still_yielded_empty(self):
        entries = {entry.row["id"]: entry for entry in self.scored(warmup_steps=10)}
        self.assertEqual(entries["n1"].indices.tolist(), [])
        self.assertEqual(entries["n1"].logits.shape, (0,))
        self.assertEqual(entries["p1"].indices.tolist(), [0, 1, 2, 3])

    def test_rows_are_streamed_one_read_at_a_time(self):
        store_root, dataset_root = self.write_store()
        reads = []
        original = selection.read_row_windows

        def counting(root, row, shape, layout):
            reads.append(row["id"])
            return original(root, row, shape, layout)

        iterator = selection.store_window_scores(self.profile, self.arrays, store_root, *self.rows_and_layout(dataset_root),
                                                 warmup_steps=WARMUP)
        with unittest.mock.patch.object(selection, "read_row_windows", counting):
            next(iterator)
            self.assertEqual(reads, ["n1"])
            next(iterator)
            self.assertEqual(reads, ["n1", "n2"])

    def test_a_negative_warmup_is_refused(self):
        with self.assertRaisesRegex(ContractError, "head_window_selection_count"):
            self.scored(warmup_steps=-1)


class RunTest(SelectionCase):
    def setUp(self):
        super().setUp()
        self.profile_path = cases.write_profile_file(CONFIG.THIRD_WINDOW_COUNT, self.directory / "profile.json")
        self.checkpoint = cases.write_personal_checkpoint(self.profile, self.directory / "checkpoint.npz", self.arrays)
        self.output = self.directory / "selected"

    def command(self, store_root, dataset_root, *extra, output=None):
        return ["--profile", str(self.profile_path), "--checkpoint", str(self.checkpoint),
                "--dataset-root", str(dataset_root), "--store-root", str(store_root),
                "--output-dir", str(output or self.output), "--window-count", "4", "--warmup-steps", str(WARMUP), *extra]

    def run_main(self, argv, policy=UNGUARDED):
        with contextlib.redirect_stdout(io.StringIO()):
            return selection.main(argv, path_policy=policy)

    def test_writes_windows_the_export_accepts_in_either_store_layout(self):
        for layout in (stores.STORE_CACHE_DIRECTORY, stores.FIRST_STORE_CACHE_DIRECTORY):
            with self.subTest(layout=layout):
                root = self.directory / layout.replace("/", "-")
                root.mkdir()
                store_root, dataset_root = stores.write_store(root, self.records, cache_directory=layout)
                output = root / "selected"
                self.assertEqual(self.run_main(self.command(store_root, dataset_root, output=output)), 0)
                loaded = head_export.load_representative_windows(self.profile, output / selection.WINDOWS_FILE)
                np.testing.assert_array_equal(loaded, np.stack([window for _, _, window in self.expected[:4]]))
                report = json.loads((output / selection.SELECTION_FILE).read_text(encoding="utf-8"))
                self.assertEqual(report["inputs"]["cache_directory"], layout)
                self.assertEqual([(row["record_id"], row["index"]) for row in report["selection"]],
                                 [(name, index) for name, index, _ in self.expected[:4]])
                self.assertEqual(report["rows_read"], 4)
                self.assertEqual(sorted(path.name for path in output.iterdir()),
                                 [selection.SELECTION_FILE, selection.WINDOWS_FILE])

    def test_row_subset_reads_only_the_chosen_rows(self):
        store_root, dataset_root = self.write_store()
        argv = self.command(store_root, dataset_root, "--positive-rows", "1", "--negative-rows", "1")
        self.run_main(argv)
        report = json.loads((self.output / selection.SELECTION_FILE).read_text(encoding="utf-8"))
        # evenly spaced from the id-sorted rows: the first positive (p1) and the first negative (n1)
        self.assertEqual({row["record_id"] for row in report["selection"]}, {"p1", "n1"})
        self.assertEqual(report["rows_read"], 2)

    def test_an_existing_output_is_refused_and_left_alone(self):
        store_root, dataset_root = self.write_store()
        self.output.mkdir()
        (self.output / selection.WINDOWS_FILE).write_bytes(b"kept")
        with self.assertRaisesRegex(ContractError, "head_window_selection_output_exists"):
            self.run_main(self.command(store_root, dataset_root))
        self.assertEqual([path.name for path in self.output.iterdir()], [selection.WINDOWS_FILE])
        self.assertEqual((self.output / selection.WINDOWS_FILE).read_bytes(), b"kept")

    def test_the_path_policy_guards_checkpoint_and_output_before_the_store_is_read(self):
        seen = []

        def refuse(path):
            seen.append(("output", Path(path)))
            raise ContractError("path_policy_refused")

        policy = PrivatePathPolicy(lambda path: seen.append(("input", Path(path))) or path, refuse)
        with self.assertRaisesRegex(ContractError, "path_policy_refused"):
            self.run_main(self.command(self.directory / "missing-store", self.directory / "missing-dataset"), policy)
        self.assertEqual(seen, [("input", self.checkpoint), ("output", self.output)])
        self.assertFalse(self.output.exists())

    def test_a_changed_array_and_a_mixed_layout_are_refused(self):
        store_root, dataset_root = self.write_store()
        array_file = next((store_root / stores.STORE_CACHE_DIRECTORY).glob("*.npy"))
        original = array_file.read_bytes()
        array_file.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ContractError, "score_distribution_array_hash"):
            self.run_main(self.command(store_root, dataset_root))
        self.assertFalse(self.output.exists())
        array_file.write_bytes(original)
        index = self.rows(dataset_root)
        index[0]["array"]["relative"] = "elsewhere/" + index[0]["array"]["relative"].split("/")[-1]
        document = json.loads((dataset_root / "index.json").read_text(encoding="utf-8"))
        (dataset_root / "index.json").write_text(json.dumps({**document, "rows": index}), encoding="utf-8")
        with self.assertRaisesRegex(ContractError, "score_distribution_store_layout"):
            self.run_main(self.command(store_root, dataset_root))
        self.assertFalse(self.output.exists())


class WindowScoresRunTest(SelectionCase):
    """The ``window-scores`` command: every eligible window of the store, scored, as one record and one array file."""

    def setUp(self):
        super().setUp()
        self.profile_path = cases.write_profile_file(CONFIG.THIRD_WINDOW_COUNT, self.directory / "profile.json")
        self.checkpoint = cases.write_personal_checkpoint(self.profile, self.directory / "checkpoint.npz", self.arrays)
        self.output = self.directory / "scores"

    def command(self, store_root, dataset_root, *extra, output=None):
        return ["--profile", str(self.profile_path), "--checkpoint", str(self.checkpoint),
                "--dataset-root", str(dataset_root), "--store-root", str(store_root),
                "--output-dir", str(output or self.output), "--warmup-steps", str(WARMUP), *extra]

    def run_main(self, argv, policy=UNGUARDED):
        with contextlib.redirect_stdout(io.StringIO()):
            return selection.window_scores_main(argv, path_policy=policy)

    def written(self):
        record = json.loads((self.output / selection.WINDOW_SCORES_RECORD_FILE).read_text(encoding="utf-8"))
        with np.load(self.output / selection.WINDOW_SCORES_ARRAYS_FILE, allow_pickle=False) as arrays:
            return record, {name: arrays[name] for name in arrays.files}

    def test_writes_every_eligible_window_with_its_reference_logit(self):
        store_root, dataset_root = self.write_store()
        self.assertEqual(self.run_main(self.command(store_root, dataset_root)), 0)
        self.assertEqual(sorted(path.name for path in self.output.iterdir()),
                         sorted([selection.WINDOW_SCORES_ARRAYS_FILE, selection.WINDOW_SCORES_RECORD_FILE]))
        record, arrays = self.written()
        self.assertEqual(sorted(arrays), ["counts", "indices", "labels", "logits", "records"])
        self.assertEqual(arrays["records"].tolist(), ["n1", "n2", "p1", "p2"])
        self.assertEqual(arrays["labels"].tolist(), [NEGATIVE, NEGATIVE, POSITIVE, POSITIVE])
        self.assertEqual(arrays["counts"].tolist(), [2, 2, 4, 2])
        self.assertEqual(arrays["indices"].tolist(), [2, 3, 5, 6, 0, 1, 2, 3, 0, 2])
        o = self.ordered
        windows = np.stack([o[7], o[9], o[4], o[11], o[1], o[3], o[6], o[8], o[2], o[10]])
        # one batch here, one batch per row in the command: the last bit of a float64 sum may differ
        np.testing.assert_allclose(arrays["logits"], head_export.reference_logits(self.profile, self.arrays, windows),
                                   rtol=1e-12, atol=0)
        for logit, window in zip(arrays["logits"], windows):
            self.assertAlmostEqual(logit, stores.reference_logit(self.profile, self.arrays, window), places=9)
        self.assertEqual((record["rows_read"], record["window_count"]), (4, 10))

    def test_the_record_has_exactly_the_specified_members_and_digests(self):
        store_root, dataset_root = self.write_store()
        self.run_main(self.command(store_root, dataset_root))
        record, _ = self.written()
        self.assertEqual(set(record), {"kind", "version", "inputs", "store", "arrays", "warmup_steps", "rows_read",
                                       "window_count", "timing"})
        self.assertEqual((record["kind"], record["version"]), ("training-window-scores", 1))
        self.assertEqual(set(record["inputs"]), {"index_sha256", "checkpoint_sha256", "classifier_profile_sha256",
                                                 "cache_directory"})
        self.assertEqual(record["inputs"]["index_sha256"],
                         hashlib.sha256((dataset_root / "index.json").read_bytes()).hexdigest())
        self.assertEqual(record["inputs"]["checkpoint_sha256"], hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())
        self.assertEqual(record["inputs"]["cache_directory"], stores.STORE_CACHE_DIRECTORY)
        self.assertEqual(record["arrays"], {"file": selection.WINDOW_SCORES_ARRAYS_FILE, "sha256": hashlib.sha256(
            (self.output / selection.WINDOW_SCORES_ARRAYS_FILE).read_bytes()).hexdigest()})
        self.assertEqual(record["warmup_steps"], WARMUP)
        self.assertEqual(set(record["timing"]), {"scoring_seconds"})

    def test_the_store_digest_is_recorded_and_unchanged(self):
        store_root, dataset_root = self.write_store()
        cache = store_root / stores.STORE_CACHE_DIRECTORY
        before = head_score_distribution.store_aggregate_sha256(cache)
        self.run_main(self.command(store_root, dataset_root))
        record, _ = self.written()
        self.assertEqual(head_score_distribution.store_aggregate_sha256(cache), before)
        self.assertEqual(record["store"], {"aggregate_sha256_before": before, "aggregate_sha256_after": before,
                                           "equal": True})

    def test_a_store_that_changes_while_scoring_is_refused_and_nothing_is_written(self):
        store_root, dataset_root = self.write_store()
        digests = iter(["a" * 64, "b" * 64])
        with unittest.mock.patch.object(selection, "store_aggregate_sha256", lambda directory: next(digests)):
            with self.assertRaisesRegex(ContractError, "training_window_scores_store_changed"):
                self.run_main(self.command(store_root, dataset_root))
        self.assertFalse(self.output.exists())

    def test_row_subset_reads_only_the_chosen_rows(self):
        store_root, dataset_root = self.write_store()
        self.run_main(self.command(store_root, dataset_root, "--positive-rows", "1", "--negative-rows", "1"))
        record, arrays = self.written()
        self.assertEqual(arrays["records"].tolist(), ["n1", "p1"])
        self.assertEqual(record["rows_read"], 2)

    def test_an_existing_output_is_refused_and_left_alone(self):
        store_root, dataset_root = self.write_store()
        self.output.mkdir()
        (self.output / selection.WINDOW_SCORES_RECORD_FILE).write_bytes(b"kept")
        with self.assertRaisesRegex(ContractError, "training_window_scores_output_exists"):
            self.run_main(self.command(store_root, dataset_root))
        self.assertEqual([path.name for path in self.output.iterdir()], [selection.WINDOW_SCORES_RECORD_FILE])

    def test_the_path_policy_guards_checkpoint_and_output_before_the_store_is_read(self):
        seen = []

        def refuse(path):
            seen.append(("output", Path(path)))
            raise ContractError("path_policy_refused")

        policy = PrivatePathPolicy(lambda path: seen.append(("input", Path(path))) or path, refuse)
        with self.assertRaisesRegex(ContractError, "path_policy_refused"):
            self.run_main(self.command(self.directory / "missing-store", self.directory / "missing-dataset"), policy)
        self.assertEqual(seen, [("input", self.checkpoint), ("output", self.output)])
        self.assertFalse(self.output.exists())


class PerHopStoreTest(unittest.TestCase):
    """The same selection and scoring on a per-hop store: windows are assembled from each row's hops.

    Expected windows come from ``stores.hop_record`` (the frontend's definition of a window), and the logits of
    those windows from the independent float64 restatement of the head.
    """

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        self.arrays = stores.varied_weights(self.profile)
        self.frames, dimensions = self.profile.input_shape[1:]
        steps = np.random.default_rng(stores.SEED).normal(size=(40, dimensions)).astype(np.float32)
        # ends at the row start (zero history), inside the history span and past it; the negative starts after the warmup
        self.records = [stores.hop_record("n1", NEGATIVE, steps[:30], [0, 1, 5, 20, 29], self.frames),
                        stores.hop_record("p1", POSITIVE, steps[5:40], [0, 3, 11, 12, 34], self.frames),
                        stores.hop_record("p2", POSITIVE, steps[10:20], [9], self.frames)]
        self.layout = stores.per_hop_layout(self.profile)
        self.store_root, self.dataset_root = stores.write_store(self.directory, self.records, layout=self.layout)
        self.rows, self.declared = head_score_distribution.issued_rows_and_layout(
            (self.dataset_root / "index.json").read_bytes())

    def eligible(self):
        """(record id, index, window) of every eligible window in row id order, from the record definitions."""
        return [(stored["id"], index, window) for stored in sorted(self.records, key=lambda stored: stored["id"])
                for window, index in zip(stored["windows"], stored["indices"])
                if stored["label"] == POSITIVE or index >= WARMUP]

    def test_the_index_declares_the_per_hop_layout(self):
        self.assertEqual(self.declared, self.layout)

    def test_every_eligible_window_is_the_frontend_window_with_its_reference_logit(self):
        entries = list(selection.store_window_scores(self.profile, self.arrays, self.store_root, self.rows,
                                                     self.declared, warmup_steps=WARMUP))
        wanted = self.eligible()
        self.assertEqual([(entry.row["id"], index) for entry in entries for index in entry.indices.tolist()],
                         [(name, index) for name, index, _ in wanted])
        np.testing.assert_array_equal(np.concatenate([entry.windows for entry in entries]),
                                      np.stack([window for _, _, window in wanted]))
        for logit, (_, _, window) in zip(np.concatenate([entry.logits for entry in entries]), wanted):
            self.assertAlmostEqual(logit, stores.reference_logit(self.profile, self.arrays, window), places=9)

    def test_the_lowest_margin_windows_are_chosen_among_the_assembled_ones(self):
        windows, chosen = selection.lowest_margin_windows(self.profile, self.arrays, self.store_root, self.rows,
                                                          self.declared, count=4, warmup_steps=WARMUP)
        wanted = sorted(((abs(stores.reference_logit(self.profile, self.arrays, window)), name, index, window)
                         for name, index, window in self.eligible() if window.any()),
                        key=lambda item: item[:3])[:4]
        self.assertEqual([(row["record_id"], row["index"]) for row in chosen], [(name, index) for _, name, index, _ in wanted])
        np.testing.assert_array_equal(windows, np.stack([window for *_, window in wanted]))

    def test_the_commands_read_a_per_hop_store(self):
        profile_path = cases.write_profile_file(CONFIG.THIRD_WINDOW_COUNT, self.directory / "profile.json")
        checkpoint = cases.write_personal_checkpoint(self.profile, self.directory / "checkpoint.npz", self.arrays)
        common = ["--profile", str(profile_path), "--checkpoint", str(checkpoint), "--dataset-root", str(self.dataset_root),
                  "--store-root", str(self.store_root), "--warmup-steps", str(WARMUP)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(selection.main([*common, "--output-dir", str(self.directory / "selected"), "--window-count", "3"],
                                            path_policy=UNGUARDED), 0)
            self.assertEqual(selection.window_scores_main([*common, "--output-dir", str(self.directory / "scores")],
                                                          path_policy=UNGUARDED), 0)
        loaded = head_export.load_representative_windows(self.profile, self.directory / "selected" / selection.WINDOWS_FILE)
        self.assertEqual(loaded.shape, (3, *self.profile.input_shape[1:]))
        with np.load(self.directory / "scores" / selection.WINDOW_SCORES_ARRAYS_FILE, allow_pickle=False) as arrays:
            self.assertEqual(arrays["records"].tolist(), ["n1", "p1", "p2"])
            self.assertEqual(arrays["counts"].tolist(), [3, 5, 1])
            self.assertEqual(arrays["indices"].tolist(), [5, 20, 29, 0, 3, 11, 12, 34, 9])

    def test_an_array_of_the_wrong_extent_is_refused(self):
        array_path = self.store_root / self.rows[0]["array"]["relative"]
        hops = np.load(array_path)
        for name, changed in {"one hop short": hops[:-1], "one hop more": np.vstack([hops, hops[:1]])}.items():
            with self.subTest(name):
                np.save(array_path, changed)
                data = array_path.read_bytes()
                row = {**self.rows[0], "array": {**self.rows[0]["array"], "bytes": len(data),
                                                 "sha256": hashlib.sha256(data).hexdigest()}}
                with self.assertRaisesRegex(ContractError, "score_distribution_array_layout"):
                    list(selection.store_window_scores(self.profile, self.arrays, self.store_root, [row], self.declared,
                                                       warmup_steps=WARMUP))


if __name__ == "__main__":
    unittest.main()
