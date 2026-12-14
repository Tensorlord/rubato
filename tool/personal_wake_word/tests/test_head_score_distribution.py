"""Score distribution summary: expectations are worked out by hand from small logit lists."""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tool.personal_wake_word.prepared_runtime import head_export, head_score_distribution as distribution
from tool.personal_wake_word.prepared_runtime import head_stage_harness
from tool.personal_wake_word.prepared_runtime.contract import ContractError
from . import head_export_cases as cases
from . import head_export_test_config as CONFIG
from . import head_store_cases as stores
from .head_store_cases import NEGATIVE, POSITIVE, record

TENSORFLOW_INSTALLED = importlib.util.find_spec("tensorflow") is not None


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.asarray(values, dtype=np.float64)))


def entry(label, logits, first_index=0):
    logits = np.asarray(logits, dtype=np.float64)
    return {"label": label, "index": np.arange(first_index, first_index + len(logits)),
            "logit": logits, "score": sigmoid(logits)}


def build_windows():
    """Two positive records and two negative records; the first negative window of 'n1' is in warmup."""
    return {"p1": entry(1, [5.0, 6.0, -1.0]), "p2": entry(1, [4.0, 7.0]),
            "n1": entry(0, [9.0, 1.0, -2.0, -3.0]), "n2": entry(0, [0.5, -4.0, -5.0], first_index=2)}


def summarize(windows=None, **changes):
    arguments = {"warmup_steps": 1, "percentiles": [0, 50, 100], "rates": [0.0, 0.25]}
    arguments.update(changes)
    return distribution.summarize_distribution(windows or build_windows(), **arguments)


class SummaryTest(unittest.TestCase):
    def test_counts_and_percentiles(self):
        result = summarize()
        self.assertEqual(result["records"], {"positive": 2, "negative": 2})
        self.assertEqual(result["positive"]["windows"], 5)
        self.assertEqual(result["negative_all_windows"]["windows"], 7)
        # n1 loses index 0 only; n2 starts at index 2, so nothing of it is dropped
        self.assertEqual(result["negative_after_warmup"]["windows"], 6)
        self.assertEqual(result["positive"]["logit_percentiles"], {"0": -1.0, "50": 5.0, "100": 7.0})

    def test_operating_point_allows_at_most_the_rate_of_negative_windows(self):
        # negative logits after warmup, descending: 1.0, 0.5, -2.0, -3.0, -4.0, -5.0 (6 windows)
        none_allowed, quarter_allowed = summarize()["operating_points_on_negative_after_warmup"]
        self.assertEqual(none_allowed["threshold_logit"], 1.0)
        self.assertEqual(none_allowed["negative_windows_above"], 0)
        self.assertEqual(none_allowed["positive_windows_above"], 4)  # 5, 6, 4, 7 are above 1.0; -1.0 is not
        self.assertEqual(none_allowed["positive_records_with_any_window_above"], 2)
        # floor(0.25 * 6) = 1 window may activate, so the boundary is the second highest logit
        self.assertEqual(quarter_allowed["threshold_logit"], 0.5)
        self.assertEqual(quarter_allowed["negative_windows_above"], 1)
        self.assertEqual(quarter_allowed["negative_records_with_any_window_above"], 1)
        self.assertAlmostEqual(quarter_allowed["threshold_score_of_boundary_window"], float(sigmoid(0.5)))

    def test_saturated_scores_are_counted_and_logits_still_rank(self):
        windows = {"p": entry(1, [40.0, 30.0]), "n": entry(0, [-120.0, -110.0, 35.0])}
        for stored in windows.values():  # the exported model returns float32 scores
            stored["score"] = stored["score"].astype(np.float32).astype(np.float64)
        result = summarize(windows, warmup_steps=0, rates=[0.0])
        self.assertEqual(result["positive"]["score_exactly_one"], 2)
        self.assertEqual(result["negative_all_windows"]["score_exactly_zero"], 2)
        point = result["operating_points_on_negative_after_warmup"][0]
        self.assertEqual(point["threshold_logit"], 35.0)
        self.assertEqual(point["positive_windows_above"], 1)  # only 40 is strictly above 35

    def test_one_change_refusals(self):
        with self.assertRaisesRegex(ContractError, "score_distribution_class_empty"):
            summarize({"p": entry(1, [1.0])})
        with self.assertRaisesRegex(ContractError, "score_distribution_rate"):
            summarize(rates=[1.5])
        with self.assertRaisesRegex(ContractError, "score_distribution_class_empty"):
            summarize(warmup_steps=10)  # every negative window is inside the warmup region


class RowSelectionTest(unittest.TestCase):
    def rows(self):
        return [{"id": f"r{number:02d}", "label": number % 2} for number in range(20)]

    def test_evenly_spaced_and_sorted_by_id(self):
        chosen = distribution.select_rows(list(reversed(self.rows())), 1, 5)
        self.assertEqual([row["id"] for row in chosen], ["r01", "r05", "r09", "r13", "r17"])

    def test_all_rows_when_no_count_and_refusal_when_too_many(self):
        self.assertEqual(len(distribution.select_rows(self.rows(), 0, None)), 10)
        with self.assertRaisesRegex(ContractError, "score_distribution_row_count"):
            distribution.select_rows(self.rows(), 0, 11)


class StoreReadingTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_aggregate_matches_an_independent_computation_and_files_are_untouched(self):
        (self.root / "b.npy").write_bytes(b"two")
        (self.root / "a.json").write_bytes(b"one!")
        stamp = (self.root / "a.json").stat().st_mtime_ns
        lines = "".join(f"{name}\t{len(data)}\t{hashlib.sha256(data).hexdigest()}\n"
                        for name, data in (("a.json", b"one!"), ("b.npy", b"two")))
        self.assertEqual(distribution.store_aggregate_sha256(self.root), hashlib.sha256(lines.encode()).hexdigest())
        self.assertEqual((self.root / "a.json").stat().st_mtime_ns, stamp)

    def test_row_windows_are_hash_checked_and_shape_checked_against_the_profile_shape(self):
        shape = (1, 3, 2)  # a made-up profile shape: nothing in the module fixes it
        windows = np.arange(12, dtype=np.float32).reshape(2, 3, 2) + 1
        path = self.root / "row.npy"
        np.save(path, windows)
        data = path.read_bytes()
        row = {"array": {"relative": "row.npy", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()},
               "indices": [7, 8]}
        np.testing.assert_array_equal(distribution.read_row_windows(self.root, row, shape, None), windows)
        wrong_hash = {**row, "array": {**row["array"], "sha256": "0" * 64}}
        with self.assertRaisesRegex(ContractError, "score_distribution_array_hash"):
            distribution.read_row_windows(self.root, wrong_hash, shape, None)
        with self.assertRaisesRegex(ContractError, "score_distribution_array_layout"):
            distribution.read_row_windows(self.root, {**row, "indices": [7]}, shape, None)
        with self.assertRaisesRegex(ContractError, "score_distribution_array_layout"):
            distribution.read_row_windows(self.root, row, (1, 4, 2), None)


class PerHopStoreReadingTest(unittest.TestCase):
    """A per-hop store holds one vector per stored step of a row; the windows are the frontend's, assembled from them."""

    FRAMES, DIMENSIONS = 4, 3
    LAYOUT = {"projection": "per_hop_float32", "dtype": "float32", "hop_dimensions": DIMENSIONS, "window_hops": FRAMES}
    SHAPE = (1, FRAMES, DIMENSIONS)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def vectors(self, steps):
        return (np.arange(1, steps + 1, dtype=np.float32)[:, None] * 10
                + np.arange(self.DIMENSIONS, dtype=np.float32)[None, :])

    def store(self, indices, *, name="a", steps=9, mutate=None):
        """The one row of a per-hop store: its record, its index row and the store root."""
        stored = stores.hop_record("row", POSITIVE, self.vectors(steps), indices, self.FRAMES)
        if mutate is not None:
            stored["stored"] = mutate(stored["stored"])
        store_root, dataset_root = stores.write_store(self.root / name, [stored], layout=self.LAYOUT)
        index = json.loads((dataset_root / "index.json").read_text(encoding="utf-8"))
        return stored, index["rows"][0], store_root

    def test_windows_are_assembled_from_the_hops_of_the_row_including_the_zero_history(self):
        for name, indices in {"at the row start": [0, 1, 2], "inside the history span": [2, 3, 4],
                              "after it": [5, 6, 7, 8], "one window": [6]}.items():
            with self.subTest(name):
                stored, row, store_root = self.store(indices, name=name)
                windows = distribution.read_row_windows(store_root, row, self.SHAPE, self.LAYOUT)
                np.testing.assert_array_equal(windows, stored["windows"])
                self.assertEqual(windows.dtype, np.float32)

    def test_the_first_window_of_a_row_that_starts_at_step_zero_has_zero_history(self):
        _, row, store_root = self.store([0, 1])
        windows = distribution.read_row_windows(store_root, row, self.SHAPE, self.LAYOUT)
        np.testing.assert_array_equal(windows[0], np.vstack([np.zeros((3, 3)), self.vectors(1)]))

    def test_an_array_of_another_extent_or_content_is_refused(self):
        not_finite = np.float32("nan")
        for name, mutate in {"one hop short": lambda hops: hops[:-1],
                             "one hop more": lambda hops: np.vstack([hops, hops[:1]]),
                             "float64": lambda hops: hops.astype(np.float64),
                             "not finite": lambda hops: np.vstack([[not_finite] * self.DIMENSIONS, hops[1:]])}.items():
            with self.subTest(name):
                _, row, store_root = self.store([4, 5, 6], name=name, mutate=mutate)
                with self.assertRaisesRegex(ContractError, "score_distribution_array_layout"):
                    distribution.read_row_windows(store_root, row, self.SHAPE, self.LAYOUT)

    def test_a_layout_that_is_not_the_profile_window_is_refused(self):
        _, row, store_root = self.store([4, 5, 6])
        for shape in ((1, self.FRAMES + 1, self.DIMENSIONS), (1, self.FRAMES, self.DIMENSIONS + 1)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ContractError, "score_distribution_array_layout"):
                distribution.read_row_windows(store_root, row, shape, self.LAYOUT)

    def test_the_hash_of_the_array_is_checked_before_its_layout(self):
        _, row, store_root = self.store([4, 5, 6])
        with self.assertRaisesRegex(ContractError, "score_distribution_array_hash"):
            distribution.read_row_windows(store_root, {**row, "array": {**row["array"], "sha256": "0" * 64}},
                                          self.SHAPE, self.LAYOUT)


class IssuedLayoutTest(unittest.TestCase):
    PER_HOP = {"projection": "per_hop_float32", "dtype": "float32", "hop_dimensions": 96, "window_hops": 25}

    def index(self, projection, layout=None):
        origin = {"receipt_identity": {"implementation": {"storage_projection": projection}}}
        if layout is not None:
            origin["store_layout"] = layout
        return json.dumps({"origin": origin, "rows": [{"id": "r"}]}).encode()

    def test_the_origin_decides_which_layout_the_store_has(self):
        self.assertEqual(distribution.issued_rows_and_layout(self.index("eligible_packed_float32")),
                         ([{"id": "r"}], None))
        self.assertEqual(distribution.issued_rows_and_layout(self.index("per_hop_float32", self.PER_HOP)),
                         ([{"id": "r"}], self.PER_HOP))

    def test_each_single_change_to_a_valid_declaration_is_refused(self):
        for name, document in {
                "per-hop store without its layout": self.index("per_hop_float32"),
                "layout beside the packed projection": self.index("eligible_packed_float32", self.PER_HOP),
                "foreign projection": self.index("foreign_layout"),
                "layout of another dtype": self.index("per_hop_float32", {**self.PER_HOP, "dtype": "float64"}),
                "layout with an extra member": self.index("per_hop_float32", {**self.PER_HOP, "stride": 1}),
                "no origin": json.dumps({"rows": []}).encode()}.items():
            with self.subTest(name), self.assertRaisesRegex(ContractError, "score_distribution_store_layout"):
                distribution.issued_rows_and_layout(document)


class StoreCacheDirectoryTest(unittest.TestCase):
    def rows(self, directory="store"):
        def pair(name):
            return {"relative": f"{directory}/{name}", "bytes": 1, "sha256": "0" * 64}

        return [{"id": f"r{number}", "label": number % 2, "array": pair(f"k{number}.npy"), "receipt": pair(f"k{number}.json")}
                for number in range(3)]

    def test_the_index_names_the_directory_in_either_store_layout(self):
        for directory in ("store", "provider/cache"):
            with self.subTest(directory=directory):
                self.assertEqual(distribution.store_cache_directory(self.rows(directory)), directory)

    def test_a_row_without_a_receipt_is_still_placed_by_its_array(self):
        rows = self.rows()
        del rows[1]["receipt"]
        self.assertEqual(distribution.store_cache_directory(rows), "store")

    def test_each_single_change_to_a_valid_index_is_refused(self):
        def changed(change):
            rows = self.rows()
            change(rows)
            return rows

        def move(rows):
            rows[2]["receipt"]["relative"] = "elsewhere/k2.json"

        def absolute(rows):
            rows[0]["array"]["relative"] = "/store/k0.npy"

        def parent_traversal(rows):
            rows[0]["array"]["relative"] = "store/../k0.npy"

        def flat(rows):
            rows[0]["array"]["relative"] = "k0.npy"

        def no_array(rows):
            del rows[0]["array"]

        def not_text(rows):
            rows[0]["array"]["relative"] = 7

        self.assertEqual(distribution.store_cache_directory(self.rows()), "store")
        for name, change in {"a second directory": move, "an absolute path": absolute, "a parent traversal": parent_traversal,
                             "no directory": flat, "a row without an array": no_array, "a non-text path": not_text}.items():
            with self.subTest(name), self.assertRaisesRegex(ContractError, "score_distribution_store_layout"):
                distribution.store_cache_directory(changed(change))
        with self.assertRaisesRegex(ContractError, "score_distribution_store_layout"):
            distribution.store_cache_directory([])


@unittest.skipUnless(TENSORFLOW_INSTALLED, "TensorFlow is not installed on this host; this runs on the training VM")
class StageChainTest(unittest.TestCase):
    """Window selection, export and score distribution through the stage harness on a ``store_transfer`` layout."""

    WARMUP = 2
    SELECTED = 4

    def test_selection_export_and_scoring_agree_with_the_independent_oracle_on_either_store_layout(self):
        for per_hop in (False, True):
            with self.subTest(per_hop=per_hop):
                self.chain(per_hop)

    def chain(self, per_hop):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            stage = root / "stage"
            stage.mkdir(mode=0o700)
            profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
            arrays = stores.varied_weights(profile)
            if per_hop:  # the same window counts, built from the vectors of each row's steps (zero history at the start)
                frames, dimensions = profile.input_shape[1:]
                steps = np.random.default_rng(stores.SEED).normal(size=(7, dimensions)).astype(np.float32)
                records = [stores.hop_record("p1", POSITIVE, steps[:4], range(4), frames),
                           stores.hop_record("p2", POSITIVE, steps[2:7], range(3), frames),
                           stores.hop_record("n1", NEGATIVE, steps[:6] + 1, range(6), frames),
                           stores.hop_record("n2", NEGATIVE, steps - 1, range(3, 7), frames)]
                layout = stores.per_hop_layout(profile)
            else:
                windows = stores.varied_windows(profile, 17)
                records = [record("p1", POSITIVE, windows[:4]), record("p2", POSITIVE, windows[4:7]),
                           record("n1", NEGATIVE, windows[7:13]), record("n2", NEGATIVE, windows[13:], first_index=3)]
                layout = None
            store_root, dataset_root = stores.write_store(root, records, layout=layout)
            profile_path = cases.write_profile_file(CONFIG.THIRD_WINDOW_COUNT, root / "profile.json")
            checkpoint = cases.write_personal_checkpoint(profile, stage / "checkpoint.npz", arrays)
            data = ["--profile", profile_path, "--checkpoint", checkpoint]
            reader = ["--dataset-root", dataset_root, "--store-root", store_root]

            def run(*arguments):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(head_stage_harness.main(["--stage-root", str(stage), *map(str, arguments)]), 0)

            run("select-windows", *data, *reader, "--output-dir", stage / "windows",
                "--window-count", self.SELECTED, "--warmup-steps", self.WARMUP)
            run("export", *data, "--windows", stage / "windows" / "windows.npy", "--output-dir", stage / "export")
            run("score", *data, *reader, "--classifier", stage / "export" / head_export.MODEL_FILE,
                "--output-dir", stage / "score", "--warmup-steps", self.WARMUP,
                "--percentiles", "50", "--false-activation-rates", "0")

            eligible = [(abs(stores.reference_logit(profile, arrays, window)), stored["id"], index)
                        for stored in records for window, index in zip(stored["windows"], stored["indices"])
                        if stored["label"] == POSITIVE or index >= self.WARMUP]
            wanted = sorted(eligible)[:self.SELECTED]
            chosen = json.loads((stage / "windows" / "window-selection.json").read_text(encoding="utf-8"))["selection"]
            self.assertEqual([(row["record_id"], row["index"]) for row in chosen],
                             [(record_id, index) for _, record_id, index in wanted])
            exported = json.loads((stage / "export" / head_export.REPORT_FILE).read_text(encoding="utf-8"))
            self.assertEqual(exported["representative_windows"], self.SELECTED)
            self.assertAlmostEqual(exported["logits"]["minimum_absolute_reference_logit"], wanted[0][0], places=6)
            self.assertAlmostEqual(exported["logits"]["maximum_absolute_reference_logit"], wanted[-1][0], places=6)

            summary = json.loads((stage / "score" / distribution.SUMMARY_FILE).read_text(encoding="utf-8"))
            lines = "".join(f"{path.name}\t{path.stat().st_size}\t{hashlib.sha256(path.read_bytes()).hexdigest()}\n"
                            for path in sorted((store_root / "store").iterdir()))
            self.assertEqual(summary["store"]["cache_directory"], "store")
            self.assertEqual(summary["store"]["aggregate_sha256_before"], hashlib.sha256(lines.encode()).hexdigest())
            self.assertTrue(summary["store"]["equal"])
            self.assertEqual(summary["windows_scored"], 17)
            after_warmup = [stores.reference_logit(profile, arrays, window)
                            for stored in records if stored["label"] == NEGATIVE
                            for window, index in zip(stored["windows"], stored["indices"]) if index >= self.WARMUP]
            block = summary["distribution"]
            self.assertEqual(block["negative_after_warmup"]["windows"], len(after_warmup))
            self.assertAlmostEqual(block["operating_points_on_negative_after_warmup"][0]["threshold_logit"],
                                   max(after_warmup), places=6)


if __name__ == "__main__":
    unittest.main()
