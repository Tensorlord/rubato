"""The phrase-end band of the personal sampler and the phrase spans document it draws from.

The rule: a draw that lands on a record of a listed negative kind takes a window that
ends `end <= t <= end + cap` after the row's phrase end with the configured share, otherwise one of the record's other
windows, each uniformly; `cap` is the profile's positive-window cap (12,800 samples, 10 hops of 1,280). Bands below are
worked out by hand from that rule. The draw without the option is restated in `reference_draws` from the documented
class -> category -> record -> window rule, without importing the sampler.
"""

from collections import Counter
from copy import deepcopy
import hashlib
import json
from math import sqrt
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from .. import training_data as data_source
from ..intake.profile import IntakeError
from ..intake.tests.support import profile
from ..intake.typed_metadata import NEGATIVE_KINDS
from ..issued_training import _issued_row_plans
from ..phrase_end_band import apply_phrase_end_band, phrase_spans_document, write_phrase_spans
from ..training_sample import SAMPLE_MAXIMUM_METADATA_BYTES, _row_plans
from .class_balance_cases import EPOCH, HOP, SEED, sampler, synthetic_index

CAPPED_PROFILE = "continuous_history_train"
UNCAPPED_PROFILE = "history_train"
CAP = 12800
DRAWS = 20000
REASON = "sample_sampler_authority"
# (record id, label, negative kind, stored windows); the window of index k ends at (k + 1) * 1280.
RECORDS = (("near-miss-a", 0, "near_miss", 20), ("near-miss-b", 0, "near_miss", 24),
           ("near-miss-c", 0, "near_miss", 20), ("keyboard-a", 0, "keyboard", 6), ("positive-a", 1, None, 7),
           ("positive-b", 1, None, 4))
# The index of each record's first stored window; 0 when not listed. A real row stores its windows from the end of
# the 33-window feature warmup on, so its first stored window (position 0) ends at hop 34, not hop 1.
FIRST_INDICES = {"near-miss-c": 33}
# near-miss-a: the phrase ends at 7,680 = hop 6, so windows ending 7,680 .. 20,480 (positions 5 to 15).
# near-miss-b: the phrase ends at 8,000, between hops; windows ending 8,960 .. 20,800 are positions 6 to 15.
# near-miss-c: stored windows end at 43,520 .. 67,840 (hops 34 to 53); the phrase ends at 51,500, so windows ending
# 52,480 .. 64,000 (hops 41 to 50) are positions 7 to 16. Taken as hop indices the band would start 33 windows later.
WINDOWS = {row_id: windows for row_id, _, _, windows in RECORDS}
SPANS = {"near-miss-a": [2560, 7680], "near-miss-b": [3000, 8000], "near-miss-c": [45000, 51500],
         "keyboard-a": [0, 1280]}
BANDS = {"near-miss-a": [5, 16], "near-miss-b": [6, 16], "near-miss-c": [7, 17]}
CATEGORIES = {"near_miss": 0.3, "keyboard": 0.3}
MANIFEST_SHA256 = "d" * 64


def banded_sampler(shares=None, draws=DRAWS):
    settings = sampler(positive_mass=0.4, negative_mass=0.6, categories=CATEGORIES, draws=draws)
    settings["phrase_end_band_shares"] = {"near_miss": 0.5} if shares is None else shares
    return settings


def index(records=RECORDS):
    return synthetic_index(records, first_indices=FIRST_INDICES)


def plans(settings, spans=SPANS, profile_id=CAPPED_PROFILE, records=RECORDS):
    selected = profile(profile_id)
    return apply_phrase_end_band(_row_plans(index(records), selected, settings), settings, spans, selected, REASON)


def draws_of(settings, row_plans):
    config = {"purpose": "personal_training", "sampler": settings, "schedule": {"epochs": 1}}
    return list(data_source.personal_training_draws(SimpleNamespace(config=config,
                                                                    report={"row_plans": row_plans}), EPOCH))


def reference_draws(rows, categories, positive_mass, count):
    """The documented draw: a stratum (categories in kind order, positives last) with probability mass / total,
    then a record and a window, each a uniform integer of one PCG64 stream seeded by SeedSequence([seed, epoch]).
    Equal probabilities take the uniform integer the original two-class sampler took."""
    total = positive_mass + sum(categories.values())
    strata = [([row for row in rows if row["label"] == 0 and row["group"].get("negative_kind") == kind],
               categories[kind] / total) for kind in NEGATIVE_KINDS if kind in categories]
    strata.append(([row for row in rows if row["label"] == 1], positive_mass / total))
    probabilities = [probability for _, probability in strata]
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, EPOCH])))
    result = []
    for _ in range(count):
        if len(set(probabilities)) == 1:
            members = strata[int(generator.integers(len(strata)))][0]
        else:
            members = strata[int(generator.choice(len(strata), p=probabilities))][0]
        row = members[int(generator.integers(len(members)))]
        position = int(generator.integers(len(row["eligible_ends"])))
        result.append([row["id"], position, row["eligible_ends"][position]])
    return result


def in_band(draw):
    end = SPANS[draw.row_id][1]
    return end <= draw.emitted_end <= end + CAP


class WithoutTheOptionTest(unittest.TestCase):
    def test_the_categorised_draws_are_those_of_the_documented_rule(self):
        settings = sampler(positive_mass=0.4, negative_mass=0.6, categories=CATEGORIES, draws=2000)
        row_plans = plans(settings)
        expected = reference_draws(row_plans, CATEGORIES, 0.4, 2000)
        self.assertEqual([[draw.row_id, draw.position, draw.emitted_end] for draw in draws_of(settings, row_plans)],
                         expected)

    def test_the_uncategorised_draws_need_no_group_and_refuse_a_band(self):
        # The draw of an uncategorised sampler reads no `group` of a row plan (class balance); the option is absent.
        settings = sampler(positive_mass=0.4, negative_mass=0.6, draws=2000)
        row_plans = plans(settings)
        without_groups = [{key: value for key, value in plan.items() if key != "group"} for plan in row_plans]
        self.assertEqual(draws_of(settings, without_groups), draws_of(settings, row_plans))
        without_groups[0]["phrase_end_band"] = [0, 1]
        with self.assertRaisesRegex(IntakeError, "^sampler_phrase_end_band_rows$"):
            draws_of(settings, without_groups)

    def test_spans_change_no_row_plan_of_a_sampler_without_the_option(self):
        settings = sampler(positive_mass=0.4, negative_mass=0.6, categories=CATEGORIES)
        self.assertEqual(plans(settings), _row_plans(index(), profile(CAPPED_PROFILE), settings))


class BandTest(unittest.TestCase):
    def test_each_row_of_a_listed_kind_states_its_band_and_no_other_row_does(self):
        self.assertEqual({plan["id"]: plan.get("phrase_end_band") for plan in plans(banded_sampler())},
                         {**BANDS, "keyboard-a": None, "positive-a": None, "positive-b": None})

    def test_the_band_receives_the_configured_share_of_the_kinds_draws(self):
        for share in (0.5, 0.8, 0.2):
            settings = banded_sampler({"near_miss": share})
            draws = draws_of(settings, plans(settings))
            near_miss = [draw for draw in draws if draw.row_id.startswith("near-miss")]
            with self.subTest(share=share):
                tolerance = 5 * sqrt(share * (1 - share) / len(near_miss))
                self.assertAlmostEqual(sum(map(in_band, near_miss)) / len(near_miss), share, delta=tolerance)

    def test_the_category_shares_stay_the_configured_masses(self):
        draws = draws_of(banded_sampler(), plans(banded_sampler()))
        counts = Counter(draw.row_id.split("-")[0] for draw in draws)
        tolerance = 5 * sqrt(0.25 / len(draws))
        self.assertAlmostEqual(counts["near"] / len(draws), 0.3, delta=tolerance)
        self.assertAlmostEqual(counts["keyboard"] / len(draws), 0.3, delta=tolerance)

    def test_every_window_inside_and_outside_the_band_is_drawn_and_nothing_else(self):
        draws = draws_of(banded_sampler(), plans(banded_sampler()))
        for row_id, (first, stop) in BANDS.items():
            windows = WINDOWS[row_id]
            positions = {draw.position for draw in draws if draw.row_id == row_id}
            with self.subTest(row=row_id):
                self.assertEqual(positions, set(range(windows)))
                self.assertTrue(all(first <= draw.position < stop
                                    for draw in draws if draw.row_id == row_id and in_band(draw)))

    def test_the_draw_reports_the_stored_window_end_of_its_position(self):
        for draw in draws_of(banded_sampler(draws=500), plans(banded_sampler())):
            self.assertEqual(draw.emitted_end, (FIRST_INDICES.get(draw.row_id, 0) + draw.position + 1) * HOP)



class BandRefusalTest(unittest.TestCase):
    """Each refusal is the valid banded case with one change."""

    def test_the_valid_case_is_planned(self):
        self.assertEqual(len(plans(banded_sampler())), len(RECORDS))

    def test_a_row_of_a_listed_kind_without_a_span_fails_closed(self):
        spans = {key: value for key, value in SPANS.items() if key != "near-miss-b"}
        with self.assertRaisesRegex(IntakeError, "^sampler_phrase_span_missing$"):
            plans(banded_sampler(), spans=spans)

    def test_a_profile_without_a_positive_window_cap_has_no_band(self):
        with self.assertRaisesRegex(IntakeError, "^sampler_phrase_end_band_profile$"):
            plans(banded_sampler(), profile_id=UNCAPPED_PROFILE)

    def test_a_band_without_a_window_or_with_every_window_is_refused(self):
        cases = {"after the last window": [0, 30000], "covers every window": [0, 1]}
        for name, span in cases.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^sampler_phrase_end_band_empty$"):
                records = (("near-miss-a", 0, "near_miss", 10 if name == "covers every window" else 20),
                           *RECORDS[1:])
                plans(banded_sampler(), spans={**SPANS, "near-miss-a": span}, records=records)

    def test_shares_outside_the_open_unit_interval_or_off_the_categories_are_refused(self):
        cases = {"zero": {"near_miss": 0}, "one": {"near_miss": 1}, "negative": {"near_miss": -0.5},
                 "text": {"near_miss": "0.5"}, "boolean": {"near_miss": True}, "empty": {},
                 "kind without a category mass": {"near_miss": 0.5, "music": 0.5}, "not an object": 0.5}
        for name, shares in cases.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, f"^{REASON}$"):
                plans(banded_sampler(shares))

    def test_draws_need_the_band_exactly_on_the_rows_of_listed_kinds(self):
        without_bands = _row_plans(index(), profile(CAPPED_PROFILE), banded_sampler())
        with self.assertRaisesRegex(IntakeError, "^sampler_phrase_end_band_rows$"):
            draws_of(banded_sampler(), without_bands)
        unlisted = sampler(positive_mass=0.4, negative_mass=0.6, categories=CATEGORIES)
        with self.assertRaisesRegex(IntakeError, "^sampler_phrase_end_band_rows$"):
            draws_of(unlisted, plans(banded_sampler()))


def manifest_item(row_id, span):
    return {"id": row_id, "attributes": {"foreground_span": span, "voice": "v"}}


def spans_inputs():
    """A manifest whose items state spans, and an index of it with two negatives, a background alone and a positive."""
    items = [manifest_item("near-miss-a", [2560, 7680]), manifest_item("background-a", None),
             manifest_item("positive-a", [4000, 20000]), manifest_item("speech-a", [100, 900]),
             manifest_item("not-in-the-index", [1, 2])]
    manifest = {"selection": {"items": items}}
    data = json.dumps(manifest).encode()
    rows = [{"id": "near-miss-a", "label": 0}, {"id": "background-a", "label": 0},
            {"id": "positive-a", "label": 1}, {"id": "speech-a", "label": 0}]
    index = {"admission": {"manifest_sha256": hashlib.sha256(data).hexdigest()}, "rows": rows}
    return manifest, data, index


class PhraseSpansDocumentTest(unittest.TestCase):
    def test_the_spans_of_the_indexs_negatives_that_state_one_bound_to_the_manifest(self):
        manifest, data, index = spans_inputs()
        document = phrase_spans_document(manifest, hashlib.sha256(data).hexdigest(), index)
        self.assertEqual(document, {"kind": "phrase-spans", "version": 1,
                                    "producer_manifest_sha256": hashlib.sha256(data).hexdigest(),
                                    "spans": {"near-miss-a": [2560, 7680], "speech-a": [100, 900]}})

    def test_an_index_of_another_manifest_is_refused(self):
        manifest, _, index = spans_inputs()
        with self.assertRaisesRegex(IntakeError, "^phrase_spans_manifest_binding$"):
            phrase_spans_document(manifest, "e" * 64, index)

    def test_a_negative_the_manifest_does_not_hold_is_refused(self):
        manifest, data, index = spans_inputs()
        index["rows"].append({"id": "unknown", "label": 0})
        with self.assertRaisesRegex(IntakeError, "^phrase_spans_row_unknown$"):
            phrase_spans_document(manifest, hashlib.sha256(data).hexdigest(), index)

    def test_the_command_writes_a_new_file_once(self):
        manifest, data, index = spans_inputs()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_bytes(data)
            (root / "index.json").write_text(json.dumps(index), encoding="utf-8")
            output = root / "phrase-spans.json"
            summary = write_phrase_spans(root / "manifest.json", root / "index.json", output)
            written = output.read_bytes()
            self.assertEqual(summary["sha256"], hashlib.sha256(written).hexdigest())
            self.assertEqual(json.loads(written)["spans"], {"near-miss-a": [2560, 7680], "speech-a": [100, 900]})
            with self.assertRaises(FileExistsError):
                write_phrase_spans(root / "manifest.json", root / "index.json", output)


class IssuedRoutePlansTest(unittest.TestCase):
    """The issued route reads the document from its hashed binding and checks its manifest."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name).resolve() / "phrase-spans.json"
        self.document = {"kind": "phrase-spans", "version": 1, "producer_manifest_sha256": MANIFEST_SHA256,
                         "spans": deepcopy(SPANS)}
        self.path.write_text(json.dumps(self.document), encoding="utf-8")

    def config(self, **changes):
        config = {"sampler": banded_sampler(), "limits": {"metadata_bytes": SAMPLE_MAXIMUM_METADATA_BYTES},
                  "training_identity": {"producer_manifest_sha256": MANIFEST_SHA256},
                  "phrase_spans": {"path": str(self.path), "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}}
        config.update(changes)
        return config

    def issued(self, config):
        return _issued_row_plans(index(), profile(CAPPED_PROFILE), config)

    def test_the_bound_document_gives_the_bands(self):
        self.assertEqual({plan["id"]: plan["phrase_end_band"] for plan in self.issued(self.config())
                          if "phrase_end_band" in plan}, BANDS)

    def test_a_document_changed_after_binding_is_refused(self):
        config = self.config()
        self.path.write_text(json.dumps({**self.document, "spans": {**SPANS, "near-miss-a": [0, 9000]}}),
                             encoding="utf-8")
        with self.assertRaisesRegex(IntakeError, "^start_binding_drift$"):
            self.issued(config)

    def test_a_document_of_another_producer_manifest_is_refused(self):
        with self.assertRaisesRegex(IntakeError, "^phrase_spans_manifest_binding$"):
            self.issued(self.config(training_identity={"producer_manifest_sha256": "e" * 64}))

    def test_a_malformed_document_is_refused(self):
        self.path.write_text(json.dumps({**self.document, "spans": {"near-miss-a": [9000, 7680]}}), encoding="utf-8")
        with self.assertRaisesRegex(IntakeError, "^phrase_spans_document$"):
            self.issued(self.config())


if __name__ == "__main__":
    unittest.main()
