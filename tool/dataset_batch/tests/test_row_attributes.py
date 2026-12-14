"""Row attributes: every planned row states what training and analysis read about it.

Expectations come from the row attributes rule (what training and analysis read about a row) and from the
interfaces of the two consumers that read them (training observability and evaluation analysis):

- every rendered row has exactly the members `channel`, `context`, `background_id`, `background_level_dbfs`, `voice`,
  `text_id`, `text_group`, `text_family`, `split`, `split_group`, `foreground_span` and `privacy`, null where the row has no
  such fact;
- `foreground_span` is the first sample and the end of the phrase or foreground in the rendered file, so on builder rows
  it follows the placement, and after rendering it agrees with the receipt the renderer wrote;
- privacy is `public`, `synthetic` or `owner_private`, the class of the most private source of the row;
- a held-out positive is rendered self-contained: a mix whose phrase has a lead-in of at least the warmup plus one step,
  and a shorter lead-in is refused.

The sources are builders.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tool.dataset_batch.background_contexts import contexts_of
from tool.dataset_batch.channel_rows import expand_channel_rows
from tool.dataset_batch.cli import execute
from tool.dataset_batch.cohorts.negative_sets import additional_negatives
from tool.dataset_batch.row_attributes import (HELD_OUT_SPLITS, attach_row_attributes, check_row_attributes,
                                               foreground_span, minimum_lead_in, row_attributes, row_privacy,
                                               rows_per_text_family, validate_attributes_member)
from tool.dataset_batch.runtime import logical_rows
from tool.dataset_batch.selection import validate_preparation_rows
from tool.dataset_batch.source_route import (OWNER_PRIVATE, PHONE_MICROPHONE, PUBLIC_CORPUS, RECORDED_ROUTES, ROUTES,
                                             SYNTHETIC, SYNTHETIC_PRIVACY, most_private, privacy_of_route,
                                             source_privacy)
from tool.dataset_batch.tests import test_clean_context as clean
from tool.dataset_batch.tests import test_negative_sets as negative_sets
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.test_background_contexts import CONTEXT_FRAMES, PROFILE
from tool.dataset_batch.tests.test_channel_rows import ALL, contexts_config, routed, routed_catalog
from tool.personal_wake_word.intake.profile import load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE

# The rule's member list, written out here and not read from the code under test.
SPEC_MEMBERS = ("channel", "context", "background_id", "background_level_dbfs", "voice", "text_id", "text_group",
                "text_family", "split", "split_group", "foreground_span", "privacy")
PRIVACY_OF_SPEC = ("public", "synthetic", "owner_private")
INPUT_PROFILE = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
BACKGROUND_FRAMES, POSITIVE_FRAMES, CLIP_FRAMES, POSITIVE_TARGET = 100, 4, 20, [1, 3]
TEXT = {"id": "aaaa", "group": "train", "family": "wake_word_neighbours"}


def with_voices(data):
    """The routed catalog with a voice and a provider on every foreground, and a listed text on the first speech clip."""
    data = deepcopy(data)
    for row in data["positives"] + data["negative_foregrounds"]:
        row.update(voice="voice-" + row["id"], provider="test-source")
    first = next(row for row in data["negative_foregrounds"] if row["negative_kind"] == "speech")
    first["text"] = dict(TEXT)
    return data


def planned(config, data=None):
    """`(rows, contexts)`: the plan's rows with their channel members and attributes."""
    contexts = contexts_of(config, PROFILE)
    rows = logical_rows(data or with_voices(routed_catalog()), config, CONTEXT_FRAMES, PROFILE)
    rows, _ = expand_channel_rows(rows, config, contexts)
    return attach_row_attributes(rows, contexts), contexts


def without_channels(config):
    config = deepcopy(config)
    del config["channels"]
    for context in config["contexts"]:
        del context["channel_policy"]
    return config


class MemberTests(unittest.TestCase):
    def test_every_row_has_exactly_the_listed_members(self):
        rows, _ = planned(contexts_config(ALL, ALL))
        self.assertGreater(len(rows), 100)
        for row in rows:
            with self.subTest(row["id"]):
                self.assertEqual(set(row["attributes"]), set(SPEC_MEMBERS))

    def test_the_members_of_a_mix_are_the_row_facts_and_a_missing_fact_is_null(self):
        config = contexts_config(ALL, ALL)
        rows, _ = planned(config)
        mixed = next(row for row in rows if row["variant"] == "mixed" and row["background"] == "gym"
                     and row["channel"]["id"] == "phone" and row["original"]["route"] == SYNTHETIC)
        attributes = mixed["attributes"]
        self.assertEqual(attributes["channel"], "phone")
        self.assertEqual(attributes["context"], "loud")
        self.assertEqual((attributes["background_id"], attributes["background_level_dbfs"]),
                         (mixed["background_source"]["id"], mixed["background_target_dbfs"]))
        self.assertEqual((attributes["voice"], attributes["split"]), ("voice-" + mixed["foreground_source"]["id"], mixed["split"]))
        # A positive has no listed text; the builder positives have no split group.
        self.assertEqual((attributes["text_id"], attributes["text_group"], attributes["text_family"]), (None, None, None))
        self.assertIsNone(attributes["split_group"])
        plain = next(row for row in rows if row["variant"] == "clean")
        self.assertEqual((plain["attributes"]["context"], plain["attributes"]["background_id"],
                          plain["attributes"]["background_level_dbfs"]), (None, None, None))

    def test_a_listed_text_reaches_every_row_of_its_clip(self):
        rows, _ = planned(without_channels(contexts_config(ALL, ALL)))
        with_text = [row for row in rows if row["attributes"]["text_id"] is not None]
        self.assertTrue(with_text)
        for row in with_text:
            self.assertEqual(row["attributes"]["text_id"], TEXT["id"])
            self.assertEqual((row["attributes"]["text_group"], row["attributes"]["text_family"]), (TEXT["group"], TEXT["family"]))
            self.assertEqual(row["foreground_source"]["text"], TEXT)
        self.assertEqual({row["foreground_source"]["id"] for row in with_text}, {"speech00"})

    def test_a_row_without_channels_has_a_null_channel(self):
        rows, _ = planned(without_channels(contexts_config(ALL, ALL)))
        self.assertEqual({row["attributes"]["channel"] for row in rows}, {None})

    def test_a_background_alone_has_no_voice_and_no_span(self):
        rows, _ = planned(contexts_config(ALL, ALL))
        alone = [row for row in rows if row.get("negative_kind") == "background_only"]
        self.assertTrue(alone)
        for row in alone:
            self.assertEqual((row["attributes"]["voice"], row["attributes"]["foreground_span"]), (None, None))
            self.assertEqual(row["attributes"]["background_id"], row["background_source"]["id"])


class SpanTests(unittest.TestCase):
    def test_a_positives_span_is_its_target_placed_by_the_centred_leading_context(self):
        rows, _ = planned(without_channels(contexts_config(ALL, ALL)))
        mixed = [row for row in rows if row["variant"] == "mixed"]
        self.assertGreater(len(mixed), 50)
        # The phrase is centred in the background: (background - phrase) // 2 frames before it.
        leading = (BACKGROUND_FRAMES - POSITIVE_FRAMES) // 2
        for row in mixed:
            with self.subTest(row["id"]):
                self.assertEqual(row["placement"]["leading_frames"], leading)
                self.assertEqual(row["attributes"]["foreground_span"],
                                 [POSITIVE_TARGET[0] + leading, POSITIVE_TARGET[1] + leading])

    def test_a_negative_clips_span_is_the_clip_where_the_placement_puts_it(self):
        rows, _ = planned(without_channels(contexts_config(ALL, ALL)))
        clips = [row for row in rows if row["role"] == "negative" and "foreground_source" in row]
        self.assertTrue(clips)
        leading = (BACKGROUND_FRAMES - CLIP_FRAMES) // 2
        for row in clips:
            with self.subTest(row["id"]):
                self.assertEqual(row["attributes"]["foreground_span"], [leading, leading + CLIP_FRAMES])

    def test_a_clip_kept_as_it_is_spans_its_file_and_a_clean_positive_its_target(self):
        data = with_voices(routed_catalog())
        data["negatives"] = [routed({"id": "plain-speech", "split": "train", "negative_kind": "speech", "variant": "negative",
                                     "voice": "v", "lineage": ["plain"], "canonical": {"frames": 30, "pcm_sha256": "0" * 64}},
                                    PUBLIC_CORPUS, "negative")]
        rows, _ = planned(without_channels(contexts_config(ALL, ALL)), data)
        plain = {row["id"]: row["attributes"]["foreground_span"] for row in rows
                 if "foreground_source" not in row and "background_source" not in row}
        self.assertEqual(plain.pop("plain-speech"), [0, 30])
        self.assertTrue(plain)
        self.assertEqual(set(map(tuple, plain.values())), {tuple(POSITIVE_TARGET)})

    def test_the_clean_context_places_the_phrase_after_exactly_the_context(self):
        config = clean.clean_config()
        contexts = contexts_of(config, clean.PROFILE)
        catalog = clean.clean_catalog()
        for row in catalog["positives"] + catalog["negative_foregrounds"]:
            row.update(voice="voice-" + row["id"], original={"route": SYNTHETIC})
        rows = attach_row_attributes(clean.clean_rows(logical_rows(catalog, config, INPUT_PROFILE.padding, clean.PROFILE)), contexts)
        self.assertEqual(len(rows), 9)
        for row in rows:
            with self.subTest(row["id"]):
                self.assertEqual(row["attributes"]["context"], "clean")
                self.assertEqual((row["attributes"]["background_id"], row["attributes"]["background_level_dbfs"]), (None, None))
                shift = INPUT_PROFILE.padding
                if row["role"] == "positive":
                    self.assertEqual(row["attributes"]["foreground_span"], [clean.TARGET[0] + shift, clean.TARGET[1] + shift])
                else:
                    self.assertEqual(row["attributes"]["foreground_span"], [shift, shift + 30000])

    def test_a_row_the_planner_would_not_place_has_no_span_to_invent(self):
        row = {"id": "x", "role": "positive", "split": "train", "variant": "clean", "target_interval": None}
        with self.assertRaisesRegex(ValueError, "^foreground_span_target_missing: x"):
            foreground_span(row)


class RenderedSpanTests(unittest.TestCase):
    """The attributes of rows the renderer wrote agree with the receipts it wrote beside them."""

    setUp = test_plan_contract.PlanContractTests.setUp

    def render(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            execute(self.config_path, "render")
        return json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())["selection"]["items"]

    def test_the_span_of_a_rendered_row_is_where_the_renderer_put_the_foreground(self):
        items = self.render()
        mixed = [row for row in items if row["variant"] == "mixed"]
        clips = [row for row in items if row["role"] == "negative" and "foreground_source" in row]
        self.assertTrue(mixed)
        for row in items:
            self.assertEqual(set(row["attributes"]), set(SPEC_MEMBERS), row["id"])
        for row in mixed:
            with self.subTest(row["id"]):
                receipt = row["mix"]
                phrase = receipt["foreground_preparation"]["target_interval"]["samples"]
                self.assertEqual(row["attributes"]["foreground_span"],
                                 [receipt["foreground_start_frame"] + phrase[0], receipt["foreground_start_frame"] + phrase[1]])
        for row in clips:
            with self.subTest(row["id"]):
                self.assertEqual(row["attributes"]["foreground_span"],
                                 [row["mix"]["foreground_start_frame"], row["mix"]["foreground_end_frame"]])

    def test_the_rendered_attributes_survive_the_validators_and_a_contradicting_member_is_refused(self):
        items = self.render()
        validate_preparation_rows(items)
        for row in items:
            with self.subTest(row["id"]):
                validate_attributes_member(row)
        items[0]["attributes"]["split"] = "final"
        with self.assertRaisesRegex(ValueError, "^attributes_row_drift"):
            validate_preparation_rows(items)


class TextFamilyCountTests(unittest.TestCase):
    """The plan and render reports count rows per text family from the attributes alone."""

    # Hand count: a clip of each family and some without any; every clip is a speech clip of the builder catalog.
    FAMILIES = {"speech00": "wake_word_neighbours", "speech01": "wake_word_neighbours", "speech02": "numbers"}

    def planned_rows(self):
        data = with_voices(routed_catalog())
        for row in data["negative_foregrounds"]:
            family = self.FAMILIES.get(row["id"])
            if family:
                row["text"] = {"id": "text-" + row["id"], "group": "train", "family": family}
        return planned(without_channels(contexts_config(ALL, ALL)), data)[0]

    def test_the_cells_count_the_rows_of_each_family_and_the_rows_with_none_and_add_up_to_the_rows(self):
        rows = self.planned_rows()
        report = rows_per_text_family(rows)
        rendered = [row for row in rows if row["role"] != "background"]
        # Expected: the rows over each clip of the test's own table, whatever the attributes say.
        expected = Counter()
        for row in rendered:
            clip = row.get("foreground_source", {}).get("id")
            expected[row["role"], self.FAMILIES.get(clip) if row["role"] == "negative" else None] += 1
        self.assertEqual({(cell["class"], cell["text_family"]): cell["rows"] for cell in report}, dict(expected))
        self.assertEqual(sum(cell["rows"] for cell in report), len(rendered))
        families = {cell["text_family"] for cell in report}
        self.assertEqual(families, {None, "wake_word_neighbours", "numbers"})
        self.assertIn(("positive", None), {(cell["class"], cell["text_family"]) for cell in report})
        self.assertGreater(expected["negative", "wake_word_neighbours"], expected["negative", "numbers"])

    def test_the_count_reads_the_attributes_member_and_nothing_else(self):
        def row(identifier, role, family, text="ignored"):
            return {"id": identifier, "role": role, "attributes": {"text_family": family},
                    "foreground_source": {"text": {"family": "other", "text": text}}}
        rows = [row("a", "negative", "alpha"), row("b", "negative", "alpha", "an alpha phrase"), row("c", "negative", "beta"),
                row("d", "negative", None, "alpha"), row("e", "positive", None), row("f", "positive", None),
                {"id": "g", "role": "background"}]
        self.assertEqual(rows_per_text_family(rows),
                         [{"class": "negative", "text_family": None, "rows": 1},
                          {"class": "negative", "text_family": "alpha", "rows": 2},
                          {"class": "negative", "text_family": "beta", "rows": 1},
                          {"class": "positive", "text_family": None, "rows": 2}])
        with self.assertRaisesRegex(ValueError, "^attributes_missing: h"):
            rows_per_text_family([{"id": "h", "role": "negative"}])


class RenderedTextFamilyTests(unittest.TestCase):
    setUp = test_plan_contract.PlanContractTests.setUp

    def test_the_plan_report_and_the_render_report_carry_the_same_cells_as_the_rows(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            planned_report = execute(self.config_path, "plan")
            rendered_report = execute(self.config_path, "render")
        items = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())["selection"]["items"]
        expected = Counter((row["role"], row["attributes"]["text_family"]) for row in items)
        for cells in (planned_report["statistics"]["rows_per_text_family"], rendered_report["rendered_per_text_family"]):
            self.assertEqual({(cell["class"], cell["text_family"]): cell["rows"] for cell in cells}, dict(expected))
            self.assertEqual(sum(cell["rows"] for cell in cells), planned_report["preflight"]["counts"]["total"])
        self.assertEqual(planned_report["identity"], rendered_report["identity"])


class PrivacyTests(unittest.TestCase):
    def test_the_privacy_of_a_route(self):
        self.assertEqual(privacy_of_route(SYNTHETIC), "synthetic")
        self.assertEqual(privacy_of_route(PUBLIC_CORPUS), "public")
        self.assertEqual({privacy_of_route(route) for route in RECORDED_ROUTES}, {OWNER_PRIVATE})
        self.assertEqual({privacy_of_route(route) for route in ROUTES}, set(PRIVACY_OF_SPEC))
        with self.assertRaisesRegex(ValueError, "^source_route_unknown"):
            privacy_of_route("studio")

    def test_a_row_is_as_private_as_its_most_private_source(self):
        self.assertEqual(most_private(["public", "synthetic"]), "synthetic")
        self.assertEqual(most_private(["synthetic", "owner_private", "public"]), "owner_private")
        with self.assertRaisesRegex(ValueError, "^privacy_class_unknown"):
            most_private(["secret"])
        for foreground, background, expected in ((SYNTHETIC, PHONE_MICROPHONE, "owner_private"),
                                                 (PUBLIC_CORPUS, SYNTHETIC, "synthetic"),
                                                 (PUBLIC_CORPUS, PUBLIC_CORPUS, "public")):
            row = {"foreground_source": {"id": "f", "original": {"route": foreground}},
                   "background_source": {"id": "b", "original": {"route": background}}}
            with self.subTest(foreground=foreground, background=background):
                self.assertEqual(row_privacy(row), expected)

    def test_a_source_that_states_its_privacy_is_believed_over_its_route(self):
        self.assertEqual(source_privacy({"id": "s", "original": {"route": PHONE_MICROPHONE, "privacy": "synthetic"}}), "synthetic")
        with self.assertRaisesRegex(ValueError, "^source_privacy_unknown"):
            source_privacy({"id": "s", "original": {"route": SYNTHETIC, "privacy": "secret"}})
        with self.assertRaisesRegex(ValueError, "^source_route_missing"):
            source_privacy({"id": "s", "original": {}})

    def test_the_privacy_of_planned_rows_follows_their_sources(self):
        rows, _ = planned(without_channels(contexts_config(ALL, ALL)))
        kinds = {(row["variant"], row.get("background")): row["attributes"]["privacy"] for row in rows}
        # Synthetic or headset voices over the owner's recordings, and a public clip over them, are all the owner's.
        self.assertEqual(kinds[("mixed", "gym")], "owner_private")
        self.assertEqual(kinds[("negative", "gym")], "owner_private")
        self.assertEqual({row["attributes"]["privacy"] for row in rows if row["variant"] == "clean" and row["original"]["route"] == SYNTHETIC},
                         {"synthetic"})


class NegativeSetFactsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def load(self, name, builder, route):
        (self.directory / name).mkdir()
        builder(self.directory / name)
        config = {"additional_negatives": [{"directory": str(self.directory / name), "route": route}]}
        return additional_negatives(config, [], [], negative_sets.POLICY)

    def test_a_generated_clip_carries_the_text_facts_its_generator_recorded(self):
        rows, _ = self.load("texts", lambda directory: negative_sets.text_set(directory, {"trained": ("cccc", "train")}), SYNTHETIC)
        self.assertEqual(rows[0]["text"], {"id": "cccc", "group": "train", "family": None})

    def test_a_clip_of_a_set_without_texts_has_no_text_member(self):
        rows, _ = self.load("public", negative_sets.public_set, PUBLIC_CORPUS)
        self.assertNotIn("text", rows[0])

    def test_every_held_out_entry_states_the_privacy_of_its_sets_route(self):
        for route, expected in ((SYNTHETIC, SYNTHETIC_PRIVACY), (PUBLIC_CORPUS, "public"), (PHONE_MICROPHONE, OWNER_PRIVATE)):
            with self.subTest(route):
                _, held_out = self.load("set-" + route, negative_sets.generated_set, route)
                self.assertEqual({entry["split"] for entry in held_out}, set(negative_sets.HELD_OUT))
                self.assertEqual({entry["privacy"] for entry in held_out}, {expected})


class HeldOutPositiveTests(unittest.TestCase):
    """A positive of the development or final split is rendered self-contained, with the warmup lead-in."""

    def minimum(self):
        # The runtime scores no step before its warmup; the profile's classifier input and extra hops decide it.
        document = INPUT_PROFILE.document
        steps = document["selected"]["input_shape"][1] + document["frontend"]["conservative_extra_hops"]
        return (steps + 1) * document["frontend"]["hop_samples"]

    def held_out(self, lead_in, split="development", **changes):
        """A mixed positive of `split` whose phrase starts `lead_in` frames into its file."""
        rows, contexts = planned(without_channels(contexts_config(ALL, ALL)))
        row = deepcopy(next(row for row in rows if row["variant"] == "mixed"))
        phrase = 1600
        row.update(split=split, **changes)
        row["canonical"] = {**row["canonical"], "frames": lead_in + phrase + 5000}
        row["target_interval"] = {**row["target_interval"], "samples": [lead_in, lead_in + phrase]}
        row["attributes"] = row_attributes(row, contexts)
        return row, contexts

    def test_the_minimum_lead_in_is_the_warmup_plus_one_step(self):
        self.assertEqual(minimum_lead_in(INPUT_PROFILE), self.minimum())
        self.assertEqual(minimum_lead_in(INPUT_PROFILE), INPUT_PROFILE.positive_history + INPUT_PROFILE.hop)

    def test_a_lead_in_shorter_than_the_warmup_is_refused(self):
        for split in HELD_OUT_SPLITS:
            for lead_in in (0, INPUT_PROFILE.hop, INPUT_PROFILE.positive_history, self.minimum() - 1):
                row, contexts = self.held_out(lead_in, split)
                with self.subTest(split=split, lead_in=lead_in), self.assertRaisesRegex(
                        ValueError, "^held_out_positive_lead_in_short: %s: %d < %d" % (row["id"], lead_in, self.minimum())):
                    check_row_attributes([row], contexts, INPUT_PROFILE)

    def test_a_lead_in_of_the_warmup_plus_one_step_or_more_is_accepted(self):
        for split in HELD_OUT_SPLITS:
            for lead_in in (self.minimum(), self.minimum() + 1, 3 * self.minimum()):
                row, contexts = self.held_out(lead_in, split)
                with self.subTest(split=split, lead_in=lead_in):
                    self.assertEqual(check_row_attributes([row], contexts, INPUT_PROFILE), [row])
                    self.assertEqual(row["attributes"]["foreground_span"][0], lead_in)

    def test_a_train_positive_is_not_held_to_the_held_out_rule(self):
        row, contexts = self.held_out(0, "train")
        check_row_attributes([row], contexts, INPUT_PROFILE)

    def test_a_held_out_positive_that_is_no_mix_is_refused(self):
        row, contexts = self.held_out(self.minimum(), variant="clean")
        with self.assertRaisesRegex(ValueError, "^held_out_positive_not_self_contained: " + row["id"]):
            check_row_attributes([row], contexts, INPUT_PROFILE)


class CheckTests(unittest.TestCase):
    def rows(self):
        """Six planned rows of the train split (the builder catalog also holds development positives)."""
        rows, contexts = planned(without_channels(contexts_config(ALL, ALL)))
        return [row for row in rows if row["split"] == "train"][:6], contexts

    def test_planned_rows_pass(self):
        rows, contexts = self.rows()
        self.assertEqual(check_row_attributes(rows, contexts, INPUT_PROFILE), rows)

    def test_a_row_without_attributes_is_refused(self):
        rows, contexts = self.rows()
        del rows[0]["attributes"]
        with self.assertRaisesRegex(ValueError, "^attributes_missing: " + rows[0]["id"]):
            check_row_attributes(rows, contexts, INPUT_PROFILE)

    def test_a_stored_member_that_differs_from_the_row_is_refused(self):
        damage = {"privacy": lambda a: a.update(privacy="public" if a["privacy"] != "public" else "synthetic"),
                  "voice": lambda a: a.update(voice="someone else"),
                  "span": lambda a: a.update(foreground_span=[0, 1]),
                  "context": lambda a: a.update(context="other"),
                  "text": lambda a: a.update(text_id="zzzz")}
        for name, change in damage.items():
            rows, contexts = self.rows()
            change(rows[0]["attributes"])
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^attributes_changed: " + rows[0]["id"]):
                check_row_attributes(rows, contexts, INPUT_PROFILE)

    def test_the_member_set_is_exact(self):
        cases = {"extra": lambda a: a.update(note="x"), "missing": lambda a: a.pop("voice"),
                 "renamed": lambda a: a.update(family=a.pop("text_family")),
                 "unknown privacy": lambda a: a.update(privacy="secret"),
                 "span outside the file": lambda a: a.update(foreground_span=[0, 10 ** 9]),
                 "span reversed": lambda a: a.update(foreground_span=[5, 5])}
        for name, change in cases.items():
            rows, contexts = self.rows()
            change(rows[0]["attributes"])
            with self.subTest(name), self.assertRaises(ValueError):
                check_row_attributes(rows, contexts, INPUT_PROFILE)



if __name__ == "__main__":
    unittest.main()
