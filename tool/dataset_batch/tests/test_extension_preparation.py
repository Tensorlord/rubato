"""Composing the documents of an extension: manifest, registry, assets and start configuration of a set that grew.

Expected behaviour: the composed manifest holds the items of
the base and of the delta in id order, as a full build of the same catalog writes them; the registry is the base's entries as
they are followed by the entries of the delta's rows; the extraction is asked for the delta's records only and the admission
of the start configuration runs over the whole composed set.
"""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import unittest

from tool.dataset_batch.channel_holdout import Holdout
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.custody import digest
from tool.dataset_batch.extension_base import derive_ledger
from tool.dataset_batch.extension_composition import compose_set
from tool.dataset_batch.partition_registry import appended_registry_entries
from tool.dataset_batch.tests.extension_support import (BASE_NEGATIVES, BASE_POSITIVES, BASE_ROWS, DELTA_ROWS, FULL_ROWS,
                                                        PreparedExtensionCase, read)
from tool.personal_wake_word.training_config import load_start_plan

DATASET = "dataset"


class ComposedManifestTests(PreparedExtensionCase):
    def test_the_composed_manifest_holds_the_items_of_the_full_build_in_id_order(self):
        composed = self.documents(self.part_prepared)["manifest"]["selection"]
        full = self.documents(self.full_prepared)["manifest"]["selection"]
        self.assertEqual(len(composed["items"]), FULL_ROWS)
        self.assertEqual([row["id"] for row in composed["items"]], [row["id"] for row in full["items"]])
        self.assertEqual(composed["items"], full["items"])
        self.assertEqual(composed["membership_sha256"], full["membership_sha256"])
        self.assertEqual(composed["counts"], full["counts"])

    def test_the_composed_manifest_is_admitted_whole_and_binds_the_authority_of_the_catalog(self):
        composed = self.documents(self.part_prepared)["manifest"]["selection"]
        full = self.documents(self.full_prepared)["manifest"]["selection"]
        self.assertEqual(composed["authority_bindings"], full["authority_bindings"])
        self.assertEqual(composed["excluded"], full["excluded"])
        self.assertEqual(composed["manifest_sha256"], digest({key: value for key, value in composed.items()
                                                              if key != "manifest_sha256"}))

    def test_the_parts_are_read_and_not_written(self):
        before = (self.tree_digest(self.base_root), self.tree_digest(self.part_root))
        self.prepare(self.part_path, self.directory / (self.own() + "-prepared"), self.full_catalog)
        self.assertEqual((self.tree_digest(self.base_root), self.tree_digest(self.part_root)), before)

    def test_the_summary_says_what_was_kept_and_what_is_new(self):
        extension = self.summary["extension"]
        self.assertEqual((extension["base_rows"], extension["new_rows"]), (BASE_ROWS, DELTA_ROWS))
        base_entries = len(self.documents(self.base_prepared)["registry"]["entries"])
        self.assertEqual(extension["base_registry_entries"], base_entries)
        self.assertEqual(extension["base_registry_entries"] + extension["new_registry_entries"], self.summary["registry_entries"])


class ComposedRegistryTests(PreparedExtensionCase):
    def test_extension_registry_keeps_base_prefix(self):
        base = self.documents(self.base_prepared)["registry"]["entries"]
        composed = self.documents(self.part_prepared)["registry"]["entries"]
        self.assertGreater(len(composed), len(base))
        self.assertEqual(composed[:len(base)], base)

    def test_the_composed_registry_lists_the_identities_of_the_full_builds_registry(self):
        composed = self.documents(self.part_prepared)["registry"]["entries"]
        full = self.documents(self.full_prepared)["registry"]["entries"]

        def identities(entries):
            return {value for entry in entries for value in entry["identities"]}

        def ancestors(entries):
            return {value for entry in entries for value in entry["ancestors"]}
        self.assertEqual(identities(composed), identities(full))
        self.assertEqual(ancestors(composed), ancestors(full))
        self.assertEqual(len(composed), len(full))
        self.assertEqual({entry["role"] for entry in composed}, {entry["role"] for entry in full})

    def test_a_value_the_base_lists_is_not_listed_again_by_a_new_entry(self):
        composed = self.documents(self.part_prepared)["registry"]["entries"]
        base_count = len(self.documents(self.base_prepared)["registry"]["entries"])
        listed = {value for entry in composed[:base_count] for value in entry["identities"]}
        for entry in composed[base_count:]:
            shared = listed & set(entry["identities"])
            self.assertEqual(shared, set(), entry["identities"][:1])

    def test_a_new_row_that_would_change_an_entry_of_the_base_is_refused_by_name(self):
        base_items = self.items_of(self.base_root)
        positive = next(row for row in base_items if row["role"] == "positive")
        negative = next(row for row in base_items if row["role"] == "negative" and "background_source" not in row)
        # A negative whose id is a value the lineage of a base positive carries: in a registry of the whole set that value
        # is owned by the negative's role, so the base positive's entry would list it as an ancestor and not as an identity.
        token = positive["lineage"][0]
        new = deepcopy(negative)
        new["id"] = token
        base_entries = self.documents(self.base_prepared)["registry"]["entries"]
        with self.assertRaisesRegex(ValueError, "^extension_registry_base_changed: "):
            appended_registry_entries(base_entries, base_items, [new], lambda rows: [], Holdout(), [])
        # The control: the same new row under an id nothing refers to is appended and the base's entries are as they were.
        control = deepcopy(new)
        control["id"] = token + "-other"
        appended = appended_registry_entries(base_entries, base_items, [control], lambda rows: [], Holdout(), [])
        self.assertEqual(appended[:len(base_entries)], base_entries)
        self.assertGreater(len(appended), len(base_entries))

    def test_a_stored_registry_the_current_code_does_not_reproduce_for_the_base_rows_is_refused_by_name(self):
        base_items = self.items_of(self.base_root)
        base_entries = deepcopy(self.documents(self.base_prepared)["registry"]["entries"])
        base_entries[0]["identities"] = ["another-recording-" + base_entries[0]["identities"][0], *base_entries[0]["identities"][1:]]
        new = deepcopy(next(row for row in base_items if row["role"] == "negative" and "background_source" not in row))
        new["id"] = "an-id-nothing-refers-to"
        first = self.documents(self.base_prepared)["registry"]["entries"][0]["identities"][0]
        with self.assertRaisesRegex(ValueError, "^extension_registry_base_changed: the stored registry of the base does not list "
                                    + first):
            appended_registry_entries(base_entries, base_items, [new], lambda rows: [], Holdout(), [])

    def test_a_base_registry_of_another_kind_is_refused_before_anything_is_written(self):
        other = self.directory / (self.own() + "-registry.json")
        other.write_text(json.dumps({"schema": "something-else", "entries": []}))
        path, _, _ = self.write_extension(self.own())
        config = read(path)
        config["extends"]["base_registry"] = str(other)
        path.write_text(json.dumps(config))
        self.run_with(self.full_catalog, path, "render")
        destination = self.directory / (self.own() + "-prepared")
        with self.assertRaisesRegex(ValueError, "^extension_base_registry_invalid: "):
            self.prepare(path, destination, self.full_catalog)
        self.assertFalse(destination.exists())

    def test_a_base_registry_that_is_not_named_is_refused_before_anything_is_written(self):
        path, _, _ = self.write_extension(self.own())
        config = read(path)
        del config["extends"]["base_registry"]
        path.write_text(json.dumps(config))
        self.run_with(self.full_catalog, path, "render")
        destination = self.directory / (self.own() + "-prepared")
        with self.assertRaisesRegex(ValueError, "^extension_base_registry_missing"):
            self.prepare(path, destination, self.full_catalog)
        self.assertFalse(destination.exists())


class ComposedStartTests(PreparedExtensionCase):
    def test_the_assets_cover_every_row_each_in_the_part_that_holds_its_audio(self):
        assets = self.documents(self.part_prepared)["assets"]["assets"]
        self.assertEqual(len(assets), FULL_ROWS)
        part_ids = {row["id"] for row in self.items_of(self.part_root)}
        for identifier, asset in assets.items():
            root = self.part_root if identifier in part_ids else self.base_root
            self.assertTrue(Path(asset["path"]).is_relative_to(root), identifier)
            self.assertTrue(Path(asset["path"]).is_file(), identifier)

    def test_the_extraction_is_asked_for_the_records_of_the_delta_only(self):
        start = read(self.part_prepared / "start.json")
        delta = [row["id"] for row in self.items_of(self.part_root)]
        self.assertEqual(start["selected_ids"], delta)
        base = {row["id"] for row in self.items_of(self.base_root)}
        self.assertFalse(set(start["selected_ids"]) & base)
        self.assertEqual(self.summary["selected_records"], len(delta))

    def test_the_start_configuration_admits_the_whole_composed_set(self):
        path = self.part_prepared / "start.json"
        start = read(path)
        mixed = {row["id"] for row in self.items_of(self.part_root) if row["variant"] == "mixed"}
        start["selected_ids"] = [identifier for identifier in start["selected_ids"] if identifier in mixed]
        probe = self.part_prepared / "probe-start.json"
        probe.write_text(json.dumps(start), encoding="utf-8")
        plan = load_start_plan(probe)
        self.assertEqual(plan.config["selected_ids"], start["selected_ids"])
        self.assertEqual(len(plan.preparation.manifest_view["items"]), FULL_ROWS)
        probe.unlink()


class RefusedCompositionTests(PreparedExtensionCase):
    def compose_with(self, name, edit):
        """A copy of the part's configuration over a copy of the base, damaged by `edit(base_root, ledger, config)`."""
        root, ledger = self.copy_of_base(name)
        path, config, _ = self.write_extension(name)
        document = read(path)
        document["extends"].update(base_root=str(root), base_ledger=str(ledger))
        edit(root, ledger, document)
        path.write_text(json.dumps(document))
        return path, document

    def test_a_manifest_of_the_base_that_changed_is_refused_by_its_digest(self):
        def append_blank(root, ledger, config):
            with (root / "manifest.json").open("ab") as stream:
                stream.write(b" ")
        path, document = self.compose_with(self.own(), append_blank)
        with self.assertRaisesRegex(ValueError, "^extension_base_changed: manifest.json"):
            compose_set(document)

    def test_a_part_rendered_over_another_base_is_refused(self):
        other_path, _, other_root = self.render_set(self.own("-other"), self.catalog_of(BASE_POSITIVES[:2], BASE_NEGATIVES))
        other_ledger = self.directory / (self.own() + "-other-ledger.jsonl")
        derive_ledger(load_runtime(other_path), other_ledger)
        path, document = self.compose_with(self.own(), lambda root, ledger, config: config["extends"].update(
            base_root=str(other_root), base_ledger=str(other_ledger)))
        with self.assertRaisesRegex(ValueError, "^extension_base_changed: the part names the base [0-9a-f]+, not [0-9a-f]+$"):
            compose_set({**document, "output_root": str(self.part_root)})

    def test_a_part_that_never_completed_is_refused(self):
        empty = self.directory / (self.own() + "-empty")
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "^extension_part_incomplete: "):
            compose_set({**read(self.part_path), "output_root": str(empty)})

    def test_a_row_of_the_part_that_the_base_holds_is_refused_naming_the_row(self):
        copy = self.directory / (self.own() + "-part")
        shutil.copytree(self.part_root, copy)
        manifest = read(copy / "manifest.json")
        base_id = self.items_of(self.base_root)[0]["id"]
        manifest["selection"]["items"][0]["id"] = base_id
        (copy / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "^extension_clip_in_base: %s$" % base_id):
            compose_set({**read(self.part_path), "output_root": str(copy)})

    def test_a_copy_of_the_base_under_another_root_is_the_same_base(self):
        # The part names its base by identity and digests, not by where the base stood when the part was rendered.
        path, document = self.compose_with(self.own(), lambda root, ledger, config: None)
        composed = compose_set({**document, "output_root": str(self.part_root)})
        self.assertEqual(len(composed.items), 54)


if __name__ == "__main__":
    unittest.main()
