"""Document kind and version, and the one-time rewrite of earlier ids, on temporary copies only."""

import json
from pathlib import Path
import sys
import unittest

from .. import document_schema_migration as migration
from . import document_schema_test_config as CONFIG
from ..dataset_selection import validate_dataset_selection
from .document_migration_builders import (
    LOCK_EARLIER_ID, OVERLAY_EARLIER_ID, REVIEW_EARLIER_ID, Workspace, earlier_document, encode, holder_of, sha256)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset as root_dataset  # noqa: E402
from ..prepared_runtime import dataset as prepared_dataset  # noqa: E402
from ..prepared_runtime import document_schema  # noqa: E402
from ..prepared_runtime.contract import ContractError  # noqa: E402
from ..prepared_runtime.document_schema import FROZEN_PARTITIONS, SYNTHETIC_FIXTURES, Schema, kind_name  # noqa: E402


def rewritten(data, **options):
    return migration.rewrite_bytes(data, kinds=True, digests={}, **options)


class SchemaFieldsTest(unittest.TestCase):
    def test_fields_name_kind_and_version_separately(self):
        schema = Schema("example-kind", 4)
        self.assertEqual({"schema": "example-kind", "version": 4}, schema.fields())
        self.assertEqual("example-kind", kind_name(schema))
        self.assertEqual("example-kind", kind_name("example-kind"))

    def test_each_change_to_kind_or_version_is_refused(self):
        schema = Schema("example-kind", 4)
        valid = schema.fields()
        self.assertTrue(schema.matches(valid))
        for name, document in {
            "earlier combined id": {"schema": "example-kind-v4", "version": 4},
            "missing version": {"schema": "example-kind"},
            "other version": {**valid, "version": 5},
            "text version": {**valid, "version": "4"},
            "boolean version": {"schema": "example-kind", "version": True},
            "other kind": {**valid, "schema": "other-kind"},
            "not an object": [valid],
        }.items():
            with self.subTest(name):
                self.assertFalse(schema.matches(document))

    def test_manifest_reader_refuses_the_earlier_id(self):
        for name, document in {
            "earlier id": {"schema": "spc-synthetic-fixtures-v1"},
            "kind without version": {"schema": SYNTHETIC_FIXTURES.name},
            "other version": {**SYNTHETIC_FIXTURES.fields(), "version": SYNTHETIC_FIXTURES.version + 1},
        }.items():
            with self.subTest(name), self.assertRaisesRegex(ContractError, "generated-fixture manifest"):
                prepared_dataset.load_manifest(Path("unused.json"), Path("."), synthetic=True,
                                               manifest_document=document)


class EarlierIdTableTest(unittest.TestCase):
    def test_every_earlier_id_maps_to_its_kind_and_version(self):
        for earlier, (name, version) in CONFIG.EARLIER_ID_TO_KIND.items():
            with self.subTest(earlier):
                found = migration.EARLIER_IDS[earlier]
                self.assertEqual((name, version), (found.name, found.version))

    def test_each_earlier_id_is_rewritten_to_kind_and_version(self):
        for earlier, (name, version) in CONFIG.EARLIER_ID_TO_KIND.items():
            with self.subTest(earlier):
                result = rewritten(encode(earlier_document(earlier)))
                self.assertEqual({**earlier_document(name), "schema": name, "version": version},
                                 json.loads(result.data))


class RewriteBytesTest(unittest.TestCase):
    def test_pretty_document_changes_only_the_kind_line_and_gains_a_version_line(self):
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=repr(newline)):
                before = encode(earlier_document(REVIEW_EARLIER_ID), newline)
                expected = before.replace(
                    f'  "schema": "{REVIEW_EARLIER_ID}",{newline}'.encode(),
                    f'  "schema": "spc-reviewed-phrases",{newline}  "version": 1,{newline}'.encode())
                self.assertNotEqual(before, expected)
                self.assertEqual(expected, rewritten(before).data)

    def test_compact_and_tab_indented_documents_keep_their_layout(self):
        self.assertEqual(b'{"schema":"spc-reviewed-phrases","version":1,"a":1}',
                         rewritten(b'{"schema":"spc-reviewed-phrases-v1","a":1}').data)
        self.assertEqual(b'{\n\t"a": 1,\n\t"schema": "spc-reviewed-phrases",\n\t"version": 1\n}\n',
                         rewritten(b'{\n\t"a": 1,\n\t"schema": "spc-reviewed-phrases-v1"\n}\n').data)

    def test_byte_order_mark_and_trailing_bytes_are_kept(self):
        before = b'\xef\xbb\xbf{"schema": "spc-reviewed-phrases-v1"}\r\n\r\n'
        self.assertEqual(b'\xef\xbb\xbf{"schema": "spc-reviewed-phrases", "version": 1}\r\n\r\n',
                         rewritten(before).data)

    def test_nested_documents_are_rewritten_where_they_sit(self):
        nested = {"recipe": "spc-augmentation-recipe-v1", "implementation": "spc-augmentation-implementation-v1",
                  "noise_review": "spc-noise-review-v1"}
        overlay = {"schema": OVERLAY_EARLIER_ID, "records": [{"schema": "unrelated", "n": 1}],
                   **{name: {"schema": earlier, "ranges": []} for name, earlier in nested.items()}}
        result = rewritten(encode(overlay))
        self.assertEqual(len(nested) + 1, result.kind_edits)
        migrated = json.loads(result.data)
        for name, earlier in nested.items():
            kind, version = CONFIG.EARLIER_ID_TO_KIND[earlier]
            self.assertEqual({"schema": kind, "version": version, "ranges": []}, migrated[name])
        self.assertEqual([{"schema": "unrelated", "n": 1}], migrated["records"])

    def test_every_json_value_shape_is_stepped_over_exactly(self):
        shapes = '"a": [-1.5e3, true, false, null, {}, [], "q\\"x\\\\"], '
        before = ('{' + shapes + '"schema": "spc-reviewed-phrases-v1",\n'
                  ' "b": {"c": {"schema": "spc-noise-review-v1"}, "d": 0}}').encode()
        expected = ('{' + shapes + '"schema": "spc-reviewed-phrases",\n'
                    ' "version": 1,\n'
                    ' "b": {"c": {"schema": "spc-noise-review", "version": 1}, "d": 0}}').encode()
        self.assertEqual(expected, rewritten(before).data)

    def test_policy_kind_references_gain_their_own_version_members(self):
        policy = {"schema": "reviewed-positive-preparation-policy-v1", "corpus_schema": "reviewed-positive-corpus-v1",
                  "receipt_schema": "reviewed-positive-window-receipt-v1",
                  "layout": {"manifest_file": "reviewed-positive-corpus-v1.json"}}
        migrated = json.loads(rewritten(encode(policy)).data)
        for member in ("", "corpus_", "receipt_"):
            earlier = policy[member + "schema"]
            kind, version = CONFIG.EARLIER_ID_TO_KIND[earlier]
            self.assertEqual((kind, version), (migrated[member + "schema"], migrated[member + "version"]))
        self.assertEqual(policy["layout"], migrated["layout"])

    def test_field_values_and_nested_kinds_lose_their_suffix(self):
        earlier_field, new_field = CONFIG.EARLIER_FIELD_VALUES["label_origin"]
        earlier_kind, new_kind = CONFIG.EARLIER_FIELD_VALUES["kind"]
        document = earlier_document("spc-machine-phrases-v1", label_origin=earlier_field,
                                    transform={"kind": earlier_kind})
        migrated = json.loads(rewritten(encode(document)).data)
        self.assertEqual((new_field, new_kind), (migrated["label_origin"], migrated["transform"]["kind"]))

    def test_version_that_agrees_with_the_earlier_id_is_kept(self):
        migrated = rewritten(encode(earlier_document(LOCK_EARLIER_ID, version=1))).data
        self.assertEqual(1, json.loads(migrated)["version"])
        self.assertEqual(1, migrated.count(b'"version"'))

    def test_the_rewrite_reverses_to_the_original_bytes(self):
        before = encode(earlier_document(LOCK_EARLIER_ID), "\r\n")
        result = rewritten(before)
        migrated = result.data.decode("utf-8")
        self.assertEqual(before.decode("utf-8"), migration.restore(migrated, result.rows))

    def test_each_mismatch_is_refused(self):
        cases = {
            "version that disagrees with the earlier id": encode(earlier_document(LOCK_EARLIER_ID, version=2)),
            "repeated key": b'{"schema": "spc-frozen-partitions-v1", "records": [], "records": []}',
            "not UTF-8": b'{"schema": "spc-frozen-partitions-v1", "note": "\xff"}',
            "not JSON": b'{"schema": "spc-frozen-partitions-v1"',
            "non-standard number": b'{"schema": "spc-frozen-partitions-v1", "value": NaN}',
            "earlier id under another member": encode(earlier_document(REVIEW_EARLIER_ID, origin=REVIEW_EARLIER_ID)),
            "earlier id in a list": encode(earlier_document(REVIEW_EARLIER_ID, kinds=[REVIEW_EARLIER_ID])),
            "earlier id as member name": encode(earlier_document(REVIEW_EARLIER_ID, **{REVIEW_EARLIER_ID: 1})),
        }
        for name, data in cases.items():
            with self.subTest(name), self.assertRaises(migration.MigrationError):
                rewritten(data)

    def test_an_earlier_id_inside_a_longer_string_is_not_a_kind_position(self):
        document = earlier_document(LOCK_EARLIER_ID, layout={"file": f"{LOCK_EARLIER_ID}.json"})
        self.assertEqual(document["layout"], json.loads(rewritten(encode(document)).data)["layout"])


class DocumentSelectionTest(unittest.TestCase):
    def setUp(self):
        self.space = Workspace(self)

    def test_dry_run_changes_nothing_and_reports_the_plan(self):
        self.space.put("lock.json", encode(earlier_document(LOCK_EARLIER_ID)))
        before = self.space.snapshot()
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual(["lock.json"], [Path(node.path).name for node in plan.rewrites])
        code, out, _ = self.space.run()
        self.assertEqual(0, code)
        self.assertEqual("dry_run", json.loads(out)["mode"])
        self.assertEqual(before, self.space.snapshot())

    def test_a_document_of_another_kind_that_quotes_an_earlier_id_is_listed_and_left_alone(self):
        quoting = self.space.put("artifact.json", encode(
            {"schema": "unrelated-record", "sampler": {"schema": "spc-original-attempt-slots-v1"}}))
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual([], plan.rewrites)
        self.assertEqual([str(quoting)], plan.quoting)

    def test_documents_without_an_earlier_id_are_not_candidates(self):
        self.space.put("plain.json", b"not json at all")
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual([], plan.rewrites)

    def test_a_record_of_a_run_in_either_spelling_is_left_for_its_producer(self):
        for earlier in CONFIG.REISSUED_EARLIER_IDS:
            with self.subTest(earlier):
                path = self.space.put("record.json", encode(earlier_document(earlier)))
                plan = self.space.plan()
                self.assertFalse(plan.clean)
                self.assertEqual("record_of_a_run", next(iter(plan.blocked.values()))[0][0])
                path.unlink()

    def test_each_unreadable_document_blocks_the_plan(self):
        cases = {"not JSON": b'{"schema": "spc-frozen-partitions-v1"',
                 "byte for byte invalid text": b'{"schema": "spc-frozen-partitions-v1", "n": "\xff"}'}
        for name, data in cases.items():
            with self.subTest(name):
                path = self.space.put("bad.json", data)
                plan = self.space.plan()
                self.assertFalse(plan.clean)
                self.assertEqual("unparseable", next(iter(plan.blocked.values()))[0][0])
                path.unlink()

    def test_a_missing_document_path_is_an_error(self):
        with self.assertRaises(migration.MigrationError):
            migration.build_plan([self.space.root / "missing"])


def unversioned_selection(newline="\n", **fields):
    """A dataset selection as written before it carried a version member."""
    document = {"schema": "dataset-selection", **CONFIG.SELECTION_MEMBERS, **fields}
    return encode(document, newline)


class UnversionedKindTest(unittest.TestCase):
    """A kind that never had a version member keeps its kind and gains ``version`` after it."""

    def setUp(self):
        self.space = Workspace(self)

    def test_the_member_is_inserted_after_the_kind_and_nothing_else_changes(self):
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=repr(newline)):
                before = unversioned_selection(newline)
                version = CONFIG.UNVERSIONED_KINDS["dataset-selection"]
                expected = before.replace(
                    f'  "schema": "dataset-selection",{newline}'.encode(),
                    f'  "schema": "dataset-selection",{newline}  "version": {version},{newline}'.encode())
                self.assertNotEqual(before, expected)
                self.assertEqual(expected, rewritten(before).data)

    def test_the_rewrite_reverses_to_the_original_bytes(self):
        before = unversioned_selection()
        result = rewritten(before)
        self.assertEqual(before, migration.restore(result.data.decode(), result.rows).encode())

    def test_a_selection_that_has_a_version_is_not_a_candidate(self):
        for version in (CONFIG.UNVERSIONED_KINDS["dataset-selection"], CONFIG.UNKNOWN_VERSION):
            with self.subTest(version=version):
                path = self.space.put("selection.json", unversioned_selection(version=version))
                plan = self.space.plan()
                self.assertTrue(plan.clean)
                self.assertEqual([], plan.rewrites)
                path.unlink()

    def test_the_plan_lists_the_selection_and_a_dry_run_changes_nothing(self):
        self.space.put("selection.json", unversioned_selection())
        before = self.space.snapshot()
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual(["selection.json"], [Path(node.path).name for node in plan.rewrites])
        code, out, _ = self.space.run()
        self.assertEqual((0, "dry_run"), (code, json.loads(out)["mode"]))
        self.assertEqual(before, self.space.snapshot())

    def test_applied_selection_is_accepted_by_the_reader_and_its_holder_follows(self):
        selection = self.space.put("selection.json", unversioned_selection())
        old_digest = sha256(selection.read_bytes())
        holder = self.space.put("config.json", encode(holder_of(old_digest)))
        holder_before = holder.read_bytes()
        self.space.apply(self.space.plan())
        migrated = validate_dataset_selection(json.loads(selection.read_text(encoding="utf-8")))
        self.assertEqual(CONFIG.UNVERSIONED_KINDS["dataset-selection"], migrated["version"])
        self.assertEqual(holder_before.replace(old_digest.encode(), sha256(selection.read_bytes()).encode()),
                         holder.read_bytes())

    def test_second_run_finds_nothing_to_migrate(self):
        self.space.put("selection.json", unversioned_selection())
        self.space.apply(self.space.plan())
        again = self.space.plan()
        self.assertTrue(again.clean)
        self.assertEqual([], again.rewrites)
        self.assertEqual([], again.quoting)

    def test_a_current_selection_and_a_record_embedding_it_quote_no_earlier_id(self):
        current = CONFIG.UNVERSIONED_KINDS["dataset-selection"]
        self.space.put("selection.json", unversioned_selection(version=current))
        self.space.put("record.json", encode(
            {"schema": "unrelated-record", "dataset_selection": {"profile": json.loads(
                unversioned_selection(version=current))}}))
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual([], plan.rewrites)
        self.assertEqual([], plan.quoting)
        code, out, _ = self.space.run()
        self.assertEqual(0, code)
        output = json.loads(out)
        self.assertEqual(0, output["counts"]["documents_quoting_an_earlier_id"])
        self.assertEqual([], output["quoting_an_earlier_id"])

    def test_a_named_current_selection_quotes_no_earlier_id(self):
        selection = self.space.put("selection.json", unversioned_selection(
            version=CONFIG.UNVERSIONED_KINDS["dataset-selection"]))
        self.assertEqual([], migration.build_plan([selection]).quoting)

    def test_a_document_that_quotes_an_earlier_id_next_to_a_current_selection_is_still_listed(self):
        quoting = self.space.put("record.json", encode(
            {"schema": "unrelated-record", "sampler": {"schema": "spc-original-attempt-slots-v1"},
             "selection": json.loads(unversioned_selection(version=CONFIG.UNVERSIONED_KINDS["dataset-selection"]))}))
        plan = self.space.plan()
        self.assertEqual([str(quoting)], plan.quoting)

    def test_a_selection_embedded_in_a_migrating_document_gains_its_version_where_it_sits(self):
        selection = json.loads(unversioned_selection())
        record = earlier_document(REVIEW_EARLIER_ID, dataset_selection={"profile": selection, "note": "kept"})
        path = self.space.put("record.json", encode(record))
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual(2, plan.rewrites[0].rewrite.kind_edits)
        self.space.apply(plan)
        migrated = json.loads(path.read_text(encoding="utf-8"))
        version = CONFIG.UNVERSIONED_KINDS["dataset-selection"]
        self.assertEqual({**selection, "version": version}, migrated["dataset_selection"]["profile"])
        self.assertEqual("kept", migrated["dataset_selection"]["note"])
        validate_dataset_selection(migrated["dataset_selection"]["profile"])
        self.assertEqual([], self.space.plan().rewrites)

    def test_a_selection_embedded_in_a_document_that_is_not_migrating_stays_as_written(self):
        record = {"schema": "unrelated-record", "dataset_selection": {"profile": json.loads(unversioned_selection())}}
        path = self.space.put("record.json", encode(record))
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual([], plan.rewrites)
        self.assertEqual(encode(record), path.read_bytes())

    def test_kinds_that_never_had_a_suffixed_id_have_no_earlier_id(self):
        for kind in CONFIG.KINDS_WITHOUT_EARLIER_ID:
            for earlier in (f"{kind}-v1", f"{kind}_v1"):
                with self.subTest(earlier):
                    self.assertNotIn(earlier, migration.EARLIER_IDS)

    def test_the_versions_the_migration_adds_are_the_ones_the_kinds_are_registered_with(self):
        for kind, version in CONFIG.UNVERSIONED_KINDS.items():
            with self.subTest(kind):
                self.assertEqual(version, migration.UNVERSIONED_KINDS[kind].version)


class RetiredKindTest(unittest.TestCase):
    """A kind no program uses any more is still migrated, so a tree written before the retirement migrates as before."""

    POLICY_ID, = CONFIG.RETIRED_EARLIER_IDS
    PROFILE_ID = "private-reviewed-positive-preparation-v1"
    CORPUS_ID = "reviewed-positive-corpus-v1"
    RECEIPT_ID = "reviewed-positive-window-receipt-v1"

    def setUp(self):
        self.space = Workspace(self)

    def bound(self, path):
        return {"path": path.name, "sha256": sha256(path.read_bytes()), "bytes": path.stat().st_size}

    def policy(self):
        return self.space.put("policy.json", encode(earlier_document(
            self.POLICY_ID, corpus_schema=self.CORPUS_ID, receipt_schema=self.RECEIPT_ID)))

    def holders(self, policy):
        profile = self.space.put("profile.json", encode(earlier_document(
            self.PROFILE_ID, preparation_policy=self.bound(policy))))
        corpus = self.space.put("corpus.json", encode(earlier_document(
            self.CORPUS_ID, preparation_identity={"preparation_policy": self.bound(policy)})))
        return profile, corpus

    def test_the_kind_is_known_to_the_migration_and_registered_nowhere_else(self):
        self.assertNotIn(CONFIG.RETIRED_EARLIER_IDS[self.POLICY_ID][0], document_schema.REGISTERED)
        found = migration.EARLIER_IDS[self.POLICY_ID]
        self.assertEqual(CONFIG.RETIRED_EARLIER_IDS[self.POLICY_ID], (found.name, found.version))

    def test_a_policy_of_the_retired_kind_is_planned_with_the_documents_that_bind_it(self):
        policy = self.policy()
        self.holders(policy)
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual({"policy.json", "profile.json", "corpus.json"}, {Path(node.path).name for node in plan.rewrites})

    def test_an_applied_tree_has_current_kinds_and_every_holder_follows_the_policy(self):
        policy = self.policy()
        profile, corpus = self.holders(policy)
        old_digest = sha256(policy.read_bytes())
        self.space.apply(self.space.plan())
        kind, version = CONFIG.RETIRED_EARLIER_IDS[self.POLICY_ID]
        migrated = json.loads(policy.read_text(encoding="utf-8"))
        self.assertEqual((kind, version), (migrated["schema"], migrated["version"]))
        for member, earlier in (("corpus_", self.CORPUS_ID), ("receipt_", self.RECEIPT_ID)):
            self.assertEqual(CONFIG.EARLIER_ID_TO_KIND[earlier],
                             (migrated[member + "schema"], migrated[member + "version"]))
        new_digest = sha256(policy.read_bytes())
        self.assertNotEqual(old_digest, new_digest)
        held = (json.loads(profile.read_text(encoding="utf-8"))["preparation_policy"]["sha256"],
                json.loads(corpus.read_text(encoding="utf-8"))["preparation_identity"]["preparation_policy"]["sha256"])
        self.assertEqual((new_digest, new_digest), held)
        again = self.space.plan()
        self.assertTrue(again.clean)
        self.assertEqual([], again.rewrites)

    def test_a_tree_without_the_policy_document_still_migrates(self):
        policy = self.policy()
        profile, corpus = self.holders(policy)
        policy.unlink()
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual({"profile.json", "corpus.json"}, {Path(node.path).name for node in plan.rewrites})
        self.space.apply(plan)
        self.assertEqual(CONFIG.EARLIER_ID_TO_KIND[self.PROFILE_ID][0], json.loads(profile.read_text(encoding="utf-8"))["schema"])

    def test_a_policy_that_is_current_already_is_not_a_candidate(self):
        kind, version = CONFIG.RETIRED_EARLIER_IDS[self.POLICY_ID]
        self.space.put("policy.json", encode(earlier_document(kind, version=version)))
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual([], plan.rewrites)


class CurrentReadersTest(unittest.TestCase):
    def setUp(self):
        self.space = Workspace(self)

    def test_migrated_lock_is_accepted_by_the_current_readers(self):
        import contract as root_contract
        entries = [{"source_kind": "owner_recorded", "sha256": CONFIG.DIGEST_A, "_private": "kept out"}]
        for name, dataset, error in (("root", root_dataset, root_contract.ContractError),
                                     ("prepared", prepared_dataset, ContractError)):
            with self.subTest(name):
                earlier = dict(dataset.partition_snapshot(entries))
                earlier.pop("version")
                earlier["schema"] = LOCK_EARLIER_ID
                path = self.space.put(f"{name}.json", encode(earlier))
                with self.assertRaises(error):
                    dataset.check_partition_lock(path, entries)
                self.space.apply(self.space.plan())
                dataset.check_partition_lock(path, entries)
                self.space.manifest.unlink()
                path.unlink()
                for backup in self.space.backups.iterdir():
                    backup.unlink()

    def test_migrated_lock_matches_its_registered_kind(self):
        path = self.space.put("lock.json", encode(earlier_document(LOCK_EARLIER_ID)))
        self.space.apply(self.space.plan())
        self.assertTrue(FROZEN_PARTITIONS.matches(json.loads(path.read_text(encoding="utf-8"))))
        self.assertEqual(CONFIG.PLAIN_FIELDS["records"], json.loads(path.read_text(encoding="utf-8"))["records"])

    def test_second_run_finds_nothing_to_migrate(self):
        self.space.put("lock.json", encode(earlier_document(LOCK_EARLIER_ID)))
        self.space.apply(self.space.plan())
        again = self.space.plan()
        self.assertTrue(again.clean)
        self.assertEqual([], again.rewrites)
        self.assertEqual([], again.quoting)


if __name__ == "__main__":
    unittest.main()
