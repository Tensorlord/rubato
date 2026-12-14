"""Fail-closed, byte-preserving feature store re-key and restore, with the real resolver."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .. import feature_store_rekey as rekey
from .. import training_data as data
from ..intake.profile import digest, IntakeError
from ..training_config import load_start_plan
from ..training_data import RowCache
from . import feature_identity_test_config as CONFIG
from .training_cache_cases import cache_scenario
from .training_support import apply_case, bind_scenario, write_json

CACHE = cache_scenario()

LEGACY = rekey.LegacyIdentifiers(CONFIG.LEGACY_RECEIPT_SCHEMA, CONFIG.LEGACY_PROFILE_SCHEMA,
                                 CONFIG.LEGACY_PROFILE_IDENTITY)
# Beyond what the JSON parser bounds: nesting past the recursion limit, an integer past the digit limit.
NESTING_DEPTH = 2 * sys.getrecursionlimit()
INTEGER_DIGITS = sys.get_int_max_str_digits() + 1
LONE_SURROGATE = chr(0xD800)
SHARED_IDENTITY_FIELDS = ("source_row_sha256", "record_authority_sha256", "prepared_pcm_sha256",
                          "projection_sha256", "storage_projection", "runtime_identity")


def old_projection(document, legacy):
    """The earlier extraction-profile projection, spelled out independently of the tool."""
    selected = {name: value for name, value in document["selected"].items() if name != "feature_type"}
    frontend = {("legacy_frames" if name == "source_frames" else name): value
                for name, value in document["frontend"].items()}
    return {"schema": legacy.profile_schema, "identity": legacy.profile_identity,
            "selected": selected, "frontend": frontend, "models": document["models"],
            "backend_contract": {"kind": document["policy"]["frozen_backend_kind"]}}


def snapshot(root):
    return {path.name: path.read_bytes() if path.is_file() else None for path in Path(root).iterdir()}


class FeatureStoreRekeyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        path, config, start = bind_scenario(cls.directory.name)
        apply_case(config, start["cases"]["feature_preparation"])
        config["storage"].update(CACHE["cache_limits"])
        write_json(path, config)
        cls.config_path = path
        cls.plan = load_start_plan(path)
        cls.rows = cls.plan.preparation.manifest["items"]
        cls.version = cls.plan.config["runtime"]["tensorflow_version"]
        cls.limit = cls.plan.config["storage"]["metadata_allowance_bytes"]

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name) / "store"
        self.root.mkdir()
        self.backup = Path(self.work.name) / "backup"
        self.pcm = CONFIG.PREPARED_PCM_SHA256

    # -- builders: a valid record from before the re-keying, each negative case changes one thing --

    def current(self, row):
        return data.metadata_identity(self.plan, row, self.pcm, self.version)

    def write_record(self, row, mutate=None, profile_document=None, root=None):
        current = self.current(row)
        profile_document = self.plan.profile.document if profile_document is None else profile_document
        profile_sha256 = digest(old_projection(profile_document, LEGACY))
        identity = {"schema": CONFIG.LEGACY_OBJECT_SCHEMA, "profile_sha256": profile_sha256,
                    "implementation": {"storage_projection": CONFIG.STORAGE_PROJECTION,
                                       "extractor_sha256": digest("extractor")},
                    **{name: deepcopy(current["feature_identity"][name]) for name in SHARED_IDENTITY_FIELDS}}
        metadata = {"feature_identity": identity, "profile_sha256": profile_sha256,
                    "backend_identity": {"kind": current["backend_identity"]["kind"],
                                         "models": deepcopy(current["backend_identity"]["models"]),
                                         "sources_sha256": digest("sources")},
                    "intake_bindings": {"runtime_identity": deepcopy(identity["runtime_identity"])},
                    "prepared_pcm_sha256": self.pcm,
                    "original_pcm_sha256": row["canonical"]["pcm_sha256"], "row_id": row["id"]}
        if mutate is not None:
            mutate(identity, metadata)
        key = digest(identity)
        metadata["cache_key"] = key
        root = self.root if root is None else root
        array_path = root / f"{key}.npy"
        with array_path.open("wb") as stream:
            np.save(stream, np.asarray(CONFIG.ARRAY_VALUES, dtype=np.float32), allow_pickle=False)
        array_bytes = array_path.read_bytes()
        receipt = {"schema": LEGACY.receipt_schema, "metadata": metadata,
                   "projection": CONFIG.STORAGE_PROJECTION, "stored_indices": [0, 1],
                   "array_sha256": hashlib.sha256(array_bytes).hexdigest(),
                   "array_bytes": len(array_bytes), "row_plan_sha256": digest("row plan")}
        (root / f"{key}.json").write_text(json.dumps(receipt), encoding="utf-8")
        return key, array_bytes

    def make_store(self, mutate_first=None, *, every_record=False, **options):
        """One old pair per planned record; `mutate_first` changes only the first one."""
        self.assertGreater(len(self.rows), 1)
        return {row["id"]: self.write_record(
                    row, mutate_first if index == 0 or every_record else None, **options)
                for index, row in enumerate(self.rows)}

    def run_rekey(self, resolver=None, **options):
        options.setdefault("legacy_receipt_schema", LEGACY.receipt_schema)
        return rekey.rekey_feature_store(
            self.root, rekey.build_resolver(self.plan, LEGACY) if resolver is None else resolver,
            maximum_receipt_bytes=self.limit, **options)

    def assert_refused(self, reason, resolver=None, **options):
        """Refused with exactly this reason; the store (and backup directory) are untouched."""
        before = snapshot(self.root)
        backup_existed = self.backup.exists()
        for apply in (False, True):
            with self.subTest(apply=apply):
                with self.assertRaisesRegex(IntakeError, f"^{reason}$"):
                    self.run_rekey(resolver, apply=apply, backup_dir=self.backup, **options)
                self.assertEqual(snapshot(self.root), before)
                self.assertEqual(self.backup.exists(), backup_existed)

    def expected_new_keys(self):
        return {row["id"]: self.current(row)["cache_key"] for row in self.rows}

    # -- a valid store ---------------------------------------------------------

    def test_dry_run_is_the_default_and_writes_nothing(self):
        self.make_store()
        before = snapshot(self.root)
        result = self.run_rekey()
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["records"], len(self.rows))
        self.assertEqual(snapshot(self.root), before)
        self.run_rekey(backup_dir=self.backup)
        self.assertFalse(self.backup.exists())

    def test_apply_renames_pairs_keeps_array_bytes_and_writes_readable_receipts(self):
        old = self.make_store()
        result = self.run_rekey(apply=True, backup_dir=self.backup)
        self.assertFalse(result["dry_run"])
        self.assertEqual(result["records"], len(self.rows))
        new_keys = self.expected_new_keys()
        self.assertEqual({path.name for path in self.root.iterdir()},
                         {key + suffix for key in new_keys.values() for suffix in (".npy", ".json")})
        reader = SimpleNamespace(storage={"metadata_allowance_bytes": self.limit})
        for row_id, (_, array_bytes) in old.items():
            key = new_keys[row_id]
            self.assertEqual((self.root / f"{key}.npy").read_bytes(), array_bytes)
            receipt_path = self.root / f"{key}.json"
            receipt = RowCache.read_receipt(reader, {
                "path": str(receipt_path), "sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest()})
            self.assertEqual(receipt["kind"], CONFIG.NEW_RECEIPT_SCHEMA)
            self.assertEqual(receipt["version"], CONFIG.NEW_RECEIPT_VERSION)
            self.assertEqual(receipt["metadata"]["cache_key"], key)
            self.assertEqual(digest(receipt["metadata"]["feature_identity"]), key)
            self.assertEqual(receipt["array_sha256"], hashlib.sha256(array_bytes).hexdigest())
            self.assertEqual(receipt["array_bytes"], len(array_bytes))

    # -- backup, manifest, restore ---------------------------------------------

    def test_apply_backs_up_every_old_receipt_and_records_a_manifest(self):
        old = self.make_store()
        originals = {name: content for name, content in snapshot(self.root).items() if name.endswith(".json")}
        result = self.run_rekey(apply=True, backup_dir=self.backup)
        manifest = json.loads((self.backup / "rekey-manifest.json").read_bytes())
        self.assertEqual(Path(result["manifest"]), self.backup / "rekey-manifest.json")
        self.assertEqual((manifest["kind"], manifest["version"]),
                         (CONFIG.REKEY_MANIFEST_KIND, CONFIG.REKEY_MANIFEST_VERSION))
        self.assertEqual({path.name for path in self.backup.iterdir()},
                         set(originals) | {"rekey-manifest.json"})
        for name, content in originals.items():
            self.assertEqual((self.backup / name).read_bytes(), content)
        new_keys = self.expected_new_keys()
        for row_id, (old_key, array_bytes) in old.items():
            [entry] = [entry for entry in manifest["entries"] if entry["old_key"] == old_key]
            self.assertEqual(entry["new_key"], new_keys[row_id])
            self.assertEqual(entry["array_sha256"], hashlib.sha256(array_bytes).hexdigest())
            self.assertEqual(entry["array_bytes"], len(array_bytes))
        self.assertEqual(len(manifest["entries"]), len(self.rows))

    def test_restore_puts_every_old_name_and_byte_back(self):
        self.make_store()
        before = snapshot(self.root)
        self.run_rekey(apply=True, backup_dir=self.backup)
        self.assertNotEqual(snapshot(self.root).keys(), before.keys())
        result = rekey.restore_feature_store(self.backup / "rekey-manifest.json")
        self.assertEqual(result, {"restored": len(self.rows)})
        self.assertEqual(snapshot(self.root), before)

    def test_restore_completes_after_a_partly_removed_old_set(self):
        old = self.make_store()
        self.run_rekey(apply=True, backup_dir=self.backup)
        [(old_key, _), *_] = old.values()
        first_new = self.expected_new_keys()[self.rows[0]["id"]]
        (self.root / f"{old_key}.npy").hardlink_to(self.root / f"{first_new}.npy")
        rekey.restore_feature_store(self.backup / "rekey-manifest.json")
        self.assertEqual({path.name for path in self.root.iterdir()},
                         {key + suffix for key, _ in old.values() for suffix in (".npy", ".json")})

    def test_restore_refuses_a_store_changed_since_the_rekey(self):
        changes = {
            "new receipt": lambda new_key: (self.root / f"{new_key}.json").write_bytes(b"{}"),
            "new array": lambda new_key: (self.root / f"{new_key}.npy").write_bytes(b"x"),
            "backup receipt": lambda new_key: next(self.backup.glob("[0-9a-f]*.json")).write_bytes(b"{}"),
        }
        for name, change in changes.items():
            with self.subTest(change=name):
                self.setUp()
                self.make_store()
                self.run_rekey(apply=True, backup_dir=self.backup)
                change(self.expected_new_keys()[self.rows[0]["id"]])
                before = snapshot(self.root)
                with self.assertRaisesRegex(IntakeError, "^restore_store_changed$"):
                    rekey.restore_feature_store(self.backup / "rekey-manifest.json")
                self.assertEqual(snapshot(self.root), before)

    def test_restore_refuses_a_foreign_file_in_the_store(self):
        self.make_store()
        self.run_rekey(apply=True, backup_dir=self.backup)
        (self.root / "foreign.bin").write_bytes(b"unknown")
        before = snapshot(self.root)
        with self.assertRaisesRegex(IntakeError, "^restore_unknown_file$"):
            rekey.restore_feature_store(self.backup / "rekey-manifest.json")
        self.assertEqual(snapshot(self.root), before)

    def test_restore_refuses_a_record_with_no_complete_pair(self):
        self.make_store()
        self.run_rekey(apply=True, backup_dir=self.backup)
        (self.root / f"{self.expected_new_keys()[self.rows[0]['id']]}.npy").unlink()
        before = snapshot(self.root)
        with self.assertRaisesRegex(IntakeError, "^restore_pair_missing$"):
            rekey.restore_feature_store(self.backup / "rekey-manifest.json")
        self.assertEqual(snapshot(self.root), before)

    def test_restore_refuses_a_missing_backup_receipt(self):
        self.make_store()
        self.run_rekey(apply=True, backup_dir=self.backup)
        next(self.backup.glob("[0-9a-f]*.json")).unlink()
        before = snapshot(self.root)
        with self.assertRaisesRegex(IntakeError, "^restore_backup_missing$"):
            rekey.restore_feature_store(self.backup / "rekey-manifest.json")
        self.assertEqual(snapshot(self.root), before)

    def test_apply_needs_a_new_or_empty_backup_directory_outside_the_store(self):
        self.make_store()
        with self.assertRaisesRegex(IntakeError, "^rekey_backup_required$"):
            self.run_rekey(apply=True)
        self.backup.mkdir()
        (self.backup / "earlier.json").write_bytes(b"{}")
        self.assert_refused("rekey_backup_not_empty")
        inside = self.root / "backup"
        with self.assertRaisesRegex(IntakeError, "^rekey_backup_location$"):
            self.run_rekey(apply=True, backup_dir=inside)

    def test_empty_existing_backup_directory_is_accepted(self):
        self.make_store()
        self.backup.mkdir()
        self.run_rekey(apply=True, backup_dir=self.backup)
        self.assertTrue((self.backup / "rekey-manifest.json").is_file())

    # -- the real resolver: each provenance check refuses ----------------------

    def test_old_provenance_that_differs_from_the_plan_is_refused(self):
        cases = {
            "source row": lambda identity, metadata: identity.update(source_row_sha256="9" * 64),
            "record authority": lambda identity, metadata: identity.update(record_authority_sha256="9" * 64),
            "projection": lambda identity, metadata: identity.update(projection_sha256="9" * 64),
            "storage projection": lambda identity, metadata: identity.update(storage_projection="other_layout"),
            "prepared recording": lambda identity, metadata: identity.update(prepared_pcm_sha256="9" * 64),
            "original recording": lambda identity, metadata: metadata.update(original_pcm_sha256="9" * 64),
        }
        for name, mutate in cases.items():
            with self.subTest(change=name):
                self.setUp()
                self.make_store(mutate)
                self.assert_refused("rekey_provenance_mismatch")

    def test_old_runtime_that_differs_from_the_current_one_is_refused(self):
        def other_identity_runtime(identity, metadata):
            identity["runtime_identity"]["tensorflow_version"] = "other-runtime"

        def other_bindings_runtime(identity, metadata):
            metadata["intake_bindings"]["runtime_identity"]["tensorflow_version"] = "other-runtime"

        for name, mutate in {"identity": other_identity_runtime, "bindings": other_bindings_runtime}.items():
            with self.subTest(changed=name):
                self.setUp()
                self.make_store(mutate)
                self.assert_refused("rekey_runtime_mismatch")

    def test_old_models_that_differ_from_the_profile_are_refused(self):
        def other_recorded_models(identity, metadata):
            metadata["backend_identity"]["models"]["embedding"]["sha256"] = "9" * 64

        self.make_store(other_recorded_models)
        self.assert_refused("rekey_models_mismatch")

    def test_a_store_extracted_with_other_models_is_refused(self):
        other = deepcopy(self.plan.profile.document)
        other["models"]["embedding"]["sha256"] = "9" * 64

        def recorded_models(identity, metadata):
            metadata["backend_identity"]["models"] = other["models"]

        self.make_store(recorded_models, every_record=True, profile_document=other)
        self.assert_refused("rekey_models_mismatch")

    def test_old_backend_kind_that_differs_from_the_profile_is_refused(self):
        def other_backend(identity, metadata):
            metadata["backend_identity"]["kind"] = "other_backend"

        self.make_store(other_backend)
        self.assert_refused("rekey_backend_mismatch")

    def test_a_store_extracted_under_other_frontend_or_selected_settings_is_refused(self):
        document = self.plan.profile.document
        names = {"frontend": next(name for name, value in document["frontend"].items()
                                  if type(value) is float),
                 "selected": "zero_samples_each_side"}
        for section, name in names.items():
            with self.subTest(section=section, member=name):
                self.setUp()
                other = deepcopy(document)
                other[section][name] += 1
                self.make_store(profile_document=other)
                self.assert_refused("rekey_profile_mismatch")

    def test_a_receipt_whose_profile_digest_is_recorded_inconsistently_is_refused(self):
        def other_metadata_digest(identity, metadata):
            metadata["profile_sha256"] = "9" * 64

        def other_identity_digest(identity, metadata):
            identity["profile_sha256"] = "9" * 64

        for name, mutate in {"receipt": other_metadata_digest, "identity": other_identity_digest}.items():
            with self.subTest(changed=name):
                self.setUp()
                self.make_store(mutate)
                self.assert_refused("rekey_profile_mismatch")

    def test_each_wrong_legacy_argument_is_refused_as_a_profile_mismatch(self):
        wrong = {"profile schema": rekey.LegacyIdentifiers(LEGACY.receipt_schema, "other", LEGACY.profile_identity),
                 "profile identity": rekey.LegacyIdentifiers(LEGACY.receipt_schema, LEGACY.profile_schema, "other")}
        for name, legacy in wrong.items():
            with self.subTest(argument=name):
                self.setUp()
                self.make_store()
                self.assert_refused("rekey_profile_mismatch", resolver=rekey.build_resolver(self.plan, legacy))

    def test_a_wrong_legacy_receipt_schema_argument_is_refused(self):
        self.make_store()
        self.assert_refused("rekey_receipt_schema", legacy_receipt_schema="other")

    def test_legacy_arguments_must_be_non_empty_text(self):
        for values in ((None, "a", "b"), ("a", "", "b"), ("a", "b", 3)):
            with self.subTest(values=values), self.assertRaisesRegex(IntakeError, "^rekey_legacy_argument$"):
                rekey.LegacyIdentifiers(*values)

    def test_record_without_prepared_pcm_or_unknown_to_the_plan_is_refused(self):
        def without_pcm(identity, metadata):
            metadata["prepared_pcm_sha256"] = "short"

        def unknown_record(identity, metadata):
            metadata["row_id"] = "not-in-the-plan"

        for name, reason, mutate in (("pcm", "rekey_provenance_missing", without_pcm),
                                     ("record", "rekey_record_unknown", unknown_record)):
            with self.subTest(change=name):
                self.setUp()
                self.make_store(mutate)
                self.assert_refused(reason)

    # -- the store itself ------------------------------------------------------

    def test_key_that_is_not_the_digest_of_the_recorded_identity_is_refused(self):
        old = self.make_store()
        key = old[self.rows[0]["id"]][0]
        path = self.root / f"{key}.json"
        receipt = json.loads(path.read_bytes())
        receipt["metadata"]["feature_identity"]["storage_projection"] = "edited_after_keying"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        self.assert_refused("rekey_old_identity")

    def test_array_that_does_not_match_its_receipt_is_refused(self):
        old = self.make_store()
        key = old[self.rows[0]["id"]][0]
        path = self.root / f"{key}.json"
        receipt = json.loads(path.read_bytes())
        receipt["array_sha256"] = "0" * 64
        path.write_text(json.dumps(receipt), encoding="utf-8")
        self.assert_refused("rekey_array_mismatch")

    def test_unknown_member_or_unpaired_receipt_is_refused_without_change(self):
        old = self.make_store()
        (self.root / "foreign.bin").write_bytes(b"unknown")
        self.assert_refused("rekey_unknown_file")
        (self.root / "foreign.bin").unlink()
        (self.root / f"{old[self.rows[0]['id']][0]}.npy").unlink()
        (self.root / f"{'0' * 64}.npy").write_bytes(b"x")
        self.assert_refused("rekey_pair")

    def test_member_that_is_not_a_plain_file_is_refused(self):
        old = self.make_store()
        receipt = self.root / f"{old[self.rows[0]['id']][0]}.json"
        receipt.unlink()
        receipt.mkdir()
        self.assert_refused("rekey_unknown_file")

    def rewrite_first_receipt(self, change):
        """Store the first receipt changed in place by `change`, or as the bytes `change` returns."""
        key = next(iter(self.make_store().values()))[0]
        path = self.root / f"{key}.json"
        document = json.loads(path.read_bytes())
        content = change(document)
        path.write_bytes(json.dumps(document).encode("utf-8") if content is None else content)

    def test_receipt_that_is_not_a_parsable_document_is_refused(self):
        cases = {
            "empty": b"",
            "not json": b"{not json",
            "invalid utf-8": b"\xff\xfe{}",
            "array": b"[]",
            "null": b"null",
            "duplicate member": b'{"schema": 1, "schema": 2}',
            "non-finite number": b'{"array_bytes": NaN}',
            "nesting beyond the parser": b'{"metadata": ' + b"[" * NESTING_DEPTH + b"]" * NESTING_DEPTH + b"}",
            "integer beyond the parser": b'{"array_bytes": ' + b"9" * INTEGER_DIGITS + b"}",
        }
        for name, content in cases.items():
            with self.subTest(receipt=name):
                self.setUp()
                self.rewrite_first_receipt(lambda document: content)
                self.assert_refused("rekey_receipt")

    def test_receipt_members_of_the_wrong_shape_are_refused(self):
        missing = object()
        wrong_shapes = (missing, None, [], "text", 7)
        members = (
            ("metadata", ("metadata",), "rekey_receipt", wrong_shapes),
            ("feature identity", ("metadata", "feature_identity"), "rekey_receipt", wrong_shapes),
            ("intake bindings", ("metadata", "intake_bindings"), "rekey_receipt", wrong_shapes),
            ("backend identity", ("metadata", "backend_identity"), "rekey_receipt", wrong_shapes),
            ("record id", ("metadata", "row_id"), "rekey_record_unknown", (*wrong_shapes, {})),
            ("prepared recording", ("metadata", "prepared_pcm_sha256"), "rekey_provenance_missing",
             (*wrong_shapes, {})),
            ("receipt schema", ("schema",), "rekey_receipt_schema", wrong_shapes),
            ("cache key", ("metadata", "cache_key"), "rekey_old_identity", wrong_shapes),
            ("array digest", ("array_sha256",), "rekey_array_mismatch", wrong_shapes),
            ("array size", ("array_bytes",), "rekey_array_mismatch", wrong_shapes))
        for name, path, reason, values in members:
            for value in values:
                def change(document):
                    target = document
                    for step in path[:-1]:
                        target = target[step]
                    if value is missing:
                        del target[path[-1]]
                    else:
                        target[path[-1]] = value

                with self.subTest(member=name, value="missing" if value is missing else value):
                    self.setUp()
                    self.rewrite_first_receipt(change)
                    self.assert_refused(reason)

    def test_identity_text_that_cannot_be_encoded_is_a_malformed_receipt(self):
        self.rewrite_first_receipt(
            lambda document: document["metadata"]["feature_identity"].update(note=LONE_SURROGATE))
        self.assert_refused("rekey_receipt")

    def test_oversized_receipt_is_refused_before_it_is_read(self):
        self.rewrite_first_receipt(lambda document: b" " * (self.limit + 1))
        read_bytes = Path.read_bytes

        def guarded(path):
            self.assertLessEqual(path.stat().st_size, self.limit, "a receipt over the bound was read")
            return read_bytes(path)

        before = snapshot(self.root)
        with patch.object(Path, "read_bytes", guarded), self.assertRaisesRegex(
                IntakeError, "^rekey_receipt_size$"):
            self.run_rekey()
        self.assertEqual(snapshot(self.root), before)

    def test_resolver_answers_that_do_not_form_a_new_identity_are_refused(self):
        real = rekey.build_resolver(self.plan, LEGACY)
        old = self.make_store()

        def wrong_cache_key(metadata):
            return {**real(metadata), "cache_key": "0" * 64}

        first = real(json.loads((self.root / f"{old[self.rows[0]['id']][0]}.json").read_bytes())["metadata"])
        old_keys = sorted(key for key, _ in old.values())

        def same_target(metadata):
            return first

        def collides_with_an_old_name(metadata):
            other = old_keys[(old_keys.index(metadata["cache_key"]) + 1) % len(old_keys)]
            receipt = json.loads((self.root / f"{other}.json").read_bytes())
            return {"cache_key": other, "feature_identity": receipt["metadata"]["feature_identity"]}

        self.assert_refused("rekey_new_identity", resolver=wrong_cache_key)
        self.assert_refused("rekey_duplicate_target", resolver=same_target)
        self.assert_refused("rekey_target_exists", resolver=collides_with_an_old_name)

    def test_failed_publication_removes_what_it_created_and_keeps_the_old_pairs(self):
        self.make_store()
        before = snapshot(self.root)
        calls = []
        real_link = rekey.os.link

        def failing_link(source, target):
            calls.append(target)
            if len(calls) == 2:
                raise OSError("simulated")
            real_link(source, target)

        with patch.object(rekey.os, "link", side_effect=failing_link), self.assertRaises(OSError):
            self.run_rekey(apply=True, backup_dir=self.backup)
        self.assertEqual(snapshot(self.root), before)

    # -- the old profile definition --------------------------------------------

    def test_old_profile_digest_follows_the_old_projection_of_the_current_profile(self):
        document = self.plan.profile.document
        self.assertEqual(rekey.pre_epic_profile_sha256(document, LEGACY),
                         digest(old_projection(document, LEGACY)))
        changed = deepcopy(document)
        changed["models"]["mel"]["sha256"] = "9" * 64
        self.assertNotEqual(rekey.pre_epic_profile_sha256(changed, LEGACY),
                            rekey.pre_epic_profile_sha256(document, LEGACY))

    def test_command_checks_applies_and_restores_the_configured_cache(self):
        cache = Path(self.plan.config["paths"]["cache"])
        cache.mkdir()
        self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
        self.root = cache
        self.make_store()
        before = snapshot(cache)
        base = ["--config", str(self.config_path), "--legacy-receipt-schema", LEGACY.receipt_schema,
                "--legacy-profile-schema", LEGACY.profile_schema,
                "--legacy-profile-identity", LEGACY.profile_identity]

        def command(*arguments):
            output = io.StringIO()
            with redirect_stdout(output):
                code = rekey.main([*arguments])
            return code, json.loads(output.getvalue())

        self.assertEqual(command(*base), (0, {"dry_run": True, "records": len(self.rows)}))
        self.assertEqual(snapshot(cache), before)
        code, applied = command(*base, "--apply", "--backup-dir", str(self.backup))
        self.assertEqual((code, applied["dry_run"], applied["records"]), (0, False, len(self.rows)))
        self.assertNotEqual(snapshot(cache).keys(), before.keys())
        code, restored = command("--restore", applied["manifest"])
        self.assertEqual((code, restored), (0, {"restored": len(self.rows)}))
        self.assertEqual(snapshot(cache), before)

    def test_command_reports_a_refusal_without_a_traceback(self):
        base = ["--config", str(self.config_path), "--legacy-receipt-schema", LEGACY.receipt_schema,
                "--legacy-profile-schema", "other", "--legacy-profile-identity", LEGACY.profile_identity]
        cache = Path(self.plan.config["paths"]["cache"])
        cache.mkdir()
        self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
        self.root = cache
        self.make_store()
        before = snapshot(cache)
        errors = io.StringIO()
        with patch("sys.stderr", errors):
            self.assertEqual(rekey.main(base), 2)
        self.assertIn("rekey_profile_mismatch", errors.getvalue())
        self.assertEqual(snapshot(cache), before)


    def test_command_reports_a_malformed_receipt_without_a_traceback(self):
        cache = Path(self.plan.config["paths"]["cache"])
        cache.mkdir()
        self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
        self.root = cache
        self.rewrite_first_receipt(lambda document: document["metadata"].update(intake_bindings=[]))
        before = snapshot(cache)
        base = ["--config", str(self.config_path), "--legacy-receipt-schema", LEGACY.receipt_schema,
                "--legacy-profile-schema", LEGACY.profile_schema,
                "--legacy-profile-identity", LEGACY.profile_identity]
        errors = io.StringIO()
        with patch("sys.stderr", errors):
            self.assertEqual(rekey.main(base), 2)
        lines = errors.getvalue().splitlines()
        self.assertTrue(all(json.loads(line)["type"] == "digest" for line in lines[:-1]))
        self.assertEqual(lines[-1], "re-key refused: rekey_receipt")
        self.assertEqual(snapshot(cache), before)


class FeatureStoreRekeyCommandTest(unittest.TestCase):
    def test_command_requires_the_three_legacy_arguments(self):
        for missing in ("--legacy-receipt-schema", "--legacy-profile-schema", "--legacy-profile-identity"):
            arguments = ["--config", "unused.json", "--legacy-receipt-schema", "a",
                         "--legacy-profile-schema", "b", "--legacy-profile-identity", "c"]
            index = arguments.index(missing)
            del arguments[index:index + 2]
            with self.subTest(missing=missing), redirect_stderr(io.StringIO()),                     self.assertRaises(SystemExit) as raised:
                rekey.main(arguments)
            self.assertEqual(raised.exception.code, 2)

    def test_apply_requires_a_backup_directory_and_restore_takes_nothing_else(self):
        base = ["--config", "unused.json", "--legacy-receipt-schema", "a",
                "--legacy-profile-schema", "b", "--legacy-profile-identity", "c"]
        for arguments in (base + ["--apply"], ["--restore", "manifest.json", "--apply"],
                          ["--restore", "manifest.json", "--config", "unused.json"]):
            with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()),                     self.assertRaises(SystemExit) as raised:
                rekey.main(arguments)
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
