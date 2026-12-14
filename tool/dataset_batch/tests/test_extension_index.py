"""The issued index of an extended set, derived from its composed documents and the handoff of the extended store.

Expected behaviour: the index rows of the composed set are those of
the same set prepared whole, in id order, with the route admitting the composed registry as it admits the whole set's. The
extraction is replaced by rows built from the planned geometry of the records, the base's rows being those of the base's own
preparation and the extension's those of the new records, as the handoff of an extended store holds them.
"""
import io
import json
from pathlib import Path

from tool.dataset_batch.tests.extension_support import DATASET, PreparedExtensionCase, read
from tool.personal_wake_word import issued_index
from tool.personal_wake_word.feature_extraction.store_extension import EARLIER_BINDINGS
from tool.personal_wake_word.feature_extraction.store_producer import HANDOFF_KIND, HANDOFF_VERSION
from tool.personal_wake_word.feature_identity import HOP_STORAGE_PROJECTION
from tool.personal_wake_word.hop_layout import stored_array_bytes, store_layout
from tool.personal_wake_word.intake.admission import validate_preparation_document
from tool.personal_wake_word.intake.profile import digest, load_profile
from tool.personal_wake_word.training_config import planned_rows
from tool.personal_wake_word.training_progress import ProgressReporter

BACKEND_KIND = "original_cpu_mel_litert_gpu_embedding"
PLAN_CONFIG = {"purpose": "feature_preparation", "storage": {"row_overhead_bytes": 0}, "sampler": {}}


class IssuedIndexOfExtensionTests(PreparedExtensionCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.profile = load_profile(cls.config["input_profile"]["path"], cls.config["input_profile"]["identity"])

    def documents_of(self, prepared):
        dataset = prepared / DATASET
        return read(dataset / "manifest.json"), read(dataset / "registry.json"), read(dataset / "authority.json")

    def admitted(self, prepared):
        manifest, registry, authority = self.documents_of(prepared)
        selection = manifest["selection"]
        return validate_preparation_document(manifest, selection["manifest_sha256"], registry["entries"], authority,
                                             self.profile)

    def handoff_rows(self, items, store):
        """The rows the extraction hands over for `items`: their planned geometry, a key and pinned pairs of the right size."""
        rows = [row for row in items if row["split"] == "train"]
        result = []
        for plan in planned_rows(rows, self.profile, PLAN_CONFIG):
            row = {member: plan[member] for member in ("id", "row_sha256", "label", "indices", "eligible_ends", "group")}
            key = digest({"record": plan["id"], "row": plan["row_sha256"]})
            row.update(cache_key=key, prepared_pcm_sha256=digest({"prepared": plan["id"]}))
            for role, suffix, size in (("array", ".npy", stored_array_bytes(plan["indices"], self.profile.frames,
                                                                           self.profile.dimensions)),
                                       ("receipt", ".json", 1000)):
                row[role] = {"relative": store + "/" + key + suffix, "source_path": "/%s/%s%s" % (store, key, suffix),
                             "bytes": size, "sha256": digest({role: key})}
            result.append(row)
        return result

    def origin_of(self, plan, earlier=()):
        bindings = {"manifest_sha256": plan.manifest_sha256, "registry_sha256": plan.registry_sha256,
                    "authority_sha256": plan.authority_sha256, "runtime_identity": {"python_version": "test"}}
        identity = {"extraction_profile_sha256": "a" * 64, "full_profile_sha256": self.profile.fingerprint,
                    "runtime_identity": {"python_version": "test"},
                    "implementation": {"storage_projection": HOP_STORAGE_PROJECTION},
                    "qualification_backend_identity": {"kind": BACKEND_KIND, "models": {}},
                    "qualification_intake_bindings": bindings}
        if earlier:
            identity[EARLIER_BINDINGS] = list(earlier)
        return {"backend": {"kind": BACKEND_KIND, "precision": "float32"}, "manifest_sha256": plan.manifest_sha256,
                "registry_sha256": plan.registry_sha256, "authority_sha256": plan.authority_sha256,
                "receipt_identity": identity}

    def derive(self, prepared, rows, origin, name):
        handoff = {"kind": HANDOFF_KIND, "version": HANDOFF_VERSION, "origin": origin,
                   "store": {"directory": "/store", "pair_files": 2 * len(rows), "layout": store_layout(self.profile)},
                   "extraction": {"records": len(rows)}, "rows": rows}
        path = self.directory / (name + "-handoff.json")
        path.write_text(json.dumps(handoff), encoding="utf-8")
        dataset = prepared / DATASET
        return issued_index.derive_issued_documents(
            path, dataset / "manifest.json", dataset / "registry.json", dataset / "authority.json",
            dataset / "protection-evidence.json", self.config["input_profile"]["path"],
            self.config["input_profile"]["identity"], reporter=ProgressReporter(stream=io.StringIO()))

    def whole(self):
        manifest, _, _ = self.documents_of(self.full_prepared)
        plan = self.admitted(self.full_prepared)
        return self.derive(self.full_prepared, self.handoff_rows(manifest["selection"]["items"], "store"),
                           self.origin_of(plan), "whole")

    def extended(self):
        base_manifest, _, _ = self.documents_of(self.base_prepared)
        composed_manifest, _, _ = self.documents_of(self.part_prepared)
        base_plan, plan = self.admitted(self.base_prepared), self.admitted(self.part_prepared)
        base_rows = self.handoff_rows(base_manifest["selection"]["items"], "store")
        base_bindings = self.origin_of(base_plan)["receipt_identity"]["qualification_intake_bindings"]
        new_ids = {row["id"] for row in self.items_of(self.part_root)}
        new_rows = self.handoff_rows([row for row in composed_manifest["selection"]["items"] if row["id"] in new_ids], "store")
        rows = sorted([*base_rows, *new_rows], key=lambda row: row["id"])
        return self.derive(self.part_prepared, rows, self.origin_of(plan, earlier=[base_bindings]), "extended"), base_rows

    def test_the_index_of_the_composed_set_has_the_rows_of_the_set_prepared_whole(self):
        extended, base_rows = self.extended()
        whole = self.whole()
        self.assertEqual(extended["index"]["rows"], whole["index"]["rows"])
        self.assertEqual(extended["index"]["resolved_ids"], whole["index"]["resolved_ids"])
        self.assertEqual(extended["index"]["admission"]["selection_resolution_sha256"],
                         whole["index"]["admission"]["selection_resolution_sha256"])
        self.assertEqual(extended["background_metadata"], whole["background_metadata"])
        self.assertGreater(len(extended["index"]["rows"]), len(base_rows))

    def test_the_issued_route_admits_the_composed_registry_as_it_admits_the_whole_sets(self):
        extended, _ = self.extended()
        self.assertEqual(extended["route_admission"], {"admitted": True, "reason": None})
        self.assertEqual(self.whole()["route_admission"], {"admitted": True, "reason": None})

    def test_the_index_rows_of_the_base_are_its_handoff_rows_as_they_were(self):
        extended, base_rows = self.extended()
        by_id = {row["id"]: row for row in extended["index"]["rows"]}
        for row in base_rows:
            self.assertEqual(by_id[row["id"]], row)

    def test_the_origin_of_the_index_names_the_composed_documents_and_keeps_the_earlier_bindings(self):
        extended, _ = self.extended()
        origin = extended["index"]["origin"]
        self.assertEqual(len(origin["receipt_identity"][EARLIER_BINDINGS]), 1)
        self.assertEqual(origin["registry_sha256"], digest_of_file(self.part_prepared / DATASET / "registry.json"))
        self.assertEqual(origin["manifest_sha256"], digest_of_file(self.part_prepared / DATASET / "manifest.json"))

    def test_a_handoff_of_the_new_records_only_is_a_partial_store_naming_the_base_rows(self):
        # Extraction of the extension's start configuration without `--extends`, or beside a base handoff that lacks rows.
        manifest, _, _ = self.documents_of(self.part_prepared)
        plan = self.admitted(self.part_prepared)
        new_ids = {row["id"] for row in self.items_of(self.part_root)}
        items = manifest["selection"]["items"]
        rows = self.handoff_rows([row for row in items if row["id"] in new_ids], "store")
        windowed = [row["id"] for row in items]  # the fixture's isolated profile gives every row, a clean positive too, windows
        missing = [identifier for identifier in windowed if identifier not in new_ids]
        with self.assertRaisesRegex(Exception, r"^extraction_store_partial: the handoff: %d of %d rows of the preparation with "
                                               r"windows have no record: " % (len(missing), len(windowed))):
            self.derive(self.part_prepared, rows, self.origin_of(plan), "partial")

    def test_a_handoff_of_the_rows_the_start_selects_is_issued_for_the_whole_set_and_for_the_extension(self):
        # What an extraction of the start configurations `prepare` writes holds: every row with windows, which under the
        # fixture's isolated profile is every row of the set, the clean positives too.
        def with_windows(items):
            return list(items)
        manifest, _, _ = self.documents_of(self.full_prepared)
        plan = self.admitted(self.full_prepared)
        whole = self.derive(self.full_prepared, self.handoff_rows(with_windows(manifest["selection"]["items"]), "store"),
                            self.origin_of(plan), "whole-selected")
        base_manifest, _, _ = self.documents_of(self.base_prepared)
        composed, _, _ = self.documents_of(self.part_prepared)
        base_plan, part_plan = self.admitted(self.base_prepared), self.admitted(self.part_prepared)
        base_bindings = self.origin_of(base_plan)["receipt_identity"]["qualification_intake_bindings"]
        rows = self.handoff_rows(with_windows(composed["selection"]["items"]), "store")
        extended = self.derive(self.part_prepared, rows, self.origin_of(part_plan, earlier=[base_bindings]), "extended-selected")
        self.assertEqual(extended["index"]["rows"], whole["index"]["rows"])
        self.assertEqual(len(extended["index"]["rows"]), len(rows))
        self.assertEqual(len(rows), len(composed["selection"]["items"]))
        self.assertTrue(any(row["group"]["view"] == "clean" for row in extended["index"]["rows"]))
        self.assertGreater(len(base_manifest["selection"]["items"]), 0)

    def test_a_handoff_bound_to_the_base_s_documents_is_refused_by_the_composed_preparation(self):
        manifest, _, _ = self.documents_of(self.part_prepared)
        base_plan = self.admitted(self.base_prepared)
        rows = self.handoff_rows(manifest["selection"]["items"], "store")
        with self.assertRaisesRegex(Exception, "issued_index_preparation_drift"):
            self.derive(self.part_prepared, rows, self.origin_of(base_plan), "drift")


def digest_of_file(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    import unittest
    unittest.main()
