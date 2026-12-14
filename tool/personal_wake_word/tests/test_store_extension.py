"""Extracting the records of an extension into the store of its base, with a scripted frontend (no GPU).

The base of these cases is the complete extraction of the preparation, with the handoff cut to the base's rows: an extraction
that selects fewer rows than its preparation holds is refused (`extraction_store_partial`), so a base is never a partial store.

Expected behaviour of an extension: the records of the base are not extracted
again and their pairs are the same files; the handoff of the extended store holds the rows of the base (their keys and digests
as they were, located in the extended store) and the new ones, in id order, as a store extracted whole holds them; an origin that differs from the base's in what the records are
made with refuses the extension before it writes; the reader accepts the receipts of both extractions.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .. import dataset_issue, training_sample
from ..feature_extraction import store_extension, store_producer
from ..feature_extraction.store_extension import EARLIER_BINDINGS, BaseStore
from ..hop_layout import stored_hop_bytes
from ..intake.profile import IntakeError, digest
from ..training_config import load_start_plan
from .test_gpu_feature_extraction import Scenario, session, sha256_of
from .training_support import write_json


def without_locator(row):
    """A handoff row less the members that say where its pair files are."""
    return {**row, **{role: {member: value for member, value in row[role].items() if member not in ("relative", "source_path")}
                      for role in ("array", "receipt")}}


class ExtensionScenario(Scenario):
    """The synthetic plan, cut in two by its selected ids: the records of a base and the records an extension adds."""

    def setUp(self):
        super().setUp()
        ids = [row["id"] for row in self.plan.rows]
        self.assertGreaterEqual(len(ids), 2)
        self.base_ids, self.new_ids = ids[:1], ids[1:]
        self.base_plan = self.plan_of(self.base_ids, "base")
        self.new_plan = self.plan_of(self.new_ids, "new")

    def plan_of(self, ids, name):
        """The start configuration of the scenario with other selected ids and its own output, cache and reservation."""
        document = json.loads((self.root / "config.json").read_bytes())
        document["selected_ids"] = list(ids)
        for member, leaf in (("output", "documents"), ("cache", "store"), ("fit_reservation", "reservation")):
            document["paths"][member] = str(self.root / (name + "-" + leaf))
        path = self.root / (name + "-config.json")
        write_json(path, document)
        return load_start_plan(path)

    results = 0

    def run_extraction(self, plan, *, base=None, gpu=None, result=None):
        self.plan = plan
        self.store = Path(plan.config["paths"]["cache"])
        self.documents = Path(plan.config["paths"]["output"])
        self.results += 1
        qualified = self.qualification_file(name="result-%d.json" % self.results) if result is None else result
        self.read = []

        def samples(plan, row, asset):
            self.read.append(row["id"])
            return self.samples[row["id"]]
        with patch.object(store_producer, "read_train_pcm", side_effect=samples):
            return store_producer.extract_store(plan, self.assets, gpu or session(self.profile), qualified,
                                                store=self.store, documents=self.documents, base=base)

    def handoff_of(self, documents):
        return json.loads((Path(documents) / store_producer.HANDOFF_FILE).read_bytes())

    def make_base(self):
        """The base: every record of the preparation extracted once (`whole_documents`), its handoff cut to the rows of the base.

        The pairs of the new rows stay in the base's store; the base names only its own, so `adopt` places those.
        """
        self.run_extraction(self.plan_of(self.base_ids + self.new_ids, "whole"))
        self.base_store, self.whole_documents = self.store, self.documents
        handoff = self.handoff_of(self.whole_documents)
        rows = [row for row in handoff["rows"] if row["id"] in self.base_ids]
        self.base_documents = self.root / "base-documents"
        self.base_documents.mkdir()
        write_json(self.base_documents / store_producer.HANDOFF_FILE,
                   {**handoff, "rows": rows, "store": {**handoff["store"], "pair_files": 2 * len(rows)}})
        return BaseStore.open(self.base_documents / store_producer.HANDOFF_FILE)

    def extended(self):
        """The base extracted first, then the new records extracted as its extension; returns the summary."""
        base = self.make_base()
        self.gpu = session(self.profile)
        return self.run_extraction(self.new_plan, base=base, gpu=self.gpu)


class ExtensionTests(ExtensionScenario):
    def test_extension_extracts_the_new_records_only_and_the_store_holds_every_pair(self):
        summary = self.extended()
        self.assertEqual((summary["extracted_records"], summary["records"]), (len(self.new_ids), len(self.samples)))
        self.assertEqual(summary["extension"]["base_records"], len(self.base_ids))
        self.assertEqual(sorted(path.name for path in self.store.iterdir()),
                         sorted(name for row in self.handoff_of(self.documents)["rows"]
                                for name in (row["cache_key"] + ".npy", row["cache_key"] + ".json")))
        # The audio of the new records was read and the frontend ran for them, and for no record of the base.
        self.assertEqual(self.read, self.new_ids)
        self.assertGreater(self.gpu.invocations["embedding"], 0)

    def test_a_second_extraction_into_the_same_store_computes_nothing_and_changes_no_file(self):
        self.extended()
        before = {path.name: sha256_of(path) for path in self.store.iterdir()}
        gpu = session(self.profile)
        # The documents of a run must not exist; the store may hold the earlier run's pairs, which are authenticated and reused.
        self.documents.rename(self.documents.with_name("first-documents"))
        base = BaseStore.open(self.base_documents / store_producer.HANDOFF_FILE)
        summary = self.run_extraction(self.new_plan, base=base, gpu=gpu)
        self.assertEqual((summary["extracted_records"], summary["reused_records"]), (0, len(self.new_ids)))
        self.assertEqual(summary["extension"]["base_pairs"], {"linked": 0, "copied": 0, "present": 2 * len(self.base_ids)})
        self.assertEqual(before, {path.name: sha256_of(path) for path in self.store.iterdir()})

    def test_the_pairs_of_the_base_are_the_same_files(self):
        self.extended()
        base_rows = self.handoff_of(self.base_documents)["rows"]
        for row in base_rows:
            for role in ("array", "receipt"):
                name = row["cache_key"] + (".npy" if role == "array" else ".json")
                self.assertEqual(sha256_of(self.store / name), row[role]["sha256"])
                self.assertEqual(sha256_of(self.base_store / name), row[role]["sha256"])
        self.assertEqual(sum(summary for summary in (self.handoff_of(self.documents)["extraction"]["extension"]["base_pairs"]
                                                      [kind] for kind in ("linked", "copied", "present"))),
                         2 * len(base_rows))

    def test_the_handoff_rows_are_those_of_a_store_extracted_whole_in_id_order(self):
        self.extended()
        extended = self.handoff_of(self.documents)
        whole = self.handoff_of(self.whole_documents)
        self.assertEqual([row["id"] for row in extended["rows"]], sorted(row["id"] for row in extended["rows"]))
        self.assertEqual({row["id"]: (row["cache_key"], row["array"]["sha256"], row["receipt"]["sha256"])
                          for row in extended["rows"]},
                         {row["id"]: (row["cache_key"], row["array"]["sha256"], row["receipt"]["sha256"])
                          for row in whole["rows"]})
        self.assertEqual(extended["store"]["pair_files"], whole["store"]["pair_files"])
        self.assertEqual(extended["store"]["layout"], whole["store"]["layout"])

    def test_every_row_of_the_extended_handoff_names_the_extended_store_whatever_the_base_s_was_called(self):
        self.extended()
        self.assertNotEqual(self.base_store.name, self.store.name)
        extended = self.handoff_of(self.documents)
        base_rows = {row["id"]: row for row in self.handoff_of(self.base_documents)["rows"]}
        for row in extended["rows"]:
            for role, suffix in (("array", ".npy"), ("receipt", ".json")):
                name = row["cache_key"] + suffix
                self.assertEqual((row[role]["relative"], row[role]["source_path"]),
                                 (self.store.name + "/" + name, str(self.store / name)))
            if row["id"] in base_rows:
                # Only the locator of a base row changes.
                self.assertEqual(without_locator(row), without_locator(base_rows[row["id"]]))
        # The dataset issue reads the store of the handoff: one directory holds every pair the rows name.
        dataset_issue.list_store(self.store, extended["rows"])

    def test_the_origin_of_the_extended_store_lists_the_bindings_of_the_base_extraction(self):
        self.extended()
        base_origin = self.handoff_of(self.base_documents)["origin"]
        origin = self.handoff_of(self.documents)["origin"]
        identity = origin["receipt_identity"]
        self.assertEqual(identity[EARLIER_BINDINGS], [base_origin["receipt_identity"]["qualification_intake_bindings"]])
        without = deepcopy(origin)
        without["receipt_identity"].pop(EARLIER_BINDINGS)
        self.assertEqual(without, base_origin)

    def test_the_reader_accepts_every_receipt_of_both_extractions_under_the_extended_origin(self):
        self.extended()
        handoff = self.handoff_of(self.documents)
        config = {"feature_origin": {"path": str(self.documents / store_producer.DECLARATION_FILE)},
                  "limits": {"metadata_bytes": 1_000_000}, "origin": handoff["origin"]}
        plan = type("Plan", (), {"config": config, "profile": self.profile})()
        for row in handoff["rows"]:
            training_sample._selected_receipt(plan, row, json.loads((self.store / (row["cache_key"] + ".json")).read_bytes()))

    def test_an_extension_of_an_extension_lists_the_bindings_of_every_part_below_it_oldest_first(self):
        self.extended()
        origin = self.handoff_of(self.documents)["origin"]
        handoff = {"origin": origin, "rows": [], "store": {}}
        newest = deepcopy(origin)
        newest["receipt_identity"]["qualification_intake_bindings"]["manifest_sha256"] = "5" * 64
        newest["receipt_identity"].pop(EARLIER_BINDINGS)
        composed = BaseStore(handoff, self.store).composed_origin(newest)["receipt_identity"]
        bindings = origin["receipt_identity"]
        self.assertEqual(composed[EARLIER_BINDINGS], [*bindings[EARLIER_BINDINGS], bindings["qualification_intake_bindings"]])
        self.assertEqual(composed["qualification_intake_bindings"]["manifest_sha256"], "5" * 64)


class RefusalTests(ExtensionScenario):
    def base(self):
        return self.make_base()

    def refuse(self, base, reason):
        with self.assertRaises(IntakeError) as raised:
            self.run_extraction(self.new_plan, base=base)
        self.assertEqual(str(raised.exception), reason)

    def test_an_origin_that_differs_from_the_base_s_refuses_before_a_pair_is_written(self):
        base = self.base()
        base.handoff["origin"]["receipt_identity"]["runtime_identity"]["numpy_version"] = "other"
        self.refuse(base, "extension_origin_changed: receipt_identity.runtime_identity.numpy_version")
        self.assertEqual(list(Path(self.new_plan.config["paths"]["cache"]).iterdir()), [])
        self.assertFalse(Path(self.new_plan.config["paths"]["output"]).exists())

    def test_each_member_of_the_origin_that_the_records_are_made_with_is_named(self):
        changes = {
            "backend.precision": lambda origin: origin["backend"].update(precision="float16"),
            "receipt_identity.extraction_profile_sha256":
                lambda origin: origin["receipt_identity"].update(extraction_profile_sha256="0" * 64),
            "receipt_identity.implementation": lambda origin: origin["receipt_identity"].update(implementation={}),
            "receipt_identity.qualification_backend_identity":
                lambda origin: origin["receipt_identity"]["qualification_backend_identity"].update(models={}),
            "receipt_identity.qualification_intake_bindings.runtime_identity":
                lambda origin: origin["receipt_identity"]["qualification_intake_bindings"].update(runtime_identity={})}
        for member, change in changes.items():
            with self.subTest(member):
                base = self.fresh_base()
                change(base.handoff["origin"])
                with self.assertRaises(IntakeError) as raised:
                    self.run_extraction(self.new_plan, base=base)
                self.assertTrue(str(raised.exception).startswith("extension_origin_changed: " + member),
                                str(raised.exception))

    def fresh_base(self):
        if not hasattr(self, "_base_handoff"):
            self.make_base()
            self._base_handoff = self.base_documents / store_producer.HANDOFF_FILE
        return BaseStore.open(self._base_handoff)

    def test_a_store_layout_other_than_the_base_s_refuses(self):
        base = self.base()
        base.handoff["store"]["layout"] = {**base.handoff["store"]["layout"], "window_hops": 1}
        self.refuse(base, "extension_origin_changed: store.layout")

    def test_the_preparation_digests_alone_do_not_refuse(self):
        base = self.base()
        for name in ("manifest_sha256", "registry_sha256", "authority_sha256"):
            base.handoff["origin"][name] = "1" * 64
            base.handoff["origin"]["receipt_identity"]["qualification_intake_bindings"][name] = "1" * 64
        self.run_extraction(self.new_plan, base=base)

    def test_a_pair_of_the_base_that_is_not_the_pinned_bytes_is_refused(self):
        base = self.base()
        victim = self.base_store / (base.rows[0]["cache_key"] + ".npy")
        data = bytearray(victim.read_bytes())
        data[-1] ^= 0xFF
        victim.write_bytes(bytes(data))
        self.refuse(base, "extension_store_pair_changed: " + victim.name)

    def test_a_record_the_base_holds_is_refused(self):
        base = self.base()
        plan = self.plan_of(self.new_ids + self.base_ids, "overlap")
        with self.assertRaises(IntakeError) as raised:
            self.run_extraction(plan, base=base)
        self.assertEqual(str(raised.exception).split(":")[0], "extension_row_in_base")

    def test_a_base_without_a_handoff_of_its_kind_is_refused(self):
        self.make_base()
        path = self.whole_documents / store_producer.HANDOFF_FILE
        document = json.loads(path.read_bytes())
        document["kind"] = "other"
        write_json(self.root / "other-handoff.json", document)
        with self.assertRaises(IntakeError) as raised:
            BaseStore.open(self.root / "other-handoff.json")
        self.assertEqual(str(raised.exception), "extension_base_handoff_invalid")


class CoverageTests(ExtensionScenario):
    """A store holds a record for every row of its preparation: a partial store is refused before any array is written."""

    def refused(self, plan, reason, base=None):
        with self.assertRaises(IntakeError) as raised:
            self.run_extraction(plan, base=base)
        self.assertRegex(str(raised.exception), reason)
        self.assertEqual(list(Path(plan.config["paths"]["cache"]).glob("*")), [], "no pair was written")
        self.assertFalse(Path(plan.config["paths"]["output"]).exists(), "no document was written")

    def test_a_start_that_selects_part_of_the_preparation_is_refused_without_a_base(self):
        # The extension's own start configuration (the new rows only) extracted without `--extends`: a store of those rows.
        self.refused(self.new_plan, r"^extraction_store_partial: the selected rows: 1 of 2 rows of the preparation with windows "
                                    r"have no record: %s$" % self.base_ids[0])

    def test_a_base_handoff_that_lacks_a_row_the_selection_does_not_name_is_refused(self):
        base = self.make_base()
        base.rows = []
        self.refused(self.new_plan, r"^extraction_store_partial: the selected rows and the base's: 1 of 2 rows of the "
                                    r"preparation with windows have no record: %s$" % self.base_ids[0], base=base)

    def test_a_base_row_that_is_no_row_of_the_preparation_is_refused(self):
        base = self.make_base()
        base.rows = [*base.rows, {**base.rows[0], "id": "ghost"}]
        self.refused(self.new_plan, r"^extraction_store_foreign_rows: the selected rows and the base's: 1 records are no row "
                                    r"of the preparation: ghost$", base=base)

    def test_every_row_of_a_whole_extraction_carries_the_digest_of_its_preparation_row(self):
        # What a base handoff is checked against: `row_sha256` of each row is the digest of the manifest's row of its id.
        self.run_extraction(self.plan_of(self.base_ids + self.new_ids, "whole"))
        items = {item["id"]: item for item in self.plan.preparation.manifest_view["items"]}
        rows = self.handoff_of(self.documents)["rows"]
        self.assertEqual(sorted(row["id"] for row in rows), sorted(items))
        for row in rows:
            self.assertEqual(row["row_sha256"], digest(items[row["id"]]), row["id"])

    def test_a_base_handoff_of_another_rendering_with_the_same_ids_is_refused_before_any_array(self):
        # The base handoff of a set rendered otherwise: the same ids and origin, rows whose `row_sha256` is another row's.
        self.make_base()
        handoff = self.handoff_of(self.base_documents)
        victim = handoff["rows"][0]
        item = next(item for item in self.plan.preparation.manifest_view["items"] if item["id"] == victim["id"])
        other_rendering = {**item, "canonical": {**item["canonical"], "pcm_sha256": "f" * 64}}
        victim["row_sha256"] = digest(other_rendering)
        path = self.root / "other-rendering-handoff.json"
        write_json(path, handoff)
        base = BaseStore.open(path, self.base_store)
        self.refused(self.new_plan, r"^extraction_store_row_changed: the selected rows and the base's: 1 of %d records are "
                                    r"not of the preparation's row of their id: %s$" % (len(self.base_ids + self.new_ids),
                                                                                      victim["id"]), base=base)

    def test_a_store_of_the_whole_preparation_and_an_extension_that_completes_it_are_not_refused(self):
        self.run_extraction(self.plan_of(self.base_ids + self.new_ids, "complete"))
        self.assertEqual(len(self.handoff_of(self.documents)["rows"]), len(self.base_ids + self.new_ids))
        self.extended()


class CapacityTests(ExtensionScenario):
    """The free space must hold the new records and, where no hard link can be made, a copy of the base's pairs."""

    def needs(self):
        """The bytes of the new records' arrays, and the reserve, as the configuration states them."""
        _, row_plans = store_producer.selected_rows(self.new_plan)
        storage = self.new_plan.config["storage"]
        profile = self.new_plan.profile
        arrays = sum(stored_hop_bytes(row["indices"], profile.frames, profile.dimensions) + storage["row_overhead_bytes"]
                     for row in row_plans)
        return arrays, storage["free_reserve_bytes"], row_plans

    def check(self, base, store, free, budget=None):
        plan = self.new_plan
        if budget is not None:
            config = plan.config
            config["storage"]["disk_budget_bytes"] = budget
            plan = replace(plan, config_json=json.dumps(config))
        _, row_plans = store_producer.selected_rows(plan)
        with patch.object(store_producer.shutil, "disk_usage", return_value=SimpleNamespace(free=free)):
            store_producer.require_capacity(plan, store, row_plans, base)

    def test_a_copy_of_every_pair_is_counted_when_no_hard_link_can_be_made(self):
        base = self.make_base()
        arrays, reserve, _ = self.needs()
        store = Path(self.new_plan.config["paths"]["cache"])
        # A volume that links takes only the new records: that much free space is enough.
        self.check(base, store, arrays + reserve)
        with patch.object(store_extension.os, "link", side_effect=OSError("cross-device")):
            with self.assertRaises(IntakeError) as raised:
                self.check(base, store, arrays + reserve)
            self.assertEqual(str(raised.exception), "start_disk_reserve")
            self.assertEqual(base.copy_bytes(store), base.pair_bytes())
            self.check(base, store, arrays + reserve + base.pair_bytes())

    def test_a_pair_already_placed_is_not_copied_again_and_not_counted_as_this_runs_bytes(self):
        base = self.make_base()
        arrays, reserve, _ = self.needs()
        store = Path(self.new_plan.config["paths"]["cache"])
        store.mkdir()
        base.adopt(store)
        with patch.object(store_extension.os, "link", side_effect=OSError("cross-device")):
            self.assertEqual(base.copy_bytes(store), 0)
        # The base's pairs in the store are not bytes this run has written: the new records still need their room.
        with self.assertRaises(IntakeError) as raised:
            self.check(base, store, arrays + reserve - 1)
        self.assertEqual(str(raised.exception), "start_disk_reserve")
        self.check(base, store, arrays + reserve)

    def test_the_budget_is_that_of_the_whole_store_the_base_included(self):
        base = self.make_base()
        arrays, _, row_plans = self.needs()
        store = Path(self.new_plan.config["paths"]["cache"])
        with self.assertRaises(IntakeError) as raised:
            self.check(base, store, 1 << 40, budget=arrays + base.pair_bytes() - 1)
        self.assertEqual(str(raised.exception), "start_cache_disk_budget")
        self.check(base, store, 1 << 40, budget=arrays + base.pair_bytes())


if __name__ == "__main__":
    unittest.main()
