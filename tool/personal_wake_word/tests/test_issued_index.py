"""The issued index and background metadata derived from an extraction handoff.

The scenario is the synthetic GPU store of `dataset_issue_builders`: its rows play the handoff's rows, its
registry and producer documents play the preparation. The intake's admission of a rendered envelope has its
own tests; here it is replaced by a function that returns what the real one returns for the same arguments
(the digests of its inputs), so the binding of those digests to the handoff is what is tested. Expected
members are written down by hand, not read from the code.
"""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from .. import dataset_issue, issued_index
from ..feature_extraction.store_producer import HANDOFF_KIND, HANDOFF_VERSION
from ..intake.profile import IntakeError, digest
from ..training_progress import ProgressReporter
from . import dataset_issue_builders as builders
from .dataset_issue_builders import Base, Case, sha256, write_json

PROFILE_ID = builders.PROFILE
INDEX_SCHEMA = "transferred-sampling-index"
PROJECTION = "eligible_positive_all_negative"
SAMPLER = {"groups": [], "status": "unresolved_owner_weights", "train_admitted": False}
SELECTION_POLICY_SHA256 = sha256(b"selection policy")
MANIFEST_SELECTION_SHA256 = sha256(b"manifest selection")
AUTHORITY = [{"bytes": 1, "path": "synthetic-authority-source.json", "sha256": sha256(b"synthetic authority")}]
EVIDENCE = {"schema": "protection-evidence"}
GYM = "gym"


def admission_by_digests(document, expected_manifest_sha256, partitions, expected_authority, profile):
    """What `validate_preparation_document` returns: the digests of the manifest, registry and authority it was given."""
    return SimpleNamespace(manifest_sha256=expected_manifest_sha256, registry_sha256=digest(partitions),
                           authority_sha256=digest(expected_authority))


def dataset_issue_files():
    """The files a dataset issue lists, written out by hand."""
    return {"background-metadata.json", "feature-origin.json", "index-intake-profiles.json", "index.json",
            "registry.json", "training_record_identities.json", "transfer-inventory.json",
            "transfer-locators.json", "transfer-lock.json", "transfer-readback.json", "transfer-receipt.json"}


class Preparation:
    """The handoff and the preparation documents of one scenario, written into the case's input directory."""

    def __init__(self, case, *, registry_edit=None, handoff_edit=None, items_edit=None):
        self.case = case
        inputs = case.inputs
        self.registry = json.loads((inputs / "registry.json").read_bytes())
        if registry_edit:
            registry_edit(self.registry)
        self.registry_path = inputs / "prep-registry.json"
        write_json(self.registry_path, self.registry)
        self.authority_path = inputs / "prep-authority.json"
        write_json(self.authority_path, AUTHORITY)
        self.evidence_path = inputs / "prep-protection-evidence.json"
        write_json(self.evidence_path, EVIDENCE)
        self.rows = [self._handoff_row(row) for row in case.rows]
        self.items = [self._item(row, source) for row, source in zip(self.rows, case.record_manifest["selection"]["items"])]
        if items_edit:
            items_edit(self.items)
        # The extraction writes each row's `row_sha256` as the digest of the preparation's item (`planned_rows`); the rows of
        # the scenario come from another store, so they are bound to the items here, after any edit of the items.
        by_id = {item["id"]: item for item in self.items}
        for row in self.rows:
            if row["id"] in by_id:
                row["row_sha256"] = digest(by_id[row["id"]])
        self.manifest = {"schema": "dataset-preparation-manifest", "selection": {
            "manifest_sha256": MANIFEST_SELECTION_SHA256, "selection_policy_sha256": SELECTION_POLICY_SHA256,
            "sampler": SAMPLER, "items": self.items}}
        self.manifest_path = inputs / "prep-manifest.json"
        write_json(self.manifest_path, self.manifest)
        store = {"directory": str(case.store_root / case.cache_prefix), "pair_files": 2 * len(self.rows)}
        if case.per_hop:
            store["layout"] = deepcopy(case.layout)
        self.handoff = {"kind": HANDOFF_KIND, "version": HANDOFF_VERSION, "origin": self._origin(),
                        "store": store, "extraction": {"records": len(self.rows)}, "rows": self.rows}
        if handoff_edit:
            handoff_edit(self.handoff)
        self.handoff_path = inputs / "prep-extraction-handoff.json"
        write_json(self.handoff_path, self.handoff)
        self.output = case.repository / builders.PRIVATE_DIRECTORY / "issued-documents"

    @staticmethod
    def _handoff_row(row):
        """An index row as the extraction writes it: the issuing path is named `source_path`."""
        issued = deepcopy(row)
        for role in ("array", "receipt"):
            issued[role]["source_path"] = issued[role].pop("original_path")
        return issued

    @staticmethod
    def _item(row, source):
        group = row["group"]
        item = {**source, "split": "train", "role": "positive" if row["label"] else "negative",
                "variant": group["view"], "train_admitted": False}
        # The geometry the windows follow (`training_config.eligible_hops`): a negative as long as its last window end, a
        # positive whose target the isolated profile of the scenario pads.
        item["canonical"] = {**source["canonical"], "frames": max(row["eligible_ends"])}
        item["target_interval"] = {"samples": [0, 6400]}
        if group["view"] == "mixed":
            item.update(background_id=group["sources"]["background_source"]["base_id"], background=GYM)
        return item

    def _origin(self):
        """The origin block: the receipts' canonical digests, and the profile fingerprint they were extracted under."""
        origin = deepcopy(self.case.origin)
        origin.pop("store_layout", None)  # the extraction states the layout on the handoff's store, not on the origin
        bindings = {"manifest_sha256": MANIFEST_SELECTION_SHA256, "registry_sha256": digest(self.registry["entries"]),
                    "authority_sha256": digest(AUTHORITY)}
        origin.update(bindings)
        origin["receipt_identity"]["full_profile_sha256"] = self.case.base.profile.fingerprint
        origin["receipt_identity"]["qualification_intake_bindings"].update(bindings)
        return origin

    def arguments(self):
        return (self.handoff_path, self.manifest_path, self.registry_path, self.authority_path, self.evidence_path,
                self.case.inputs / "profiles.json", PROFILE_ID)

    def issue(self, **options):
        with mock.patch.object(issued_index, "validate_preparation_document", admission_by_digests):
            return issued_index.issue_documents(*self.arguments(), reporter=ProgressReporter(stream=io.StringIO()),
                                                **options)

    def derive(self):
        with mock.patch.object(issued_index, "validate_preparation_document", admission_by_digests):
            return issued_index.derive_issued_documents(*self.arguments(), reporter=ProgressReporter(stream=io.StringIO()))


class IssuedIndexTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Base(Path(cls.directory.name) / "base")

    def prepare(self, *, per_hop=False, **edits):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.case = Case(self.base, Path(temporary.name) / "case", per_hop=per_hop)
        return Preparation(self.case, **edits)


class DerivedDocumentsTest(IssuedIndexTestCase):
    def test_the_index_carries_the_handoff_rows_and_states_each_digest_from_its_document(self):
        preparation = self.prepare()
        index = preparation.derive()["index"]
        manifest_file, registry_file = (sha256(preparation.manifest_path.read_bytes()),
                                        sha256(preparation.registry_path.read_bytes()))
        resolved = [row["id"] for row in preparation.rows]
        protection = {"partition": "TRAIN", "evidence_sha256": sha256(preparation.evidence_path.read_bytes())}
        self.assertEqual(index["schema"], INDEX_SCHEMA)
        self.assertEqual(index["projection"], PROJECTION)
        self.assertEqual(index["rows"], preparation.rows)
        self.assertEqual(index["resolved_ids"], resolved)
        self.assertEqual(index["profile_sha256"], self.base.profile.fingerprint)
        self.assertEqual(index["selection_sha256"], SELECTION_POLICY_SHA256)
        self.assertEqual(index["sampling_sha256"], digest(SAMPLER))
        self.assertEqual(index["protection"], protection)
        # The two documents the dataset holds are bound by the sha256 of their bytes; the rest as the receipts carry them.
        self.assertEqual(index["origin"], {**preparation.handoff["origin"], "manifest_sha256": manifest_file,
                                           "registry_sha256": registry_file})
        self.assertEqual(index["admission"], {
            "manifest_sha256": manifest_file, "registry_sha256": registry_file,
            "authority_sha256": digest(AUTHORITY), "protection_sha256": digest(protection),
            "selection_resolution_sha256": digest(resolved), "sampler_decision_sha256": digest(SAMPLER)})

    def test_the_receipt_level_digests_of_the_origin_stay_the_canonical_ones(self):
        preparation = self.prepare()
        origin = preparation.derive()["index"]["origin"]
        bindings = origin["receipt_identity"]["qualification_intake_bindings"]
        self.assertEqual(bindings["registry_sha256"], digest(preparation.registry["entries"]))
        self.assertEqual(bindings["manifest_sha256"], MANIFEST_SELECTION_SHA256)
        self.assertNotEqual(origin["registry_sha256"], bindings["registry_sha256"])

    def test_the_background_metadata_names_each_background_of_the_mixed_rows_once_with_its_category(self):
        preparation = self.prepare()
        metadata = preparation.derive()["background_metadata"]
        expected = sorted({row["group"]["sources"]["background_source"]["base_id"]
                           for row in preparation.rows if row["group"]["view"] == "mixed"})
        self.assertTrue(expected)
        self.assertEqual(metadata, {"backgrounds": [{"background_id": name, "category": GYM} for name in expected]})

    def test_a_background_only_negative_rows_use_has_a_record_with_its_category(self):
        """The negative contexts of a dataset use backgrounds no positive uses; the row catalogue joins their category."""
        only_negatives = "street-only-negatives"

        def negatives_over_a_new_background(items):
            for item in [item for item in items if item["role"] == "negative"][:2]:
                item.update(background_id=only_negatives, background="street6")

        preparation = self.prepare(items_edit=negatives_over_a_new_background)
        records = preparation.derive()["background_metadata"]["backgrounds"]
        mixed = sorted({row["group"]["sources"]["background_source"]["base_id"]
                        for row in preparation.rows if row["group"]["view"] == "mixed"})
        self.assertEqual(records, sorted([{"background_id": name, "category": GYM} for name in mixed]
                                         + [{"background_id": only_negatives, "category": "street6"}],
                                         key=lambda record: record["background_id"]))

    def test_a_negative_row_without_a_background_adds_no_record(self):
        preparation = self.prepare()
        self.assertTrue(any(item["role"] == "negative" and "background_id" not in item for item in preparation.items))
        records = preparation.derive()["background_metadata"]["backgrounds"]
        self.assertEqual({record["background_id"] for record in records},
                         {item["background_id"] for item in preparation.items if "background_id" in item})

    def test_a_plain_row_that_names_its_own_kind_as_background_is_admitted_without_a_record(self):
        """A plain row has no background recording, so no record, whatever its `background` states.

        A catalogued gym or street clip is a plain negative row whose manifest item names its own
        negative kind in `background`; only the mixed rows' recordings have records.
        """
        for kind in (GYM, "street6"):
            with self.subTest(kind=kind):
                def plain_rows_naming_their_kind(items):
                    plain = [item for item in items if item["role"] == "negative" and item["variant"] != "mixed"
                             and "background_id" not in item]
                    self.assertTrue(plain)
                    for item in plain:
                        item["background"] = kind

                preparation = self.prepare(items_edit=plain_rows_naming_their_kind)
                derived = preparation.derive()
                mixed = sorted({row["group"]["sources"]["background_source"]["base_id"]
                                for row in preparation.rows if row["group"]["view"] == "mixed"})
                self.assertTrue(mixed)
                self.assertEqual(derived["background_metadata"],
                                 {"backgrounds": [{"background_id": name, "category": GYM} for name in mixed]})
                self.assertEqual(derived["route_admission"], {"admitted": True, "reason": None})

    def test_the_issued_route_admits_the_rows_against_the_registry(self):
        self.assertEqual(self.prepare().derive()["route_admission"], {"admitted": True, "reason": None})

    def test_a_registry_the_route_refuses_is_reported_with_the_documents_still_derived(self):
        def no_negative_entry(registry):
            for entry in registry["entries"]:
                entry["role"] = "positive"
        preparation = self.prepare(registry_edit=no_negative_entry)
        derived = preparation.derive()
        self.assertEqual(derived["route_admission"], {"admitted": False, "reason": "issued_training_label"})
        self.assertEqual(len(derived["index"]["rows"]), len(preparation.rows))


class WriteTest(IssuedIndexTestCase):
    def test_a_dry_run_writes_nothing_and_apply_writes_exactly_the_two_documents(self):
        preparation = self.prepare()
        result = preparation.issue()
        self.assertEqual(result["mode"], "dry_run")
        self.assertFalse(preparation.output.exists())
        result = preparation.issue(output=preparation.output)
        written = {path.name: sha256(path.read_bytes()) for path in preparation.output.iterdir()}
        self.assertEqual(set(written), {"index.json", "background-metadata.json"})
        self.assertEqual({entry["path"]: entry["sha256"] for entry in result["files"]}, written)
        self.assertEqual(result["issue_configuration"]["index"],
                         {"path": str(preparation.output / "index.json"), "recorded_schema": INDEX_SCHEMA})

    def test_an_output_directory_that_holds_anything_is_refused(self):
        preparation = self.prepare()
        preparation.output.mkdir()
        (preparation.output / "keep.txt").write_text("kept", encoding="utf-8")
        with self.assertRaisesRegex(IntakeError, "issued_index_output"):
            preparation.issue(output=preparation.output)
        self.assertEqual([path.name for path in preparation.output.iterdir()], ["keep.txt"])

    def test_an_output_inside_a_work_tree_that_git_does_not_ignore_is_refused(self):
        preparation = self.prepare()
        with self.assertRaisesRegex(IntakeError, "gpu_store_destination"):
            preparation.issue(output=self.case.repository / "visible")

    def test_the_command_line_exits_3_when_the_route_refuses_the_registry_and_0_otherwise(self):
        for refused, code in ((False, 0), (True, 3)):
            with self.subTest(refused=refused):
                preparation = self.prepare(registry_edit=(lambda registry: [entry.update(role="positive")
                                                                            for entry in registry["entries"]])
                                           if refused else None)
                arguments = [f"--{name}={path}" for name, path in zip(
                    ("handoff", "manifest", "registry", "authority", "protection-evidence", "profiles"),
                    preparation.arguments())] + [f"--profile={PROFILE_ID}"]
                out, err = io.StringIO(), io.StringIO()
                with mock.patch.object(issued_index, "validate_preparation_document", admission_by_digests), \
                        redirect_stdout(out), redirect_stderr(err):
                    self.assertEqual(issued_index.main(arguments), code, err.getvalue())
                self.assertEqual(json.loads(out.getvalue())["route_admission"]["admitted"], not refused)

    def test_apply_without_an_output_directory_is_a_usage_error(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            issued_index.main(["--apply"])


class RoundTripTest(IssuedIndexTestCase):
    def test_dataset_issue_accepts_the_derived_documents(self):
        """Index and origin admission, registry and manifest bindings, store listing, locators and record identities.

        The synthetic receipts carry constants as their intake bindings, so the receipt scan (covered by
        the dataset issue tests) is left out here.
        """
        preparation = self.prepare()
        result = preparation.issue(output=preparation.output)
        self.case.config["index"] = result["issue_configuration"]["index"]
        self.case.config["background_metadata"] = result["issue_configuration"]["background_metadata"]
        self.case.config["registry"] = str(preparation.registry_path)
        self.case.config["producer_manifest"] = str(preparation.manifest_path)
        self.case.write_config()
        scanned = {"rows": len(preparation.rows)}
        with mock.patch.object(dataset_issue, "scan_store", return_value=scanned):
            issued = dataset_issue.issue_dataset(self.case.config_file, self.case.target,
                                                 reporter=ProgressReporter(stream=io.StringIO()))
        self.assertEqual({entry["path"] for entry in issued["files"]}, dataset_issue_files())
        records = next(entry for entry in issued["files"] if entry["role"] == "record_identities")
        self.assertTrue(records["bytes"] > 0)


class LayoutTest(IssuedIndexTestCase):
    """The handoff of a per-hop store states the layout; the index carries it on its origin block."""

    def layout(self):
        return {"projection": "per_hop_float32", "dtype": "float32", "hop_dimensions": self.base.profile.dimensions,
                "window_hops": self.base.profile.frames}

    def test_a_per_hop_index_carries_the_layout_on_its_origin_and_the_result_prints_it(self):
        preparation = self.prepare(per_hop=True)
        derived = preparation.derive()
        self.assertEqual(derived["index"]["origin"]["store_layout"], self.layout())
        self.assertEqual(derived["layout"], self.layout())
        self.assertNotIn("store_layout", preparation.handoff["origin"])
        self.assertEqual(preparation.issue()["layout"], self.layout())

    def test_a_packed_window_index_carries_no_layout_and_the_result_names_the_projection(self):
        preparation = self.prepare()
        derived = preparation.derive()
        self.assertNotIn("store_layout", derived["index"]["origin"])
        self.assertEqual(derived["layout"], {"projection": "eligible_packed_float32"})

    def test_the_derived_origin_is_the_one_the_dataset_issue_declares(self):
        preparation = self.prepare(per_hop=True)
        self.assertEqual(preparation.derive()["index"]["origin"]["store_layout"],
                         json.loads((self.case.inputs / "index.json").read_bytes())["origin"]["store_layout"])

    def refused(self, **edits):
        preparation = self.prepare(**edits)
        with self.assertRaisesRegex(IntakeError, "issued_index_layout"):
            preparation.issue()

    def test_a_per_hop_handoff_that_states_no_layout(self):
        self.refused(per_hop=True, handoff_edit=lambda handoff: handoff["store"].pop("layout"))

    def test_a_layout_that_is_not_the_profiles_window_of_its_embedding_vectors(self):
        for member, value in (("window_hops", 24), ("hop_dimensions", 95), ("dtype", "float64")):
            with self.subTest(member):
                self.refused(per_hop=True, handoff_edit=lambda handoff: handoff["store"]["layout"].update({member: value}))

    def test_a_layout_that_the_rows_agree_with_but_the_profile_does_not(self):
        """Window length 24: every row pins the size that layout gives (a 128-byte header and float32 vectors)."""
        def shorter_window(handoff):
            handoff["store"]["layout"]["window_hops"] = 24
            for row in handoff["rows"]:
                steps = max(row["indices"]) + 1 - max(0, min(row["indices"]) - 23)
                row["array"]["bytes"] = 128 + steps * 96 * 4
        self.refused(per_hop=True, handoff_edit=shorter_window)

    def test_a_layout_beside_the_packed_projection(self):
        self.refused(handoff_edit=lambda handoff: handoff["store"].update(layout=self.layout()))

    def test_an_unknown_storage_projection(self):
        def foreign(handoff):
            handoff["origin"]["receipt_identity"]["implementation"]["storage_projection"] = "foreign_layout"
        self.refused(per_hop=True, handoff_edit=foreign)

    def test_a_row_that_pins_an_array_of_another_size_than_its_windows_need(self):
        def window_sized(handoff):
            handoff["rows"][0]["array"]["bytes"] = len(handoff["rows"][0]["indices"]) * 25 * 96 * 4 + 128
        self.refused(per_hop=True, handoff_edit=window_sized)


class RefusalTest(IssuedIndexTestCase):
    def refused(self, reason, **edits):
        preparation = self.prepare(**edits)
        with self.assertRaisesRegex(IntakeError, reason):
            preparation.issue()

    def test_a_handoff_of_another_kind(self):
        self.refused("issued_index_handoff", handoff_edit=lambda handoff: handoff.update(kind="other"))

    def test_an_origin_whose_authority_digest_is_not_the_preparations(self):
        self.refused("issued_index_preparation_drift",
                     handoff_edit=lambda handoff: handoff["origin"].update(authority_sha256=sha256(b"other authority")))

    def test_a_receipt_level_registry_digest_that_is_not_the_preparations(self):
        def drift(handoff):
            handoff["origin"]["receipt_identity"]["qualification_intake_bindings"]["registry_sha256"] = sha256(b"other")
        self.refused("issued_index_preparation_drift", handoff_edit=drift)

    def test_an_extraction_under_another_profile(self):
        def drift(handoff):
            handoff["origin"]["receipt_identity"]["full_profile_sha256"] = sha256(b"other profile")
        self.refused("issued_index_preparation_drift", handoff_edit=drift)

    def test_a_row_the_preparation_does_not_hold(self):
        self.refused("issued_index_row_unknown", items_edit=lambda items: items.pop())

    def test_a_handoff_that_lacks_a_row_with_windows_is_a_partial_store(self):
        # A subset handoff would be issued as a dataset of fewer rows than the manifest holds, with nothing to show it.
        def drop_last_with_windows(handoff):
            position = max(index for index, row in enumerate(handoff["rows"]) if row["group"]["view"] != "clean")
            self.dropped = handoff["rows"].pop(position)["id"]
            handoff["store"]["pair_files"] -= 2
        self.refused(r"^extraction_store_partial: the handoff: 1 of \d+ rows of the preparation with windows have no record: ",
                     handoff_edit=drop_last_with_windows)

    def test_a_handoff_that_lacks_a_clean_row_which_has_windows_is_a_partial_store(self):
        # Under the isolated profile of the scenario a clean positive is cropped and padded, so it has windows (as every row
        # of a whole-set extraction): a store without its record would be a dataset of fewer rows than the manifest says.
        def drop_clean(handoff):
            clean = [row for row in handoff["rows"] if row["group"]["view"] == "clean"]
            self.assertTrue(clean)
            self.dropped = clean[0]["id"]
            handoff["rows"] = [row for row in handoff["rows"] if row["id"] != self.dropped]
            handoff["store"]["pair_files"] = 2 * len(handoff["rows"])
        self.refused(r"^extraction_store_partial: the handoff: 1 of \d+ rows of the preparation with windows have no record: ",
                     handoff_edit=drop_clean)

    def test_a_handoff_may_leave_out_a_row_which_has_no_window(self):
        # A negative shorter than the warmup has no eligible window: no index holds it, so the store has no record of it.
        def add_a_short_negative(items):
            short = deepcopy(next(item for item in items if item["role"] == "negative"))
            short.update(id="short-negative", canonical={**short["canonical"], "frames": 1280})
            items.append(short)
        derived = self.prepare(items_edit=add_a_short_negative).derive()
        self.assertNotIn("short-negative", derived["index"]["resolved_ids"])
        self.assertEqual(derived["route_admission"], {"admitted": True, "reason": None})

    def test_a_handoff_whose_rows_carry_the_preparations_ids_but_another_rendering_is_refused_and_nothing_is_written(self):
        # A composed handoff whose base rows are those of another rendering of the same ids: same origin, same keys of ids.
        preparation = self.prepare()
        item = next(item for item in preparation.items if item["id"] == preparation.rows[0]["id"])
        other_rendering = {**item, "canonical": {**item["canonical"], "pcm_sha256": sha256(b"another rendering")}}
        preparation.handoff["rows"][0]["row_sha256"] = digest(other_rendering)
        write_json(preparation.handoff_path, preparation.handoff)
        with self.assertRaisesRegex(IntakeError, r"^extraction_store_row_changed: the handoff: 1 of %d records are not of the "
                                                 r"preparation's row of their id: %s$" % (len(preparation.rows), item["id"])):
            preparation.issue(output=preparation.output)
        self.assertFalse(preparation.output.exists())

    def test_every_row_of_the_handoff_is_bound_to_its_item_whatever_its_position(self):
        preparation = self.prepare()
        for position in (0, len(preparation.rows) - 1):
            with self.subTest(position=position):
                handoff = deepcopy(preparation.handoff)
                handoff["rows"][position]["row_sha256"] = sha256(b"another row")
                write_json(preparation.handoff_path, handoff)
                with self.assertRaisesRegex(IntakeError, r"^extraction_store_row_changed: the handoff: 1 of \d+ records .*: %s$"
                                            % handoff["rows"][position]["id"]):
                    preparation.derive()

    def test_a_row_outside_the_train_split(self):
        self.refused("issued_index_row_partition", items_edit=lambda items: items[0].update(split="dev"))

    def test_a_row_whose_class_differs_from_the_preparations(self):
        def flip(items):
            items[0]["role"] = "negative" if items[0]["role"] == "positive" else "positive"
        self.refused("issued_index_row_label", items_edit=flip)

    def test_a_mixed_row_without_a_known_background_category(self):
        def unknown(items):
            next(item for item in items if item["variant"] == "mixed")["background"] = "ocean"
        self.refused("issued_index_background", items_edit=unknown)

    def test_a_negative_row_over_a_background_without_a_known_category(self):
        def unknown(items):
            next(item for item in items if item["role"] == "negative").update(background_id="street-only", background="ocean")
        self.refused("issued_index_background", items_edit=unknown)

    def test_one_background_stated_with_two_categories(self):
        def conflict(items):
            mixed = next(item for item in items if item["variant"] == "mixed")
            other = next(item for item in items if item is not mixed and item["role"] == "positive")
            other.update(variant="mixed", background_id=mixed["background_id"], background="street6")
        self.refused("issued_index_background", items_edit=conflict)

    def test_a_registry_without_entries(self):
        preparation = self.prepare()
        write_json(preparation.registry_path, {"schema": "registry"})
        with self.assertRaisesRegex(IntakeError, "issued_index_registry"):
            preparation.issue()

    def test_a_missing_input_file(self):
        preparation = self.prepare()
        preparation.authority_path.unlink()
        with self.assertRaisesRegex(IntakeError, "issued_index_input_missing"):
            preparation.issue()


if __name__ == "__main__":
    unittest.main()
