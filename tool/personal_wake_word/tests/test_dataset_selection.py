"""Public plan membership comes from a bound cohort profile after admission."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import contextlib
import io
from unittest.mock import patch

from ..dataset_selection import (dataset_accounting, load_dataset_selection, select_dataset_rows,
                                 selection_filter_sha256, validate_dataset_selection)
from ..intake.profile import IntakeError, digest
from ..training_config import load_start_plan, verify_run_inputs
from ..training import main
from .dataset_selection_cases import (CONFLICTING_MEMBERSHIP, EMPTY_PERSONAL_CLASS_OVERRIDES, GROUP_CASES,
                                      GROUP_REGISTRY, GROUP_ROWS, KIND_CASES, KIND_REGISTRY, KIND_ROWS,
                                      PLAN_CASES, accounting, revoked_registry_entry, selection_profile)
from .dataset_selection_test_config import (ADMITTED_IDS, EMPTY_CLASS_REASON, MEMBERSHIP_DRIFT_REASON,
                                            PLAN_ARGV, PREPARED_FILENAME, PROFILE_DRIFT_REASON,
                                            PROFILE_FILENAME, REGISTRY_FILENAME, RESERVED_SPLIT,
                                            RESERVED_SPLIT_REASON, REVOKED_BASE_ID, REVOKED_LINEAGE_REASON,
                                            REPOSITORY_ALL_PROFILE, SELECTION_FORMAT_VERSION,
                                            VERSION_REASON, SCHEMA_REASON)
from .personal_sampler_cases import personal_case
from .training_support import (PACKAGE, apply_case, bind_scenario, put_document, seal_dataset, write_json)


class DatasetSelectionPlanTest(unittest.TestCase):
    def bind_profile(self, directory, config, overrides=None):
        path = Path(directory) / PROFILE_FILENAME
        write_json(path, selection_profile(**(overrides or {})))
        config["dataset_selection"] = {"path": str(path)}
        config.pop("selected_ids", None)
        return path

    def test_profile_subset_recomputes_plan_and_preserves_full_authority(self):
        for name, (overrides, expected_ids) in PLAN_CASES.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                path, config, _ = bind_scenario(directory)
                self.bind_profile(directory, config, overrides)
                write_json(path, config)
                plan = load_start_plan(path)
                self.assertEqual(plan.report["selected_ids"], expected_ids)
                self.assertEqual(len(plan.admitted_rows), len(ADMITTED_IDS))
                for key, value in accounting(expected_ids).items():
                    self.assertEqual(plan.selection["accounting"][key], value)

    def test_profile_refuses_conflicting_membership_and_live_profile_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_scenario(directory)
            self.bind_profile(directory, config)
            config["selected_ids"] = CONFLICTING_MEMBERSHIP
            write_json(path, config)
            with self.assertRaisesRegex(IntakeError, MEMBERSHIP_DRIFT_REASON):
                load_start_plan(path)
        # The selection profile is repository configuration: a run is bound to what it
        # resolved to, and an edit while the run is in flight is refused.
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_scenario(directory)
            profile_path = self.bind_profile(directory, config)
            write_json(path, config)
            plan = load_start_plan(path)
            verify_run_inputs(plan)
            write_json(profile_path, selection_profile(**PLAN_CASES["negative_only"][0]))
            with self.assertRaisesRegex(IntakeError, PROFILE_DRIFT_REASON):
                verify_run_inputs(plan)

    def test_profile_cannot_hide_reserved_or_revoked_parent_rows(self):
        hidden_rows = {"reserved_split": ("split", RESERVED_SPLIT, RESERVED_SPLIT_REASON),
                       "revoked_lineage": ("lineage", [REVOKED_BASE_ID], REVOKED_LINEAGE_REASON)}
        for name, (field, value, reason) in hidden_rows.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                path, config, _ = bind_scenario(directory)
                self.bind_profile(directory, config, PLAN_CASES["negative_only"][0])
                manifest = json.loads(Path(config["metadata"]["manifest"]["path"]).read_bytes())
                manifest["items"][-1][field] = value
                manifest["membership_sha256"] = digest(manifest["items"])
                manifest["manifest_sha256"] = digest({key: value for key, value in manifest.items()
                                                      if key != "manifest_sha256"})
                put_document(config, config["metadata"]["manifest"], manifest, PREPARED_FILENAME)
                config["metadata"]["selection_sha256"] = manifest["manifest_sha256"]
                if name == "revoked_lineage":
                    registry = json.loads(Path(config["metadata"]["registry"]["path"]).read_bytes())
                    registry["entries"].append(revoked_registry_entry())
                    put_document(config, config["metadata"]["registry"], registry, REGISTRY_FILENAME)
                seal_dataset(config)
                write_json(path, config)
                with self.assertRaisesRegex(IntakeError, reason):
                    load_start_plan(path)

    def test_personal_profile_refuses_an_empty_class(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_scenario(directory)
            apply_case(config, personal_case())
            self.bind_profile(directory, config, EMPTY_PERSONAL_CLASS_OVERRIDES)
            write_json(path, config)
            with self.assertRaisesRegex(IntakeError, EMPTY_CLASS_REASON):
                load_start_plan(path)

    def test_profile_groups_preserve_order_and_directed_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / PROFILE_FILENAME
            for name, (overrides, expected_ids) in GROUP_CASES.items():
                with self.subTest(case=name):
                    write_json(path, selection_profile(**overrides))
                    self.assertEqual(select_dataset_rows(GROUP_ROWS, GROUP_REGISTRY,
                                                         load_dataset_selection(path)), expected_ids)

    def test_negative_kinds_select_negatives_by_category(self):
        for name, (overrides, expected_ids) in KIND_CASES.items():
            with self.subTest(case=name):
                self.assertEqual(select_dataset_rows(KIND_ROWS, KIND_REGISTRY, selection_profile(**overrides)),
                                 expected_ids)

    def test_accounting_counts_negatives_by_kind_only_when_kinds_exist(self):
        by_kind = dataset_accounting(KIND_ROWS, KIND_ROWS)["by_negative_kind"]
        self.assertEqual(by_kind, {"keyboard": 1, "mouse": 1, "music": 1})
        self.assertNotIn("by_negative_kind", dataset_accounting(GROUP_ROWS, GROUP_ROWS))

    def test_negative_kinds_must_be_known_and_listed_once(self):
        for name, kinds in {"unknown": ["applause"], "duplicate": ["mouse", "mouse"], "empty": []}.items():
            with self.subTest(case=name), self.assertRaisesRegex(IntakeError, SCHEMA_REASON):
                validate_dataset_selection(selection_profile(negative_kinds=kinds))

    def test_the_clean_context_is_a_background_a_profile_can_select(self):
        clean = {**GROUP_ROWS[3], "id": "openai-clean-context", "base_id": "clean-mix", "background": "clean"}
        registry = [*GROUP_REGISTRY, {**GROUP_REGISTRY[3], "identities": ["openai-clean-context", "clean-mix"]}]
        rows = [*GROUP_ROWS, clean]
        only_clean = selection_profile(backgrounds=["clean"], variants=["mixed"])
        self.assertEqual(select_dataset_rows(rows, registry, validate_dataset_selection(only_clean)),
                         ["negative", "openai-clean-context"])
        # A profile that does not list the clean context leaves its rows out; the gym rows stay.
        gym = selection_profile(backgrounds=["gym"], variants=["mixed"])
        self.assertEqual(select_dataset_rows(rows, registry, validate_dataset_selection(gym)),
                         ["negative", "openai-gym"])
        self.assertEqual(dataset_accounting(rows, [clean])["by_background"], {"clean": 1, "gym": 0, "street6": 0})

    def test_repository_profile_admits_every_group_row(self):
        self.assertEqual(select_dataset_rows(GROUP_ROWS, GROUP_REGISTRY,
                                             load_dataset_selection(PACKAGE / REPOSITORY_ALL_PROFILE)),
                         GROUP_CASES["all"][1])

    def test_bound_profile_resolves_public_plan_without_manual_record_list(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_scenario(directory)
            selection_path = Path(directory) / PROFILE_FILENAME
            write_json(selection_path, selection_profile())
            config["dataset_selection"] = {"path": str(selection_path)}
            del config["selected_ids"]
            write_json(path, config)
            plan = load_start_plan(path)
            self.assertEqual(plan.report["selected_ids"], list(ADMITTED_IDS))
            self.assertEqual(len(plan.admitted_rows), len(ADMITTED_IDS))
            self.assertEqual(plan.rows, plan.selected_rows)
            for key, value in accounting(ADMITTED_IDS).items():
                self.assertEqual(plan.selection["accounting"][key], value)

    def test_public_cli_reports_profile_membership_without_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_scenario(directory)
            self.bind_profile(directory, config)
            write_json(path, config)
            output = io.StringIO()
            with patch("sys.argv", list(PLAN_ARGV) + [str(path)]), \
                    contextlib.redirect_stdout(output), \
                    patch("tool.personal_wake_word.training._configure_backend") as backend:
                main()
                backend.assert_not_called()
            report = json.loads(output.getvalue())
            self.assertEqual(report["selected_ids"], list(ADMITTED_IDS))
            for field in ("audio_opened", "optimizer_constructed"):
                self.assertFalse(report[field])


def independent_filter_hash(profile):
    """The recorded filter identity written down from the contract: canonical JSON of the filter members."""
    members = {key: value for key, value in profile.items() if key != "version"}
    return hashlib.sha256(json.dumps(members, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class DatasetSelectionVersionTest(unittest.TestCase):
    def test_a_selection_without_a_version_is_refused_with_the_version_reason(self):
        profile = selection_profile()
        del profile["version"]
        with self.assertRaisesRegex(IntakeError, VERSION_REASON):
            validate_dataset_selection(profile)

    def test_a_selection_with_another_version_or_a_non_integer_one_is_refused(self):
        for name, value in {"next": SELECTION_FORMAT_VERSION + 1, "zero": 0, "boolean": True,
                            "text": str(SELECTION_FORMAT_VERSION), "float": float(SELECTION_FORMAT_VERSION),
                            "null": None}.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, VERSION_REASON):
                validate_dataset_selection(selection_profile(version=value))

    def test_the_shipped_selection_declares_the_format_version(self):
        shipped = load_dataset_selection(PACKAGE / REPOSITORY_ALL_PROFILE)
        self.assertEqual(shipped["version"], SELECTION_FORMAT_VERSION)

    def test_a_document_of_another_kind_keeps_the_schema_reason(self):
        profile = selection_profile(schema="another-kind")
        del profile["version"]
        with self.assertRaisesRegex(IntakeError, SCHEMA_REASON):
            validate_dataset_selection(profile)

    def test_a_version_does_not_excuse_an_unknown_member(self):
        with self.assertRaisesRegex(IntakeError, SCHEMA_REASON):
            validate_dataset_selection(selection_profile(unexpected=True))

    def test_filter_identity_is_that_of_the_filter_members_without_the_revision(self):
        profile = selection_profile(sources=["piper"])
        self.assertEqual(selection_filter_sha256(profile), independent_filter_hash(profile))
        self.assertNotEqual(selection_filter_sha256(profile), selection_filter_sha256(selection_profile()))

    def test_planned_selection_records_the_filter_identity_of_the_earlier_form(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_scenario(directory)
            DatasetSelectionPlanTest().bind_profile(directory, config)
            write_json(path, config)
            plan = load_start_plan(path)
            self.assertEqual(plan.selection["filter_sha256"], independent_filter_hash(selection_profile()))


if __name__ == "__main__":
    unittest.main()
