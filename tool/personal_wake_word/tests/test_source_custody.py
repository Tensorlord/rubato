"""Public row-job metadata cost and what protects a run: the dataset digest.

Named workload cloning supplies valid independently registered synthetic rows.
Only frozen-model transport is simulated, as in the existing cache tests. Dataset
digests, raw bindings, PCM reads, qualification arithmetic and cache I/O are real.
A run is protected by its data and explicit extraction version; code renames do
not change cache identity.
"""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from .. import training_config as configuration
from .. import training_data as data_source
from ..intake.profile import IntakeError, digest
from ..intake.qualification import qualify_array
from ..intake.tests.support import scenario_pcm, scripted_extractor
from .source_custody_cases import (CLONE_OCCASION_SUFFIX, CLONE_REGISTRY_KIND, CLONE_TEMPLATE_ID, DRIFT_CASES,
                                   GUARD_EDITED, GUARD_FILE_NAME, GUARD_INITIAL, OUTSIDE_PUBLIC_DECODES,
                                   WARM_FRONTENDS, workload, workloads)
from .training_cache_cases import cache_scenario
from .training_support import (bind_scenario, refresh_manifest_bindings,
                                   seal_dataset, write_json)


CACHE = cache_scenario()
BASE_WORKLOAD = workload("base")


def source_tree(root):
    """A code root containing only a marker unrelated to the key."""
    tree = Path(root) / "code"
    tree.mkdir(parents=True, exist_ok=True)
    marker = tree / GUARD_FILE_NAME
    marker.write_bytes(GUARD_INITIAL.encode())
    return tree, marker


def bind_workload(directory, workload):
    path, config, _ = bind_scenario(directory)
    root = Path(directory)
    manifest = json.loads(Path(config["metadata"]["manifest"]["path"]).read_bytes())
    registry = json.loads(Path(config["metadata"]["registry"]["path"]).read_bytes())
    template = next(row for row in manifest["items"] if row["id"] == CLONE_TEMPLATE_ID)
    for identity in workload["clone_ids"]:
        row = deepcopy(template)
        row["id"] = row["base_id"] = identity
        row["occasion"]["id"] = identity + CLONE_OCCASION_SUFFIX
        row["lineage"] = [row["occasion"]["id"]]
        manifest["items"].append(row)
        registry["entries"].append({
            "identities": [identity, row["source"]["sha256"], row["canonical"]["pcm_sha256"]],
            **{key: row[key] for key in ("split", "provider", "voice", "role")},
            "occasions": [row["occasion"]], "ancestors": [],
            "record_bindings": [{"id": identity, "kind": CLONE_REGISTRY_KIND,
                                 "sha256": digest(row), "originals": []}]})
    manifest["membership_sha256"] = digest(manifest["items"])
    manifest["manifest_sha256"] = digest({key: value for key, value in manifest.items()
                                         if key != "manifest_sha256"})
    # The documents are rewritten in place in the dataset; the digest is restated.
    for key, document in (("manifest", manifest), ("registry", registry)):
        write_json(config["metadata"][key]["path"], document)
    config["metadata"]["selection_sha256"] = manifest["manifest_sha256"]
    config["selected_ids"] = [row["id"] for row in manifest["items"]]
    config["storage"].update(CACHE["cache_limits"])
    refresh_manifest_bindings(config)
    tree, marker = source_tree(root)
    config["source"]["root"] = str(tree)
    seal_dataset(config)
    write_json(path, config)
    plan = configuration.load_start_plan(path)
    assets, samples = {}, {}
    for row in plan.rows:
        name = (CLONE_TEMPLATE_ID if row["id"] in workload["clone_ids"] else row["id"])
        samples[row["id"]] = scenario_pcm(CACHE["pcm_generators"][name])
        target = root / (row["id"] + ".wav")
        canonical = row["canonical"]
        with wave.open(str(target), "wb") as output:
            output.setnchannels(canonical["channels"])
            output.setsampwidth(canonical["sample_width_bytes"])
            output.setframerate(canonical["sample_rate_hz"])
            output.writeframes(samples[row["id"]].tobytes())
        assets[row["id"]] = {"path": str(target), "bytes": target.stat().st_size,
                              "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    return plan, assets, marker


class SourceCustodyTest(unittest.TestCase):
    def job(self, plan, assets, cache=None, after_row=None):
        events, decoded, results = [], [], []
        loads, read, file_digest = json.loads, data_source.read_train_pcm, hashlib.file_digest
        read_binding = configuration.read_binding
        frontend = CACHE["frontend"]
        version = loads(plan.config_json)["runtime"]["tensorflow_version"]

        def count_decode(content, *args, **kwargs):
            if content == plan.config_json:
                decoded.append(len(loads(content)["selected_ids"]))
            return loads(content, *args, **kwargs)

        def audit_hash(stream, *args, **kwargs):
            events.append(("hash", str(Path(stream.name).resolve())))
            return file_digest(stream, *args, **kwargs)

        def binding(spec, *args, **kwargs):
            events.append(("binding", spec["path"]))
            return read_binding(spec, *args, **kwargs)

        def read_pcm(candidate, row, asset):
            events.append(("pcm", row["id"]))
            return read(candidate, row, asset)

        class ScriptedContext:
            def __init__(self, *args):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def qualify(self, identity, samples):
                row = next(row for row in plan.rows if row["id"] == identity)
                result = qualify_array(plan.preparation, identity, samples, plan.profile,
                                       lambda: scripted_extractor(plan.profile, frontend)[0],
                                       CACHE["backend_identity"])
                metadata = {**result.metadata, **data_source.frozen_identity(plan, row, samples, version),
                            **CACHE["metadata_overrides"]}
                result = replace(result, metadata=metadata)
                results.append(result)
                return result

        with ExitStack() as stack:
            stack.enter_context(patch.object(configuration.json, "loads", side_effect=count_decode))
            stack.enter_context(patch.object(hashlib, "file_digest", side_effect=audit_hash))
            stack.enter_context(patch.object(configuration, "read_binding", side_effect=binding))
            stack.enter_context(patch.object(data_source, "read_train_pcm", side_effect=read_pcm))
            stack.enter_context(patch.object(data_source, "FrozenQualificationContext", ScriptedContext))
            rows = data_source.qualified_rows(plan, assets, version, cache, None)
            try:
                output = []
                for item in rows:
                    output.append(item)
                    if after_row:
                        after_row(len(output))
            finally:
                rows.close()
                self.last_events = events
                self.last_decoded = decoded
        return output, results, decoded, events

    def dataset_events(self, events, plan):
        """Every dataset document read or hashed while the row job ran."""
        root = Path(json.loads(plan.config_json)["dataset"]["root"]).resolve()
        return [event for event in events if event[0] in ("binding", "hash")
                and Path(event[1]).resolve().is_relative_to(root)]

    def test_public_row_job_decodes_selected_ids_once_and_never_rereads_the_dataset(self):
        # Regression: N whole selected-ID decodes become N squared ID visits;
        # asserting only valid output would miss that cost entirely. The dataset
        # is hashed when the plan loads and when a run starts and ends, never per row.
        for named in workloads():
            with self.subTest(workload=named["name"]), tempfile.TemporaryDirectory() as directory:
                plan, assets, _ = bind_workload(directory, named)
                outside = []
                original = json.loads

                def count(content, *args, **kwargs):
                    if content == plan.config_json:
                        outside.append(content)
                    return original(content, *args, **kwargs)

                with patch.object(configuration.json, "loads", side_effect=count):
                    configuration.verify_run_inputs(plan)
                self.assertEqual(len(outside), OUTSIDE_PUBLIC_DECODES)
                full, full_results, decodes, events = self.job(plan, assets)
                print(json.dumps({"workload": named["name"], "job_decodes": len(decodes),
                                  "selected_id_visits": sum(decodes)}))
                self.assertEqual(len(full), named["expected_rows"])
                self.assertEqual(self.dataset_events(events, plan), [])
                cache = data_source.RowCache(plan)
                cold, cold_results, cold_decodes, cold_events = self.job(plan, assets, cache)
                warm, warm_results, warm_decodes, warm_events = self.job(plan, assets, cache)
                self.assertEqual(len(warm_results), WARM_FRONTENDS)
                self.assertEqual(self.dataset_events(cold_events, plan), [])
                self.assertEqual(self.dataset_events(warm_events, plan), [])
                self.assertEqual([item[:2] for item in full], [item[:2] for item in cold])
                self.assertEqual([item[:2] for item in full], [item[:2] for item in warm])
                for (row_plan, expected, _), first, second in zip(full, full_results, cold_results):
                    self.assertEqual(first.metadata, second.metadata)
                    np.testing.assert_array_equal(first.original_features, second.original_features)
                    np.testing.assert_array_equal(first.prepared_features, second.prepared_features)
                    array_path, receipt_path = cache.files(expected["cache_key"])
                    self.assertEqual(json.loads(receipt_path.read_bytes())["metadata"], first.metadata)
                    np.testing.assert_array_equal(np.load(array_path, allow_pickle=False),
                                                  first.prepared_features[row_plan["indices"]])
                print(json.dumps({"workload": named["name"], "semantic_sha256": digest([
                    {"row_plan": item[0], "identity": item[1], "metadata": result.metadata,
                     "original_sha256": hashlib.sha256(result.original_features.tobytes()).hexdigest(),
                     "prepared_sha256": hashlib.sha256(result.prepared_features.tobytes()).hexdigest(),
                     "receipt": json.loads(cache.files(item[1]["cache_key"])[1].read_bytes())}
                    for item, result in zip(full, full_results)])}))
                for observed in (decodes, cold_decodes, warm_decodes):
                    self.assertEqual(len(observed), named["expected_job_decodes"])

    def test_run_proceeds_when_an_unrelated_source_file_is_edited(self):
        with tempfile.TemporaryDirectory() as directory:
            plan, assets, marker = bind_workload(directory, BASE_WORKLOAD)
            marker.write_bytes(GUARD_EDITED.encode())
            # The edit precedes the plan's audits and a second edit lands mid-job.
            configuration.verify_run_inputs(plan)
            cache = data_source.RowCache(plan)

            def edit_again(count):
                marker.write_bytes(GUARD_INITIAL.encode())

            rows, _, _, _ = self.job(plan, assets, cache, edit_again)
            self.assertEqual(len(rows), BASE_WORKLOAD["expected_rows"])
            configuration.verify_run_inputs(plan)

    def test_changed_dataset_refuses_at_plan_load_and_at_every_later_audit(self):
        for case in DRIFT_CASES:
            with self.subTest(case=case["name"]), tempfile.TemporaryDirectory() as directory:
                plan, assets, _ = bind_workload(directory, BASE_WORKLOAD)
                config = json.loads(plan.config_json)
                dataset = Path(config["dataset"]["root"])
                config_path = Path(directory) / "config.json"
                target = Path(config["metadata"][case.get("target", "registry")]["path"])
                if case["action"] == "append":
                    target.write_bytes(target.read_bytes() + case["text"].encode())
                elif case["action"] == "add":
                    (dataset / case["name_of_file"]).write_bytes(case["text"].encode())
                else:
                    target.unlink()
                with self.assertRaisesRegex(IntakeError, case["reason"]):
                    configuration.verify_run_inputs(plan)
                with self.assertRaisesRegex(IntakeError, case["reason"]):
                    configuration.load_start_plan(config_path)

    def test_dataset_edit_after_the_row_job_is_caught_before_results_are_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            plan, assets, _ = bind_workload(directory, BASE_WORKLOAD)
            registry = Path(json.loads(plan.config_json)["metadata"]["registry"]["path"])
            rows, _, _, _ = self.job(plan, assets, data_source.RowCache(plan))
            self.assertEqual(len(rows), BASE_WORKLOAD["expected_rows"])
            registry.write_bytes(registry.read_bytes() + b" ")
            with self.assertRaisesRegex(IntakeError, "start_dataset_drift"):
                configuration.verify_run_inputs(plan)

    def test_classifier_profile_edit_during_a_run_refuses(self):
        # The classifier profile is repository configuration, not dataset data: the
        # run is bound to its semantic fingerprint instead.
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_scenario(directory)
            copy = Path(directory) / "classifier.json"
            shutil.copyfile(config["classifier"]["profile"]["path"], copy)
            config["classifier"]["profile"]["path"] = str(copy)
            write_json(path, config)
            plan = configuration.load_start_plan(path)
            configuration.verify_run_inputs(plan)
            document = json.loads(copy.read_bytes())
            document["hidden_units"] += 1
            write_json(copy, document)
            with self.assertRaisesRegex(IntakeError, "start_classifier_drift"):
                configuration.verify_run_inputs(plan)


if __name__ == "__main__":
    unittest.main()
