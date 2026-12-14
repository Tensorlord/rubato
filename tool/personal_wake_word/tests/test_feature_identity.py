"""Behavioral contract for source-independent provenance identities."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ..feature_identity import extraction_implementation, feature_object_identity
from ..intake.profile import digest, load_profile
from . import feature_identity_test_config as CONFIG
from .training_support import PACKAGE


def identity_inputs():
    row = deepcopy(CONFIG.SOURCE_ROW)
    row_plan = {**deepcopy(CONFIG.ROW_PLAN), "id": row["id"], "row_sha256": digest(row)}
    profile_document = {"selected": {"input_shape": list(CONFIG.INPUT_SHAPE),
                                      "output_shape": list(CONFIG.OUTPUT_SHAPE),
                                      "dtype": CONFIG.FEATURE_DTYPE,
                                      "feature_type": "embedding_history"},
                        "frontend": {"source_frames": 2, "embedding_dimensions": CONFIG.INPUT_SHAPE[-1]},
                        "models": deepcopy(CONFIG.MODEL_IDENTITIES),
                        "policy": {"frozen_backend_kind": "scripted_cpu",
                                   "extraction_version": CONFIG.EXTRACTION_VERSION}}
    profile = SimpleNamespace(document=profile_document)
    return row, row_plan, profile, deepcopy(CONFIG.RUNTIME_IDENTITY), deepcopy(CONFIG.AUTHORITY)


def derive_expected(row, row_plan, profile, runtime, authority, prepared_pcm, storage_projection):
    projection = {key: row_plan[key] for key in (
        "prepared_frames", "prepared_complete_hops", "prepared_tail_samples",
        "eligible_ends", "indices", "label")}
    profile_content = {"selected": profile.document["selected"],
                       "frontend": profile.document["frontend"],
                       "models": profile.document["models"],
                       "backend_contract": {"kind": profile.document["policy"]["frozen_backend_kind"]},
                       "extraction_version": profile.document["policy"]["extraction_version"]}
    return digest({"source_row_sha256": digest(row),
                   "record_authority_sha256": digest(authority),
                   "prepared_pcm_sha256": prepared_pcm,
                   "extraction_profile": profile_content,
                   "model_identities": profile_content["models"],
                   "runtime_identity": runtime,
                   "projection_sha256": digest(projection),
                   "storage_projection": storage_projection})


class FeatureIdentityTest(unittest.TestCase):
    def get_identity(self, row, row_plan, profile, runtime, authority, pcm=None):
        return feature_object_identity(
            row, row_plan, profile, runtime,
            prepared_pcm_sha256=CONFIG.PREPARED_PCM_SHA256 if pcm is None else pcm,
            record_authority=authority,
            implementation={"storage_projection": CONFIG.STORAGE_PROJECTION})

    def test_key_matches_independent_provenance_definition(self):
        row, row_plan, profile, runtime, authority = identity_inputs()
        actual = self.get_identity(row, row_plan, profile, runtime, authority)
        self.assertEqual(actual["cache_key"], derive_expected(
            row, row_plan, profile, runtime, authority, CONFIG.PREPARED_PCM_SHA256,
            CONFIG.STORAGE_PROJECTION))

    def test_every_key_provenance_change_changes_the_key(self):
        row, row_plan, profile, runtime, authority = identity_inputs()
        original = self.get_identity(row, row_plan, profile, runtime, authority)["cache_key"]
        changes = []
        changed = deepcopy(row); changed["canonical"]["pcm_sha256"] = "d" * 64
        changed_plan = {**row_plan, "row_sha256": digest(changed)}
        changes.append((changed, changed_plan, profile, runtime, authority, CONFIG.PREPARED_PCM_SHA256))
        changed_authority = deepcopy(authority); changed_authority[0]["role"] = "dev"
        changes.append((row, row_plan, profile, runtime, changed_authority, CONFIG.PREPARED_PCM_SHA256))
        changed_plan = {**row_plan, "indices": [1]}
        changes.append((row, changed_plan, profile, runtime, authority, CONFIG.PREPARED_PCM_SHA256))
        changed_profile = deepcopy(profile.document)
        changed_profile["policy"]["extraction_version"] += 1
        changes.append((row, row_plan, SimpleNamespace(document=changed_profile), runtime, authority,
                        CONFIG.PREPARED_PCM_SHA256))
        changed_profile = deepcopy(profile.document)
        changed_profile["models"]["embedding"]["sha256"] = "e" * 64
        changes.append((row, row_plan, SimpleNamespace(document=changed_profile), runtime, authority,
                        CONFIG.PREPARED_PCM_SHA256))
        changed_runtime = {**runtime, "tensorflow_version": "changed-runtime"}
        changes.append((row, row_plan, profile, changed_runtime, authority, CONFIG.PREPARED_PCM_SHA256))
        changes.append((row, row_plan, profile, runtime, authority, "f" * 64))
        names = ("source row", "authority", "projection", "extraction version",
                 "model", "runtime", "prepared PCM")
        for name, values in zip(names, changes):
            with self.subTest(change=name):
                self.assertNotEqual(self.get_identity(*values[:5], pcm=values[5])["cache_key"], original)

    def test_extraction_implementation_is_the_storage_projection_and_no_source_content(self):
        self.assertEqual(extraction_implementation(), {"storage_projection": CONFIG.STORAGE_PROJECTION})

    def test_profile_accepts_configured_shape_and_feature_type_changes(self):
        profile_path = PACKAGE / "intake/profiles.json"
        document = json.loads(profile_path.read_bytes())
        selected = document["profiles"]["history_train"]
        frames, dimensions = selected["input_shape"][1:]
        frames += 1
        hop = document["frontend"]["hop_samples"]
        extra = document["frontend"]["conservative_extra_hops"]
        steady = document["frontend"]["steady_input_samples"]
        history = (frames + extra) * hop
        uncertainty = history + steady
        padding = ((uncertainty + hop - 1) // hop) * hop
        selected.update(input_shape=[1, frames, dimensions], feature_type="alternate_embedding")
        selected["positive_history_samples"] = history
        selected["uncertain_history_samples"] = uncertainty
        selected["zero_samples_each_side"] = padding
        selected["window_bytes"] = frames * dimensions * 4
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            profile = load_profile(path, "history_train")
        self.assertEqual(profile.frames, frames)
        self.assertEqual(profile.document["selected"]["feature_type"], "alternate_embedding")


if __name__ == "__main__":
    unittest.main()
