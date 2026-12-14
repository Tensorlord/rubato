"""Labeling documents carry a kind and a version; readers accept only the version they know."""

from copy import deepcopy
import hashlib
import itertools
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import wave

import jsonschema

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

import annotation as root_annotation  # noqa: E402
import augment as root_augment  # noqa: E402
import derived as root_derived  # noqa: E402
import prepared_runtime.document_schema as root_document_schema  # noqa: E402
import sampling as root_sampling  # noqa: E402
from contract import ContractError as RootContractError  # noqa: E402

from ..prepared_runtime import annotation as prepared_annotation
from ..prepared_runtime import augment as prepared_augment
from ..prepared_runtime import derived as prepared_derived
from ..prepared_runtime import document_schema as prepared_document_schema
from ..prepared_runtime import sampling as prepared_sampling
from ..prepared_runtime.contract import ContractError as PreparedContractError
from . import document_schema_test_config as CONFIG

REVIEW_KIND = CONFIG.LABELING_EARLIER_IDS["spc-reviewed-phrases-v1"]
NOISE_KIND = CONFIG.LABELING_EARLIER_IDS["spc-noise-review-v1"]
SYNTHETIC_NOISE_KIND = CONFIG.LABELING_EARLIER_IDS["spc-synthetic-noise-review-v1"]
QUALITY_KIND = CONFIG.LABELING_EARLIER_IDS["spc-generated-quality-review-v1"]
RECIPE_KIND = CONFIG.LABELING_EARLIER_IDS["spc-augmentation-recipe-v1"]
SAMPLER_KIND = CONFIG.LABELING_EARLIER_IDS[CONFIG.SAMPLER_EARLIER_ID]


def earlier_seed(recipe, parent_sha256, kind, candidate_attempt):
    """The seed the code before the rename derived: a hash of the recipe as it was then written."""
    earlier_recipe = {**{key: value for key, value in recipe.items() if key not in ("schema", "version")},
                      "schema": CONFIG.EARLIER_RECIPE_ID}
    text = json.dumps([earlier_recipe, parent_sha256, kind, candidate_attempt],
                      sort_keys=True, separators=(",", ":"), allow_nan=False)
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def document(kind_and_version, **members):
    kind, version = kind_and_version
    return {"schema": kind, "version": version, **members}


def write_source(directory):
    path = Path(directory) / "source.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(CONFIG.SOURCE_RATE)
        stream.writeframes(b"\x01\x00" * CONFIG.SOURCE_RATE * CONFIG.SOURCE_SECONDS)
    return path


class Copy:
    """One copy of the labeling modules: the root scripts or the prepared runtime."""

    annotation = derived = augment = sampling = document_schema = ContractError = None

    def review_entry(self, directory, review_changes=None):
        source = write_source(directory)
        identity, _ = self.annotation.read_source(source)
        review = document(REVIEW_KIND, source=identity, attempts=[deepcopy(CONFIG.ACCEPTED_ATTEMPT)],
                          session_review_complete=True, reviewer=CONFIG.REVIEWER,
                          reviewed_at=CONFIG.REVIEWED_AT, tool_identity=CONFIG.TOOL_IDENTITY)
        review.update(review_changes or {})
        review_path = Path(directory) / "review.json"
        review_path.write_text(json.dumps(review, sort_keys=True), encoding="utf-8")
        entry = {"_path": source, "_review_path": review_path, "sha256": identity["wav_sha256"],
                 "annotation_review": {"sha256": hashlib.sha256(review_path.read_bytes()).hexdigest()},
                 "role": "positive_verified", "phrase_boundaries_verified": True,
                 "phrases": self.annotation.accepted_phrases(review["attempts"])}
        return entry, identity["sample_count"]

    def read_review(self, review_changes=None):
        with tempfile.TemporaryDirectory() as directory:
            entry, count = self.review_entry(directory, review_changes)
            policy = SimpleNamespace(input=lambda path: path)
            return self.annotation.validate_review_for_entry(entry, count, path_policy=policy)


class RootCopy(Copy):
    annotation, derived, augment = root_annotation, root_derived, root_augment
    sampling, document_schema, ContractError = root_sampling, root_document_schema, RootContractError


class PreparedCopy(Copy):
    annotation, derived, augment = prepared_annotation, prepared_derived, prepared_augment
    sampling, document_schema, ContractError = prepared_sampling, prepared_document_schema, PreparedContractError


class LabelingDocumentReadTests:
    copy = None

    def test_review_with_current_kind_and_version_is_accepted(self):
        phrases = self.copy.read_review()
        self.assertEqual(phrases, [(CONFIG.ACCEPTED_ATTEMPT["start_sample"], CONFIG.ACCEPTED_ATTEMPT["end_sample"])])

    def test_review_with_unknown_version_is_refused(self):
        with self.assertRaises(self.copy.ContractError):
            self.copy.read_review({"version": CONFIG.UNKNOWN_VERSION})

    def test_review_with_persisted_id_spelling_is_refused(self):
        versioned_id = next(old for old, (kind, _) in CONFIG.LABELING_EARLIER_IDS.items() if kind == REVIEW_KIND[0])
        with self.assertRaises(self.copy.ContractError):
            self.copy.read_review({"schema": versioned_id})

    def test_review_without_a_version_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            entry, count = self.copy.review_entry(directory)
            review = json.loads(entry["_review_path"].read_text(encoding="utf-8"))
            del review["version"]
            entry["_review_path"].write_text(json.dumps(review, sort_keys=True), encoding="utf-8")
            entry["annotation_review"]["sha256"] = hashlib.sha256(entry["_review_path"].read_bytes()).hexdigest()
            with self.assertRaises(self.copy.ContractError):
                self.copy.annotation.validate_review_for_entry(
                    entry, count, path_policy=SimpleNamespace(input=lambda path: path))

    def test_review_with_a_boolean_version_is_refused(self):
        with self.assertRaises(self.copy.ContractError):
            self.copy.read_review({"version": True})

    def test_licensed_noise_review_requires_the_known_version(self):
        derived = self.copy.derived
        self.assertEqual(derived.validate_noise_review(document(NOISE_KIND, ranges=[]), {}, synthetic=False), [])
        for review in (document((NOISE_KIND[0], CONFIG.UNKNOWN_VERSION), ranges=[]),
                       {"schema": NOISE_KIND[0], "ranges": []}):
            with self.subTest(review=review), self.assertRaises(self.copy.ContractError):
                derived.validate_noise_review(review, {}, synthetic=False)

    def test_synthetic_noise_review_is_exactly_its_kind_and_version(self):
        derived = self.copy.derived
        self.assertEqual(derived.validate_noise_review(document(SYNTHETIC_NOISE_KIND), {}, synthetic=True), [])
        self.assertEqual(derived.validate_noise_review(None, {}, synthetic=True), [])
        for review in (document((SYNTHETIC_NOISE_KIND[0], CONFIG.UNKNOWN_VERSION)),
                       document(SYNTHETIC_NOISE_KIND, ranges=[])):
            with self.subTest(review=review), self.assertRaises(self.copy.ContractError):
                derived.validate_noise_review(review, {}, synthetic=True)

    def test_quality_review_kind_and_version_are_checked_before_its_content(self):
        entries = [{"_manifest_sha256": "a" * 64}]
        current = document(QUALITY_KIND, manifest_sha256="b" * 64)
        with self.assertRaisesRegex(self.copy.ContractError, "different manifest bytes"):
            self.copy.derived.validate_quality_review(current, entries)
        for review in ({**current, "version": CONFIG.UNKNOWN_VERSION}, {**current, "schema": "unrelated"}):
            with self.subTest(review=review), self.assertRaisesRegex(self.copy.ContractError, "quality review"):
                self.copy.derived.validate_quality_review(review, entries)

    def test_augmentation_recipe_requires_the_known_version(self):
        augment = self.copy.augment
        recipe = deepcopy(augment.DEFAULT_RECIPE)
        augment.validate_recipe(recipe)
        self.assertEqual((recipe["schema"], recipe["version"]), RECIPE_KIND)
        for change in ({"version": CONFIG.UNKNOWN_VERSION}, {"version": True}, {"schema": "unrelated"}):
            with self.subTest(change=change), self.assertRaises(self.copy.ContractError):
                augment.validate_recipe({**recipe, **change})

    def test_sampler_policy_names_its_kind_and_version(self):
        policy = self.copy.sampling.SAMPLER_POLICY
        self.assertEqual((policy["schema"], policy["version"]), SAMPLER_KIND)

    def test_module_constants_hold_the_kind_without_a_version(self):
        for module, name, versioned_id in CONFIG.MODULE_CONSTANTS:
            with self.subTest(name=name):
                self.assertEqual(getattr(getattr(self.copy, module), name), CONFIG.LABELING_EARLIER_IDS[versioned_id][0])

    def test_registry_covers_each_labeling_kind_with_the_current_version(self):
        registry = self.copy.document_schema
        for earlier, (kind, version) in CONFIG.LABELING_EARLIER_IDS.items():
            with self.subTest(kind=kind):
                self.assertEqual((registry.schema_for(kind).name, registry.schema_for(kind).version), (kind, version))
                self.assertEqual(registry.schema_fields(kind), {"schema": kind, "version": version})
                self.assertTrue(registry.has_schema({"schema": kind, "version": version}, kind))
                self.assertFalse(registry.has_schema({"schema": kind, "version": CONFIG.UNKNOWN_VERSION}, kind))
                self.assertFalse(registry.has_schema({"schema": earlier, "version": version}, kind))

    def test_registry_refuses_a_kind_it_does_not_hold(self):
        with self.assertRaises(ValueError):
            self.copy.document_schema.schema_fields("unregistered-kind")

    def test_augmentation_seed_equals_the_seed_of_the_code_before_the_rename(self):
        augment = self.copy.augment
        for changes in CONFIG.RECIPE_VARIANTS:
            recipe = {**augment.DEFAULT_RECIPE, **changes}
            for parent, kind, attempt in itertools.product(
                    CONFIG.PARENT_DIGESTS, CONFIG.AUGMENTATION_TRANSFORM_KINDS, range(CONFIG.CANDIDATE_ATTEMPTS)):
                with self.subTest(changes=changes, parent=parent[:4], kind=kind, attempt=attempt):
                    self.assertEqual(earlier_seed(recipe, parent, kind, attempt),
                                     augment.variant_seed(recipe, parent, kind, attempt))

    def test_augmentation_seed_does_not_depend_on_how_the_recipe_names_its_kind(self):
        augment = self.copy.augment
        recipe = augment.DEFAULT_RECIPE
        respelled = {**recipe, "schema": "unrelated-spelling", "version": CONFIG.UNKNOWN_VERSION}
        parent, kind = CONFIG.PARENT_DIGESTS[0], CONFIG.AUGMENTATION_TRANSFORM_KINDS[0]
        self.assertEqual(augment.variant_seed(recipe, parent, kind, 0), augment.variant_seed(respelled, parent, kind, 0))

    def test_augmentation_seed_depends_on_every_recipe_value_and_view(self):
        augment = self.copy.augment
        recipe, parent = augment.DEFAULT_RECIPE, CONFIG.PARENT_DIGESTS[0]
        kind = CONFIG.AUGMENTATION_TRANSFORM_KINDS[0]
        seeds = {augment.variant_seed(recipe, parent, kind, 0)}
        seeds.add(augment.variant_seed({**recipe, "seed": recipe["seed"] + 1}, parent, kind, 0))
        seeds.add(augment.variant_seed(recipe, CONFIG.PARENT_DIGESTS[1], kind, 0))
        seeds.add(augment.variant_seed(recipe, parent, CONFIG.AUGMENTATION_TRANSFORM_KINDS[1], 0))
        seeds.add(augment.variant_seed(recipe, parent, kind, 1))
        self.assertEqual(len(CONFIG.PARENT_DIGESTS[:2]) + len(CONFIG.AUGMENTATION_TRANSFORM_KINDS[:2]) + 1, len(seeds))


class RootCopyReadTest(LabelingDocumentReadTests, unittest.TestCase):
    copy = RootCopy()


class PreparedCopyReadTest(LabelingDocumentReadTests, unittest.TestCase):
    copy = PreparedCopy()


class ReviewedPositiveDocumentTest(unittest.TestCase):
    """The reviewed-positive profile and documents carry kind and version; the preparation policy is code."""

    PROFILE_KIND = CONFIG.LABELING_EARLIER_IDS["private-reviewed-positive-preparation-v1"]
    BINDING = {"path": "bound.json", "sha256": "0" * 64, "bytes": 1}

    def schema(self):
        return json.loads((PACKAGE / "manifests/reviewed-positive-corpus.schema.json").read_text(encoding="utf-8"))

    def validator(self, name):
        return jsonschema.Draft202012Validator({**self.schema(), "$ref": f"#/$defs/{name}"})

    def profile(self, **changes):
        kind, version = self.PROFILE_KIND
        return {"schema": kind, "version": version, "workspace": "workspace", "output_root": "prepared",
                **{name: dict(self.BINDING) for name in ("source_closure", "prepared_policy", "occasion_evidence")},
                **changes}

    def test_profile_with_current_kind_and_version_is_accepted(self):
        self.validator("profile").validate(self.profile())

    def test_profile_with_unknown_version_is_refused(self):
        with self.assertRaises(jsonschema.ValidationError):
            self.validator("profile").validate(self.profile(version=CONFIG.UNKNOWN_VERSION))

    def test_profile_with_persisted_id_spelling_is_refused(self):
        with self.assertRaises(jsonschema.ValidationError):
            self.validator("profile").validate(self.profile(schema="private-reviewed-positive-preparation-v1"))

    def test_each_document_definition_requires_its_kind_and_version(self):
        definitions = self.schema()["$defs"]
        for name, versioned_id in (("profile", "private-reviewed-positive-preparation-v1"),
                             ("receipt", "reviewed-positive-window-receipt-v1"),
                             ("corpus", "reviewed-positive-corpus-v1")):
            kind, version = CONFIG.LABELING_EARLIER_IDS[versioned_id]
            with self.subTest(document=name):
                properties = definitions[name]["properties"]
                self.assertEqual(properties["schema"], {"const": kind})
                self.assertEqual(properties["version"], {"const": version})
                self.assertIn("version", definitions[name]["required"])

    def test_the_preparation_policy_is_neither_a_document_nor_a_member_of_the_schema(self):
        schema = self.schema()
        retired, = CONFIG.RETIRED_EARLIER_IDS.values()
        self.assertEqual({"profile", "corpus", "receipt"},
                         {entry["$ref"].rsplit("/", 1)[1] for entry in schema["oneOf"]})
        self.assertNotIn("policy", schema["$defs"])
        self.assertNotIn(retired[0], json.dumps(schema))
        for name in ("profile", "identity"):
            with self.subTest(definition=name):
                self.assertNotIn("preparation_policy", schema["$defs"][name]["properties"])
                self.assertNotIn("preparation_policy", schema["$defs"][name]["required"])

    def test_the_registries_hold_no_preparation_policy_kind(self):
        retired, = CONFIG.RETIRED_EARLIER_IDS.values()
        for registry in (root_document_schema, prepared_document_schema):
            with self.subTest(registry=registry.__name__), self.assertRaises(ValueError):
                registry.schema_for(retired[0])


if __name__ == "__main__":
    unittest.main()
