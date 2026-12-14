"""Producer-shaped session authority and directed ancestry, through public APIs."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ..admission import row_identities, validate_manifest, validate_metadata, validate_preparation_document
from ..profile import IntakeError, load_profile
from .audio_config import NATIVE_RATE_HZ
from .metadata_builders import (AUTHORITY, completed_envelope, entry_for, envelope_registry, prepared_manifest,
                                prepared_registry, producer_row, registered, revocation, selection_profile,
                                seal, with_changes)
from .profile_config import INPUT_PROFILE
from .support import PACKAGE, patch, profile

EXTERNAL_DOCUMENT_CASES = [{'name': 'registry_requires_typed_occasion_collection',
                            'operation': 'registry',
                            'patches': [{'path': [0, 'occasions'], 'value': 'synthetic-batch-v1'}],
                            'reason': 'metadata_schema'},
                           {'name': 'registry_unknown_field',
                            'operation': 'registry',
                            'patches': [{'path': [0, 'training_authority'], 'value': True}],
                            'reason': 'metadata_schema'},
                           {'name': 'registry_identity_type',
                            'operation': 'registry',
                            'patches': [{'path': [0, 'identities'], 'value': [False]}],
                            'reason': 'metadata_schema'},
                           {'name': 'authority_hash_alphabet',
                            'operation': 'authority',
                            'patches': [{'path': ['owner_review_sha256'],
                                         'value': 'zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz'}],
                            'reason': 'metadata_schema'},
                           {'name': 'profile_wrong_shape_length',
                            'operation': 'profiles',
                            'patches': [{'path': ['profiles', 'history_train', 'input_shape'], 'value': [1, 25]}],
                            'reason': 'metadata_schema'},
                           {'name': 'profile_boolean_hop',
                            'operation': 'profiles',
                            'patches': [{'path': ['frontend', 'hop_samples'], 'value': True}],
                            'reason': 'metadata_schema'},
                           {'name': 'profile_integral_float_hop',
                            'operation': 'profiles',
                            'patches': [{'path': ['frontend', 'hop_samples'], 'value': 1280.0}],
                            'reason': 'metadata_schema'},
                           {'name': 'profile_unknown_field',
                            'operation': 'profiles',
                            'patches': [{'path': ['frontend', 'alternate_hop'], 'value': 1280}],
                            'reason': 'metadata_schema'},
                           {'name': 'profile_model_hash_malformed',
                            'operation': 'profiles',
                            'patches': [{'path': ['models', 'mel', 'sha256'],
                                         'value': 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'}],
                            'reason': 'metadata_schema'},
                           {'name': 'manifest_rebound_nested_final',
                            'operation': 'manifest',
                            'reason': 'row_train_preparation_only',
                            'patches': [{'path': ['items', 1, 'foreground_source', 'split'], 'value': 'final'}]},
                           {'name': 'manifest_rebound_nested_float_foreground',
                            'operation': 'manifest',
                            'reason': '^canonical_format$',
                            'patches': [{'path': ['items', 1, 'foreground_source', 'canonical', 'sample_width_bytes'],
                                         'value': 8}]},
                           {'name': 'manifest_rebound_nested_admitted',
                            'operation': 'manifest',
                            'reason': 'row_train_preparation_only',
                            'patches': [{'path': ['items', 1, 'foreground_source', 'train_admitted'], 'value': True}]},
                           {'name': 'manifest_rebound_source_path_type',
                            'operation': 'manifest',
                            'reason': 'metadata_schema',
                            'patches': [{'path': ['items', 0, 'source', 'path'], 'value': []}]},
                           {'name': 'manifest_rebound_selection_variant_type',
                            'operation': 'manifest',
                            'reason': 'metadata_schema',
                            'patches': [{'path': ['profile', 'variants'], 'value': 'mixed'}]},
                           {'name': 'manifest_rebound_unknown_manifest_field',
                            'operation': 'manifest',
                            'reason': 'metadata_schema',
                            'patches': [{'path': ['allow_training'], 'value': True}]},
                           {'name': 'envelope_source_binding_path_type',
                            'operation': 'envelope',
                            'patches': [{'path': ['source_bindings', 'sources', 0, 'path'], 'value': []}],
                            'reason': 'metadata_schema'},
                           {'name': 'envelope_unknown_field',
                            'operation': 'envelope',
                            'patches': [{'path': ['admit_now'], 'value': True}],
                            'reason': 'metadata_schema'},
                           {'name': 'envelope_receipt_foreground_split',
                            'operation': 'envelope',
                            'patches': [{'path': ['selection', 'items', 1, 'mix', 'foreground_preparation', 'split'],
                                         'value': 'final'}],
                            'reason': 'manifest_drift'}]


# (case, path in the sealed manifest, replacement, reason the boundary must give).
# A reason is asserted, not just a refusal: a case that a different guard happens to
# refuse (for example a date that only fails registry drift) would hide the lost check.
METADATA_BOUNDARY_CASES = [
    ('foreground_reserved_split_contradiction', ['items', 1, 'foreground_source', 'split'], 'final',
     'row_train_preparation_only'),
    ('foreground_invalid_pcm_width',
     ['items', 1, 'foreground_source', 'canonical', 'sample_width_bytes'], 8,
     'canonical_format'),
    ('foreground_already_admitted', ['items', 1, 'foreground_source', 'train_admitted'], True,
     'row_train_preparation_only'),
    ('top_level_source_path_wrong_type', ['items', 0, 'source', 'path'], [],
     'metadata_schema:rows:0.source.path'),
    ('selection_variant_wrong_collection_type', ['profile', 'variants'], 'mixed',
     'metadata_schema:selection:variants'),
    ('source_invalid_hex', ['items', 0, 'source', 'sha256'], 'z' * 64,
     'metadata_schema:rows:0.source.sha256'),
    ('occasion_authority_wrong_type', ['items', 1, 'occasion', 'authority'], True,
     'metadata_schema:rows:1.occasion.authority'),
    ('occasion_date_impossible', ['items', 1, 'occasion', 'recording_date'], '2026-02-30',
     'metadata_schema:rows:1.occasion.recording_date'),
    ('target_unknown_field', ['items', 1, 'target_interval', 'claimed_human'], True,
     'metadata_schema:rows:1.target_interval'),
    ('target_scalar_interval', ['items', 1, 'target_interval', 'samples'], '20000,60000',
     'metadata_schema:rows:1.target_interval'),
    ('canonical_integral_float', ['items', 0, 'canonical', 'frames'], 103677.0,
     'metadata_schema:rows:0.canonical'),
    ('nested_provider_contradiction', ['items', 1, 'foreground_source', 'provider'], 'piper',
     'target_foreground_identity'),
    ('background_invalid_float_hash',
     ['items', 1, 'background_source', 'canonical', 'float_sha256'], 'g' * 64,
     'metadata_schema:rows:1.background_source.canonical'),
    ('background_reserved_split', ['items', 1, 'background_source', 'split'], 'final',
     'row_train_preparation_only'),
    ('background_pcm_hash_on_float', ['items', 1, 'background_source', 'canonical', 'pcm_sha256'],
     'd' * 64, 'metadata_schema:rows:1.background_source.canonical'),
    ('background_wrong_role', ['items', 1, 'background_source', 'role'], 'negative',
     'metadata_schema:rows:1.background_source.canonical'),
    ('background_rate_not_the_configured_rate',
     ['items', 1, 'background_source', 'canonical', 'sample_rate_hz'], NATIVE_RATE_HZ, 'canonical_format'),
    ('background_wrong_group', ['items', 1, 'background_source', 'background'], 'street6',
     'mixed_background_binding'),
    ('background_fake_training_admission', ['items', 1, 'background_source', 'train_admitted'], True,
     'row_train_preparation_only'),
    ('source_missing_required_path', ['items', 0, 'source'], {'sha256': 'b' * 64},
     'metadata_schema:rows:0.source'),
    ('foreground_original_missing_frames', ['items', 1, 'foreground_source', 'original'], {},
     'metadata_schema:rows:1.foreground_source.original'),
    ('occasion_missing_authority', ['items', 1, 'occasion'],
     {'id': 'fixture-occasion', 'recording_date': None}, 'metadata_schema:rows:1.occasion'),
    ('nested_null_source', ['items', 1, 'foreground_source', 'source'], None,
     'metadata_schema:rows:1.foreground_source.source'),
    ('mixed_only_selection_keeps_foreground_source_custody', ['profile', 'variants'], ['mixed'], None)]


class ProducerBoundaryTest(unittest.TestCase):
    def test_all_external_documents_validate_before_plan_creation(self):
        selected = profile(INPUT_PROFILE)
        original = prepared_manifest(selected)
        partitions = prepared_registry()
        authority = deepcopy(AUTHORITY)
        envelope = completed_envelope(selected)
        envelope_partitions = envelope_registry(envelope)
        self.assertEqual(validate_preparation_document(envelope, envelope["selection"]["manifest_sha256"],
                         envelope_partitions, envelope["selection"]["authority_bindings"], selected).manifest,
                         envelope["selection"])
        for case in EXTERNAL_DOCUMENT_CASES:
            operation = case["operation"]
            with self.subTest(case=case["name"]), self.assertRaisesRegex(IntakeError, case["reason"]):
                if operation == "manifest":
                    changed = deepcopy(original)
                    for change in case["patches"]:
                        patch(changed, change["path"], change["value"])
                    seal(changed)
                    validate_manifest(changed, changed["manifest_sha256"], partitions, authority, selected)
                    continue
                changed = deepcopy({"registry": partitions, "authority": authority,
                                    "profiles": json.loads((PACKAGE / "profiles.json").read_text()),
                                    "envelope": envelope}[operation])
                for change in case["patches"]:
                    patch(changed, change["path"], change["value"])
                if operation == "profiles":
                    with TemporaryDirectory() as directory:
                        path = Path(directory) / "profiles.json"
                        path.write_text(json.dumps(changed), encoding="utf-8")
                        load_profile(path, INPUT_PROFILE)
                elif operation == "envelope":
                    validate_preparation_document(changed, envelope["selection"]["manifest_sha256"],
                                                 envelope_partitions, envelope["selection"]["authority_bindings"],
                                                 selected)
                else:
                    validate_metadata(original["items"], original["profile"],
                                      changed if operation == "registry" else partitions,
                                      changed if operation == "authority" else authority, authority, selected)

    def test_complete_recursive_metadata_boundary(self):
        selected = profile(INPUT_PROFILE)
        original = prepared_manifest(selected)
        partitions = prepared_registry()
        authority = deepcopy(AUTHORITY)

        def refusal(document):
            """The reason validate_metadata gives, or None when it accepts the rows."""
            try:
                result = validate_metadata(document["items"], document["profile"], partitions,
                                           authority, authority, selected)
            except IntakeError as error:
                return str(error)
            self.assertEqual(result, document["items"])
            return None

        self.assertIsNone(refusal(original))
        for name, path, value, expected_reason in METADATA_BOUNDARY_CASES:
            changed = deepcopy(original)
            patch(changed, path, value)
            with self.subTest(case=name):
                self.assertEqual(refusal(changed), expected_reason)

    def test_typed_occasion_and_directed_ancestry(self):
        selected = profile(INPUT_PROFILE)
        for name, expected, row, selection, entries in ancestry_cases(selected):
            with self.subTest(case=name):
                if expected == "accepted":
                    result = validate_metadata([row], selection, entries, AUTHORITY, AUTHORITY, selected)
                    self.assertEqual(result, [row])
                    self.assertEqual(row_identities(result[0]),
                                     {row["id"], row["base_id"], row["source"]["sha256"],
                                      row["canonical"]["pcm_sha256"]})
                else:
                    with self.assertRaisesRegex(IntakeError, expected):
                        validate_metadata([row], selection, entries, AUTHORITY, AUTHORITY, selected)


def ancestry_cases(selected):
    """(name, expected, row, selection, registry): one registry change per case from the valid one."""
    row = producer_row()
    revoked = revocation(selected)["base_id"]
    other = "fixture-other-voice"
    excluded = selection_profile(exclude_voices=[{"provider": "openai", "voice": other}])
    revoked_entry = entry_for(row, [revoked], voice="ash")
    other_entry = entry_for(row, ["fixture-other-source"], voice=other)
    reserved_occasion = {"id": "fixture-reserved-occasion",
                         "authority": "owner_confirmed_single_occasion_date_unknown", "recording_date": None}

    def reserved(split):
        return entry_for(row, ["fixture-reserved-ancestor"], provider="licensed", voice="ambient",
                         role="negative", split=split, occasions=[deepcopy(reserved_occasion)])

    def unselected(split):
        return entry_for(row, [f"fixture-unselected-{split}"], provider="licensed", voice="ambient",
                         role="negative", split=split, occasions=[
                             {"id": "fixture-unselected-shared-occasion",
                              "authority": "retained_source_occasion", "recording_date": None}])

    dated = with_changes(row, (["occasion", "recording_date"], "2026-10-01"))
    standard = selection_profile()
    return [
        ("typed_synthetic_occasion_preserved", "accepted", row, standard, registered(row)),
        ("safe_sibling_of_revoked_source", "accepted", row, standard, registered(row, revoked_entry)),
        ("safe_sibling_of_excluded_voice", "accepted", row, excluded, registered(row, other_entry)),
        ("directed_revoked_ancestor", "content_revoked", row, standard,
         registered(row, revoked_entry, ancestors=[revoked])),
        ("recursive_revoked_alias", "content_revoked", row, standard,
         registered(row, revoked_entry, entry_for(row, ["fixture-alias"], ancestors=[revoked]),
                    ancestors=["fixture-alias"])),
        ("ancestor_only_excluded_voice", "ancestor_voice_excluded", row, excluded,
         registered(row, other_entry, ancestors=["fixture-other-source"])),
        ("whole_occasion_reserved_development", "registry_split_collision", row, standard,
         registered(row, with_changes(other_entry, (["split"], "development")))),
        ("whole_occasion_reserved_final", "registry_split_collision", row, standard,
         registered(row, with_changes(other_entry, (["split"], "final")))),
        ("directed_reserved_ancestor_development", "ancestry_reserved_split", row, standard,
         registered(row, reserved("development"), ancestors=["fixture-reserved-ancestor"])),
        ("directed_reserved_ancestor_final", "ancestry_reserved_split", row, standard,
         registered(row, reserved("final"), ancestors=["fixture-reserved-ancestor"])),
        ("explicit_synthetic_manifest_date_preserved", "accepted", dated, standard, registered(dated)),
        ("unselected_global_reserved_occasion_collision", "registry_split_collision", row, standard,
         registered(row, unselected("train"), unselected("final")))]
