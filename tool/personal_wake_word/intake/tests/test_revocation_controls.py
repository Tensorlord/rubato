"""Registered ancestry isolates revocation from missing-record refusal."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest

from ..admission import validate_metadata
from ..profile import IntakeError, digest
from .metadata_builders import AUTHORITY, authenticated, authenticated_graph, clean_row
from .profile_config import INPUT_PROFILE
from .support import profile


def register_revocation_controls(entries, revocations):
    """Keep authenticated rejected-content aliases together for fictional controls."""
    row = revocations['original_metadata']
    return [*entries, {'identities': sorted(set(revocations['identities'] + revocations['hashes'])),
        'ancestors': [], 'occasions': [deepcopy(row['occasion'])],
        **{field: row[field] for field in ('split', 'provider', 'voice', 'role')}}]


def revocation_case():
    """Build fictional registered root and alias controls."""
    root = 'fictional-revoked-original'
    alias = 'e' * 64
    revoked = {'base_id': root, 'identities': [root], 'hashes': [],
               'authority': 'owner_content_revocation', 'scope': 'base_aliases_and_all_descendants'}
    return {
        'revocations': {'identities': [root], 'hashes': [alias],
            'original_metadata': {'id': root, 'provider': 'openai', 'voice': 'fictional-revoked-voice',
                'role': 'positive', 'split': 'train',
                'occasion': {'id': 'fictional-revoked-occasion',
                    'authority': 'source_manifest_synthetic_session', 'recording_date': None}}},
        'enabled_revocations': [revoked], 'disabled_revocations': [],
        'cases': [
            {'name': 'registered_root', 'lineage_token': root, 'expected_reason': 'content_revoked'},
            {'name': 'registered_derived_float_alias', 'lineage_token': alias,
             'expected_reason': 'content_revoked'},
        ],
    }


class RegisteredRevocationControlTest(unittest.TestCase):
    def test_registered_original_and_derived_alias_have_valid_counterparts(self):
        scenario = revocation_case()
        source = authenticated_graph()
        original = clean_row()
        selected = profile(INPUT_PROFILE)
        document = selected.document
        document['policy']['revocations'] = scenario['disabled_revocations']
        counterpart = replace(selected, document_json=json.dumps(document))
        document['policy']['revocations'] = scenario['enabled_revocations']
        revoked = replace(selected, document_json=json.dumps(document))
        entries = authenticated(source, counterpart)
        for control in scenario['cases']:
            with self.subTest(case=control['name']):
                row = deepcopy(original)
                row['lineage'].append(control['lineage_token'])
                partitions = register_revocation_controls(deepcopy(entries), scenario['revocations'])
                # Explicit fictional record binding makes only ancestry/revocation observable.
                next(entry for entry in partitions if row['id'] in entry['identities'])['record_bindings'].append(
                    {'id': row['id'], 'kind': 'derived', 'sha256': digest(row),
                     'originals': [{'id': original['id'], 'sha256': digest(original)}]})
                self.assertEqual(validate_metadata([row], source['selection'], partitions,
                    AUTHORITY, AUTHORITY, counterpart), [row])
                with self.assertRaisesRegex(IntakeError, control['expected_reason']):
                    validate_metadata([row], source['selection'], partitions,
                        AUTHORITY, AUTHORITY, revoked)


if __name__ == '__main__':
    unittest.main()
