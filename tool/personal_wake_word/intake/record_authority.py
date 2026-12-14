"""Bind independent original authority and final receipts before row validation.

Callers authenticate these metadata byte identities from their custody evidence.
This boundary never opens paths named by an original or a receipt.
"""

from copy import deepcopy
import hashlib

from .boundary import validate_document
from .profile import digest, parse_metadata, require


def bind_record_authority(entries, original_bytes, expected_original_sha256,
                          receipt_bytes, expected_receipt_sha256, profile):
    """Return a registry with exact atomic original and derived associations.

The two expected raw hashes come from independent authority/producer handoff,
never from the row being checked. Derived receipts reference exact original
record hashes and cannot add original authority.
    """
    limit = profile.document['policy']['max_metadata_bytes']
    documents = []
    for payload, expected, document_type in (
            (original_bytes, expected_original_sha256, 'original_record_authority'),
            (receipt_bytes, expected_receipt_sha256, 'derived_record_receipts')):
        validate_document(expected, 'hash')
        require(hashlib.sha256(payload).hexdigest() == expected, 'record_authority_drift')
        document = parse_metadata(payload, limit)
        validate_document(document, document_type)
        documents.append(document)
    validate_document(entries, 'entries')
    require(all(not entry.get('record_bindings') for entry in entries),
            'record_authority_already_bound')
    result = deepcopy(entries)
    indexed = {}
    for entry in result:
        for identity in entry['identities']:
            indexed.setdefault(identity, []).append(entry)
    originals, receipts = documents
    require(len(originals['rows']) <= profile.document['policy']['max_manifest_items']
            and len(receipts['records']) <= profile.document['policy']['max_manifest_items'],
            'record_authority_limit')
    original_records = {(row['id'], digest(row)) for row in originals['rows']}
    require(len({row['id'] for row in originals['rows']}) == len(originals['rows']),
            'original_record_duplicate')
    require(all(row['variant'] != 'mixed' and not any(key in row for key in
                ('foreground_source', 'background_source', 'mix', 'recipe', 'target_mapping'))
                for row in originals['rows']), 'original_record_derived')
    require(len({receipt['row']['id'] for receipt in receipts['records']}) == len(receipts['records']),
            'derived_record_duplicate')
    original_rows = {(row['id'], digest(row)): row for row in originals['rows']}
    receipt_rows = {(item['row']['id'], digest(item['row'])): item for item in receipts['records']}
    resolving = set()
    correlated = {}

    def source_basis(row):
        # These are output identity/receipt fields, never original source facts.
        return {key: value for key, value in row.items()
                if key not in ('id', 'prepared_object', 'preparation_result')}

    def original_basis(row):
        key = (row['id'], digest(row))
        if key in original_rows:
            return {key}
        require(key in receipt_rows and key not in resolving, 'derived_source_binding')
        if key in correlated:
            return correlated[key]
        resolving.add(key)
        receipt = receipt_rows[key]
        references = {(item['id'], item['sha256']) for item in receipt['originals']}
        require(bool(references) and references <= original_records, 'derived_original_binding')
        sources = [row[field] for field in ('foreground_source', 'background_source') if field in row]
        if sources:
            expected = set().union(*(original_basis(source) for source in sources))
            require(references == expected, 'derived_source_binding')
        else:
            # A clean/negative copy retains the entire original basis. A registered
            # unrelated ID/digest cannot authorize that otherwise unchanged copy.
            require(len(references) == 1 and all(source_basis(row) == source_basis(original_rows[item])
                                               for item in references), 'derived_source_binding')
        resolving.remove(key)
        correlated[key] = references
        return references

    def attach(row, kind, references):
        require(row['id'] in indexed, 'record_authority_unregistered')
        binding = {'id': row['id'], 'kind': kind, 'sha256': digest(row), 'originals': references}
        for entry in indexed[row['id']]:
            require(all(row[field] == entry[field] for field in ('provider', 'voice', 'role', 'split'))
                    and row['occasion'] in entry['occasions'], 'record_authority_custody')
            entry.setdefault('record_bindings', []).append(binding)

    for row in originals['rows']:
        attach(row, 'original', [])
    for receipt in receipts['records']:
        require(all((reference['id'], reference['sha256']) in original_records
                    for reference in receipt['originals']), 'derived_original_binding')
        original_basis(receipt['row'])
        attach(receipt['row'], 'derived', receipt['originals'])
    return result
