"""Transferred-store sample; deliberately separate from TRAIN admission.

The issued index represents a prior admission decision, protected with the rest of
the dataset by one directory digest. Only drawn record pairs are observed here; the
context makes no claim about other current feature files.
"""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from itertools import islice
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import shutil

import numpy as np

from .intake.profile import (IntakeError, digest, frozen_backend_identity, load_profile,
                             parse_metadata, require)
from .class_balance import draw_strata, record_probabilities, validate_class_masses
from .dataset_selection import selection_filter_sha256
from .feature_identity import HOP_STORAGE_PROJECTION, STORAGE_PROJECTION
from .feature_origin import admit_feature_origin, require_declared_kind
from .hop_layout import assemble_window, declared_layout, layout_description, stored_hop_shape
from .path_safety import local_path
from .document_kinds import (TRAINING_SAMPLE_CONFIG, TRAINING_SAMPLE_QUALIFICATION,
                             schema_value)
from .reader_environment import reader_observation
from .sampler_settings import sampler_status_trains
from .training_config import (PACKAGE, read_binding,
                              read_bound_document, verify_dataset, verify_run_inputs,
                              EXTERNAL_DOCUMENT_KINDS)
from .training_data import (SampledSourceBatch, _cache_file_identity, no_alias_path,
                                personal_training_draws)
from .prepared_runtime.head_profile import HeadProfile, admit_train_batch
from .pulled_dataset import pull_custody_fault, pull_receipt_path
from .metadata_views import freeze_document


def _plan_document(plan, field):
    """Decode exact serialized plan state once into an immutable internal view."""
    serialized = getattr(plan, field)
    documents = plan.__dict__.setdefault('_decoded_documents', {})
    prior = documents.get(field)
    if prior is None or prior[0] != serialized:
        prior = serialized, freeze_document(json.loads(serialized))
        documents[field] = prior
    return prior[1]


def _plan_document_copy(plan, field):
    """Return a detached mutable document without reparsing its serialized form."""
    return deepcopy(_plan_document(plan, field))


def _plan_config_view(plan):
    """Read the cached plan config, or a config supplied by a narrow adapter."""
    return (_plan_document(plan, 'config_json')
            if hasattr(plan, 'config_json') else plan.config)


def _plan_index_view(plan):
    """Read the cached index, or the index supplied by a producer adapter."""
    return (_plan_document(plan, 'index_json')
            if hasattr(plan, 'index_json') else plan.index)


SAMPLE_CONFIG_BYTES = 1_048_576
# Rows of one index: the issued reader's per-record ceiling (`issued_training.MAXIMUM_IDENTITY_RECORDS`), which lies
# within the intake item limit (`policy.max_manifest_items`).
SAMPLE_MAXIMUM_INDEX_ROWS = 65_536
SAMPLE_MAXIMUM_WINDOWS_PER_RECORD = 1_000_000
SAMPLE_MAXIMUM_SAMPLE_DRAWS = 64
# The bound of every document the training VM reads (index, registry, background metadata, selection).
SAMPLE_MAXIMUM_METADATA_BYTES = 268_435_456
# The producer manifest repeats the nested source rows of every row (about 14.8 KB per row, 456 MB at 30,000
# rows). Only the host commands `issued_index` and `dataset_issue` read it; the VM never does. A manifest composed from
# an extension (about 15.3 KB for a row an extension adds) holds the row ceiling's 65,536 rows within it.
MAXIMUM_PRODUCER_MANIFEST_BYTES = 1_073_741_824
SAMPLE_MAXIMUM_SELECTED_FILE_BYTES = 268_435_456
SAMPLE_MAXIMUM_HASH_BYTES = 536_870_912
SAMPLE_MAXIMUM_BATCH_BYTES = 1_048_576
SAMPLE_MAXIMUM_OUTPUT_BYTES = 4_194_304
SAMPLE_MAXIMUM_HEADER_BYTES = 16_384
SAMPLE_FREE_RESERVE_BYTES = 2_147_483_648
SAMPLE_HASH_CHUNK_BYTES = 65_536
SAMPLE_LIMITS = {
    'metadata_bytes': SAMPLE_MAXIMUM_METADATA_BYTES,
    'maximum_selected_file_bytes': SAMPLE_MAXIMUM_SELECTED_FILE_BYTES,
    'maximum_hash_bytes': SAMPLE_MAXIMUM_HASH_BYTES,
    'maximum_batch_bytes': SAMPLE_MAXIMUM_BATCH_BYTES,
    'maximum_output_bytes': SAMPLE_MAXIMUM_OUTPUT_BYTES,
    'maximum_header_bytes': SAMPLE_MAXIMUM_HEADER_BYTES,
    'free_reserve_bytes': SAMPLE_FREE_RESERVE_BYTES,
}
SAMPLE_PROJECTION = 'eligible_positive_all_negative'
SAMPLE_READER_PLATFORM = 'Linux'
BOOT_ID_PATH = '/proc/sys/kernel/random/boot_id'
NETWORK_ADDRESS_ROOT = '/sys/class/net'
NETWORK_ADDRESS_LEAF = 'address'
SAMPLE_REPORT_FILE = 'sample-result.json'


def _object(value, required, optional=()):
    require(isinstance(value, dict) and set(required) <= set(value)
            and not (set(value) - set(required) - set(optional)), 'start_config_schema')


def _text(value):
    require(type(value) is str and bool(value.strip()), 'start_config_schema')


def _integer(value, minimum=0):
    require(type(value) is int and value >= minimum, 'start_config_schema')


def _hash(value):
    require(type(value) is str and len(value) == 64
            and all(character in '0123456789abcdef' for character in value), 'start_config_schema')


def _binding(value, hashed=False):
    fields = {'path', 'sha256'} if hashed else {'path'}
    _object(value, fields)
    _text(value['path'])
    if hashed: _hash(value['sha256'])


def _validate(document, kind, *, receipt_schema=None):
    """Admit the closed issued metadata shapes consumed by this module.

    `receipt_schema` is the receipt discriminator an admitted feature-origin declaration
    states; without one the current spelling is the only one accepted.
    """
    if kind == 'hash':
        _hash(document)
        return document
    if kind == 'config':
        _object(document, {'schema', 'purpose', 'fit_authorized', 'source', 'intake', 'classifier',
                           'runtime', 'origin', 'transfer', 'cohort', 'dataset_selection', 'dataset',
                           'sampling', 'sample', 'head', 'limits', 'reader'})
        require(document['schema'] == schema_value(TRAINING_SAMPLE_CONFIG)
                and document['purpose'] == 'transfer_sample_qualification'
                and document['fit_authorized'] is False, 'start_config_schema')
        _object(document['source'], {'root'}); _text(document['source']['root'])
        _object(document['dataset'], {'root', 'sha256'}); _text(document['dataset']['root']); _hash(document['dataset']['sha256'])
        _object(document['intake'], {'profiles', 'profile', 'profile_sha256'}); _binding(document['intake']['profiles']); _text(document['intake']['profile']); _hash(document['intake']['profile_sha256'])
        _object(document['classifier'], {'profile', 'profile_sha256'}); _binding(document['classifier']['profile']); _hash(document['classifier']['profile_sha256'])
        _binding(document['dataset_selection'])
        _object(document['transfer'], {'root', 'receipt', 'lock', 'locators', 'inventory', 'custody', 'readback'})
        _text(document['transfer']['root'])
        for key in ('receipt', 'lock', 'locators', 'inventory', 'readback'): _binding(document['transfer'][key])
        _object(document['limits'], {'metadata_bytes', 'maximum_selected_file_bytes', 'maximum_hash_bytes', 'maximum_batch_bytes', 'maximum_output_bytes', 'maximum_header_bytes', 'free_reserve_bytes'})
        for value in document['limits'].values(): _integer(value, 1)
        for section in ('runtime', 'origin', 'cohort', 'sampling', 'sample', 'head', 'reader'):
            require(type(document[section]) is dict, 'start_config_schema')
        backend = document['origin'].get('backend')
        require(type(backend) is dict and type(backend.get('kind')) is str and bool(backend['kind']),
                'start_config_schema')
        _object(document['sample'], {'epoch', 'draw_limit', 'output', 'export_leaf'})
        _integer(document['sample']['epoch'])
        _integer(document['sample']['draw_limit'], 1)
        _text(document['sample']['output']); _text(document['sample']['export_leaf'])
        return document
    if kind == 'expected_receipt':
        fields = {'schema', 'metadata', 'projection', 'stored_indices', 'array_sha256', 'array_bytes', 'row_plan_sha256'}
        _object(document, fields)
        require(document['schema'] == (receipt_schema or EXTERNAL_DOCUMENT_KINDS['feature_row_cache'])
                and document['projection'] == SAMPLE_PROJECTION
                and type(document['metadata']) is dict, 'start_config_schema')
        require(type(document['stored_indices']) is list, 'start_config_schema')
        for index in document['stored_indices']: _integer(index)
        _hash(document['array_sha256']); _integer(document['array_bytes'], 1); _hash(document['row_plan_sha256'])
        return document
    if kind == 'index':
        fields = {'schema', 'projection', 'resolved_ids', 'origin', 'protection', 'selection_sha256',
                  'sampling_sha256', 'profile_sha256', 'rows', 'admission'}
        _object(document, fields)
        require(document['schema'] == EXTERNAL_DOCUMENT_KINDS['transferred_sampling_index']
                and document['projection'] == SAMPLE_PROJECTION
                and type(document['resolved_ids']) is list and type(document['rows']) is list
                and type(document['origin']) is dict and type(document['protection']) is dict
                and type(document['admission']) is dict, 'start_config_schema')
        for value in (document['selection_sha256'], document['sampling_sha256'], document['profile_sha256']): _hash(value)
        for row in document['rows']:
            _object(row, {'id', 'row_sha256', 'label', 'cache_key', 'indices', 'eligible_ends', 'group', 'array', 'receipt', 'prepared_pcm_sha256'})
            for field in ('id',): _text(row[field])
            for field in ('row_sha256', 'cache_key', 'prepared_pcm_sha256'): _hash(row[field])
            require(type(row['label']) is int and row['label'] in (0, 1) and type(row['group']) is dict, 'start_config_schema')
            for field in ('indices', 'eligible_ends'):
                require(type(row[field]) is list and bool(row[field]), 'start_config_schema')
                for value in row[field]: _integer(value, 1 if field == 'eligible_ends' else 0)
            for field in ('array', 'receipt'):
                _object(row[field], {'relative', 'source_path', 'bytes', 'sha256'})
                _text(row[field]['relative']); _text(row[field]['source_path']); _integer(row[field]['bytes'], 1); _hash(row[field]['sha256'])
        return document
    require(False, 'start_config_schema')


def _read(binding, limit, *parser):
    path = no_alias_path(binding['path'], existing=True)
    require(path.is_file() and path.stat().st_nlink == 1, 'sample_metadata_alias')
    require(path.stat().st_size <= limit, 'start_metadata_budget')
    return read_binding(binding, limit, *parser)


def _read_hashed(binding, limit):
    """Like `_read`, also returning the sha256 of the exact bytes read."""
    path = no_alias_path(binding['path'], existing=True)
    require(path.is_file() and path.stat().st_nlink == 1, 'sample_metadata_alias')
    require(path.stat().st_size <= limit, 'start_metadata_budget')
    return read_bound_document(binding, limit)


@dataclass(frozen=True)
class TransferredSamplePlan:
    config_json: str
    index_json: str
    profile: object
    head: HeadProfile
    selection_filter_sha256: str
    row_plans_json: str

    @property
    def config(self):
        return _plan_document_copy(self, 'config_json')

    @property
    def index(self):
        return _plan_document_copy(self, 'index_json')

    @property
    def row_plans(self):
        return _plan_document_copy(self, 'row_plans_json')


@dataclass(frozen=True)
class _AcceptedSamplingPopulation:
    """Metadata-only adapter to the accepted sampler; never a StartPlan."""

    config_json: str
    report_json: str

    @property
    def config(self):
        return _plan_document(self, 'config_json')

    @property
    def report(self):
        return _plan_document(self, 'report_json')


def observe_custody(plan):
    """Observe local boot/UID/MAC independently of supplied receipt declarations.

    The outer execution owner separately retains the exclusive admitted lease.
    The transfer receipt binds its actual release/reopen record.
    """
    require(platform.system() == SAMPLE_READER_PLATFORM, 'sample_custody_platform')
    config = _plan_document(plan, 'config_json')
    expected = config['transfer']['custody']
    root = no_alias_path(config['transfer']['root'], existing=True)
    boot_path = Path(BOOT_ID_PATH)
    require(boot_path.stat().st_size <= config['limits']['metadata_bytes'], 'sample_custody_budget')
    boot_id = boot_path.read_text().strip()
    addresses = {path.joinpath(NETWORK_ADDRESS_LEAF).read_text().strip().lower()
                 for path in Path(NETWORK_ADDRESS_ROOT).iterdir()}
    require(expected['mac'].lower() in addresses, 'sample_custody_mac')
    return {'boot_id': boot_id, 'uid': os.getuid(), 'mac': expected['mac'],
            'root': str(root), 'lease_operation_id': expected['lease_operation_id']}


# The refusal of a run on a pulled store for each answer of `pull_custody_fault`; a receipt that is not complete
# or is another operation's is refused as a transfer receipt is.
PULL_CUSTODY_REFUSALS = {'receipt': 'sample_pull_receipt', 'incomplete': 'sample_transfer_incomplete',
                         'lease': 'sample_transfer_incomplete', 'root': 'sample_pull_custody_root',
                         'data': 'sample_pull_data'}


def _pull_custody(config, rows):
    """The receipt of the pulled root gives custody of the run's dataset and pair files under the run's lease."""
    transfer = config['transfer']
    binding, root = transfer['pull_receipt'], Path(transfer['root'])
    # The receipt that the root holds now: a later pull into it rewrites that file and no copy of it.
    require(Path(binding['path']) == pull_receipt_path(root), 'sample_pull_receipt')
    content = _read(binding, config['limits']['metadata_bytes'], lambda content, _limit: content)
    fault = pull_custody_fault(content, operation_id=transfer['custody']['lease_operation_id'], root=root,
                               dataset_sha256=config['dataset']['sha256'], rows=rows)
    require(fault is None, PULL_CUSTODY_REFUSALS.get(fault))


def _transfer_metadata(plan):
    config = _plan_config_view(plan)
    transfer = config['transfer']
    limit = config['limits']['metadata_bytes']
    receipt = _read(transfer['receipt'], limit)
    lock = _read(transfer['lock'], limit)
    readback, readback_sha256 = _read_hashed(transfer['readback'], limit)
    require(receipt.get('outcome') == 'completed' and receipt.get('admissibility') is True
            and receipt.get('resource_quarantined') is False
            and receipt.get('channels_client_closed') is True
            and receipt.get('remote_group_custody') == 'ACTUAL_GUARD_AND_INNER_TERMINAL'
            # The run's lease is the operation that put the store where it is: the transfer, or a later pull.
            and ('pull_receipt' in transfer
                 or receipt.get('operation_id') == transfer['custody']['lease_operation_id']),
            'sample_transfer_incomplete')
    if 'pull_receipt' in transfer:
        _pull_custody(config, _plan_index_view(plan)['rows'])
    require(all(lock.get(key) is True for key in ('acquired', 'exclusive_proved', 'released',
                'reopened', 'guest_reopen_disposed')) and lock.get('cleanup_errors') == [],
            'sample_transfer_custody')
    stages = receipt.get('stages')
    require(type(stages) is list, 'sample_transfer_terminal')
    readback_stages = [stage for stage in stages if stage.get('id') == 'transfer-byte-readback']
    require(len(readback_stages) == 1, 'sample_transfer_terminal')
    stage = readback_stages[0]
    guard, inner = stage.get('guard', {}), stage.get('inner_terminal', {})
    require(stage.get('ssh_terminal') is True and guard.get('outcome') == 'completed'
            and guard.get('process_group_terminal') is True
            and type(guard.get('exit_status')) is int and guard['exit_status'] == 0
            and inner.get('terminal') is True and type(inner.get('returncode')) is int
            and inner['returncode'] == 0, 'sample_transfer_terminal')
    totals = receipt.get('transfer', {})
    require(type(totals.get('files')) is int and totals['files'] > 0
            and type(totals.get('bytes')) is int and totals['bytes'] > 0, 'sample_transfer_readback')
    for key in ('file_journal_sha256', 'chunk_journal_sha256'):
        _validate(totals.get(key), 'hash')
    # The copy states the layout of the store it holds; it must be the layout the index declares. A receipt
    # of a packed-window copy written before the layout was stated carries none.
    layout = declared_layout(_plan_index_view(plan).get('origin'), 'sample_transfer_layout')
    require(totals.get('layout') == layout_description(layout) or (layout is None and 'layout' not in totals),
            'sample_transfer_layout')
    # These are bounded transport metadata, never provider catalogs or features.
    mapping = _read(transfer['locators'], limit)
    inventory = _read(transfer['inventory'], limit)
    require(type(inventory.get('files')) is list
            and totals['files'] == len(inventory['files'])
            and totals['bytes'] == sum(row['bytes'] for row in inventory['files'])
            and all(readback.get(key) == totals[key] for key in
                    ('files', 'bytes', 'file_journal_sha256', 'chunk_journal_sha256'))
            and receipt.get('controlled_outputs', {}).get('transfer_byte_readback', {}).get('sha256')
                == readback_sha256, 'sample_transfer_readback')
    require(mapping.get('schema') == EXTERNAL_DOCUMENT_KINDS['transfer_locators']
            and type(mapping.get('objects')) is list, 'sample_locator_binding')
    mapped = {}
    for row in mapping['objects']:
        require(type(row) is dict and type(row.get('row_id')) is str
                and row['row_id'] not in mapped, 'sample_locator_duplicate')
        mapped[row['row_id']] = row
    require(type(readback.get('pair_files')) is int and readback['pair_files'] == len(mapped) * 2,
            'sample_transfer_readback')
    for row in _plan_index_view(plan)['rows']:
        expected = {'row_id': row['id'], 'cache_key': row['cache_key'],
                    **{role: {key: row[role][key] for key in ('relative', 'bytes', 'sha256')}
                       for role in ('array', 'receipt')}}
        require(mapped.get(row['id']) == expected, 'sample_locator_binding')


def _row_plans(index, profile, sampler=None):
    """Per-record geometry and selection masses of an issued index.

    `sampler` is the run's configured class balance. Without one (an issuer checking geometry)
    each class gets half the mass, as the sampler did before the balance was configurable.
    """
    rows = index['rows']
    require(len(rows) <= SAMPLE_MAXIMUM_INDEX_ROWS, 'sample_index_rows')
    require(index['projection'] == SAMPLE_PROJECTION
            and [row['id'] for row in rows] == index['resolved_ids'], 'sample_index_membership')
    classes = [sum(row['label'] == label for row in rows) for label in (0, 1)]
    require(all(classes), 'sample_index_classes')
    require(len({row['cache_key'] for row in rows}) == len(rows), 'sample_index_duplicate')
    locators = [row[role]['relative'] for row in rows for role in ('array', 'receipt')]
    require(len(locators) == len(set(locators)), 'sample_locator_duplicate')
    plans = []
    for row in rows:
        indices, ends = row['indices'], row['eligible_ends']
        require(row['group'].get('row_id') == row['id'], 'sample_index_label')
        require(len(indices) == len(ends) <= SAMPLE_MAXIMUM_WINDOWS_PER_RECORD
                and indices == sorted(indices)
                and ends == [(position + 1) * profile.hop for position in indices], 'sample_index_geometry')
        for role, suffix in (('array', '.npy'), ('receipt', '.json')):
            require(PureWindowsPath(row[role]['source_path']).name == row['cache_key'] + suffix
                    and Path(row[role]['relative']).name == row['cache_key'] + suffix,
                    'sample_locator_basename')
        plans.append({key: row[key] for key in ('id', 'label', 'indices', 'eligible_ends', 'group')})
    if sampler is None:
        masses = [1 / (len(classes) * classes[plan['label']]) for plan in plans]
    else:
        masses = record_probabilities(sampler, plans)
    for plan, mass in zip(plans, masses):
        plan['record_mass'] = mass
        plan['window_weight'] = mass / len(plan['eligible_ends'])
    return plans


def declared_origin(config, profile):
    """The admitted feature-origin declaration of an issued run configuration, or None.

    Only a configuration that binds a declaration (inside the dataset directory) can
    have it; the recorded receipt spellings and the recorded profile projection are
    reachable through no other door.
    """
    binding = config.get('feature_origin')
    if binding is None:
        return None
    document = _read(binding, config['limits']['metadata_bytes'])
    return admit_feature_origin(document, profile, config['origin'])


def _plan_declared_origin(plan):
    cache = plan.__dict__.setdefault('_declared_origin', {})
    if 'value' not in cache:
        cache['value'] = declared_origin(_plan_config_view(plan), plan.profile)
    return cache['value']


def accepted_intake_bindings(receipt_identity):
    """The preparation bindings a receipt of the store may carry: those of the origin's own extraction and, for a store
    extended by `extension`, those of the extractions of the parts below it (`earlier_qualification_intake_bindings`,
    oldest first). A store that was extracted in one run has no earlier ones."""
    return [receipt_identity['qualification_intake_bindings'],
            *receipt_identity.get('earlier_qualification_intake_bindings', [])]


def _selected_receipt(plan, row, receipt):
    """Check an issued receipt only after its catalog-pinned raw authentication.

    Original-recording PCM/record-authority and the feature key remain authenticated
    opaque commitments. No unavailable source row is reconstructed here.
    """
    declared = _plan_declared_origin(plan)
    config = _plan_config_view(plan)
    _validate(receipt, 'expected_receipt',
              receipt_schema=None if declared is None else declared.receipt_schema)
    metadata = receipt['metadata']
    if declared is not None:
        require_declared_kind(declared, metadata, row['id'])
    expected = config['origin']['receipt_identity']
    projection_kind = SAMPLE_PROJECTION
    identity = metadata.get('feature_identity')
    qualification = metadata.get('qualification_binding')
    require(type(identity) is dict and type(qualification) is dict, 'sample_receipt_identity')
    require(metadata.get('row_id') == row['id'] and metadata.get('cache_key') == row['cache_key']
            and metadata.get('prepared_pcm_sha256') == row['prepared_pcm_sha256']
            and metadata.get('profile_sha256') == expected['extraction_profile_sha256']
            and metadata.get('intake_bindings') == {'runtime_identity': expected['runtime_identity']}
            and metadata.get('backend_identity') == {
                'kind': config['origin']['backend']['kind'],
                'models': expected['qualification_backend_identity']['models'],
                'sources_sha256': digest(expected['implementation'])}
            and metadata.get('train_admitted') is False and metadata.get('evaluation_eligible') is False,
            'sample_receipt_identity')
    hops, tail = metadata.get('prepared_complete_hops'), metadata.get('prepared_tail_samples')
    require(type(hops) is int and hops > row['indices'][-1] and type(tail) is int
            and 0 <= tail < plan.profile.hop and metadata.get('eligible_ends') == row['eligible_ends'],
            'sample_receipt_geometry')
    geometry = {key: row[key] for key in ('id', 'row_sha256', 'indices', 'eligible_ends', 'label', 'group')}
    geometry.update(prepared_frames=hops * plan.profile.hop + tail, prepared_complete_hops=hops,
                    prepared_tail_samples=tail,
                    payload_bytes=hops * plan.profile.document['selected']['window_bytes'],
                    cache_payload_bytes=len(row['indices']) * plan.profile.document['selected']['window_bytes'])
    projection = {key: geometry[key] for key in ('prepared_frames', 'prepared_complete_hops',
                  'prepared_tail_samples', 'eligible_ends', 'indices', 'label')}
    require(identity.get('schema') == (EXTERNAL_DOCUMENT_KINDS['feature_object_identity'] if declared is None
                                       else declared.identity_schema)
            and digest(identity) == row['cache_key']
            and identity.get('source_row_sha256') == row['row_sha256']
            and identity.get('prepared_pcm_sha256') == row['prepared_pcm_sha256']
            and identity.get('profile_sha256') == expected['extraction_profile_sha256']
            and identity.get('implementation') == expected['implementation']
            and identity.get('runtime_identity') == expected['runtime_identity']
            and identity.get('storage_projection') == expected['implementation']['storage_projection']
            and identity.get('projection_sha256') == digest(projection), 'sample_receipt_identity')
    _validate(identity.get('record_authority_sha256'), 'hash')
    _validate(metadata.get('original_pcm_sha256'), 'hash')
    _validate(qualification.get('cache_key'), 'hash')
    require(qualification.get('row_id') == row['id']
            and qualification.get('original_pcm_sha256') == metadata['original_pcm_sha256']
            and qualification.get('prepared_pcm_sha256') == row['prepared_pcm_sha256']
            and qualification.get('profile_sha256') == expected['full_profile_sha256']
            and qualification.get('backend_identity') == expected['qualification_backend_identity']
            and qualification.get('intake_bindings') in accepted_intake_bindings(expected)
            and receipt['projection'] == projection_kind and receipt['stored_indices'] == row['indices']
            and receipt['array_sha256'] == row['array']['sha256'] and receipt['array_bytes'] == row['array']['bytes']
            and receipt['row_plan_sha256'] == digest(geometry), 'sample_receipt_binding')


def _storage_projection(plan):
    """The storage layout the run's origin declares for every array of the store."""
    projection = _plan_config_view(plan)['origin']['receipt_identity']['implementation']['storage_projection']
    require(projection in (STORAGE_PROJECTION, HOP_STORAGE_PROJECTION), 'sample_storage_projection')
    return projection


def array_geometry(plan, row):
    """The shape an array of `row` must have under the store's layout.

    Stored windows: one window per eligible window. Per-hop: one vector per stored step, and the
    classifier input must be the profile's window of such vectors.
    """
    shape = plan.head.input_shape
    if _storage_projection(plan) == STORAGE_PROJECTION:
        return (len(row['indices']), *shape[1:])
    require(tuple(shape[1:]) == (plan.profile.frames, plan.profile.dimensions), 'sample_feature_tensor')
    return stored_hop_shape(row['indices'], plan.profile.frames, plan.profile.dimensions)


def copy_window(plan, row, values, position, destination):
    """Copy the `position`-th eligible window of `row` out of its mapped array into `destination`.

    A stored window is copied as it is. A per-hop window is assembled from the consecutive hops of the
    same array, equal bit for bit to the stored window of the other layout.
    """
    if _storage_projection(plan) == STORAGE_PROJECTION:
        destination[...] = values[position]
    else:
        assemble_window(values, row['indices'], plan.profile.frames, position, destination)


def load_sample_plan(config_path):
    """Read only bounded issued metadata; no full roster/admission/cache API."""
    path = no_alias_path(config_path, existing=True)
    with path.open('rb') as stream:
        content = stream.read(SAMPLE_CONFIG_BYTES + 1)
    require(len(content) <= SAMPLE_CONFIG_BYTES, 'sample_config_budget')
    config = _validate(parse_metadata(content, SAMPLE_CONFIG_BYTES), 'config')
    verify_dataset(config)
    for key in config['limits']:
        ceiling = SAMPLE_LIMITS[key]
        require(config['limits'][key] <= ceiling, 'sample_limit_policy')
    sample = config['sample']
    sampling = config['sampling']
    sampler = sampling['sampler']
    require('draw' in sampler, 'sample_sampler_authority')
    require(sample['draw_limit'] <= SAMPLE_MAXIMUM_SAMPLE_DRAWS
            and sample['draw_limit'] <= sampler['draw']['draws_per_epoch']
            and sample['epoch'] < sampling['schedule']['epochs'], 'sample_draw_budget')
    require(sampler_status_trains(sampler['status']) and sampler['policy'] == 'balanced_classes'
            and not sampler['record_masses']
            and sampler['draw']['algorithm'] == 'class_record_window_v1'
            and sampler['draw']['record_choice'] == 'uniform_within_class'
            and sampler['draw']['window_choice'] == 'uniform_eligible'
            and sampler['draw']['replacement'] is True and sampler['draw']['bit_generator'] == 'PCG64'
            and sampler['draw']['sample_weight'] == 'inverse_epoch_draw_count', 'sample_sampler_authority')
    validate_class_masses(sampler)
    limit = config['limits']['metadata_bytes']
    _read(config['intake']['profiles'], limit)
    profile = load_profile(config['intake']['profiles']['path'], config['intake']['profile'])
    head = HeadProfile.from_document(_read(config['classifier']['profile'], limit))
    require(profile.fingerprint == config['intake']['profile_sha256']
            and head.classifier_profile_sha256 == config['classifier']['profile_sha256']
            and head.input_shape == (1, profile.frames, profile.dimensions), 'sample_profile_binding')
    require(profile.document['policy']['frozen_backend_kind'] == config['origin']['backend']['kind'],
            'sample_profile_binding')
    require(config['origin']['receipt_identity']['extraction_profile_sha256'] == digest({
                key: profile.document[key] for key in ('identity', 'selected', 'frontend', 'models')}),
            'sample_profile_binding')
    selection = _read(config['dataset_selection'], limit)
    index = _validate(_read(config['cohort'], limit), 'index')
    require(index['origin'] == config['origin'] and index['selection_sha256'] == selection_filter_sha256(selection)
            and index['sampling_sha256'] == digest(sampling)
            and index['profile_sha256'] == profile.fingerprint, 'sample_index_binding')
    row_plans = _row_plans(index, profile, sampler)
    draw_strata(sampler, row_plans)
    plan = TransferredSamplePlan(json.dumps(config, sort_keys=True),
                                 json.dumps(index, sort_keys=True), profile, head, selection_filter_sha256(selection),
                                 json.dumps(row_plans, sort_keys=True))
    source_root = no_alias_path(config['source']['root'], existing=True)
    transfer_root = no_alias_path(config['transfer']['root'], existing=True)
    require(not source_root.is_relative_to(transfer_root) and not transfer_root.is_relative_to(source_root),
            'sample_source_transfer_overlap')
    verify_run_inputs(plan)
    _transfer_metadata(plan)
    require(reader_observation() == config['reader'], 'sample_reader_runtime')
    require(observe_custody(plan) == config['transfer']['custody'], 'sample_custody_drift')
    return plan


class TransferredTrainingSample:
    """One bounded, detached sample. Entry/close touch selected pairs only."""

    def __init__(self, plan):
        require(type(plan) is TransferredSamplePlan, 'sample_plan_required')
        self.plan = plan
        self.config = plan.config
        self.active = False
        self.consumed = False
        self.entries = {}
        self.arrays = {}
        self.draws = ()
        self.head = None
        self.technical = None
        self.io = {'opened_pairs': [], 'selected_file_bytes': 0, 'hash_bytes': 0,
                   'receipt_read_bytes': 0, 'copied_window_bytes': 0, 'arrays_mapped': 0}

    def _hash_pair(self, path, binding):
        require(path.stat().st_size == binding['bytes'], 'sample_feature_size')
        require(self.io['hash_bytes'] + binding['bytes'] <= self.config['limits']['maximum_hash_bytes'],
                'sample_hash_budget')
        identity = _cache_file_identity(path)
        value = hashlib.sha256()
        remaining = binding['bytes']
        chunk_bytes = SAMPLE_HASH_CHUNK_BYTES
        with path.open('rb') as stream:
            while remaining:
                block = stream.read(min(remaining, chunk_bytes))
                require(block, 'sample_feature_size')
                remaining -= len(block)
                self.io['hash_bytes'] += len(block)
                value.update(block)
            require(not stream.read(1), 'sample_feature_size')
        require(value.hexdigest() == binding['sha256'] and identity == _cache_file_identity(path),
                'sample_feature_drift')
        return identity

    def __enter__(self):
        from .training_input import observe_sample_head, verify_training_head

        require(not self.active and not self.entries, 'sample_context')
        verify_run_inputs(self.plan)
        _transfer_metadata(self.plan)
        require(observe_custody(self.plan) == self.config['transfer']['custody'], 'sample_custody_drift')
        output = no_alias_path(self.config['sample']['output'], existing=True)
        require(output.is_dir(), 'sample_output_fresh')
        self.head, self.technical = observe_sample_head(self.plan, output)
        verify_training_head(self.plan, observation=self.head)
        population = _AcceptedSamplingPopulation(
            json.dumps({'purpose': 'personal_training', **self.config['sampling']}, sort_keys=True),
            json.dumps({'row_plans': _plan_document(self.plan, 'row_plans_json')}, sort_keys=True))
        self.draws = tuple(islice(personal_training_draws(population, self.config['sample']['epoch']),
                                  self.config['sample']['draw_limit']))
        selected = {draw.row_id for draw in self.draws}
        rows = [row for row in _plan_document(self.plan, 'index_json')['rows'] if row['id'] in selected]
        total = sum(row[role]['bytes'] for row in rows for role in ('array', 'receipt'))
        receipt_bytes = sum(row['receipt']['bytes'] for row in rows)
        require(total <= self.config['limits']['maximum_selected_file_bytes']
                and total * 2 + receipt_bytes <= self.config['limits']['maximum_hash_bytes'], 'sample_selected_budget')
        try:
            for row in rows:
                paths = {role: local_path(self.config['transfer']['root'], row[role]['relative'])
                         for role in ('array', 'receipt')}
                identities = {role: self._hash_pair(paths[role], row[role]) for role in paths}
                receipt = _read({'path': str(paths['receipt']), 'sha256': row['receipt']['sha256']},
                                min(row['receipt']['bytes'], self.config['limits']['metadata_bytes']))
                self.io['hash_bytes'] += row['receipt']['bytes']
                self.io['receipt_read_bytes'] += row['receipt']['bytes']
                _selected_receipt(self.plan, row, receipt)
                try:
                    values = np.load(paths['array'], mmap_mode='r', allow_pickle=False,
                                     max_header_size=self.config['limits']['maximum_header_bytes'])
                except (ValueError, EOFError) as error:
                    raise IntakeError('sample_feature_tensor') from error
                if not isinstance(values, np.memmap):
                    if hasattr(values, 'close'):
                        values.close()
                    raise IntakeError('sample_feature_tensor')
                self.arrays[row['id']] = values
                require(values.shape == array_geometry(self.plan, row)
                        and values.dtype == np.dtype(self.plan.head.document['dtype']), 'sample_feature_tensor')
                require(all(identities[role] == _cache_file_identity(paths[role]) for role in paths),
                        'sample_feature_drift')
                self.entries[row['id']] = {'row': row, 'paths': paths, 'identities': identities}
                self.io['opened_pairs'].append(row['id'])
                self.io['arrays_mapped'] += 1
            self.io['selected_file_bytes'] = total
            self.active = True
            return self
        except BaseException:
            self._close_maps()
            raise

    def _close_maps(self):
        for values in self.arrays.values():
            values._mmap.close()
        self.arrays.clear()

    def __exit__(self, kind, error, traceback):
        try:
            for entry in self.entries.values():
                for role, path in entry['paths'].items():
                    require(entry['identities'][role] == self._hash_pair(path, entry['row'][role]),
                            'sample_feature_drift')
            verify_run_inputs(self.plan)
            _transfer_metadata(self.plan)
            require(observe_custody(self.plan) == self.config['transfer']['custody'], 'sample_custody_drift')
        except Exception as cleanup:
            if error is None or isinstance(error, GeneratorExit):
                raise
            error.add_note('sample_close_failed:' + type(cleanup).__name__)
        finally:
            self._close_maps()
            self.active = False

    def batches(self):
        require(self.active, 'sample_context')
        require(not self.consumed, 'sample_draws_consumed')
        self.consumed = True
        size = self.config['sampling']['schedule']['batch_size']
        head = self.plan.head
        for offset in range(0, len(self.draws), size):
            draws = self.draws[offset:offset + size]
            feature_bytes = len(draws) * self.plan.profile.document['selected']['window_bytes']
            groups = [json.dumps(self.entries[draw.row_id]['row']['group'], sort_keys=True) for draw in draws]
            batch_bytes = (feature_bytes + len(draws) * (np.dtype(head.document['dtype']).itemsize
                          + np.dtype(head.document['label_dtype']).itemsize)
                          + sum(len(group.encode()) for group in groups))
            require(batch_bytes <= self.config['limits']['maximum_batch_bytes'], 'sample_batch_budget')
            features = np.empty((len(draws), *head.input_shape[1:]), dtype=head.document['dtype'])
            for destination, draw in enumerate(draws):
                entry = self.entries[draw.row_id]
                require(all(entry['identities'][role] == _cache_file_identity(path)
                            for role, path in entry['paths'].items()), 'sample_feature_drift')
                copy_window(self.plan, entry['row'], self.arrays[draw.row_id], draw.position, features[destination])
                require(entry['identities']['array'] == _cache_file_identity(entry['paths']['array']),
                        'sample_feature_drift')
            labels = np.asarray([draw.label for draw in draws], dtype=head.document['label_dtype'])
            weights = np.full(len(draws), 1 / self.config['sampling']['sampler']['draw']['draws_per_epoch'],
                              dtype=head.document['dtype'])
            key = digest([self.entries[draw.row_id]['row']['cache_key'] for draw in draws])
            batch = admit_train_batch(head, features, labels, split=head.document['training_split'],
                                      feature_cache_key=key, weights=weights, groups=groups)
            self.io['copied_window_bytes'] += features.nbytes
            yield SampledSourceBatch(batch, tuple(draws), hashlib.sha256(features.tobytes()).hexdigest(),
                                      digest([self.entries[draw.row_id]['row']['receipt']['sha256'] for draw in draws]))


def qualify_training_sample(config_path, *, observe=False):
    plan = load_sample_plan(config_path)
    config = plan.config
    require(observe == (config['head']['mode'] == 'observe'), 'sample_head_mode')
    output = no_alias_path(config['sample']['output'])
    require(not output.exists() and output.parent.is_dir(), 'sample_output_fresh')
    roots = [no_alias_path(config[group]['root'], existing=True) for group in ('source', 'transfer')]
    require(all(not output.is_relative_to(root) and not root.is_relative_to(output) for root in roots),
            'sample_output_overlap')
    require(shutil.disk_usage(output.parent).free >= config['limits']['free_reserve_bytes']
            + config['limits']['maximum_output_bytes'], 'sample_disk_reserve')
    output.mkdir(exist_ok=False)
    batches = []
    with TransferredTrainingSample(plan) as source:
        for batch in source.batches():
            batches.append({'feature_sha256': batch.feature_sha256, 'receipt_sha256': batch.receipt_sha256,
                            'batch_identity': batch.batch.identity,
                            'draws': [draw.__dict__ for draw in batch.draws],
                            'groups_sha256': digest(batch.batch.groups),
                            'labels_sha256': hashlib.sha256(batch.batch.labels.tobytes()).hexdigest(),
                            'weights_sha256': hashlib.sha256(batch.batch.weights.tobytes()).hexdigest()})
    verify_run_inputs(plan)
    result = {'schema': schema_value(TRAINING_SAMPLE_QUALIFICATION), 'sample_only': True,
              'train_authorized': False, 'full_store_authenticated_here': False,
              'unselected_post_transfer_integrity': 'unobserved',
              'receipt_integrity_scope': 'complete_transfer_at_observed_terminal',
              'sample_integrity_scope': 'selected_record_pairs_at_sample_time',
              'fit_executed': False, 'optimizer_constructed': False, 'feature_extraction_executed': False,
              'head_executed_here': observe, 'head': source.head, 'technical_export': source.technical,
              'reader': reader_observation(), 'dataset_sha256': config['dataset']['sha256'],
              'origin': config['origin'], 'transfer': config['transfer'], 'cohort': config['cohort'],
              'selection': config['dataset_selection'],
              'draw_count': len(source.draws), 'io': source.io, 'batches': batches}
    result['io']['physical_disk_bytes'] = 'unobserved'
    result['io']['accounting'] = 'hash_stream_bytes_receipt_reads_and_detached_window_bytes_not_disk_cache_misses'
    content = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    require(len(content) <= config['limits']['maximum_output_bytes'], 'sample_output_budget')
    with (output / SAMPLE_REPORT_FILE).open('xb') as stream:
        stream.write(content)
    return result
