"""Full TRAIN input with selected-record verification only.

The immutable index is the prior full-admission authority. Opening this reader
never authenticates all current cache bodies. Outer exclusive custody is required.
Each selected pair is verified once per source session, at its first open; later
reopens reuse that recorded result. Entry and close authenticate the dataset
digest, the bound metadata and custody, and close re-checks the identity of every
touched pair.
"""

from collections import OrderedDict, deque
from contextlib import closing
from dataclasses import dataclass
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import stat
from types import SimpleNamespace
from weakref import WeakValueDictionary

import numpy as np

try:
    import resource
except ImportError:  # no POSIX resource limits on this platform (Windows host)
    resource = None

from . import training_sample as transferred
from .class_balance import draw_probabilities, draw_strata, validate_class_masses
from .dataset_selection import select_dataset_rows, selection_filter_sha256, validate_dataset_selection
from .intake.admission import _ancestry, _check_revocations, _registry, channel_identity, identity_tokens
from .intake.profile import IntakeError, digest, load_profile, parse_metadata, require
from .intake.typed_metadata import BACKGROUND_KINDS, CHANNEL_ID_PATTERN, CLEAN_BACKGROUND, NEGATIVE_KINDS
from .document_kinds import (ISSUED_TRAINING_CONFIG, ISSUED_TRAINING_INPUT,
                             ISSUED_TRAINING_PLAN, schema_value)
from .path_safety import CheckedRoot, file_identity, stat_identity
from .phrase_end_band import (CONFIG_MEMBER as PHRASE_SPANS_MEMBER, MANIFEST_BINDING_REASON, SHARES_MEMBER,
                              WINDOW_CHOICE, apply_phrase_end_band, band_probabilities, validate_phrase_spans)
from .reader_environment import reader_observation
from .sampler_settings import sampler_status_trains
from .training_config import verify_dataset, verify_run_inputs
from .training_data import SampledSourceBatch, no_alias_path, personal_training_draws
from .prepared_runtime.head_profile import HeadProfile, admit_train_batch


# Every record a session opens stays mapped (no reopen after epoch 0). The pair
# count is the identity-ledger ceiling: one mapping per touched record. The mapped
# byte ceiling holds a store of about 4 GB of arrays and stays below the training
# VM's 8 GiB maximum; mapped file pages are clean and reclaimable. A store above
# either ceiling falls back to least-recently-used eviction and reopening. Receipt
# bytes are a per-record ceiling only: no receipt body is retained after a record's
# first open.
MAXIMUM_IDENTITY_RECORDS = 65_536
MAXIMUM_IDENTITY_BYTES = 67_108_864
MAXIMUM_OPEN_PAIRS = MAXIMUM_IDENTITY_RECORDS
MAXIMUM_MAPPED_BYTES = 4_831_838_208
MAXIMUM_RECEIPT_BYTES = 8_388_608
# CPython's mmap duplicates the descriptor, so on POSIX every kept mapping holds one
# file handle. Descriptors kept free for the runtime, logs and sockets.
FILE_HANDLE_RESERVE = 256
MAPPING_CACHE_LIMITS = {
    'maximum_open_pairs': MAXIMUM_OPEN_PAIRS,
    'maximum_mapped_bytes': MAXIMUM_MAPPED_BYTES,
    'maximum_receipt_bytes': MAXIMUM_RECEIPT_BYTES,
    'maximum_identity_records': MAXIMUM_IDENTITY_RECORDS,
    'maximum_identity_bytes': MAXIMUM_IDENTITY_BYTES,
}
MAPPING_CACHE_FIELDS = frozenset(MAPPING_CACHE_LIMITS)
# Background categories by source id, for background records that name none. A record that states
# its own `category` in the background metadata needs no entry here.
BACKGROUND_SOURCE_CATEGORIES = {
    'gym2': 'gym', 'gym3': 'gym', 'gym5': 'gym', 'street6': 'street6',
}
PROFILE_FEATURE_FIELDS = ('identity', 'selected', 'frontend', 'models')
ISSUED_CONFIG_BYTES = transferred.SAMPLE_CONFIG_BYTES
TRANSFER_HASH_CHUNK_BYTES = transferred.SAMPLE_HASH_CHUNK_BYTES


def _validate(document, kind):
    if kind == 'config':
        return _validate_issued_config(document)
    if kind == 'mapping_cache':
        require(type(document) is dict and set(document) == MAPPING_CACHE_FIELDS,
                'start_config_schema')
        for key, ceiling in MAPPING_CACHE_LIMITS.items():
            require(type(document[key]) is int and 1 <= document[key] <= ceiling,
                    'start_config_schema')
        return document
    return transferred._validate(document, kind)


def _validate_issued_config(document):
    required = {'schema', 'purpose', 'fit_authorized', 'source', 'intake', 'classifier',
                'runtime', 'origin', 'transfer', 'cohort', 'dataset_selection', 'dataset',
                'limits', 'reader', 'sampler', 'schedule', 'registry', 'background_metadata',
                'index_intake', 'paths', 'storage', 'training_identity', 'qualification', 'draw_scores'}
    optional = {'training_dispatch', 'training_prefetch', 'feature_origin', 'development_gate', 'resume',
                PHRASE_SPANS_MEMBER}
    require(type(document) is dict and required <= set(document)
            and not (set(document) - required - optional), 'start_config_schema')
    require(document['schema'] == schema_value(ISSUED_TRAINING_CONFIG)
            and document['purpose'] == 'personal_training'
            and type(document['fit_authorized']) is bool, 'start_config_schema')
    for key in ('source',):
        value = document[key]
        require(type(value) is dict and set(value) == {'root'}
                and type(value['root']) is str and bool(value['root'].strip()), 'start_config_schema')
    for key in ('intake', 'index_intake'):
        value = document[key]
        require(type(value) is dict and set(value) == {'profiles', 'profile', 'profile_sha256'}
                and type(value['profiles']) is dict and set(value['profiles']) == {'path'}
                and type(value['profiles']['path']) is str and type(value['profile']) is str,
                'start_config_schema')
        transferred._hash(value['profile_sha256'])
    for key in ('classifier',):
        value = document[key]
        require(type(value) is dict and set(value) == {'profile', 'profile_sha256'}
                and type(value['profile']) is dict and set(value['profile']) == {'path'}
                and type(value['profile']['path']) is str, 'start_config_schema')
        transferred._hash(value['profile_sha256'])
    transferred._binding(document['dataset_selection'])
    if 'feature_origin' in document:
        transferred._binding(document['feature_origin'])
    # The phrase spans document and the band's window choice come with the phrase-end band, and only with it.
    if PHRASE_SPANS_MEMBER in document:
        transferred._binding(document[PHRASE_SPANS_MEMBER], hashed=True)
    sampler = document['sampler']
    banded = isinstance(sampler, dict) and SHARES_MEMBER in sampler
    window_choice = sampler.get('draw', {}).get('window_choice') if isinstance(sampler, dict) else None
    require(banded == (PHRASE_SPANS_MEMBER in document) == (window_choice == WINDOW_CHOICE), 'start_config_schema')
    data = document['dataset']
    require(type(data) is dict and set(data) == {'root', 'sha256'} and type(data['root']) is str,
            'start_config_schema')
    transferred._hash(data['sha256'])
    for key in ('cohort', 'registry', 'background_metadata'):
        transferred._binding(document[key])
    transfer = document['transfer']
    # `pull_receipt` only of a store pulled from the artifact store (pulled_dataset).
    require(type(transfer) is dict and set(transfer) - {'pull_receipt'}
            == {'root', 'receipt', 'lock', 'locators', 'inventory', 'custody', 'readback'},
            'start_config_schema')
    transferred._text(transfer['root'])
    custody = transfer['custody']
    require(type(custody) is dict and set(custody) == {'boot_id', 'uid', 'mac', 'lease_operation_id', 'root'}
            and type(custody['uid']) is int, 'start_config_schema')
    for key in ('boot_id', 'mac', 'lease_operation_id', 'root'): transferred._text(custody[key])
    transferred._integer(custody['uid'])
    for key in ('receipt', 'lock', 'locators', 'inventory', 'readback'): transferred._binding(transfer[key])
    if 'pull_receipt' in transfer:
        transferred._binding(transfer['pull_receipt'])
    for section in ('runtime', 'origin', 'reader', 'sampler', 'schedule', 'paths', 'storage', 'training_identity', 'qualification', 'limits'):
        require(type(document[section]) is dict, 'start_config_schema')
    limits = document['limits']
    require(set(limits) == {'metadata_bytes', 'maximum_selected_file_bytes', 'maximum_hash_bytes',
                            'maximum_batch_bytes', 'maximum_output_bytes', 'maximum_header_bytes',
                            'free_reserve_bytes'}, 'start_config_schema')
    for value in limits.values(): transferred._integer(value, 1)
    from .training_observation import validate_policy as validate_draw_scores
    validate_draw_scores(document['draw_scores'])
    if 'development_gate' in document:
        from .development_gate import validate_policy
        validate_policy(document['development_gate'], run_epochs=document['schedule'].get('epochs'))
        # The share of draws at the threshold and the gate's wakes are read against the same phone rule.
        require(document['draw_scores']['threshold'] == document['development_gate']['threshold'],
                'draw_scores_gate_threshold')
    if 'resume' in document:
        from .training_resume import validate_member
        validate_member(document['resume'], epochs=document['schedule'].get('epochs'),
                        private_parent=document['paths'].get('private_parent'), output=document['paths'].get('output'))
    return document


@dataclass(frozen=True)
class IssuedTrainingMetadata:
    """Issued-index metadata, independent of a live TRAIN store."""
    config_json: str
    profile: object
    head: HeadProfile
    selection_filter_sha256: str

    @property
    def config(self):
        return transferred._plan_document_copy(self, 'config_json')


@dataclass(frozen=True)
class IssuedTrainingPlan:
    config_json: str
    index_json: str
    selected_json: str
    report_json: str
    profile: object
    head: HeadProfile
    selection_filter_sha256: str

    @property
    def config(self):
        return transferred._plan_document_copy(self, 'config_json')

    @property
    def index(self):
        return transferred._plan_document_copy(self, 'index_json')

    @property
    def rows(self):
        return transferred._plan_document_copy(self, 'selected_json')

    @property
    def admitted_rows(self):
        return self.index['rows']

    @property
    def report(self):
        return transferred._plan_document_copy(self, 'report_json')

    @property
    def training_identity(self):
        return self.config['training_identity']

def _head_plan(plan):
    """The plan fields the shared head observation reads."""
    return SimpleNamespace(config=transferred._plan_document(plan, 'config_json'),
                           head=plan.head, profile=plan.profile,
                           selection_filter_sha256=plan.selection_filter_sha256)


def _issued_row_plans(index, profile, config):
    """Row plans of the selected rows; under a phrase-end band each band row also states its band.

    The phrase spans document is read from its hashed binding and must be of the dataset's producer manifest.
    """
    sampler = config['sampler']
    plans = transferred._row_plans(index, profile, sampler)
    if PHRASE_SPANS_MEMBER in config:
        spans = validate_phrase_spans(transferred._read(config[PHRASE_SPANS_MEMBER],
                                                        config['limits']['metadata_bytes']))
        require(spans['producer_manifest_sha256'] == config['training_identity']['producer_manifest_sha256'],
                MANIFEST_BINDING_REASON)
        apply_phrase_end_band(plans, sampler, spans['spans'], profile, 'sample_sampler_authority')
    return plans


def verify_issued_metadata(plan):
    """Authenticate immutable metadata and live custody, never cache bodies."""
    require(type(plan) is IssuedTrainingPlan, 'issued_training_plan_required')
    config = transferred._plan_document(plan, 'config_json')
    verify_run_inputs(plan)
    verify_issued_training_metadata(plan)
    limit = config['limits']['metadata_bytes']
    index, index_sha256 = transferred._read_hashed(config['cohort'], limit)
    require(json.dumps(index, sort_keys=True) == plan.index_json
            and index_sha256 == config['training_identity']['full_index_sha256'],
            'issued_training_plan_binding')
    for field in ('registry', 'background_metadata'):
        transferred._read(config[field], limit)
    report = transferred._plan_document(plan, 'report_json')
    rows = transferred._plan_document(plan, 'selected_json')
    selected_ids = [row['id'] for row in rows]
    membership = set(selected_ids)
    require(rows == [row for row in index['rows'] if row['id'] in membership]
            and digest(selected_ids) == config['training_identity']['cohort_sha256']
            and report['dataset_selection']['selected_ids'] == selected_ids
            and report['row_plans'] == _issued_row_plans(
                {**index, 'rows': rows, 'resolved_ids': selected_ids}, plan.profile, config)
            and plan.profile.fingerprint == config['intake']['profile_sha256']
            and plan.head.classifier_profile_sha256 == config['classifier']['profile_sha256'],
            'issued_training_plan_binding')
    transferred._read(config['index_intake']['profiles'], limit)
    transferred._transfer_metadata(plan)
    require(reader_observation() == config['reader'], 'sample_reader_runtime')
    require(transferred.observe_custody(plan) == config['transfer']['custody'], 'sample_custody_drift')


def _selection_rows(index, entries, backgrounds, profile):
    registry, occasions, custody = _registry(entries, profile.document['policy'])
    background_records = {row['background_id']: row for row in backgrounds['backgrounds']}
    require(len(background_records) == len(backgrounds['backgrounds']), 'issued_training_background_duplicate')
    categories = BACKGROUND_SOURCE_CATEGORIES
    result = []
    for row in index['rows']:
        group = row['group']
        require(group.get('row_id') == row['id'] and type(group.get('sources')) is dict,
                'issued_training_group')
        # A row issued before channels existed has none; a channel is a closed identifier and ends the row's id.
        channel = group.get('channel')
        require(channel is None or (type(channel) is str and re.fullmatch(CHANNEL_ID_PATTERN, channel) is not None
                                    and row['id'].endswith('__' + channel)), 'issued_training_group')
        lineage = [*group['lineage'], *(source['base_id'] for source in group['sources'].values())]
        identities = {row['id'], group['base_id'], *lineage}
        # A channel the registry holds out is reached from every row issued through it, whatever its entry lists.
        held_out = ([channel_identity(channel)] if channel is not None
                    and identity_tokens(channel_identity(channel)) in registry else [])
        ancestry = list(_ancestry(identities.union(held_out), registry, occasions))
        require(all(entry['split'] == 'train' for _, entry in ancestry), 'issued_training_partition')
        # The ancestry walk does not follow a session. A session the registry gives another split holds the row out
        # whether it is the row's occasion, a source's occasion or a label of its lineage.
        sessions = [group['occasion']['id'], *(source['occasion']['id'] for source in group['sources'].values())]
        require(all(custody.get(identity_tokens(value), 'train') == 'train' for value in [*sessions, *lineage]),
                'issued_training_partition')
        _check_revocations(identities | {identity for identity, _ in ancestry}, profile)
        role = 'positive' if row['label'] else 'negative'
        negative_kind = group.get('negative_kind')
        require(negative_kind is None or (role == 'negative' and negative_kind in NEGATIVE_KINDS),
                'issued_training_group')
        direct = registry.get(identity_tokens(row['id']), [])
        require(any(entry['role'] == role for entry in direct), 'issued_training_label')
        positives = {(entry['provider'], entry['voice']) for _, entry in ancestry if entry['role'] == 'positive'}
        foreground = {(entry['provider'], entry['voice'])
                      for entry in registry.get(identity_tokens(group['base_id']), []) if entry['role'] == role}
        require(len(foreground) == 1, 'issued_training_source')
        provider, voice = next(iter(foreground))
        variant = group['view']
        background = None
        if role == 'positive':
            require(positives and variant in ('clean', 'mixed'), 'issued_training_source')
            if variant == 'mixed' and 'background_source' not in group['sources']:
                # A mixed row that holds no background recording is the clean context's: it has no background record.
                background = CLEAN_BACKGROUND
            elif variant == 'mixed':
                background_id = group['sources']['background_source'].get('base_id')
                record = background_records.get(background_id, {})
                background = record.get('category', categories.get(record.get('source_id')))
                require(background in BACKGROUND_KINDS and background != CLEAN_BACKGROUND, 'issued_training_background')
        else:
            require(not positives and variant == 'negative', 'issued_training_label')
        result.append({'id': row['id'], 'base_id': group['base_id'], 'lineage': lineage,
                       'occasion': group['occasion'], 'role': role, 'provider': provider, 'voice': voice,
                       'variant': variant, 'background': background, 'negative_kind': negative_kind,
                       'channel': channel})
    return result


def selected_cohort_ids(index, entries, backgrounds, profile, selection):
    """Ids of the index rows an admitted dataset selection chooses, in selection order: the cohort a run binds."""
    metadata = _selection_rows(index, entries, backgrounds, profile)
    return select_dataset_rows(metadata, entries, selection)


def load_issued_training_metadata(config, *, progress_observer=None):
    """Validate the one supported issued contract without index or store IO."""
    require(config.get('schema') == schema_value(ISSUED_TRAINING_CONFIG),
            'issued_training_contract_unsupported')
    config = _validate(config, 'config')
    verify_dataset(config, progress_observer=progress_observer)
    _validate(MAPPING_CACHE_LIMITS, 'mapping_cache')
    limit = config['limits']['metadata_bytes']
    for key, value in config['limits'].items():
        require(value <= transferred.SAMPLE_LIMITS[key], 'sample_limit_policy')
    require(config['storage']['view'] == config['cohort'], 'issued_training_view_binding')
    require(config['storage']['row_overhead_bytes'] <= config['limits']['maximum_header_bytes'],
            'issued_training_header_budget')
    profiles = {}
    for name in ('intake', 'index_intake'):
        transferred._read(config[name]['profiles'], limit)
        profiles[name] = load_profile(config[name]['profiles']['path'], config[name]['profile'])
        require(profiles[name].fingerprint == config[name]['profile_sha256'], 'issued_training_profile_binding')
    profile, index_profile = profiles['intake'], profiles['index_intake']
    feature_fields = PROFILE_FEATURE_FIELDS
    require(all(profile.document[field] == index_profile.document[field] for field in feature_fields),
            'issued_training_profile_equivalence')
    head = HeadProfile.from_document(transferred._read(config['classifier']['profile'], limit))
    require(head.classifier_profile_sha256 == config['classifier']['profile_sha256']
            and head.input_shape == (1, profile.frames, profile.dimensions), 'sample_profile_binding')
    if transferred.declared_origin(config, profile) is None:
        # Without a declaration the store must be of the profile's frozen backend kind and of
        # the profile's own extraction projection; a declarable kind needs its declaration.
        require(config['origin'].get('backend', {}).get('kind')
                not in profile.document['policy']['numerical_budgets'], 'feature_origin_missing')
        require(profile.document['policy']['frozen_backend_kind'] == config['origin']['backend']['kind']
                and config['origin']['receipt_identity']['extraction_profile_sha256']
                    == digest({field: profile.document[field] for field in feature_fields}),
                'sample_profile_binding')
    selection = validate_dataset_selection(transferred._read(config['dataset_selection'], limit))
    plan = IssuedTrainingMetadata(json.dumps(config, sort_keys=True), profile, head, selection_filter_sha256(selection))
    verify_issued_training_metadata(plan)
    return plan


def verify_issued_training_metadata(plan):
    """Recheck the stated identity records against each other, without TRAIN resource IO."""
    require(isinstance(plan, (IssuedTrainingMetadata, IssuedTrainingPlan)),
            'issued_training_metadata_required')
    config = transferred._plan_document(plan, 'config_json')
    require(config['training_identity']['producer_manifest_sha256'] == config['origin']['manifest_sha256'],
            'issued_training_issued_identity')


def admit_issued_training_metadata(issued):
    """Resolve full immutable admission once; no transfer, receipt or model IO."""
    require(type(issued) is IssuedTrainingMetadata, 'issued_training_metadata_required')
    verify_issued_training_metadata(issued)
    config, profile, head = transferred._plan_document(issued, 'config_json'), issued.profile, issued.head
    limit = config['limits']['metadata_bytes']
    policy = transferred
    index_profile = load_profile(config['index_intake']['profiles']['path'], config['index_intake']['profile'])
    feature_fields = PROFILE_FEATURE_FIELDS
    index, index_sha256 = transferred._read_hashed(config['cohort'], limit)
    index = transferred._validate(index, 'index')
    registry, registry_sha256 = transferred._read_hashed(config['registry'], limit)
    require(index['origin'] == config['origin'] and index['profile_sha256'] == index_profile.fingerprint
            and registry_sha256 == index['admission']['registry_sha256']
            == index['origin']['registry_sha256'], 'issued_training_index_binding')
    # The full immutable index owns admission. Sampling and a smaller selection
    # cannot change feature identity or add unknown rows.
    transferred._row_plans(index, profile)
    backgrounds = transferred._read(config['background_metadata'], limit)
    selection = validate_dataset_selection(transferred._read(config['dataset_selection'], limit))
    selected_ids = selected_cohort_ids(index, registry['entries'], backgrounds, profile, selection)
    membership = set(selected_ids)
    selected = [row for row in index['rows'] if row['id'] in membership]
    require(selected, 'dataset_selection_empty')
    sampler = config['sampler']
    row_plans = _issued_row_plans({**index, 'rows': selected, 'resolved_ids': selected_ids}, profile, config)
    identity = {'producer_manifest_sha256': index['admission']['manifest_sha256'],
                'full_index_sha256': index_sha256, 'cohort_sha256': digest(selected_ids)}
    require(config['training_identity'] == identity, 'issued_training_cohort_binding')
    require(sampler_status_trains(sampler['status']) and sampler['policy'] == 'balanced_classes'
            and not sampler['record_masses']
            and 'draw' in sampler and config['schedule']['order'] == 'class_record_window_draw',
            'sample_sampler_authority')
    validate_class_masses(sampler)
    draw_strata(sampler, row_plans)
    qualification = config['qualification']
    require(qualification['draw_limit'] <= transferred.SAMPLE_MAXIMUM_SAMPLE_DRAWS
            and qualification['draw_limit'] <= sampler['draw']['draws_per_epoch']
            and qualification['epoch'] < config['schedule']['epochs'], 'sample_draw_budget')
    size = config['schedule']['batch_size']
    report = {'schema': schema_value(ISSUED_TRAINING_PLAN), 'purpose': config['purpose'],
              'admitted_records': len(index['rows']), 'selected_records': len(selected),
              'row_plans': row_plans, 'batches_per_epoch': (sampler['draw']['draws_per_epoch'] + size - 1) // size,
              'sampler': sampler, 'schedule': config['schedule'], **draw_probabilities(sampler),
              **band_probabilities(sampler),
              'dataset_selection': {'profile': selection, 'selected_ids': selected_ids,
                                    'filter_sha256': selection_filter_sha256(selection)}, 'training_identity': identity,
              'profile_equivalence': {'index': index_profile.fingerprint, 'reader': profile.fingerprint,
                                      'feature_fields': feature_fields,
                                      'feature_sha256': digest({field: profile.document[field] for field in feature_fields})},
              'origin': config['origin'], 'fit_authorized': config['fit_authorized'],
              'feature_files_opened': 0, 'full_store_authenticated_here': False}
    plan = IssuedTrainingPlan(json.dumps(config, sort_keys=True),
        json.dumps(index, sort_keys=True), json.dumps(selected, sort_keys=True), json.dumps(report, sort_keys=True),
        profile, head, selection_filter_sha256(selection))
    verify_issued_training_metadata(plan)
    return plan


def load_issued_training_plan(config_path, *, progress_observer=None):
    """Add current transfer, reader and head checks to immutable admission."""
    path = no_alias_path(config_path, existing=True)
    budget = ISSUED_CONFIG_BYTES
    require(path.stat().st_size <= budget, 'sample_config_budget')
    issued = load_issued_training_metadata(parse_metadata(path.read_bytes(), budget),
                                           progress_observer=progress_observer)
    plan = admit_issued_training_metadata(issued)
    config = transferred._plan_document(plan, 'config_json')
    roots = [no_alias_path(config[field]['root'], existing=True) for field in ('source', 'transfer')]
    require(not roots[0].is_relative_to(roots[1]) and not roots[1].is_relative_to(roots[0]),
            'sample_source_transfer_overlap')
    verify_issued_metadata(plan)
    return plan


def validate_issued_runtime_paths(plan):
    config = transferred._plan_document(plan, 'config_json')
    parent = no_alias_path(config['paths']['private_parent'], existing=True)
    outputs = [no_alias_path(config['paths'][key]) for key in ('output', 'cache', 'fit_reservation')]
    require(len(set(outputs)) == len(outputs) and all(path.parent == parent for path in outputs),
            'start_output_siblings')
    roots = [no_alias_path(config[name]['root'], existing=True) for name in ('source', 'transfer')]
    require(all(not output.is_relative_to(root) and not root.is_relative_to(output)
                for root in roots for output in outputs), 'start_output_source_overlap')
    require(not outputs[0].exists() and not outputs[2].exists(), 'start_output_not_fresh')
    verify_issued_metadata(plan)
    return {}


def issued_view_metadata(plan, binding):
    require(binding == transferred._plan_document(plan, 'config_json')['cohort'],
            'issued_training_view_binding')
    verify_issued_metadata(plan)
    return {row['id']: row for row in plan.rows}


class _SessionClassifierHead:
    """TRAIN admission view of a head profile for one source session.

    `HeadProfile.identity` parses the serialized head profile and hashes it again
    on every call. The session computes that identity once and varies only the
    per-batch feature cache key. All other admission checks stay unchanged.
    """

    def __init__(self, head, feature_cache_key):
        self._head = head
        self._identity = head.identity(feature_cache_key)

    @property
    def document(self):
        return self._head.document

    @property
    def input_shape(self):
        return self._head.input_shape

    def identity(self, feature_cache_key):
        return {**self._identity, 'feature_cache_key': feature_cache_key}


class IssuedTrainingSource:
    """Detached TRAIN batches under observed exclusive transfer custody.

    Each selected pair is verified once per session, at its first open: pair
    hashes, file identities, the issued receipt and a finite scan. Directories
    on the pair paths are checked for links once per session (the transfer root
    and its ancestors at entry, each directory below it at its first use) and
    once more at close; a first open inspects only the two files. The touched
    ledger records that result (paths, file identities, row digest). An opened pair
    stays mapped for the whole session, so no pair is reopened after the first
    epoch; the receipt body is not retained. Only a store above the mapped-byte,
    pair-count or file-handle ceiling evicts the least recently used mapping, and
    that reopen reuses the ledger: it maps the recorded array path and checks only
    shape and dtype. Per-batch and per-delivery file, metadata and
    custody re-checks are not repeated; close re-checks every touched pair,
    source metadata and custody before any result is published. Detached copies
    never expose mapping-backed views.
    """

    def __init__(self, plan, tensorflow_version):
        require(type(plan) is IssuedTrainingPlan, 'issued_training_plan_required')
        self.plan = plan
        self.config = transferred._plan_document(plan, 'config_json')
        require(tensorflow_version == self.config['runtime']['tensorflow_version'], 'start_runtime_drift')
        self.rows = {row['id']: row for row in
                     transferred._plan_document_copy(plan, 'selected_json')}
        self.cache_limits = _validate(MAPPING_CACHE_LIMITS, 'mapping_cache')
        self.entries = OrderedDict()
        self.touched = {}
        self.deliveries = WeakValueDictionary()
        self.identity_bytes = 0
        self.mapped_bytes = 0
        self.open_pair_limit = self.cache_limits['maximum_open_pairs']
        self.metadata_entry = None
        self.transfer_root = None
        self.session_head = None
        self.active = False
        self.reader_runtime = None
        self.provider_origin_runtime = self.config['origin']['receipt_identity']['runtime_identity']
        self.io = {'opened_pairs': deque(maxlen=self.cache_limits['maximum_open_pairs']), 'hash_bytes': 0,
                   'receipt_read_bytes': 0, 'copied_window_bytes': 0, 'arrays_mapped': 0, 'cache_hits': 0,
                   'reopens': 0, 'evictions': 0, 'peak_open_pairs': 0, 'peak_mapped_bytes': 0,
                   'peak_receipt_bytes': 0, 'peak_identity_records': 0, 'peak_identity_bytes': 0}

    def __enter__(self):
        require(not self.active and not self.entries and not self.touched, 'start_sampler_context')
        self.open_pair_limit = self._file_handle_capacity()
        self.metadata_entry = self._metadata_identity()
        verify_issued_metadata(self.plan)
        require(self._metadata_unchanged(), 'start_source_drift')
        # The transfer root and its ancestors are checked here, each directory
        # below it at its first use; close re-checks every one of them once.
        self.transfer_root = CheckedRoot(self.config['transfer']['root'])
        self.reader_runtime = reader_observation()
        self.session_head = _SessionClassifierHead(self.plan.head, next(iter(self.rows.values()))['cache_key'])
        self.active = True
        return self

    def _file_handle_capacity(self):
        """Pairs that may stay mapped under the process file-handle limit.

        The soft limit is raised when the hard limit allows it, so the whole
        session stays mapped; otherwise capacity is what the limit leaves after the
        reserve and the surplus pairs are evicted and reopened.
        """
        limit = self.cache_limits['maximum_open_pairs']
        if resource is None:
            return limit
        needed = min(len(self.rows), limit) + FILE_HANDLE_RESERVE
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft == resource.RLIM_INFINITY or soft >= needed:
            return limit
        if hard == resource.RLIM_INFINITY or hard >= needed:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))
                return limit
            except (OSError, ValueError):
                pass
        else:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
                soft = hard
            except (OSError, ValueError):
                pass
        return max(1, min(limit, soft - FILE_HANDLE_RESERVE))

    def _metadata_identity(self):
        # Snapshot only the bound metadata files, never selected cache bodies.
        # Full authentication remains with verify_issued_metadata at entry/exit.
        paths = set()

        # Issued extraction identities contain relative source
        # locators. They are immutable provenance, not current reader bindings.
        current = list(self.config.values())
        for field in ('intake', 'index_intake', 'classifier', 'runtime', 'transfer'):
            current.extend(self.config[field].values())
        for binding in current:
            if isinstance(binding, dict) and set(binding) == {'path'}:
                paths.add(no_alias_path(binding['path'], existing=True))
        located = {str(path): path for path in paths}
        parents = {parent for path in paths for parent in path.parents}
        return {'paths': located,
                'identities': {key: path.lstat() for key, path in located.items()},
                'directories': {parent: parent.lstat() for parent in parents}}

    def _metadata_unchanged(self):
        # Runs at entry and close only. Inspect each ancestor once per sweep;
        # rewalking the same package directory chain per file is syscall-bound.
        for path, before in self.metadata_entry['directories'].items():
            current = path.lstat()
            if (not stat.S_ISDIR(current.st_mode)
                    or getattr(current, 'st_file_attributes', 0) & 0x400
                    or (current.st_dev, current.st_ino) != (before.st_dev, before.st_ino)):
                return False
        for key, path in self.metadata_entry['paths'].items():
            before, current = self.metadata_entry['identities'][key], path.lstat()
            if (not stat.S_ISREG(current.st_mode) or current.st_nlink != 1
                    or getattr(current, 'st_file_attributes', 0) & 0x400
                    or any(getattr(current, field) != getattr(before, field) for field in
                           ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns'))):
                return False
        return True

    def _verify_custody(self):
        require(self._metadata_unchanged(), 'start_source_drift')
        require(transferred.observe_custody(self.plan) == self.config['transfer']['custody'],
                'sample_custody_drift')

    def revalidate_delivery(self, delivery):
        """Bind a prepared batch to this active session before hand-off.

        The caller serializes this with all source operations. Every pair in
        the batch was verified at its first open in this session and is in the
        touched ledger; file, metadata and custody checks are not repeated per
        delivery (close repeats them once). Weak issuance records reject foreign
        batches without retaining batch history.
        """
        require(self.active, 'start_sampler_context')
        require(self.deliveries.get(id(delivery)) is delivery, 'issued_training_delivery_binding')
        require(all(draw.row_id in self.touched for draw in delivery.draws), 'sample_receipt_binding')
        return delivery

    def _release_pair(self, row_id, *, check):
        entry = self.entries[row_id]
        try:
            if check:
                require(self._unchanged(entry), 'sample_feature_drift')
        finally:
            # NumPy 1.26 has no public memmap.close. This source exclusively
            # owns each backing mmap and copies every delivery into detached RAM.
            try:
                entry['values']._mmap.close()
            finally:
                if entry['values']._mmap.closed:
                    del self.entries[row_id]
                    self.mapped_bytes -= entry['array_bytes']

    def _release_all(self, *, check):
        failure = None
        for row_id in tuple(self.entries):
            try:
                self._release_pair(row_id, check=check)
            except BaseException as error:
                if failure is None:
                    failure = error
                else:
                    failure.add_note('issued_training_release_failed:' + type(error).__name__)
        if failure is not None:
            raise failure

    def _make_room(self, row):
        require(row['array']['bytes'] <= self.cache_limits['maximum_mapped_bytes']
                and row['receipt']['bytes'] <= self.cache_limits['maximum_receipt_bytes'],
                'issued_training_mapping_budget')
        while self.entries and (
                len(self.entries) >= self.open_pair_limit
                or self.mapped_bytes + row['array']['bytes'] > self.cache_limits['maximum_mapped_bytes']):
            # The evicted pair stays in the touched ledger; close re-checks it.
            self._release_pair(next(iter(self.entries)), check=False)
            self.io['evictions'] += 1

    def _hash_pair_file(self, path, located, binding, *, keep=False):
        """Hash one located pair file; return its identity and, with `keep`, the bytes hashed.

        Its directories were checked by the transfer root, so only the file itself
        is inspected: the lstat taken when it was located, and one after reading.
        """
        identity = stat_identity(located)
        require(identity is not None and identity[2] == binding['bytes'], 'sample_feature_size')
        hashed = hashlib.sha256()
        content = bytearray() if keep else None
        remaining = binding['bytes']
        chunk_bytes = TRANSFER_HASH_CHUNK_BYTES
        with path.open('rb') as stream:
            while remaining:
                chunk = stream.read(min(remaining, chunk_bytes))
                require(chunk, 'sample_feature_size')
                remaining -= len(chunk)
                hashed.update(chunk)
                if keep:
                    content.extend(chunk)
                self.io['hash_bytes'] += len(chunk)
            require(not stream.read(1), 'sample_feature_size')
        require(hashed.hexdigest() == binding['sha256'] and identity == file_identity(path),
                'sample_feature_drift')
        return identity, None if content is None else bytes(content)

    @staticmethod
    def _unchanged(entry):
        return all(file_identity(path) == entry['identities'][role] for role, path in entry['paths'].items())

    def _open_pair(self, row):
        pair_bytes = sum(row[role]['bytes'] for role in ('array', 'receipt'))
        require(pair_bytes <= self.config['limits']['maximum_selected_file_bytes']
                and pair_bytes + row['receipt']['bytes'] <= self.config['limits']['maximum_hash_bytes'],
                'sample_selected_budget')
        prior = self.entries.get(row['id'])
        if prior is not None:
            # A live mapping verified earlier in this session; no per-use re-check.
            self.entries.move_to_end(row['id'])
            self.io['cache_hits'] += 1
            return prior['values'], prior
        touched = self.touched.get(row['id'])
        if touched is not None:
            return self._reopen_pair(row, touched)
        return self._first_open_pair(row)

    def _map_array(self, path):
        # A text path, not a Path: NumPy's memmap resolves a Path again, which walks
        # every directory of it once more. Directories are checked by the transfer root.
        try:
            values = np.load(str(path), mmap_mode='r', allow_pickle=False,
                             max_header_size=self.config['limits']['maximum_header_bytes'])
        except (ValueError, EOFError) as error:
            raise IntakeError('sample_feature_tensor') from error
        if not isinstance(values, np.memmap):
            if hasattr(values, 'close'):
                values.close()
            raise IntakeError('sample_feature_tensor')
        return values

    def _tensor_geometry(self, row, values):
        return (values.shape == transferred.array_geometry(self.plan, row)
                and values.dtype == np.dtype(self.plan.head.document['dtype']))

    def _first_open_pair(self, row):
        """Verify a selected pair once: locators, hashes, receipt, finite tensor, identity."""
        located = {role: self.transfer_root.locate(row[role]['relative']) for role in ('array', 'receipt')}
        paths = {role: path for role, (path, _) in located.items()}
        require(len(self.touched) < self.cache_limits['maximum_identity_records'],
                'issued_training_identity_budget')
        self._make_room(row)
        hashed = {role: self._hash_pair_file(path, info, row[role], keep=role == 'receipt')
                  for role, (path, info) in located.items()}
        identities = {role: identity for role, (identity, _) in hashed.items()}
        # Only unique, successfully authenticated pairs enter the ledger. Its
        # raw identity representation has an explicit byte reservation; it holds
        # neither mappings nor receipt bodies and never grows with reopen count.
        row_sha256 = digest(row)
        identity_bytes = len(json.dumps({'row_sha256': row_sha256,
            'files': {role: {'path': str(paths[role]), 'identity': identities[role]} for role in paths}},
            sort_keys=True, separators=(',', ':')).encode())
        require(self.identity_bytes + identity_bytes <= self.cache_limits['maximum_identity_bytes'],
                'issued_training_identity_budget')
        # The receipt is parsed from the very bytes its pinned hash was checked on.
        receipt_limit = min(row['receipt']['bytes'], self.config['limits']['metadata_bytes'])
        receipt_bytes = hashed['receipt'][1]
        require(len(receipt_bytes) <= receipt_limit, 'start_metadata_budget')
        receipt = parse_metadata(receipt_bytes, receipt_limit)
        self.io['receipt_read_bytes'] += row['receipt']['bytes']
        self.io['peak_receipt_bytes'] = max(self.io['peak_receipt_bytes'], row['receipt']['bytes'])
        transferred._selected_receipt(self.plan, row, receipt)
        values = self._map_array(paths['array'])
        try:
            require(self._tensor_geometry(row, values) and np.isfinite(values).all(), 'sample_feature_tensor')
            require(all(identities[role] == file_identity(path) for role, path in paths.items()),
                    'sample_feature_drift')
            entry = {'paths': paths, 'identities': identities, 'row_sha256': row_sha256,
                     'array_bytes': row['array']['bytes'], 'values': values}
            self.touched[row['id']] = {'paths': paths, 'identities': identities, 'row_sha256': row_sha256}
            self.identity_bytes += identity_bytes
            self.io['peak_identity_records'] = max(self.io['peak_identity_records'], len(self.touched))
            self.io['peak_identity_bytes'] = max(self.io['peak_identity_bytes'], self.identity_bytes)
            self._admit_entry(row, entry)
            return values, entry
        except BaseException:
            values._mmap.close()
            raise

    def _reopen_pair(self, row, touched):
        """Map an evicted pair again from its recorded first-open verification.

        No locator resolution, hash, receipt read, finite scan or identity check
        is repeated here; close re-checks the recorded identities. Shape and dtype
        are still required because the mapping is indexed by draw position.
        """
        self._make_room(row)
        self.io['reopens'] += 1
        values = self._map_array(touched['paths']['array'])
        try:
            require(self._tensor_geometry(row, values), 'sample_feature_tensor')
            entry = {'paths': touched['paths'], 'identities': touched['identities'],
                     'row_sha256': touched['row_sha256'], 'array_bytes': row['array']['bytes'],
                     'values': values}
            self._admit_entry(row, entry)
            return values, entry
        except BaseException:
            values._mmap.close()
            raise

    def _admit_entry(self, row, entry):
        self.entries[row['id']] = entry
        self.mapped_bytes += row['array']['bytes']
        self.io['opened_pairs'].append(row['id'])
        self.io['arrays_mapped'] += 1
        self.io['peak_open_pairs'] = max(self.io['peak_open_pairs'], len(self.entries))
        self.io['peak_mapped_bytes'] = max(self.io['peak_mapped_bytes'], self.mapped_bytes)

    def __exit__(self, kind, error, traceback):
        if not self.active and not self.entries and not self.touched:
            return
        failure = None
        try:
            # The touched ledger is the once-per-session verification record;
            # every directory on the pair paths and every pair delivered in this
            # session are re-checked here, once each. Mapped pairs are a subset
            # of the ledger; the release below does not check them again.
            if self.transfer_root is not None:
                require(self.transfer_root.unchanged(), 'sample_feature_drift')
            for row_id, entry in self.touched.items():
                require(entry['row_sha256'] == digest(self.rows[row_id]), 'sample_receipt_binding')
                require(self._unchanged(entry), 'sample_feature_drift')
            self._verify_custody()
            verify_issued_metadata(self.plan)
        except BaseException as cleanup:
            failure = cleanup
        finally:
            try:
                self._release_all(check=False)
            except BaseException as cleanup:
                if failure is None:
                    failure = cleanup
                else:
                    failure.add_note('issued_training_release_failed:' + type(cleanup).__name__)
            self.active = False
            self.transfer_root = None
            self.deliveries.clear()
            self.touched.clear()
            self.identity_bytes = 0
        if failure is not None:
            if error is None or isinstance(error, GeneratorExit):
                raise failure
            error.add_note('issued_training_close_failed:' + type(failure).__name__)

    def close(self):
        """Release this context once; repeated close is harmless."""
        self.__exit__(None, None, None)

    def batches(self, epoch, *, draw_limit=None):
        require(self.active, 'start_sampler_context')
        try:
            pending = []
            draws = personal_training_draws(self.plan, epoch)
            if draw_limit is not None:
                require(draw_limit == self.config['qualification']['draw_limit'], 'sample_draw_budget')
                draws = islice(draws, draw_limit)
            for draw in draws:
                pending.append(draw)
                if len(pending) == self.config['schedule']['batch_size']:
                    yield self._batch(pending)
                    pending = []
            if pending:
                yield self._batch(pending)
        except BaseException as error:
            try:
                self._release_all(check=True)
            except BaseException as cleanup:
                if isinstance(error, GeneratorExit):
                    raise
                error.add_note('issued_training_close_failed:' + type(cleanup).__name__)
            raise

    def _batch(self, draws):
        require(self.active, 'start_sampler_context')
        head = self.plan.head
        groups = [json.dumps(self.rows[draw.row_id]['group'], sort_keys=True) for draw in draws]
        feature_bytes = len(draws) * self.plan.profile.document['selected']['window_bytes']
        batch_bytes = (feature_bytes + len(draws) * (np.dtype(head.document['dtype']).itemsize
                       + np.dtype(head.document['label_dtype']).itemsize)
                       + sum(len(group.encode()) for group in groups))
        require(batch_bytes <= self.config['limits']['maximum_batch_bytes'], 'sample_batch_budget')
        values = np.empty((len(draws), *head.input_shape[1:]), dtype=head.document['dtype'])
        members = {}
        for position, draw in enumerate(draws):
            require(draw.row_id in self.rows and draw.label == self.rows[draw.row_id]['label']
                    and self.rows[draw.row_id]['eligible_ends'][draw.position] == draw.emitted_end,
                    'issued_training_draw_binding')
            members.setdefault(draw.row_id, []).append((position, draw.position))
        for row_id, positions in members.items():
            mapped, entry = self._open_pair(self.rows[row_id])
            # Basic slices copy directly into the owned batch. Advanced indexing
            # first allocated a second gathered feature buffer for every record.
            for destination, source in positions:
                transferred.copy_window(self.plan, self.rows[row_id], mapped, source, values[destination])
            # The cache must be the sole owner before the next admission, so an
            # evicted mapping closes without a loop-local view keeping it alive.
            del mapped, entry
        labels = np.asarray([draw.label for draw in draws], dtype=head.document['label_dtype'])
        weights = np.full(len(draws), 1 / self.config['sampler']['draw']['draws_per_epoch'],
                          dtype=head.document['dtype'])
        key = digest([self.rows[draw.row_id]['cache_key'] for draw in draws])
        batch = admit_train_batch(self.session_head, values, labels, split=head.document['training_split'],
                                  feature_cache_key=key, weights=weights, groups=groups)
        self.io['copied_window_bytes'] += values.nbytes
        delivery = SampledSourceBatch(batch, tuple(draws), hashlib.sha256(memoryview(values)).hexdigest(),
            digest([self.rows[draw.row_id]['receipt']['sha256'] for draw in draws]))
        self.deliveries[id(delivery)] = delivery
        return delivery


def qualify_issued_training_input(config_path):
    """Consume a bounded first batch through the actual public TRAIN source.

    This path needs no TensorFlow, so it does not observe the head; the training
    run observes the head on its own batches before the first update."""
    from .training_data import PersonalTrainingSource

    plan = load_issued_training_plan(config_path)
    config = plan.config
    require(config['fit_authorized'] is False, 'issued_training_qualification_authority')
    count = 0
    deliveries = []
    with PersonalTrainingSource(plan, config['runtime']['tensorflow_version']) as source:
        with closing(source.batches(config['qualification']['epoch'],
                                    draw_limit=config['qualification']['draw_limit'])) as batches:
            for delivery in batches:
                count += len(delivery.draws)
                require(count <= config['qualification']['draw_limit'], 'sample_draw_budget')
                deliveries.append({'feature_sha256': delivery.feature_sha256,
                                   'receipt_sha256': delivery.receipt_sha256,
                                   'draws': [draw.__dict__ for draw in delivery.draws]})
                if count == config['qualification']['draw_limit']:
                    break
    require(count == config['qualification']['draw_limit'], 'sample_draw_budget')
    result = {'schema': schema_value(ISSUED_TRAINING_INPUT), 'training_identity': plan.training_identity,
            'dataset_sha256': config['dataset']['sha256'],
            'origin': config['origin'], 'draw_count': count, 'batches': deliveries, 'io': {**source.io, 'opened_pairs': list(source.io['opened_pairs'])},
            'fit_executed': False, 'optimizer_constructed': False, 'head_executed_here': False,
            'feature_extraction_executed': False, 'full_store_authenticated_here': False,
            'unselected_post_transfer_integrity': 'unobserved'}
    require(len(json.dumps(result, sort_keys=True, allow_nan=False).encode())
            <= config['limits']['maximum_output_bytes'], 'sample_output_budget')
    return result


def main():
    import argparse
    from . import issued_training

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    print(json.dumps(issued_training.qualify_issued_training_input(args.config),
                     sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
