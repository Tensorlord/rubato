"""Synthetic issued-index reader scenarios, written down from the sampler contract.

Everything the reader tests expect is built here from issued_reader_test_config:
the metadata scenario, the transferred-sample producer, per-row groups, the
class -> record -> window draw order and its probabilities. Nothing is taken
from the product reader, sampler or tensor code; the draw order is a restatement
of the sampler contract with NumPy's PCG64 alone.
"""

from copy import deepcopy
import hashlib

try:
    from . import issued_reader_test_config as config
    from .sampler_draw_oracle import reference_draws as draw_rows
    from .training_sample_test_config import sample_case
    from .sample_cohort_cases import sample_row
    from .dataset_selection_test_config import SELECTION_FORMAT_VERSION
except ImportError:
    import issued_reader_test_config as config
    from sampler_draw_oracle import reference_draws as draw_rows
    from training_sample_test_config import sample_case
    from sample_cohort_cases import sample_row
    from dataset_selection_test_config import SELECTION_FORMAT_VERSION

NEGATIVE, OPENAI, PIPER = config.ALL_IDS
SYNTHETIC_AUTHORITY = 'source_manifest_synthetic_session'
SELECTION_ALL_SOURCES = ['redmi', 'azure', 'openai', 'elevenlabs', 'piper']

# Names under which the stored baseline digests refer to the scenarios they used.
DIGEST_SCENARIOS = {
    ('training-scenario', 'training-producer'): 'training',
    ('lru-scenario', 'lru-producer'): 'lru',
}


def _filler(character):
    """Placeholder bit pattern for a digest field no reader recomputes."""
    return character * 64


def _selection(sources):
    return {'schema': 'dataset-selection', 'version': SELECTION_FORMAT_VERSION, 'sources': list(sources), 'exclude_sources': [],
            'exclude_voices': [], 'variants': ['clean', 'mixed'], 'backgrounds': ['gym', 'street6'],
            'include_negatives': True}


def _occasion(identifier):
    return {'id': identifier, 'authority': SYNTHETIC_AUTHORITY, 'recording_date': None}


def _registry_entry(identities, occasion, provider, voice, role):
    return {'identities': list(identities), 'ancestors': [], 'occasions': [_occasion(occasion)],
            'provider': provider, 'voice': voice, 'role': role, 'split': 'train', 'record_bindings': []}


def expand(spec):
    return [spec['first'] + spec['step'] * index for index in range(spec['count'])]


def _row(row_id, role, windows, fill_offset, *, cache_key, row_sha256, prepared, original,
         first_index, prepared_hops):
    return sample_row(row_id, role, windows, fill_offset, cache_key=cache_key, row_sha256=row_sha256,
                      prepared=prepared, original=original, first_index=first_index,
                      prepared_hops=prepared_hops, window_shape=config.WINDOW_SHAPE,
                      accepted='synthetic-' + role)


def _fixed_rows():
    return [
        _row(NEGATIVE, 'negative', config.NEGATIVE_WINDOWS, -2.5, cache_key=_filler('a'),
             row_sha256=_filler('c'), prepared=_filler('d'), original=_filler('e'),
             first_index=config.NEGATIVE_FIRST_INDEX, prepared_hops=config.NEGATIVE_PREPARED_HOPS),
        _row(OPENAI, 'positive', config.POSITIVE_WINDOWS, 1.25, cache_key=_filler('b'),
             row_sha256=_filler('f'), prepared=_filler('d'), original=_filler('e'),
             first_index=config.POSITIVE_FIRST_INDEX, prepared_hops=config.POSITIVE_PREPARED_HOPS),
        _row(PIPER, 'positive', config.POSITIVE_WINDOWS, 3.5, cache_key=_filler('b'),
             row_sha256='ab' * 32, prepared='cd' * 32, original='ef' * 32,
             first_index=config.POSITIVE_FIRST_INDEX, prepared_hops=config.POSITIVE_PREPARED_HOPS),
    ]


def _lru_rows():
    def digest(kind, row_id):
        return hashlib.sha256(f'{kind}:{row_id}'.encode()).hexdigest()

    rows = []
    for index in range(config.LRU_NEGATIVE_RECORDS):
        row_id = f'lru-negative-{index:03d}'
        windows = config.LRU_NEGATIVE_WINDOW_CYCLE[index % len(config.LRU_NEGATIVE_WINDOW_CYCLE)]
        rows.append(_row(row_id, 'negative', windows, -(index + 1) * config.LRU_FILL_OFFSET_STEP,
                         cache_key=digest('key', row_id), row_sha256=digest('row', row_id),
                         prepared=digest('prepared', row_id), original=digest('original', row_id),
                         first_index=0, prepared_hops=windows))
    for index in range(config.LRU_POSITIVE_RECORDS):
        row_id = f'lru-piper-{index:03d}'
        windows = config.LRU_POSITIVE_WINDOW_CYCLE[index % len(config.LRU_POSITIVE_WINDOW_CYCLE)]
        rows.append(_row(row_id, 'positive', windows,
                         (index + 1) * config.LRU_FILL_OFFSET_STEP + config.LRU_POSITIVE_FILL_OFFSET_BIAS,
                         cache_key=digest('key', row_id), row_sha256=digest('row', row_id),
                         prepared=digest('prepared', row_id), original=digest('original', row_id),
                         first_index=config.POSITIVE_FIRST_INDEX,
                         prepared_hops=config.POSITIVE_PREPARED_HOPS))
    return rows


def delivered_row_groups(row_ids):
    """Groups of the delivered rows, transcribed from the sanitized row provenance."""
    negative = {'row_id': NEGATIVE, 'base_id': NEGATIVE, 'occasion': _occasion('fixture-negative-occasion'),
                'view': 'negative', 'lineage': ['fixture-negative-occasion'], 'sources': {}}
    piper = {'row_id': PIPER, 'base_id': 'fixture-piper', 'occasion': _occasion('fixture-piper-occasion'),
             'view': 'clean', 'lineage': ['fixture-piper', 'fixture-piper-occasion'], 'sources': {}}
    mixed_openai = {
        'row_id': OPENAI, 'base_id': 'fixture-openai', 'occasion': _occasion('fixture-occasion'),
        'view': 'mixed', 'lineage': ['fixture-openai', 'fixture-occasion'],
        'sources': {
            'foreground_source': {'base_id': 'fixture-openai', 'occasion': _occasion('fixture-occasion'),
                                  'view': 'clean'},
            'background_source': {'base_id': 'fixture-gym-background',
                                  'occasion': {'id': 'fixture-background-occasion', 'recording_date': None,
                                               'authority': 'owner_confirmed_single_occasion_date_unknown'},
                                  'view': 'background'}}}
    groups = {}
    for row_id in row_ids:
        if row_id == NEGATIVE:
            groups[row_id] = deepcopy(negative)
        elif row_id == OPENAI:
            groups[row_id] = deepcopy(mixed_openai)
        elif row_id == PIPER:
            groups[row_id] = deepcopy(piper)
        elif row_id.startswith('lru-negative-'):
            groups[row_id] = {**deepcopy(negative), 'row_id': row_id, 'base_id': row_id}
        elif row_id.startswith('lru-piper-'):
            groups[row_id] = {**deepcopy(piper), 'row_id': row_id}
        else:
            raise KeyError(row_id)
    return groups


def producer(draws_per_epoch, rows=None):
    """The transferred-sample metadata the reader is bound to (training-sample bind input)."""
    rows = _fixed_rows() if rows is None else rows
    result = sample_case(rows=rows, head_mode="capsule", draws_per_epoch=draws_per_epoch)
    for key in ("expected", "faults", "driver_report", "refusal_mode"):
        result.pop(key)
    result.update(schema="training-sample-scenario",
                  scope="Synthetic transferred metadata and tensors; scripted head/custody only, never genuine runtime approval")
    return result


def _training_config(extra_schedule=None):
    return {'schema': 'issued-training-config', 'purpose': 'personal_training', 'fit_authorized': False,
            'draw_scores': {'threshold': 0.5},
            'qualification': {'epoch': config.EPOCH, 'draw_limit': config.DRAW_LIMIT},
            'paths': {'private_parent': '@temporary', 'output': '@temporary/train-output',
                      'cache': '@temporary/cache-placeholder', 'fit_reservation': '@temporary/fit-once.json'},
            'storage': {'mode': 'row_cache', 'projection': 'eligible_positive_all_negative',
                        'row_overhead_bytes': 16_384, 'free_reserve_bytes': 1_048_576},
            'schedule': {'epochs': config.SCHEDULE_EPOCHS, 'batch_size': config.SCHEDULE_BATCH_SIZE,
                         'order': 'class_record_window_draw', 'learning_rate': 0.001,
                         **(extra_schedule or {})}}


def _probabilities(rows, cohort_ids):
    """Balanced classes: half the mass per class, uniform records, record mass over its windows."""
    members = [row for row in rows if row['id'] in cohort_ids]
    result = {}
    for row in members:
        record = config.CLASS_MASS / sum(other['label'] == row['label'] for other in members)
        result[row['id']] = {'record': record, 'window': record / row['ends']['count']}
    return result


def _scenario(rows, producer_document, registry, cohort_ids, extra_schedule=None):
    all_ids = [row['id'] for row in rows]
    subset_ids = [row['id'] for row in rows if row['id'] in cohort_ids]
    draws = producer_document['sampling']['sampler']['draw']['draws_per_epoch']
    return {
        'producer': producer_document,
        'registry': {'schema': 'partition-registry-v1', 'entries': registry},
        'background_metadata': {'backgrounds': [{'background_id': 'fixture-gym-background',
                                                 'source_id': 'gym2'}]},
        'config': _training_config(extra_schedule),
        'all_selection': _selection(SELECTION_ALL_SOURCES),
        'subset_selection': _selection(['openai']),
        'expected': {'all_ids': all_ids, 'subset_ids': subset_ids, 'all_records': len(all_ids),
                     'draw_count': config.DRAW_LIMIT, 'body_open_at_entry': 0, 'body_open_at_close': 0,
                     'loss_weight': 1 / draws,
                     'all_probabilities': _probabilities(rows, all_ids),
                     'subset_probabilities': _probabilities(rows, subset_ids)},
        'producer_profile_patch': {'policy': {'max_metadata_bytes': 16_777_215}},
        'source_leaf': 'source',
        'binding_leaves': {'registry': 'registry.json', 'background_metadata': 'backgrounds.json',
                           'index_intake': 'index-profile.json'},
        'refusal_reason': 'start_fit_not_authorized'}


def training_scenario(draws_per_epoch=config.TRAINING_DRAWS_PER_EPOCH):
    """Three-record cohort: one negative, two positives; the subset keeps negative + openai."""
    rows = _fixed_rows()
    registry = [
        _registry_entry(['fixture-negative'], 'fixture-negative-occasion', 'owner_recorded', 'ambient', 'negative'),
        _registry_entry(['fixture-openai', OPENAI], 'fixture-occasion', 'openai', 'fixture-voice', 'positive'),
        _registry_entry(['fixture-piper', PIPER], 'fixture-piper-occasion', 'piper', 'fixture-piper-voice',
                        'positive'),
        _registry_entry(['fixture-gym-background'], 'fixture-background-occasion', 'owner_recorded', 'ambient',
                        'background')]
    return _scenario(rows, producer(draws_per_epoch, rows), registry, {NEGATIVE, OPENAI})


def lru_scenario():
    """Many short records, so a small mapping cache has to evict and reopen pairs."""
    rows = _lru_rows()
    negatives = [row['id'] for row in rows if row['label'] == 0]
    positives = [row['id'] for row in rows if row['label'] == 1]
    registry = [
        _registry_entry(negatives, 'fixture-negative-occasion', 'owner_recorded', 'ambient', 'negative'),
        _registry_entry(['fixture-piper', *positives], 'fixture-piper-occasion', 'piper', 'fixture-piper-voice',
                        'positive'),
        _registry_entry(['fixture-gym-background'], 'fixture-background-occasion', 'owner_recorded', 'ambient',
                        'background')]
    return _scenario(rows, producer(config.LRU_DRAWS_PER_EPOCH, rows), registry,
                     {row['id'] for row in rows},
                     {'loss': 'binary_crossentropy', 'loss_reduction': 'sum', 'optimizer': 'Adam'})


def digest_scenario(scenario_name, producer_name):
    """Scenario a stored baseline-digest case refers to by its historical file names."""
    kind = DIGEST_SCENARIOS[(scenario_name, producer_name)]
    return lru_scenario() if kind == 'lru' else training_scenario(config.PREFETCH_DRAWS_PER_EPOCH)


def prefetch_scenario():
    return training_scenario(config.PREFETCH_DRAWS_PER_EPOCH)


def batch_sizes(draws, batch_size=config.SCHEDULE_BATCH_SIZE):
    """Full batches, then the remainder."""
    return [batch_size] * (draws // batch_size) + ([draws % batch_size] if draws % batch_size else [])


def reference_draws(scenario, cohort, count):
    """Independent restatement of the accepted class -> record -> window draw.

    Classes are (negative, positive) in row order; every choice is a uniform
    integer from a PCG64 stream seeded by SeedSequence([seed, epoch]).
    """
    draw = scenario['producer']['sampling']['sampler']['draw']
    members = set(scenario['expected'][cohort + '_ids'])
    rows = [{**row, 'eligible_ends': expand(row['ends'])}
            for row in scenario['producer']['rows'] if row['id'] in members]
    return draw_rows(rows, draw['seed'], config.EPOCH, count)


def training_faults():
    """Named one-change variants of the bound metadata and the refusal each must raise."""
    zero = '0' * 64
    selected = [
        ('wrong-receipt-label-commitment', 'selected_receipt', ['row_plan_sha256'], zero, 'sample_receipt_binding'),
        ('wrong-window-membership', 'selected_receipt', ['metadata', 'eligible_ends'],
         [config.HOP_SAMPLES, 2 * config.HOP_SAMPLES], 'sample_receipt_geometry'),
        ('wrong-receipt-projection', 'selected_receipt', ['projection'], 'all_windows', 'start_config_schema'),
        ('wrong-original-runtime', 'feature_identity', ['runtime_identity', 'python_version'], 'foreign-runtime',
         'sample_receipt_identity'),
        ('wrong-backend-kind', 'selected_receipt', ['metadata', 'backend_identity', 'kind'], 'cpu',
         'sample_receipt_identity'),
        ('wrong-source-row', 'feature_identity', ['source_row_sha256'], zero, 'sample_receipt_identity'),
        ('wrong-model', 'feature_identity', ['runtime_identity', 'feature_backend', 'models', 'embedding', 'sha256'],
         zero, 'sample_receipt_identity'),
        ('wrong-extractor', 'feature_identity', ['implementation', 'extractor_sha256'], zero,
         'sample_receipt_identity'),
        ('wrong-storage-projection', 'feature_identity', ['storage_projection'], 'all_float32',
         'sample_receipt_identity')]
    faults = {'selected': [{'name': name, 'variant': {'target': target, 'path': path, 'value': value},
                            'reason': reason} for name, target, path, value, reason in selected]}
    for name, path, value in (('wrong-tensor-dtype', ['dtype'], 'float64'), ('nonfinite-tensor', ['constant'], 'NaN')):
        faults['selected'].append({'name': name, 'reason': 'sample_feature_tensor',
                                   'variant': {'target': 'tensor', 'row': NEGATIVE, 'path': path, 'value': value}})
    faults['mutation'] = [
        {'name': 'selected-receipt-mutation-before-reopen', 'action': 'mutate-reopen', 'row': NEGATIVE,
         'role': 'receipt', 'offset': -1, 'xor': 1, 'reason': 'sample_feature_drift'},
        {'name': 'selected-tensor-mutation-before-close', 'action': 'mutate-close', 'row': NEGATIVE,
         'role': 'array', 'offset': -1, 'xor': 1, 'reason': 'sample_feature_drift'}]
    piper_entry = 2
    metadata = [('excluded-dev-row', 'split', 'dev', 'issued_training_partition'),
                ('excluded-unknown-row', 'identities', ['unknown-foreign-row'], 'ancestry_unregistered'),
                ('excluded-revoked-lineage', 'identities',
                 ['fixture-piper', PIPER, 'openai-ash-02-1'], 'content_revoked'),
                ('excluded-revoked-descendant-token', 'identities',
                 ['fixture-piper', PIPER, 'openai-ash-02-1-gym-mix'], 'content_revoked')]
    faults['metadata'] = [{'name': name, 'reason': reason,
                           'variant': {'target': 'registry', 'path': ['entries', piper_entry, field],
                                       'value': value}} for name, field, value, reason in metadata]
    return faults


def prefetch_case():
    """Prefetch-equivalence scenario; sizes follow from the draw count and the schedule."""
    draws = config.PREFETCH_DRAWS_PER_EPOCH
    return {
        'timeout_seconds': config.SCENARIO_TIMEOUT_SECONDS,
        'policy': deepcopy(config.PREFETCH_POLICY),
        'epoch': config.EPOCH, 'repetitions': config.PREFETCH_REPETITIONS, 'draws_per_epoch': draws,
        'expected': {'zero': 0, 'batch_sizes': batch_sizes(draws), 'draw_count': draws,
                     'loss_weight': 1 / draws, 'unique_rows': config.ALL_RECORDS, 'warm_body_read_bytes': 0},
        'fault_names': ['warm-array-byte-change', 'warm-receipt-byte-change',
                        'warm-receipt-replacement-same-bytes', 'warm-array-hardlink', 'warm-custody-change'],
        'actions': ['equivalence', 'eviction', 'benchmark', 'queued-faults'],
        'file_mode': 'r+b'}


def verify_once_case():
    """Contract of the verify-once reader; per-batch file work after the first open is nil."""
    deliveries = len(batch_sizes(config.PREFETCH_DRAWS_PER_EPOCH))
    return {
        'scope': 'Synthetic public TRAIN reader only; no runtime, model, optimizer or personal store',
        'timeout_seconds': config.VERIFY_ONCE_TIMEOUT_SECONDS, 'selection': 'all_selection',
        'first_verification_epoch': config.EPOCH, 'measured_epoch': config.MEASURED_EPOCH,
        'validations_per_delivery': config.VALIDATIONS_PER_DELIVERY,
        'forbidden_imports': ['tensorflow', 'tf_keras', 'soundfile', 'ai_edge_litert'],
        'call_budget': {
            # A delivered batch whose records were all verified at an earlier first open, including both
            # delivery validations (prefetch hand-off and grouped dispatch), performs no file-system
            # metadata call, opens no file except through the array mapping of an evicted pair, observes
            # custody zero times, parses no receipt and scans no mapped array. Only re-mapping remains.
            'measured_delivered_batch': {'stat_calls': 0, 'realpath_calls': 0, 'directory_listings': 0,
                                         'opens_outside_mapping': 0, 'custody_observations': 0,
                                         'receipt_parses': 0, 'finite_scans': 0},
            'minimum_measured_epoch_mappings': 1,
            'first_delivered_batch_receipt_parses': config.ALL_RECORDS,
            'first_delivered_batch_minimum_stat_calls': 1},
        'pair_change': {'row': NEGATIVE, 'role': 'array', 'offset': -1, 'xor': 1},
        'custody_change': {'field': 'lease_operation_id', 'value': 'synthetic-foreign-lease'},
        'expected': {'zero': 0, 'measured_epoch_deliveries': deliveries,
                     'pair_refusal': 'sample_feature_drift', 'custody_refusal': 'sample_custody_drift'},
        # Directories on the pair paths are checked once per run: the transfer root and its ancestors at
        # entry, each directory below the root at the first open that passes through it, and each of them
        # once more at close. A first open inspects its two files only: one lstat before and one after
        # hashing, one after mapping. Close inspects each touched file once.
        'path_checks': {'directory_checks_per_phase': 1, 'file_checks_per_first_open': 3,
                        'file_checks_at_close': 1},
        # A link replacing a directory on the path, or a directory swapped for another one, is refused before
        # any result: below the root at the first open through it, the root itself (checked at entry) at close.
        'directory_changes': {
            'pair-directory-link-before-first-open': {'target': 'pair_directory', 'change': 'link',
                                                      'delivery_refusal': 'start_path_alias',
                                                      'close_refusal': None},
            'root-link-after-entry': {'target': 'root', 'change': 'link', 'delivery_refusal': None,
                                      'close_refusal': 'start_path_alias'},
            'root-swap-after-entry': {'target': 'root', 'change': 'swap', 'delivery_refusal': None,
                                      'close_refusal': 'sample_feature_drift'}}}


def expected_features(scenario, cohort, count):
    """Feature batch the contract prescribes for the draws: each row's tensor is its offset plus the position."""
    import numpy as np
    specs = {row['id']: row['tensor'] for row in scenario['producer']['rows']}
    return np.stack([np.full(specs[row_id]['shape'][1:], specs[row_id]['position_fill_offset'] + position,
                             dtype=specs[row_id]['dtype'])
                     for row_id, _, _, position in reference_draws(scenario, cohort, count)])
