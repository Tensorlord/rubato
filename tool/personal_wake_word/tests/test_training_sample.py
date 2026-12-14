"""Public bounded sample delivery against independently authored JSON oracles.

The synthetic accepted index is infrastructure, never a production approval.
The fixture's arithmetic tensor grammar is independent of the product reader.
"""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    from .issued_reader_cases import delivered_row_groups
except ImportError:
    from issued_reader_cases import delivered_row_groups


if __package__:
    from . import head_observation_test_config as observed_head
    from . import training_sample_test_config as sample_config
    CASE = sample_config.sample_case()
# Run by path, this file is the sample driver and reads its case from DRIVER_SPEC_FILE.

PACKAGE = Path(__file__).resolve().parents[1]
FIXTURES = PACKAGE / 'tests/fixtures'
RUNTIME_NAMESPACE_MANIFEST = 'synthetic-namespace'
# Any kind works as long as the intake profile policy names the same one.
CONFIGURED_BACKEND_KIND = 'synthetic_configured_backend'


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, sort_keys=True), encoding='utf-8')


def binding(path):
    return {'path': str(path), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def expand(spec):
    return [spec['first'] + position * spec['step'] for position in range(spec['count'])]


def patch_value(document, path, value):
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = deepcopy(value)


def plain(path):
    """A run-config binding: the dataset digest protects the file."""
    return {'path': str(path)}


def copy_program(source):
    """A private copy of the program, so a test can run it without touching the repository."""
    target_root = source / PACKAGE.relative_to(PACKAGE.parents[1])
    for path in PACKAGE.rglob('*'):
        relative = path.relative_to(PACKAGE)
        if path.is_file() and 'tests' not in relative.parts and '__pycache__' not in relative.parts:
            target = target_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


# The storage projection of a per-hop store, written down by hand.
PER_HOP_PROJECTION = 'per_hop_float32'


def hop_vector(spec, step):
    """The embedding of one step of a per-hop row: distinct per row, per step and per value."""
    dimensions = spec['tensor']['shape'][2]
    return (spec['tensor']['position_fill_offset'] + step * 10 + np.arange(dimensions)).astype(np.float32)


def frontend_window(spec, index):
    """The window ending at step `index`: the vectors of steps `index - frames + 1 .. index`, zero rows before step 0."""
    frames, dimensions = spec['tensor']['shape'][1:]
    return np.stack([hop_vector(spec, step) if step >= 0 else np.zeros(dimensions, np.float32)
                     for step in range(index - frames + 1, index + 1)])


def per_hop_array(spec):
    """What a per-hop store keeps of a row: the vector of each step from `min(indices) - (frames - 1)`, not before 0,
    to `max(indices)`."""
    frames = spec['tensor']['shape'][1]
    indices = expand(spec['indices'])
    return np.stack([hop_vector(spec, step) for step in range(max(0, min(indices) - (frames - 1)), max(indices) + 1)])


def bind_sample(root, variant=None, backend_kind=None, per_hop=False, edit_hops=None):
    """The sample scenario in `root`. With `per_hop` the store is a per-hop store: the origin names the per-hop
    storage projection and states its layout, the transfer receipt states it too, and each row's array holds the
    vectors of its stored steps (`per_hop_array`) instead of its windows; `edit_hops` changes that array before it is
    written (a fault: another extent), the receipt and the index pin the array as written."""
    from .training_support import bind_scenario, seal_dataset
    from ..intake.profile import load_profile
    from ..feature_identity import extraction_implementation

    base_path, base, _ = bind_scenario(root)
    dataset = Path(base['dataset']['root'])
    source = root / CASE['source_leaf']
    copy_program(source)
    package = source / PACKAGE.relative_to(PACKAGE.parents[1])
    groups = delivered_row_groups([row['id'] for row in CASE['rows']])

    def locate(value):
        if isinstance(value, str):
            for token, replacement in {'@temporary': str(root), '@python': sys.version,
                                       '@numpy': np.__version__, '@platform': platform.system()}.items():
                value = value.replace(token, replacement)
            return value
        if isinstance(value, dict):
            return {key: locate(child) for key, child in value.items()}
        if isinstance(value, list):
            return [locate(child) for child in value]
        return value

    case = locate(CASE)
    if backend_kind is not None:
        case['origin']['backend']['kind'] = backend_kind
        case['receipt_identity']['qualification_backend_identity']['kind'] = backend_kind
    profile_path = package / Path(base['intake']['profiles']['path']).relative_to(PACKAGE)
    profile_document = json.loads(profile_path.read_bytes())
    profile_document['policy']['frozen_backend_kind'] = case['origin']['backend']['kind']
    if case['origin']['backend']['kind'] not in profile_document['policy']['backend_kinds']:
        profile_document['policy']['backend_kinds'].append(case['origin']['backend']['kind'])
    write_json(profile_path, profile_document)
    base['intake']['profiles'] = plain(profile_path)
    index_profile = load_profile(profile_path, base['intake']['profile'])
    base['intake']['profile_sha256'] = index_profile.fingerprint
    base['classifier']['profile'] = plain(package / Path(base['classifier']['profile']['path']).relative_to(PACKAGE))
    receipt_identity = case['receipt_identity']
    receipt_identity['full_profile_sha256'] = index_profile.fingerprint
    receipt_identity['extraction_profile_sha256'] = canonical({key: index_profile.document[key]
                                                             for key in ('identity', 'selected', 'frontend', 'models')})
    receipt_identity['qualification_backend_identity']['models'] = index_profile.document['models']
    # Bind infrastructure/source fingerprints, not tensor/group/draw goldens.
    # This lets the metadata builder and later selected reader share the same
    # actual synthetic producer source commitment without a hardcoded hash.
    receipt_identity['implementation'] = ({'storage_projection': PER_HOP_PROJECTION} if per_hop
                                          else extraction_implementation())
    backend = {'kind': case['origin']['backend']['kind'],
               'precision': case['origin']['backend']['precision'],
               'implementation': {}, 'qualification': {},
               'runtime': {'numpy_version': receipt_identity['runtime_identity']['numpy_version'],
                           'litert_version': receipt_identity['runtime_identity']['litert_version'],
                           'namespace_manifest': RUNTIME_NAMESPACE_MANIFEST}}
    backend['models'] = index_profile.document['models']
    receipt_identity['runtime_identity']['feature_backend'] = {
        'kind': backend['kind'], 'config_sha256': canonical(backend),
        'namespace_manifest': backend['runtime']['namespace_manifest'], 'precision': backend['precision'],
        'models': backend['models'], 'implementation': backend['implementation'],
        'qualification': backend['qualification']}
    receipt_identity['qualification_backend_identity'].pop('sources_sha256', None)
    receipt_identity['qualification_backend_identity']['feature_backend_sha256'] = canonical(backend)
    receipt_identity['qualification_intake_bindings']['runtime_identity'] = receipt_identity['runtime_identity']
    case['origin']['receipt_identity'] = receipt_identity
    if per_hop:
        layout = {'projection': PER_HOP_PROJECTION, 'dtype': sample_config.DTYPE, 'hop_dimensions': case['rows'][0]['tensor']['shape'][2],
                  'window_hops': case['rows'][0]['tensor']['shape'][1]}
        case['origin']['store_layout'] = layout
        case['receipt']['transfer']['layout'] = deepcopy(layout)
    if variant is not None:
        if variant['target'] in ('receipt', 'lock', 'reader'):
            patch_value(case[variant['target']], variant['path'], variant['value'])
        elif variant['target'] == 'tensor':
            row = next(row for row in case['rows'] if row['id'] == variant['row'])
            patch_value(row['tensor'], variant['path'], variant['value'])
    transferred = root / case['feature_root']
    cache = transferred / case['cache_leaf']
    cache.mkdir(parents=True)
    entries = []
    objects = []
    for spec in case['rows']:
        if per_hop:
            values = per_hop_array(spec) if edit_hops is None else edit_hops(per_hop_array(spec))
        else:
            values = np.stack([np.full(spec['tensor']['shape'][1:],
                                       spec['tensor']['constant'] if 'constant' in spec['tensor']
                                       else spec['tensor']['position_fill_offset'] + position,
                                       dtype=spec['tensor']['dtype'])
                               for position in range(spec['tensor']['shape'][0])])
        geometry = {key: deepcopy(spec[key]) for key in ('id', 'row_sha256', 'label',
                    'prepared_complete_hops', 'prepared_tail_samples')}
        geometry.update(indices=expand(spec['indices']), eligible_ends=expand(spec['ends']),
                        group=groups[spec['id']],
                        prepared_frames=spec['prepared_complete_hops'] * index_profile.hop + spec['prepared_tail_samples'],
                        payload_bytes=spec['prepared_complete_hops'] * index_profile.document['selected']['window_bytes'],
                        cache_payload_bytes=len(expand(spec['indices'])) * index_profile.document['selected']['window_bytes'])
        projection = {key: geometry[key] for key in ('prepared_frames', 'prepared_complete_hops',
                      'prepared_tail_samples', 'eligible_ends', 'indices', 'label')}
        identity = {'schema': 'feature-object-identity', 'source_row_sha256': spec['row_sha256'],
                    'record_authority_sha256': spec['row_sha256'], 'prepared_pcm_sha256': spec['prepared_pcm_sha256'],
                    'profile_sha256': receipt_identity['extraction_profile_sha256'],
                    'implementation': deepcopy(receipt_identity['implementation']),
                    'runtime_identity': deepcopy(receipt_identity['runtime_identity']),
                    'projection_sha256': canonical(projection),
                    'storage_projection': receipt_identity['implementation']['storage_projection']}
        if variant is not None and variant['target'] == 'feature_identity':
            patch_value(identity, variant['path'], variant['value'])
        key = canonical(identity)
        array_path = cache / (key + '.npy')
        if 'raw_text' in spec['tensor']:
            array_path.write_text(spec['tensor']['raw_text'], encoding='utf-8')
        else:
            with array_path.open('xb') as stream:
                np.save(stream, values, allow_pickle=False)
        metadata = {key: spec[key] for key in ('prepared_pcm_sha256',
                    'original_pcm_sha256', 'qualification_binding')}
        metadata['qualification_binding'] = {**{name: spec[name] for name in ('original_pcm_sha256', 'prepared_pcm_sha256')},
            'cache_key': spec['cache_key'], 'row_id': spec['id'], 'profile_sha256': receipt_identity['full_profile_sha256'],
            'backend_identity': receipt_identity['qualification_backend_identity'],
            'intake_bindings': receipt_identity['qualification_intake_bindings']}
        metadata.update(cache_key=key, feature_identity=identity,
                        profile_sha256=receipt_identity['extraction_profile_sha256'],
                        intake_bindings={'runtime_identity': receipt_identity['runtime_identity']})
        metadata['row_id'] = spec['id']
        metadata.update(case['metadata_flags'])
        metadata.update(backend_identity={'kind': case['origin']['backend']['kind'],
                                         'models': receipt_identity['qualification_backend_identity']['models'],
                                         'sources_sha256': canonical(receipt_identity['implementation'])},
                        prepared_complete_hops=geometry['prepared_complete_hops'],
                        prepared_tail_samples=geometry['prepared_tail_samples'], eligible_ends=geometry['eligible_ends'])
        receipt = {'schema': 'feature-row-cache', 'metadata': metadata,
                   'projection': case['index']['projection'], 'stored_indices': geometry['indices'],
                   'array_sha256': binding(array_path)['sha256'], 'array_bytes': array_path.stat().st_size,
                   'row_plan_sha256': canonical(geometry)}
        if variant is not None and variant['target'] == 'selected_receipt':
            patch_value(receipt, variant['path'], variant['value'])
        receipt_path = array_path.with_suffix('.json')
        write_json(receipt_path, receipt)
        pairs = {role: {'relative': path.relative_to(transferred).as_posix(),
                        'bytes': path.stat().st_size, 'sha256': binding(path)['sha256'],
                        'source_path': case['original_cache_root'] + '/' + path.name}
                 for role, path in (('array', array_path), ('receipt', receipt_path))}
        entries.append({**{key: geometry[key] for key in ('id', 'row_sha256', 'label', 'indices', 'eligible_ends', 'group')},
                        'cache_key': key, 'prepared_pcm_sha256': spec['prepared_pcm_sha256'], **pairs})
        objects.append({'row_id': spec['id'], 'cache_key': key,
                        **{role: {key: value for key, value in pairs[role].items()
                                  if key != 'source_path'} for role in pairs}})
    (cache / case['unselected_sentinel']).write_bytes(case['unselected_sentinel'].encode())
    index = {**case['index'], 'origin': case['origin'], 'protection': case['protection'],
             'admission': case['admission'],
             'selection_sha256': canonical({key: value for key, value in case['selection'].items()
                                                if key != 'version'}), 'rows': entries,
             'sampling_sha256': canonical(case['sampling']), 'profile_sha256': base['intake']['profile_sha256']}
    write_json(dataset / 'index.json', index)
    write_json(root / 'selection.json', case['selection'])
    receipt = case['receipt']
    receipt['transfer']['bytes'] = sum(pair['bytes'] for row in entries for pair in (row['array'], row['receipt']))
    readback = {key: value for key, value in receipt['transfer'].items() if key != 'guest_independent_readback'}
    readback['pair_files'] = receipt['transfer']['files']
    write_json(dataset / 'readback.json', readback)
    # The transfer receipt states the readback's hash: that is the receipt's own record.
    receipt['controlled_outputs'] = {'transfer_byte_readback': binding(dataset / 'readback.json')}
    write_json(dataset / 'transfer.json', receipt)
    write_json(dataset / 'lock.json', case['lock'])
    write_json(dataset / 'locators.json', {'schema': 'transfer-locators', 'objects': objects})
    write_json(dataset / 'inventory.json', {'files': [pair for row in objects for pair in (row['array'], row['receipt'])]})
    config = {'schema': 'training-sample-config', 'purpose': 'transfer_sample_qualification',
              'fit_authorized': False, 'source': {'root': str(source)},
              'dataset': {'root': str(dataset), 'sha256': '0' * 64},
              'intake': deepcopy(base['intake']), 'classifier': deepcopy(base['classifier']),
              'runtime': deepcopy(base['runtime']), 'origin': case['origin'],
              'transfer': {'root': str(transferred), 'receipt': plain(dataset / 'transfer.json'),
                           'readback': plain(dataset / 'readback.json'),
                           'lock': plain(dataset / 'lock.json'), 'locators': plain(dataset / 'locators.json'),
                           'inventory': plain(dataset / 'inventory.json'), 'custody': case['custody']},
              'cohort': plain(dataset / 'index.json'), 'dataset_selection': plain(root / 'selection.json'),
              'sampling': case['sampling'], 'sample': case['sample'], 'limits': case['limits'],
              'reader': case['reader'], 'head': case['head']}
    config['runtime'].pop('models')
    # The head is observed in the run's own runtime; without TensorFlow here that
    # observation is the one scripted seam, written for the driver to return.
    from ..training_input import head_input_contract
    from types import SimpleNamespace
    from ..prepared_runtime.head_profile import HeadProfile
    head_plan = SimpleNamespace(config=config, head=HeadProfile.load(config['classifier']['profile']['path']))
    observation = observed_head.observed_head_input(head_input_contract(head_plan))
    if variant is not None and variant['target'] == 'observation_contract':
        patch_value(observation['contract'], variant['path'], variant['value'])
    write_json(root / OBSERVATION_FILE, observation)
    # What the host really is: edits of the config's custody claim must not change it.
    write_json(root / CUSTODY_FILE, case['custody'])
    seal_dataset(config)
    path = root / 'sample-config.json'
    write_json(path, config)
    return path, config, source


OBSERVATION_FILE = 'scripted-head-observation.json'
CUSTODY_FILE = 'observed-custody.json'
DRIVER_SPEC_FILE = 'driver-spec.json'


def refresh(path, config):
    """State the dataset digest as it is now and publish the config."""
    from .training_support import seal_dataset

    seal_dataset(config)
    write_json(path, config)


class TrainingSampleTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path, self.config, self.source = bind_sample(self.root)

    def test_serialized_plan_documents_cache_immutable_views_and_return_detached_copies(self):
        from tool.personal_wake_word import training_sample as sample

        plan = sample.TransferredSamplePlan('{}', '{"rows":[{"id":"record"}]}', None, None,
                                            'filter', '{}')
        index = sample._plan_document(plan, 'index_json')
        self.assertIs(index, sample._plan_document(plan, 'index_json'))
        with self.assertRaises(TypeError):
            index['rows'][0]['id'] = 'changed'
        with self.assertRaises(TypeError):
            index['rows'].append({})
        delivered = plan.index
        self.assertIsNot(delivered, plan.index)
        delivered['rows'][0]['id'] = 'changed'
        self.assertEqual(plan.index['rows'][0]['id'], 'record')

    def run_public(self, *, fault=None, action='qualify-training-sample'):
        # The driver runs in a separate process against a copy of the program: hand it the
        # scenario it checks deliveries against.
        write_json(Path(self.path).parent / DRIVER_SPEC_FILE, {'case': CASE, 'io': {
            'features': sample_config.FEATURE_BITFLIPS, 'context': sample_config.CONTEXT_CASES,
            'drift_boot': sample_config.DRIFT_BOOT, 'first_error': sample_config.FIRST_ERROR}})
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--driver',
                   str(self.path), action]
        if fault is not None:
            command.append(fault)
        return subprocess.run(command, cwd=self.source, capture_output=True,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))

    def test_public_sample_delivers_independent_tensors_and_bounds_io(self):
        result = self.run_public()
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
        report = json.loads(result.stdout)
        self.assertEqual(report['draw_count'], CASE['expected']['draw_count'])
        for key in ('sample_only', 'train_authorized', 'full_store_authenticated_here',
                    'unselected_post_transfer_integrity'):
            self.assertEqual(report[key], CASE['expected'][key])
        self.assertEqual(report['io']['arrays_mapped'], CASE['expected']['arrays_mapped'])
        draws = [draw for batch in report['batches'] for draw in batch['draws']]
        from .sampler_draw_oracle import data_only_draws_case
        oracle = data_only_draws_case()['expected']
        self.assertEqual([[draw['row_id'], draw['emitted_end'], draw['label'], draw['position']]
                          for draw in draws], oracle['draws'])
        for draw in draws:
            self.assertEqual(draw['record_probability'], CASE['expected']['record_probability'])
            self.assertEqual(draw['window_probability'], CASE['expected']['window_probability'][draw['row_id']])
        driver = json.loads((self.root / CASE['driver_report']).read_bytes())
        self.assertEqual(driver['tensorflow_imported'], CASE['expected']['tensorflow_imported'])
        self.assertEqual(driver['payload_oracle'], 'passed')
        self.assertEqual(len(driver['opened_features']), CASE['expected']['feature_files'])
        self.assertEqual(len(driver['mapped_features']), CASE['expected']['arrays_mapped'])
        self.assertTrue(driver['all_mappings_closed'])
        self.assertLessEqual(driver['stream_read_bytes'], self.config['limits']['maximum_hash_bytes']
                             + CASE['expected']['arrays_mapped'] * self.config['limits']['maximum_header_bytes'])
        index = json.loads(Path(self.config['cohort']['path']).read_bytes())
        pairs_bytes = sum(row[role]['bytes'] for row in index['rows'] for role in ('array', 'receipt'))
        receipts_bytes = sum(row['receipt']['bytes'] for row in index['rows'])
        self.assertEqual(report['io']['hash_bytes'], pairs_bytes * CASE['expected']['hash_passes'] + receipts_bytes)
        # Feature storage and window selection are authenticated independently.
        self.assertEqual(index['origin']['receipt_identity']['implementation']['storage_projection'],
                         sample_config.STORAGE_PROJECTION)
        self.assertEqual(index['projection'], sample_config.SELECTION_PROJECTION)
        foreign = sample_config.FOREIGN_STORAGE_IDENTITY
        with tempfile.TemporaryDirectory() as directory:
            self.path, self.config, self.source = bind_sample(Path(directory), foreign)
            result = self.run_public(fault=CASE['refusal_mode'])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(foreign['reason'], result.stderr.decode(errors='replace'))
            self.assertFalse(list(Path(self.config['sample']['output']).glob('*')))

    def test_origin_backend_kind_is_the_kind_the_intake_profile_configures(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, source = bind_sample(Path(directory), backend_kind=CONFIGURED_BACKEND_KIND)
            self.assertEqual(config['origin']['backend']['kind'], CONFIGURED_BACKEND_KIND)
            self.path, self.source = path, source
            result = self.run_public()
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))

    def test_an_experiment_sampler_status_qualifies_the_sample_like_an_accepted_one(self):
        valid_config = deepcopy(self.config)
        config = deepcopy(valid_config)
        config['sampling']['sampler']['status'] = 'experiment'
        # The index states the digest of the sampling it was issued for: the experiment is issued, not patched in.
        index_path = Path(config['cohort']['path'])
        valid_index = index_path.read_bytes()
        index = json.loads(valid_index)
        index['sampling_sha256'] = canonical(config['sampling'])
        write_json(index_path, index)
        refresh(self.path, config)
        try:
            result = self.run_public()
        finally:
            index_path.write_bytes(valid_index)
            refresh(self.path, valid_config)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))

    def test_config_edits_outside_the_issued_context_refuse(self):
        valid_config = deepcopy(self.config)
        for case in sample_config.CONFIG_REFUSALS:
            with self.subTest(case=case['name']):
                config = deepcopy(valid_config)
                patch_value(config, case['path'], case['value'])
                config['sample']['output'] = str(self.root / f"{case['name']}-output")
                try:
                    refresh(self.path, config)
                    result = self.run_public(fault=CASE['refusal_mode'])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode(errors='replace'))
                    self.assertFalse(Path(config['sample']['output']).exists())
                finally:
                    refresh(self.path, valid_config)

    def test_resealed_artifact_edits_cannot_change_membership_or_transfer(self):
        valid_config = deepcopy(self.config)
        for case in sample_config.ARTIFACT_REFUSALS:
            with self.subTest(case=case['name']):
                config = deepcopy(valid_config)
                owner = config
                keys = case['binding'].split('.')
                for key in keys[:-1]:
                    owner = owner[key]
                artifact_path = Path(owner[keys[-1]]['path'])
                raw = artifact_path.read_bytes()
                document = json.loads(raw)
                patch_value(document, case['path'], case['value'])
                try:
                    write_json(artifact_path, document)
                    refresh(self.path, config)
                    result = self.run_public(fault=CASE['refusal_mode'])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode(errors='replace'))
                    self.assertFalse(Path(config['sample']['output']).exists())
                finally:
                    artifact_path.write_bytes(raw)
                    refresh(self.path, valid_config)
        refresh(self.path, valid_config)

    def test_synthetic_malformed_states_still_require_live_validity(self):
        for case in sample_config.CONSTRUCTION_REFUSALS:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    self.path, self.config, self.source = bind_sample(Path(directory), case)
                    result = self.run_public(fault=CASE['refusal_mode'])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode(errors='replace'))
                    self.assertFalse(list(Path(self.config['sample']['output']).glob('*')))

    def test_selected_bitflips_refuse_and_unselected_sentinel_stays_unobserved(self):
        for case in sample_config.FEATURE_BITFLIPS:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    self.path, self.config, self.source = bind_sample(Path(directory))
                    index = json.loads(Path(self.config['cohort']['path']).read_bytes())
                    entry = next(row for row in index['rows'] if row['id'] == case['row'])
                    path = Path(self.config['transfer']['root']) / entry[case['role']]['relative']
                    changed = bytearray(path.read_bytes())
                    changed[case['offset']] ^= case['xor']
                    path.write_bytes(changed)
                    result = self.run_public(fault=CASE['refusal_mode'])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode(errors='replace'))
                    self.assertFalse(list(Path(self.config['sample']['output']).glob('*')))

    def test_io_and_payload_oracles_detect_representative_faults(self):
        for case in sample_config.SENSITIVITY_FAULTS:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    self.path, self.config, self.source = bind_sample(Path(directory))
                    result = self.run_public(fault=case['fault'])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode(errors='replace'))

    def test_runtime_custody_and_tensorflow_import_boundaries(self):
        for case in sample_config.RUNTIME_BOUNDARIES:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    self.path, self.config, self.source = bind_sample(Path(directory))
                    result = self.run_public(fault=case['fault'])
                    if case['reason'] is None:
                        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(case['reason'], result.stderr.decode(errors='replace'))

    def test_observed_head_contract_must_match_the_plan(self):
        for case in sample_config.HEAD_OBSERVATION_REFUSALS:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    self.path, self.config, self.source = bind_sample(Path(directory), case)
                    result = self.run_public(fault=CASE['refusal_mode'])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode(errors='replace'))

    def test_changed_dataset_file_refuses_before_delivery(self):
        for case in sample_config.DATASET_CHANGES:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    self.path, self.config, self.source = bind_sample(Path(directory))
                    target = Path(self.config['dataset']['root']) / case['file']
                    if case['change'] == 'append':
                        target.write_bytes(target.read_bytes() + case['text'].encode())
                    elif case['change'] == 'remove':
                        target.unlink()
                    else:
                        (target.parent / case['file']).write_text(case['text'], encoding='utf-8')
                    result = self.run_public(fault=CASE['refusal_mode'])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode(errors='replace'))
                    self.assertFalse(Path(self.config['sample']['output']).exists())

    def test_selected_hardlinks_refuse(self):
        for case in sample_config.HARDLINKS:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    self.path, self.config, self.source = bind_sample(Path(directory))
                    index = json.loads(Path(self.config['cohort']['path']).read_bytes())
                    entry = next(row for row in index['rows'] if row['id'] == case['row'])
                    target = Path(self.config['transfer']['root']) / entry[case['role']]['relative']
                    os.link(target, Path(directory) / case['destination'])
                    result = self.run_public(fault=CASE['refusal_mode'])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode(errors='replace'))

    def test_context_early_and_error_close_release_selected_mappings(self):
        for case in sample_config.CONTEXT_CASES:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    self.path, self.config, self.source = bind_sample(Path(directory))
                    result = self.run_public(fault=case['fault'])
                    self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
                    report = json.loads(result.stdout)
                    self.assertEqual(report['delivered'], case['expected_draws'])
                    self.assertFalse(report['active'])
                    self.assertEqual(report['mapped_after_close'], [])
                    if 'reason' in case:
                        self.assertEqual(report['first_failure'], case['reason'])
                        self.assertEqual(bool(report['cleanup_notes']), case['cleanup_notes_required'])

    def test_ordinary_fit_and_full_input_routes_reject_sample_authority(self):
        for action in sample_config.ORDINARY_ACTIONS:
            with self.subTest(action=action):
                result = self.run_public(fault=CASE['refusal_mode'], action=action)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(sample_config.ORDINARY_ACTION_REASON, result.stderr.decode(errors='replace'))


def driver():
    import builtins
    import io
    import runpy
    from contextlib import ExitStack
    from unittest.mock import patch

    path = Path(sys.argv[2])
    action = sys.argv[3]
    fault = sys.argv[4] if len(sys.argv) > 4 else None
    config = json.loads(path.read_bytes())
    spec = json.loads((path.parent / DRIVER_SPEC_FILE).read_bytes())
    CASE = spec['case']
    sys.path.insert(0, config['source']['root'])
    from tool.personal_wake_word import training_data as data
    # Only the head observation, which needs the real TensorFlow runtime, is scripted.
    # The public loader, schema, dataset/receipt/index checks, sampler, file IO and
    # batch admission stay live.
    from tool.personal_wake_word import training_input as head_input
    from tool.personal_wake_word import training_sample as sample
    io_cases = spec['io']
    try:
        from .sampler_draw_oracle import data_only_draws_case
    except ImportError:
        from sampler_draw_oracle import data_only_draws_case
    draw_oracle = data_only_draws_case()['expected']['draws']
    groups = delivered_row_groups([row['id'] for row in CASE['rows']])
    specs = {row['id']: row['tensor'] for row in CASE['rows']}
    real_admit = sample.admit_train_batch
    offset = 0
    opened = set()
    mapped = set()
    mappings = []
    stream_read_bytes = 0
    real_open = io.open
    real_builtin_open = builtins.open
    real_import = builtins.__import__
    real_iterdir = Path.iterdir
    real_load = np.load
    cache = Path(config['transfer']['root']) / CASE['cache_leaf']
    approved_index = json.loads(Path(config['cohort']['path']).read_bytes())
    allowed = {Path(config['transfer']['root']) / row[role]['relative']
               for row in approved_index['rows'] for role in ('array', 'receipt')}

    class ObservedFeatureStream:
        def __init__(self, stream):
            self.stream = stream

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def read(self, *args):
            nonlocal stream_read_bytes
            value = self.stream.read(*args)
            stream_read_bytes += len(value)
            return value

        def readline(self, *args):
            nonlocal stream_read_bytes
            value = self.stream.readline(*args)
            stream_read_bytes += len(value)
            return value

        def readinto(self, *args):
            nonlocal stream_read_bytes
            count = self.stream.readinto(*args)
            stream_read_bytes += count
            return count

    def guard(opener, target, *args, **kwargs):
        if isinstance(target, (str, os.PathLike)) and Path(target).is_relative_to(cache):
            if Path(target) not in allowed:
                raise AssertionError('unselected_feature_access')
            opened.add(str(Path(target)))
            return ObservedFeatureStream(opener(target, *args, **kwargs))
        return opener(target, *args, **kwargs)

    def observed_load(target, *args, **kwargs):
        if isinstance(target, (str, os.PathLike)) and Path(target).is_relative_to(cache):
            assert Path(target) in allowed, 'unselected_feature_map'
            mapped.add(str(target))
        value = real_load(target, *args, **kwargs)
        if isinstance(value, np.memmap):
            mappings.append(value._mmap)
        return value

    def admit(profile, features, labels, **kwargs):
        nonlocal offset
        if fault == CASE['refusal_mode']:
            return real_admit(profile, features, labels, **kwargs)
        expected = draw_oracle[offset:offset + len(features)]
        if fault == CASE['faults']['features']:
            features = features + specs[expected[0][0]]['position_fill_offset']
        if fault == CASE['faults']['groups']:
            kwargs['groups'] = [CASE['faults']['groups']] * len(features)
        for position, (row_id, end, label, stored) in enumerate(expected):
            np.testing.assert_array_equal(features[position], np.full(specs[row_id]['shape'][1:],
                specs[row_id]['position_fill_offset'] + stored, dtype=specs[row_id]['dtype']))
        assert labels.tolist() == [draw[2] for draw in expected], 'label_oracle'
        assert kwargs['groups'] == [json.dumps(groups[draw[0]], sort_keys=True) for draw in expected], 'group_oracle'
        assert np.all(kwargs['weights'] == CASE['expected']['loss_weight']), 'loss_denominator'
        offset += len(features)
        return real_admit(profile, features, labels, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError('full_store_or_preparation_entered')

    def checked_import(name, *args, **kwargs):
        if fault == 'forbid-tensorflow' and name.split('.')[0] == 'tensorflow':
            raise AssertionError('capsule_imported_tensorflow')
        return real_import(name, *args, **kwargs)

    def checked_iterdir(path):
        if path.is_relative_to(cache):
            raise AssertionError('feature_directory_scan')
        return real_iterdir(path)

    with ExitStack() as scope:
        custody = json.loads((path.parent / CUSTODY_FILE).read_bytes())
        if fault == 'custody-drift':
            custody['boot_id'] = io_cases['drift_boot']
        scope.enter_context(patch.object(sample, 'observe_custody', return_value=custody))
        observation = json.loads((path.parent / OBSERVATION_FILE).read_bytes())
        scope.enter_context(patch.object(head_input, 'observe_sample_head',
                                         return_value=(observation, {'purpose': 'scripted-observation'})))
        scope.enter_context(patch.object(sample, 'admit_train_batch', side_effect=admit))
        scope.enter_context(patch.object(io, 'open', side_effect=lambda target, *a, **k: guard(real_open, target, *a, **k)))
        scope.enter_context(patch.object(builtins, 'open', side_effect=lambda target, *a, **k: guard(real_builtin_open, target, *a, **k)))
        scope.enter_context(patch.object(builtins, '__import__', side_effect=checked_import))
        scope.enter_context(patch.object(Path, 'iterdir', checked_iterdir))
        scope.enter_context(patch.object(np, 'load', side_effect=observed_load))
        for name in ('PersonalTrainingSource', 'RowCache', 'training_batches', 'read_train_pcm', 'FrozenQualificationContext'):
            scope.enter_context(patch.object(data, name, side_effect=forbidden))
        from tool.personal_wake_word import training_config as planning
        scope.enter_context(patch.object(planning, 'load_start_plan', side_effect=forbidden if action == 'qualify-training-sample' else planning.load_start_plan))
        real_enter = sample.TransferredTrainingSample.__enter__
        if fault == CASE['faults']['full_read']:
            def unselected_enter(instance):
                (cache / CASE['unselected_sentinel']).read_bytes()
                return real_enter(instance)
            scope.enter_context(patch.object(sample.TransferredTrainingSample, '__enter__', unselected_enter))
        if fault in {case['fault'] for case in io_cases['context']}:
            plan = sample.load_sample_plan(path)
            Path(config['sample']['output']).mkdir()
            source = sample.TransferredTrainingSample(plan)
            first_failure = None
            notes = []
            try:
                with source:
                    batches = source.batches()
                    batch = next(batches)
                    batches.close()
                    if fault == 'repeat-pass':
                        next(source.batches())
                    if fault == 'error-close':
                        with next(iter(source.entries.values()))['paths']['array'].open('r+b') as stream:
                            stream.seek(io_cases['features'][0]['offset'], os.SEEK_END)
                            changed = bytes([stream.read(1)[0] ^ io_cases['features'][0]['xor']])
                            stream.seek(io_cases['features'][0]['offset'], os.SEEK_END)
                            stream.write(changed)
                        raise ValueError(io_cases['first_error'])
            except ValueError as error:
                first_failure = str(error)
                notes = getattr(error, '__notes__', [])
            print(json.dumps({'delivered': len(batch.draws), 'active': source.active,
                              'mapped_after_close': list(source.arrays), 'first_failure': first_failure,
                              'cleanup_notes': notes, 'io': source.io}))
            return
        sys.argv = ['training', action, '--config', str(path)]
        if action == 'qualify-training-sample':
            sys.argv.append('--observe-head')
        runpy.run_module('tool.personal_wake_word.training', run_name='__main__')
    assert offset == CASE['expected']['draw_count'], 'draw_coverage'
    write_json(path.parent / CASE['driver_report'], {'tensorflow_imported': 'tensorflow' in sys.modules,
                'payload_oracle': 'passed', 'opened_features': sorted(opened),
                'mapped_features': sorted(mapped), 'stream_read_bytes': stream_read_bytes,
                'all_mappings_closed': all(mapping.closed for mapping in mappings)})


if __name__ == '__main__':
    if '--driver' in sys.argv:
        driver()
    else:
        unittest.main()
