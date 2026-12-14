"""Public issued-index TRAIN behavior with named synthetic metadata and IO oracles."""

from copy import deepcopy
import json
import os
import numpy as np
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch



try:
    from .issued_reader_cases import delivered_row_groups, reference_draws, training_faults, training_scenario
except ImportError:
    from issued_reader_cases import delivered_row_groups, reference_draws, training_faults, training_scenario

CASE = training_scenario()


def bind_training(root, selection, variant=None, per_hop=False, edit_hops=None):
    from . import test_training_sample as infrastructure
    from .training_support import seal_dataset
    from ..intake.profile import load_profile
    producer = CASE['producer']
    with patch.object(infrastructure, 'CASE', producer):
        path, config, source = infrastructure.bind_sample(root, variant, per_hop=per_hop, edit_hops=edit_hops)
    dataset = Path(config['dataset']['root'])
    plain = infrastructure.plain
    config.pop('sample')
    config.pop('head')
    sampling = config.pop('sampling')
    config.update(deepcopy(CASE['config']))
    config['sampler'] = sampling['sampler']
    config['paths'] = {key: value.replace('@temporary', str(root))
                       for key, value in config['paths'].items()}
    infrastructure.write_json(config['dataset_selection']['path'], selection)
    for field in ('registry', 'background_metadata'):
        target = dataset / CASE['binding_leaves'][field]
        document = deepcopy(CASE[field])
        if variant is not None and variant['target'] == field:
            infrastructure.patch_value(document, variant['path'], variant['value'])
        infrastructure.write_json(target, document)
        config[field] = plain(target)
    index = json.loads(Path(config['cohort']['path']).read_bytes())
    registry_sha256 = infrastructure.binding(config['registry']['path'])['sha256']
    index['admission']['registry_sha256'] = registry_sha256
    index['origin']['registry_sha256'] = registry_sha256
    config['origin'] = deepcopy(index['origin'])
    # Independent old reader profile differs in non-feature metadata only.
    profile_path = dataset / CASE['binding_leaves']['index_intake']
    profile = json.loads(Path(config['intake']['profiles']['path']).read_bytes())
    profile['policy'].update(CASE['producer_profile_patch']['policy'])
    infrastructure.write_json(profile_path, profile)
    config['index_intake'] = {**config['intake'], 'profiles': plain(profile_path),
                              'profile_sha256': load_profile(profile_path, config['intake']['profile']).fingerprint}
    index['profile_sha256'] = config['index_intake']['profile_sha256']
    infrastructure.write_json(config['cohort']['path'], index)
    config['storage']['view'] = deepcopy(config['cohort'])
    expected = CASE['expected']['all_ids'] if selection == CASE['all_selection'] else CASE['expected']['subset_ids']
    config['training_identity'] = {'producer_manifest_sha256': index['admission']['manifest_sha256'],
                                   'full_index_sha256': infrastructure.binding(config['cohort']['path'])['sha256'],
                                   'cohort_sha256': infrastructure.canonical(expected)}
    seal_dataset(config)
    infrastructure.write_json(path, config)
    return path, config, source


class IssuedTrainingTests(unittest.TestCase):
    def run_public(self, path, config, action):
        return subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--driver',
                               str(path), action], cwd=config['source']['root'], capture_output=True)

    def test_public_plan_switches_all_subset_all_without_feature_io(self):
        for profile, expected in ((CASE['all_selection'], CASE['expected']['all_ids']),
                                  (CASE['subset_selection'], CASE['expected']['subset_ids']),
                                  (CASE['all_selection'], CASE['expected']['all_ids'])):
            with self.subTest(profile=profile):
                with tempfile.TemporaryDirectory() as directory:
                    path, config, _ = bind_training(Path(directory), profile)
                    result = self.run_public(path, config, 'plan')
                    self.assertEqual(result.returncode, 0, result.stderr.decode())
                    report = json.loads(result.stdout)
                    self.assertEqual(report['dataset_selection']['selected_ids'], expected)
                    self.assertEqual(report['admitted_records'], CASE['expected']['all_records'])

    def test_public_plan_shows_the_configured_sampler_and_class_probabilities(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_training(Path(directory), CASE['all_selection'])
            config['sampler']['positive_mass'], config['sampler']['negative_mass'] = 0.3, 0.7
            config['sampler']['draw']['draws_per_epoch'] = 256
            config['schedule'].update({'epochs': 12, 'batch_size': 64, 'learning_rate': 0.001})
            path.write_text(json.dumps(config), encoding='utf-8')
            result = self.run_public(path, config, 'plan')
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            report = json.loads(result.stdout)
            self.assertEqual(report['sampler'], config['sampler'])
            self.assertEqual(report['schedule'], {'epochs': 12, 'batch_size': 64,
                                                  'order': 'class_record_window_draw', 'learning_rate': 0.001})
            self.assertEqual(report['class_probabilities'], {'positive': 0.3, 'negative': 0.7})
            self.assertNotIn('negative_category_probabilities', report)
            self.assertEqual(report['batches_per_epoch'], 4)

    def test_public_plan_admits_an_experiment_sampler_and_refuses_an_unknown_status(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_training(Path(directory), CASE['all_selection'])
            accepted = self.run_public(path, config, 'plan')
            self.assertEqual(accepted.returncode, 0, accepted.stderr.decode())
            for status, admitted in (('experiment', True), ('approved', False), ('technical_qualification', False)):
                with self.subTest(status=status):
                    path.write_text(json.dumps({**config, 'sampler': {**config['sampler'], 'status': status}}),
                                    encoding='utf-8')
                    result = self.run_public(path, config, 'plan')
                    if admitted:
                        self.assertEqual(result.returncode, 0, result.stderr.decode())
                        self.assertEqual(json.loads(result.stdout)['sampler']['status'], status)
                    else:
                        self.assertNotEqual(result.returncode, 0)

    def test_public_source_delivers_independent_subset_draws_without_open_close_body_io(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_training(Path(directory), CASE['subset_selection'])
            result = self.run_public(path, config, 'input')
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            report = json.loads(result.stdout)
            self.assertEqual(report['draw_count'], CASE['expected']['draw_count'])
            self.assertEqual(report['body_open_at_entry'], CASE['expected']['body_open_at_entry'])
            self.assertEqual(report['body_open_at_close'], CASE['expected']['body_open_at_close'])
            self.assertFalse(report['fit_executed'])

    def test_existing_train_route_rejects_unapproved_fit_before_model_import(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_training(Path(directory), CASE['all_selection'])
            result = self.run_public(path, config, 'train')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(CASE['refusal_reason'], result.stderr.decode())

    def test_selected_receipt_and_tensor_faults_refuse_before_delivery(self):
        faults = training_faults()
        for case in faults['selected']:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    path, config, _ = bind_training(Path(directory), CASE['subset_selection'], case['variant'])
                    result = self.run_public(path, config, 'input')
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode())

    def test_pair_mutation_refuses_on_selected_mapping_and_close(self):
        faults = training_faults()
        for case in faults['mutation']:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    path, config, _ = bind_training(Path(directory), CASE['subset_selection'])
                    result = self.run_public(path, config, case['action'])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode())

    def test_all_cohort_retains_equal_classes_and_uniform_records_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_training(Path(directory), CASE['all_selection'])
            result = self.run_public(path, config, 'input-all')
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(json.loads(result.stdout)['draw_count'], CASE['expected']['draw_count'])

    def test_public_no_fit_module_uses_trainer_input_without_model_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_training(Path(directory), CASE['subset_selection'])
            result = self.run_public(path, config, 'qualify-input')
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            report = json.loads(result.stdout)
            self.assertEqual(report['draw_count'], CASE['expected']['draw_count'])
            self.assertFalse(report['fit_executed'])
            self.assertFalse(report['optimizer_constructed'])
            self.assertFalse(report['head_executed_here'])

    def test_excluded_metadata_cannot_bypass_partition_and_unknown_row_guards(self):
        faults = training_faults()
        for case in faults['metadata']:
            with self.subTest(case=case['name']):
                with tempfile.TemporaryDirectory() as directory:
                    path, config, _ = bind_training(Path(directory), CASE['subset_selection'], case['variant'])
                    result = self.run_public(path, config, 'plan')
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(case['reason'], result.stderr.decode())


def driver():
    import builtins
    import io
    import runpy
    from contextlib import ExitStack, closing
    path = Path(sys.argv[2])
    action = sys.argv[3]
    config = json.loads(path.read_bytes())
    sys.path.insert(0, config['source']['root'])
    opened = []
    allowed = set()
    cache = Path(config['transfer']['root'])
    real_open, real_builtin, real_import = io.open, builtins.open, builtins.__import__
    phase = 'metadata'

    def guard(opener, target, *args, **kwargs):
        if isinstance(target, (str, os.PathLike)) and Path(target).is_relative_to(cache):
            assert phase == 'batch', 'feature_body_io_at_' + phase
            assert Path(target) in allowed, 'unselected_feature_body'
            opened.append(str(target))
        return opener(target, *args, **kwargs)

    def imports(name, *args, **kwargs):
        assert name.split('.')[0] not in ('tensorflow', 'soundfile', 'ai_edge_litert'), 'model_or_media_import'
        return real_import(name, *args, **kwargs)

    with ExitStack() as scope:
        scope.enter_context(patch.object(io, 'open', side_effect=lambda p, *a, **k: guard(real_open, p, *a, **k)))
        scope.enter_context(patch.object(builtins, 'open', side_effect=lambda p, *a, **k: guard(real_builtin, p, *a, **k)))
        scope.enter_context(patch.object(builtins, '__import__', side_effect=imports))
        if action in ('plan', 'train'):
            sys.argv = ['training', action, '--config', str(path)]
            from tool.personal_wake_word import training_sample as sample
            scope.enter_context(patch.object(sample, 'observe_custody', return_value=config['transfer']['custody']))
            runpy.run_module('tool.personal_wake_word.training', run_name='__main__')
            return
        from tool.personal_wake_word.training_config import load_start_plan
        from tool.personal_wake_word.training_data import PersonalTrainingSource
        from tool.personal_wake_word import training_sample as sample
        scope.enter_context(patch.object(sample, 'observe_custody', return_value=config['transfer']['custody']))
        plan = load_start_plan(path)
        allowed = {cache / row[role]['relative'] for row in plan.rows for role in ('array', 'receipt')}
        if action == 'qualify-input':
            phase = 'batch'
            sys.argv = ['issued_training', '--config', str(path)]
            runpy.run_module('tool.personal_wake_word.issued_training', run_name='__main__')
            return
        faults = training_faults()
        mutation = next((case for case in faults['mutation'] if case['action'] == action), None)
        all_cohort = action == 'input-all'
        try:
            from .sampler_draw_oracle import data_only_draws_case
        except ImportError:
            from sampler_draw_oracle import data_only_draws_case
        draws = (reference_draws(CASE, 'all', config['qualification']['draw_limit']) if all_cohort
                 else data_only_draws_case()['expected']['draws'])
        probabilities = CASE['expected']['all_probabilities' if all_cohort else 'subset_probabilities']
        specs = {row['id']: row['tensor'] for row in CASE['producer']['rows']}
        before_entry = len(opened)
        count = 0
        with PersonalTrainingSource(plan, config['runtime']['tensorflow_version']) as source:
            entry_io = len(opened) - before_entry
            phase = 'batch'
            with closing(source.batches(config['qualification']['epoch'])) as batches:
                for delivery in batches:
                    for actual, oracle in zip(delivery.draws, draws[count:]):
                        assert (actual.row_id, actual.emitted_end, actual.label, actual.position) == tuple(oracle), 'draw_oracle'
                    for position, draw in enumerate(delivery.draws):
                        tensor = specs[draw.row_id]
                        np.testing.assert_array_equal(delivery.batch.features[position],
                            np.full(tensor['shape'][1:], tensor['position_fill_offset'] + draw.position,
                                                   dtype=tensor['dtype']))
                        assert draw.record_probability == probabilities[draw.row_id]['record'], 'class_record_oracle'
                        assert draw.window_probability == probabilities[draw.row_id]['window'], 'window_oracle'
                    assert delivery.batch.labels.tolist() == [draw[2] for draw in draws[count:count + len(delivery.draws)]], 'label_oracle'
                    groups = delivered_row_groups(specs)
                    assert delivery.batch.groups == tuple(json.dumps(groups[draw.row_id], sort_keys=True)
                                                          for draw in delivery.draws), 'group_oracle'
                    assert np.all(delivery.batch.weights == CASE['expected']['loss_weight']), 'loss_oracle'
                    count += len(delivery.draws)
                    if count >= config['qualification']['draw_limit']:
                        break
            before_close = len(opened)
            if mutation is not None:
                row = next(row for row in plan.rows if row['id'] == mutation['row'])
                target = cache / row[mutation['role']]['relative']
                # Mutate in place: truncating an actively mapped file is not
                # supported on Windows and would test the OS before our reader.
                with target.open('r+b') as stream:
                    stream.seek(mutation['offset'], os.SEEK_END)
                    raw = stream.read(1)
                    stream.seek(mutation['offset'], os.SEEK_END)
                    stream.write(bytes([raw[0] ^ mutation['xor']]))
                if mutation['action'] == 'mutate-reopen':
                    with closing(source.batches(config['qualification']['epoch'])) as repeated:
                        next(repeated)
            phase = 'close'
        print(json.dumps({'draw_count': count, 'body_open_at_entry': entry_io,
                          'body_open_at_close': len(opened) - before_close, 'fit_executed': False}))


if __name__ == '__main__':
    if '--driver' in sys.argv:
        driver()
    else:
        unittest.main()
