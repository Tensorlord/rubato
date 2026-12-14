"""Public cache metadata work and live custody; scripted DSP transport only."""
from contextlib import contextmanager, ExitStack, redirect_stdout
import io
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .. import training as training
from .. import training_config as configuration
from .. import training_data as source
from ..intake import frontend
from ..intake.profile import load_profile, digest
from ..intake.tests.support import MODEL_PLACEHOLDERS, scripted_extractor
from ..training_config import load_start_plan
from .training_artifact_test_config import REPORT_FILENAME
from .cache_scaling_cases import (
    ASSETS_SCHEMA, EXPECTED_JOBS, INITIAL_COUNTS, MODES, PREPARE_ARGV, PROFILES_FILE, PROGRESS_FILE,
    ROUTES, SELECTION_FILE, scaling_progress, scaling_workloads)
from .dataset_selection_test_config import REPOSITORY_ALL_PROFILE
from .training_support import PACKAGE, seal_dataset, write_json
from .test_cache_progress import CacheProgressTest, CACHE


class PublicCacheScalingTest(unittest.TestCase):
    setUp = CacheProgressTest.setUp
    bind = CacheProgressTest.bind
    receipt_bytes = CacheProgressTest.receipt_bytes

    @contextmanager
    def frontend(self):
        # Execute the real qualifier, original legacy receipt and publication
        # adapter. Only the low-level interpreter/DSP transport is scripted.
        scenario = CACHE["frontend"]

        def stream(profile, models):
            return SimpleNamespace(extractor=scripted_extractor(profile, scenario)[0], profile=profile,
                backend_kind=profile.document['policy']['frozen_backend_kind'],
                runtime_identity={'tensorflow_version': self.version})

        with patch.object(frontend, 'frozen_stream', side_effect=stream):
            yield

    def bind_scaling_workload(self, workload, profiled):
        self.bind(workload['name'])
        config = self.plan.config
        profiles = json.loads(Path(config['intake']['profiles']['path']).read_bytes())
        for role, (_, payload) in MODEL_PLACEHOLDERS.items():
            profiles['models'][role]['sha256'] = hashlib.sha256(payload).hexdigest()
            Path(config['runtime']['models'][role]).write_bytes(payload)
        profile_path = self.root / PROFILES_FILE
        write_json(profile_path, profiles)
        config['intake']['profiles'] = {'path': str(profile_path)}
        config['intake']['profile_sha256'] = load_profile(profile_path, config['intake']['profile']).fingerprint
        assets_path = Path(config['paths']['assets']['path'])
        write_json(assets_path, {'schema': ASSETS_SCHEMA, 'assets': self.assets})
        manifest_path = Path(config['metadata']['manifest']['path'])
        manifest = json.loads(manifest_path.read_bytes())
        registry_path = Path(config['metadata']['registry']['path'])
        registry = json.loads(registry_path.read_bytes())
        for row in manifest['items']:
            previous_row_digest = digest(row)
            binding = row.get('prepared_object', row['source'])
            binding['sha256'] = self.assets[row['id']]['sha256']
            if 'bytes' in binding:
                binding['bytes'] = self.assets[row['id']]['bytes']
            for entry in registry['entries']:
                if row['id'] in entry['identities']:
                    if binding['sha256'] not in entry['identities']:
                        entry['identities'].append(binding['sha256'])
                    for record in entry['record_bindings']:
                        if record['id'] == row['id'] and record['sha256'] == previous_row_digest:
                            record['sha256'] = digest(row)
        manifest['membership_sha256'] = digest(manifest['items'])
        manifest['manifest_sha256'] = digest({key: value for key, value in manifest.items()
                                              if key != 'manifest_sha256'})
        for field, document in (('manifest', manifest), ('registry', registry)):
            target = Path(config['metadata'][field]['path'])
            write_json(target, document)
        config['metadata']['selection_sha256'] = manifest['manifest_sha256']
        if profiled:
            selection_path = self.root / SELECTION_FILE
            selection_path.write_bytes((PACKAGE / REPOSITORY_ALL_PROFILE).read_bytes())
            config['dataset_selection'] = {'path': str(selection_path)}
        seal_dataset(config)
        write_json(self.path, config)
        self.plan = load_start_plan(self.path)

    def test_public_job_decode_counts_are_constant_and_outputs_exact(self):
        self.check_scaling_matrix(profiled=False)

    def test_profile_job_metadata_is_constant_with_live_row_custody(self):
        # A full selection decode per row makes immutable metadata work quadratic.
        # Count the real CLI plan too, while requiring every live file audit.
        self.check_scaling_matrix(profiled=True)

    def check_scaling_matrix(self, profiled):
        matrix_counts = {}
        for workload in scaling_workloads():
            self.bind_scaling_workload(workload, profiled)
            original_loads = json.loads
            reference = None
            cold_report = None
            for route in ROUTES:
                cache = Path(self.plan.config['paths']['cache'])
                if cache.exists():
                    for path in cache.iterdir():
                        path.unlink()
                    cache.rmdir()
                for mode in MODES:
                    for enabled in route['observers']:
                        if mode == 'cold' and cache.exists():
                            for path in cache.iterdir():
                                path.unlink()
                            cache.rmdir()
                        output_path = Path(self.plan.config['paths']['output'])
                        if output_path.exists():
                            for path in output_path.iterdir():
                                path.unlink()
                            output_path.rmdir()
                        events, counts = [], dict(INITIAL_COUNTS)
                        strings = {name: getattr(self.plan, name + '_json') for name in counts}
                        visits, audits, profile_reads, pcm_rows, job_plans = [], [], [], [], []
                        read_binding = configuration.read_binding
                        verify = source.verify_run_inputs
                        read_pcm = source.read_train_pcm
                        prepare = source.prepare_feature_cache
                        selection_path = (original_loads(self.plan.config_json)['dataset_selection']['path']
                                          if profiled else None)

                        def decode(content, *args, **kwargs):
                            for name, value in strings.items():
                                if content == value:
                                    counts[name] += 1
                                    if name == 'selection':
                                        visits.extend(original_loads(content)['selected_ids'])
                            return original_loads(content, *args, **kwargs)

                        def audit(plan):
                            audits.append(plan)
                            return verify(plan)

                        def binding(spec, *args, **kwargs):
                            if profiled and spec['path'] == selection_path:
                                profile_reads.append(spec['path'])
                            return read_binding(spec, *args, **kwargs)

                        def pcm(plan, row, asset):
                            pcm_rows.append(row['id'])
                            return read_pcm(plan, row, asset)

                        def job(plan, *args, **kwargs):
                            job_plans.append(plan)
                            return prepare(plan, *args, **kwargs)

                        progress_path = self.root / PROGRESS_FILE
                        write_json(progress_path, scaling_progress())
                        argv = [*PREPARE_ARGV, '--config', str(self.path)]
                        if enabled:
                            argv += ['--progress-config', str(progress_path)]
                        stdout = io.StringIO()
                        with ExitStack() as stack:
                            stack.enter_context(self.frontend())
                            stack.enter_context(patch.object(json, 'loads', side_effect=decode))
                            stack.enter_context(patch.object(source, 'verify_run_inputs', side_effect=audit))
                            stack.enter_context(patch.object(configuration, 'read_binding', side_effect=binding))
                            stack.enter_context(patch.object(source, 'read_train_pcm', side_effect=pcm))
                            stack.enter_context(patch.object(source, 'prepare_feature_cache', side_effect=job))
                            stack.enter_context(patch.object(training, '_configure_frontend', return_value=(
                                SimpleNamespace(__version__=self.version), None, None)))
                            if route['name'] == 'direct':
                                report = source.prepare_feature_cache(self.plan, self.assets, self.version,
                                    progress_observer=events.append if enabled else None)
                            else:
                                with patch('sys.argv', argv), redirect_stdout(stdout):
                                    training.main()
                                lines = [original_loads(line) for line in stdout.getvalue().splitlines()]
                                report, events = lines[-1], lines[:-1]
                        label = (workload['name'], route['name'], mode, enabled, profiled)
                        print(json.dumps({'case': label, 'whole_decodes': counts,
                            'selected_id_decode_visits': len(visits), 'run_input_audits': len(audits),
                            'raw_profile_reads': len(profile_reads), 'pcm_reads': len(pcm_rows)}))
                        with self.subTest(case=label):
                            for name, maximum in route['decode_maximum'].items():
                                self.assertLessEqual(counts[name], maximum, name)
                            key = (route['name'], mode, enabled)
                            if key in matrix_counts:
                                self.assertEqual(counts, matrix_counts[key])
                            matrix_counts[key] = counts
                            self.assertLessEqual(len(visits), workload['rows'] * route['decode_maximum']['selection'])
                            self.assertEqual(len(job_plans), EXPECTED_JOBS)
                            active = job_plans[0]
                            self.assertEqual(active is self.plan, route['uses_caller_plan'])
                            # Rows are never audited one by one: the preparation job
                            # reads no dataset document and re-reads no profile.
                            self.assertEqual(audits, [])
                            self.assertEqual(len(profile_reads), route['profile_admission_reads']
                                             if profiled else 0)
                            self.assertEqual(len(pcm_rows), workload['extracted'][mode])
                            self.assertEqual(active.config['selected_ids'], workload['selected_ids'])
                            self.assertEqual(report['prepared_records'], workload['rows'])
                            self.assertEqual(report['cached_records'], workload['rows'])
                            for field, expected in workload['report_modes'][mode].items():
                                self.assertEqual(report[field], expected)
                            payloads = self.receipt_bytes()
                            tensors = sorted(hashlib.sha256(value).hexdigest() for name, value in payloads.items()
                                             if Path(name).suffix == '.npy')
                            self.assertEqual(tensors, workload['tensor_sha256'])
                            for name, value in payloads.items():
                                if Path(name).suffix == '.json':
                                    metadata = original_loads(value)['metadata']
                                    self.assertIn('qualification_binding', metadata)
                                    self.assertEqual(metadata['cache_key'], digest(metadata['feature_identity']))
                                    self.assertNotIn('implementation', metadata['feature_identity'])
                                    self.assertIn('extraction_profile', metadata['feature_identity'])
                            if reference is None:
                                reference, cold_report = payloads, report
                            self.assertEqual(payloads, reference)
                            self.assertEqual(report, {**cold_report, **workload['report_modes'][mode]})
                            if enabled:
                                actual = ([item.completed_records for item in events] if route['name'] == 'direct'
                                          else [item['completed_records'] for item in events])
                                self.assertEqual(actual, workload['progress'][route['name']])
                                totals = ([item.total_records for item in events] if route['name'] == 'direct'
                                          else [item['total_records'] for item in events])
                                self.assertEqual(totals, [workload['rows']] * len(actual))
                                windows = ([item.cached_windows for item in events] if route['name'] == 'direct'
                                           else [item['cached_windows'] for item in events])
                                self.assertEqual(windows, workload['windows'][route['name']])
                            else:
                                self.assertEqual(events, [])
                            if route['name'] == 'cli':
                                self.assertLessEqual(sum(len(line.encode()) + len(b'\n')
                                    for line in stdout.getvalue().splitlines()[:-1]),
                                    scaling_progress()['maximum_bytes'])
                                self.assertEqual(original_loads((output_path / REPORT_FILENAME).read_bytes()), report)


if __name__ == '__main__':
    unittest.main()
