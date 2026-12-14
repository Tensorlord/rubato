"""A declared feature-store origin: admission, the budget as configuration, and the issued route.

Every negative case is the valid case with one change. Expected refusals and the recorded
projection are written down here from the required behaviour and the receipts of the existing
store, not taken from the code under test.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from ..document_kinds import FEATURE_ORIGIN
from ..feature_origin import (AdmittedOrigin, admit_feature_origin, declaration_document,
                              file_binding, require_declared_kind)
from ..intake.profile import IntakeError, load_profile
from ..training_sample import _selected_receipt
from .test_issued_training import CASE, bind_training
from .training_support import seal_dataset

PACKAGE = Path(__file__).resolve().parents[1]
SHIPPED_PROFILES = PACKAGE / 'intake/profiles.json'
PROFILE = 'history_train'
# Recorded in the receipts and the index origin of the existing store.
GPU_KIND = 'original_cpu_mel_litert_gpu_embedding'
CPU_KIND = 'frozen_tflite_cpu'
SYNTHETIC_KIND = 'synthetic_scripted'
RECORDED_RECEIPT_SCHEMA = 'earlier-feature-row-cache-v1'
RECORDED_IDENTITY_SCHEMA = 'earlier-feature-object-identity-v1'
RECORDED_PROFILE_IDENTITY = 'earlier_profile_identity'
# Measured on 105 hops of synthetic input.
MEASURED_MAXIMUM_ABSOLUTE_DIFFERENCE = 6.103515625e-05
# Raised from 1e-4 after a qualification measured 1.068e-4.
OWNER_ACCEPTED_CEILING = 1.25e-4
RUNTIME = {'python_version': '3.12.4', 'numpy_version': '2.5.4', 'litert_version': '2.3.0',
           'feature_backend': {'kind': GPU_KIND, 'precision': 'float32'}}


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def shipped_document():
    return json.loads(SHIPPED_PROFILES.read_bytes())


def write_profiles(directory, document):
    path = Path(directory) / 'profiles.json'
    path.write_text(json.dumps(document, sort_keys=True), encoding='utf-8')
    return path


def recorded_profile_projection_sha256(document):
    """The receipts' extraction-profile digest, spelled out: no feature_type, legacy frame name."""
    selected = {key: value for key, value in document['profiles'][PROFILE].items() if key != 'feature_type'}
    frontend = {('legacy_frames' if key == 'source_frames' else key): value
                for key, value in document['frontend'].items()}
    return canonical({'identity': RECORDED_PROFILE_IDENTITY, 'selected': selected, 'frontend': frontend,
                      'models': document['models']})


def sha(character):
    return character * 64


def valid_declaration(document):
    return declaration_document(
        backend_kind=GPU_KIND, models=deepcopy(document['models']), runtime_identity=deepcopy(RUNTIME),
        receipt_spellings={'receipt_schema': RECORDED_RECEIPT_SCHEMA, 'identity_schema': RECORDED_IDENTITY_SCHEMA},
        profile_projection={'identity': RECORDED_PROFILE_IDENTITY},
        handoff={'path': 'handoff/origin-handoff.json', 'sha256': sha('a')},
        evidence={'max_abs_embedding_difference': MEASURED_MAXIMUM_ABSOLUTE_DIFFERENCE,
                  'paired_hops': 105, 'input': 'synthetic',
                  'source': {'path': 'qualification/actual-result.json', 'sha256': sha('b')}})


def valid_origin(document):
    return {'backend': {'kind': GPU_KIND},
            'receipt_identity': {'runtime_identity': deepcopy(RUNTIME),
                                 'extraction_profile_sha256': recorded_profile_projection_sha256(document)}}


def patch(value, path, new):
    """Replace the member at `path`; `new` None removes it."""
    target = value
    for key in path[:-1]:
        target = target[key]
    if new is None:
        del target[path[-1]]
    else:
        target[path[-1]] = deepcopy(new)
    return value


VALID = object()


class ProfileCase(unittest.TestCase):
    """Loads profiles from a temporary directory the test owns."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def load(self, document):
        return load_profile(write_profiles(self.directory.name, document), PROFILE)

    def refusal(self, operation):
        with self.assertRaises(IntakeError) as raised:
            operation()
        return raised.exception


class ShippedConfigurationTest(ProfileCase):
    def test_gpu_kind_is_registered_with_a_budget_and_frozen_kind_stays_cpu(self):
        policy = shipped_document()['policy']
        self.assertIn(GPU_KIND, policy['backend_kinds'])
        self.assertEqual(policy['frozen_backend_kind'], CPU_KIND)
        budget = policy['numerical_budgets'][GPU_KIND]['max_abs_embedding_difference']
        # The existing store's measured evidence is inside it; it is never looser than the accepted ceiling.
        self.assertGreaterEqual(budget, MEASURED_MAXIMUM_ABSOLUTE_DIFFERENCE)
        self.assertLessEqual(budget, OWNER_ACCEPTED_CEILING)
        self.assertNotIn(CPU_KIND, policy['numerical_budgets'])
        self.assertNotIn(SYNTHETIC_KIND, policy['numerical_budgets'])

    def test_the_existing_store_declaration_is_admitted_under_the_shipped_configuration(self):
        document = shipped_document()
        admitted = admit_feature_origin(valid_declaration(document), self.load(document), valid_origin(document))
        self.assertIsInstance(admitted, AdmittedOrigin)
        self.assertEqual((admitted.backend_kind, admitted.receipt_schema, admitted.identity_schema),
                         (GPU_KIND, RECORDED_RECEIPT_SCHEMA, RECORDED_IDENTITY_SCHEMA))
        self.assertEqual(admitted.max_abs_embedding_difference, MEASURED_MAXIMUM_ABSOLUTE_DIFFERENCE)
        self.assertEqual(admitted.handoff_sha256, sha('a'))


class DeclarationAdmissionTest(ProfileCase):
    def setUp(self):
        super().setUp()
        self.document = shipped_document()
        self.profile = self.load(self.document)

    def admit(self, declaration=VALID, origin=VALID, profile=None):
        return admit_feature_origin(valid_declaration(self.document) if declaration is VALID else declaration,
                                    profile or self.profile,
                                    valid_origin(self.document) if origin is VALID else origin)

    def reason(self, **options):
        return str(self.refusal(lambda: self.admit(**options)))

    def declaration(self, path, value):
        return patch(valid_declaration(self.document), path, value)

    def test_declaration_names_its_kind_and_version_from_the_registry(self):
        declaration = valid_declaration(self.document)
        self.assertEqual((declaration['schema'], declaration['version']), ('feature-origin', 1))
        self.assertEqual((FEATURE_ORIGIN.kind, FEATURE_ORIGIN.version), ('feature-origin', 1))

    def test_shape_rows_are_refused_by_their_name(self):
        rows = [
            ('wrong kind', ['schema'], 'feature-origins', 'feature_origin_schema'),
            ('missing kind', ['schema'], None, 'feature_origin_schema'),
            ('other version', ['version'], 2, 'feature_origin_version'),
            ('boolean version', ['version'], True, 'feature_origin_version'),
            ('text version', ['version'], '1', 'feature_origin_version'),
            ('missing kind of backend', ['backend_kind'], None, 'feature_origin_schema'),
            ('blank kind of backend', ['backend_kind'], ' ', 'feature_origin_schema'),
            ('missing models', ['models'], None, 'feature_origin_schema'),
            ('model without digest', ['models', 'mel'], {}, 'feature_origin_schema'),
            ('model digest upper case', ['models', 'mel', 'sha256'], 'A' * 64, 'feature_origin_schema'),
            ('missing runtime', ['runtime_identity'], None, 'feature_origin_schema'),
            ('empty runtime', ['runtime_identity'], {}, 'feature_origin_schema'),
            ('missing spellings', ['receipt_spellings'], None, 'feature_origin_schema'),
            ('blank receipt spelling', ['receipt_spellings', 'receipt_schema'], '', 'feature_origin_schema'),
            ('extra spelling', ['receipt_spellings', 'other'], 'x', 'feature_origin_schema'),
            ('missing projection', ['profile_projection'], None, 'feature_origin_schema'),
            ('blank projection identity', ['profile_projection', 'identity'], '', 'feature_origin_schema'),
            ('extra member', ['unexpected'], 1, 'feature_origin_schema'),
            ('missing evidence', ['evidence'], None, 'feature_origin_schema'),
            ('evidence without value', ['evidence', 'max_abs_embedding_difference'], None, 'feature_origin_evidence'),
            ('evidence text', ['evidence', 'max_abs_embedding_difference'], '0.00001', 'feature_origin_evidence'),
            ('evidence boolean', ['evidence', 'max_abs_embedding_difference'], True, 'feature_origin_evidence'),
            ('evidence negative', ['evidence', 'max_abs_embedding_difference'], -1e-9, 'feature_origin_evidence'),
            ('evidence not finite', ['evidence', 'max_abs_embedding_difference'], float('nan'), 'feature_origin_evidence'),
            ('no paired hops', ['evidence', 'paired_hops'], 0, 'feature_origin_evidence'),
            ('blank input', ['evidence', 'input'], ' ', 'feature_origin_evidence'),
            ('evidence without source', ['evidence', 'source'], None, 'feature_origin_evidence'),
            ('evidence source digest', ['evidence', 'source', 'sha256'], 'xyz', 'feature_origin_evidence'),
        ]
        for name, path, value, reason in rows:
            with self.subTest(name):
                self.assertEqual(self.reason(declaration=self.declaration(path, value)), reason)

    def test_a_declaration_that_is_not_an_object_is_refused(self):
        for value in ([], 'feature-origin', None):
            with self.subTest(value=value):
                self.assertEqual(self.reason(declaration=value), 'feature_origin_schema')

    def test_missing_or_malformed_handoff_binding_is_refused_by_name(self):
        rows = [('missing', ['handoff'], None), ('without path', ['handoff', 'path'], None),
                ('blank path', ['handoff', 'path'], ' '), ('without digest', ['handoff', 'sha256'], None),
                ('short digest', ['handoff', 'sha256'], 'a' * 63), ('not hexadecimal', ['handoff', 'sha256'], 'g' * 64),
                ('extra member', ['handoff', 'note'], 'x')]
        for name, path, value in rows:
            with self.subTest(name):
                self.assertEqual(self.reason(declaration=self.declaration(path, value)),
                                 'feature_origin_handoff_missing')

    def test_unknown_backend_kind_is_refused(self):
        self.assertEqual(self.reason(declaration=self.declaration(['backend_kind'], 'unregistered_gpu_kind'),
                                     origin=patch(valid_origin(self.document), ['backend', 'kind'], 'unregistered_gpu_kind')),
                         'feature_origin_unknown_kind')

    def test_a_cpu_store_cannot_be_declared_as_an_origin(self):
        # The frozen CPU kind and the synthetic kind are registered, but have no budget: not declarable,
        # whatever the origin block says.
        for kind in (CPU_KIND, SYNTHETIC_KIND):
            with self.subTest(kind=kind):
                self.assertEqual(self.reason(declaration=self.declaration(['backend_kind'], kind),
                                             origin=patch(valid_origin(self.document), ['backend', 'kind'], kind)),
                                 'feature_origin_kind_not_declarable')

    def test_a_registered_kind_without_a_budget_is_not_declarable(self):
        document = patch(shipped_document(), ['policy', 'backend_kinds'], [*self.document['policy']['backend_kinds'], 'other_kind'])
        profile = self.load(document)
        self.assertEqual(self.reason(declaration=self.declaration(['backend_kind'], 'other_kind'),
                                     origin=patch(valid_origin(document), ['backend', 'kind'], 'other_kind'),
                                     profile=profile), 'feature_origin_kind_not_declarable')

    def test_declaration_of_a_kind_other_than_the_runs_origin_is_mixed_kinds(self):
        for kind in (CPU_KIND, SYNTHETIC_KIND, 'unregistered_gpu_kind'):
            with self.subTest(origin_kind=kind):
                self.assertEqual(self.reason(origin=patch(valid_origin(self.document), ['backend', 'kind'], kind)),
                                 'feature_origin_mixed_kinds')
        self.assertEqual(self.reason(origin=patch(valid_origin(self.document), ['backend'], None)),
                         'feature_origin_mixed_kinds')

    def test_model_identities_must_equal_the_profiles(self):
        for role in ('mel', 'embedding'):
            with self.subTest(role=role):
                self.assertEqual(self.reason(declaration=self.declaration(['models', role, 'sha256'], sha('c'))),
                                 'feature_origin_model_mismatch')
        self.assertEqual(self.reason(declaration=self.declaration(['models', 'extra'], {'sha256': sha('c')})),
                         'feature_origin_model_mismatch')

    def test_runtime_identity_must_equal_the_runs_origin(self):
        self.assertEqual(self.reason(declaration=self.declaration(['runtime_identity', 'litert_version'], '2.4.0')),
                         'feature_origin_runtime_mismatch')
        self.assertEqual(self.reason(origin=patch(valid_origin(self.document),
                                                  ['receipt_identity', 'runtime_identity', 'python_version'], '3.12.3')),
                         'feature_origin_runtime_mismatch')
        self.assertEqual(self.reason(origin=patch(valid_origin(self.document), ['receipt_identity', 'runtime_identity'], None)),
                         'feature_origin_runtime_mismatch')

    def test_receipt_profile_digest_must_be_the_declared_projection_of_the_current_profile(self):
        self.assertEqual(self.reason(origin=patch(valid_origin(self.document),
                                                  ['receipt_identity', 'extraction_profile_sha256'], sha('d'))),
                         'feature_origin_profile_mismatch')
        self.assertEqual(self.reason(declaration=self.declaration(['profile_projection', 'identity'], 'isolated_other')),
                         'feature_origin_profile_mismatch')
        # Another frontend setting changes the recomputed digest, so the old store is refused.
        document = patch(shipped_document(), ['frontend', 'mel_offset'], 3.0)
        self.assertEqual(self.reason(profile=self.load(document)), 'feature_origin_profile_mismatch')

    def test_evidence_above_the_configured_budget_is_refused(self):
        budget = self.document['policy']['numerical_budgets'][GPU_KIND]['max_abs_embedding_difference']
        self.assertEqual(self.reason(declaration=self.declaration(['evidence', 'max_abs_embedding_difference'], budget * 2)),
                         'feature_origin_over_budget')
        # The budget itself is inside it.
        self.assertEqual(self.admit(declaration=self.declaration(['evidence', 'max_abs_embedding_difference'], budget))
                         .budget, budget)

    def test_the_budget_is_read_from_the_profile_not_from_the_code_or_the_declaration(self):
        for budget, expected in ((MEASURED_MAXIMUM_ABSOLUTE_DIFFERENCE / 2, 'feature_origin_over_budget'),
                                 (MEASURED_MAXIMUM_ABSOLUTE_DIFFERENCE * 3, None)):
            with self.subTest(budget=budget):
                document = patch(shipped_document(), ['policy', 'numerical_budgets', GPU_KIND,
                                                      'max_abs_embedding_difference'], budget)
                profile = self.load(document)
                if expected is None:
                    self.assertEqual(self.admit(profile=profile).budget, budget)
                else:
                    self.assertEqual(self.reason(profile=profile), expected)

    def test_the_declaration_carries_no_budget(self):
        self.assertEqual(self.reason(declaration=self.declaration(['budget'], 1.0)), 'feature_origin_schema')

    def test_receipt_of_another_kind_is_mixed_kinds_and_names_its_row(self):
        admitted = self.admit()
        require_declared_kind(admitted, {'backend_identity': {'kind': GPU_KIND}}, 'row-1')
        for metadata in ({'backend_identity': {'kind': CPU_KIND}}, {'backend_identity': {}}, {'backend_identity': None}, {}):
            with self.subTest(metadata=metadata):
                error = self.refusal(lambda: require_declared_kind(admitted, metadata, 'row-7'))
                self.assertEqual(str(error), 'feature_origin_mixed_kinds')
                self.assertEqual(error.__notes__, ['row row-7'])

    def test_file_binding_hashes_the_bytes_of_an_existing_file(self):
        path = Path(self.directory.name) / 'handoff.json'
        path.write_bytes(b'{"handoff": true}')
        self.assertEqual(file_binding(path), {'path': str(path), 'sha256': hashlib.sha256(b'{"handoff": true}').hexdigest()})


class ProfileBudgetConfigurationTest(ProfileCase):
    def test_budget_for_the_frozen_cpu_or_synthetic_kind_is_refused_by_the_profile(self):
        for kind in (CPU_KIND, SYNTHETIC_KIND):
            with self.subTest(kind=kind):
                document = patch(shipped_document(), ['policy', 'numerical_budgets', kind],
                                 {'max_abs_embedding_difference': 1.0})
                self.assertEqual(str(self.refusal(lambda: self.load(document))), 'profile_numerical_budget')

    def test_budget_for_an_unregistered_kind_is_refused_by_the_profile(self):
        document = patch(shipped_document(), ['policy', 'numerical_budgets', 'unregistered_gpu_kind'],
                         {'max_abs_embedding_difference': 1.0})
        self.assertEqual(str(self.refusal(lambda: self.load(document))), 'profile_numerical_budget')

    def test_budget_shape_is_validated_by_the_typed_profile_boundary(self):
        rows = [('missing table', ['policy', 'numerical_budgets'], None),
                ('zero', ['policy', 'numerical_budgets', GPU_KIND, 'max_abs_embedding_difference'], 0),
                ('negative', ['policy', 'numerical_budgets', GPU_KIND, 'max_abs_embedding_difference'], -1e-4),
                ('text', ['policy', 'numerical_budgets', GPU_KIND, 'max_abs_embedding_difference'], '1e-4'),
                ('no limit', ['policy', 'numerical_budgets', GPU_KIND], {})]
        for name, path, value in rows:
            with self.subTest(name):
                document = patch(shipped_document(), path, value)
                self.assertTrue(str(self.refusal(lambda: self.load(document))).startswith('metadata_schema'))

    def test_a_budget_change_changes_the_profile_fingerprint(self):
        tighter = patch(shipped_document(), ['policy', 'numerical_budgets', GPU_KIND,
                                             'max_abs_embedding_difference'], 5e-5)
        self.assertNotEqual(self.load(tighter).fingerprint, self.load(shipped_document()).fingerprint)


class IssuedRouteTest(unittest.TestCase):
    """The unchanged issued route with a declaration: only a valid declaration relaxes anything."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def scenario(self, *, declare=True, kind=GPU_KIND, plain=False):
        """The synthetic issued dataset, re-issued as a store of the declared GPU kind.

        With `plain` the dataset is returned as the synthetic scenario builds it (no re-issue).
        """
        from . import test_training_sample as infrastructure
        _, config, _ = bind_training(Path(tempfile.mkdtemp(dir=self.root)), CASE['all_selection'])
        if plain:
            return config
        dataset = Path(config['dataset']['root'])
        # The repository profile (frozen CPU kind, the GPU kind with its budget), as shipped.
        profile_path = Path(config['intake']['profiles']['path'])
        shutil.copyfile(SHIPPED_PROFILES, profile_path)
        document = shipped_document()
        config['intake']['profile_sha256'] = load_profile(profile_path, PROFILE).fingerprint
        origin = config['origin']
        origin['backend']['kind'] = kind
        origin['receipt_identity']['extraction_profile_sha256'] = recorded_profile_projection_sha256(document)
        index = json.loads(Path(config['cohort']['path']).read_bytes())
        index['origin'] = deepcopy(origin)
        infrastructure.write_json(config['cohort']['path'], index)
        config['storage']['view'] = deepcopy(config['cohort'])
        config['training_identity']['full_index_sha256'] = infrastructure.binding(config['cohort']['path'])['sha256']
        if declare:
            declaration = declaration_document(
                backend_kind=GPU_KIND, models=deepcopy(document['models']),
                runtime_identity=deepcopy(origin['receipt_identity']['runtime_identity']),
                receipt_spellings={'receipt_schema': RECORDED_RECEIPT_SCHEMA, 'identity_schema': RECORDED_IDENTITY_SCHEMA},
                profile_projection={'identity': RECORDED_PROFILE_IDENTITY},
                handoff={'path': 'handoff/origin-handoff.json', 'sha256': sha('a')},
                evidence={'max_abs_embedding_difference': MEASURED_MAXIMUM_ABSOLUTE_DIFFERENCE,
                          'paired_hops': 105, 'input': 'synthetic',
                          'source': {'path': 'qualification/actual-result.json', 'sha256': sha('b')}})
            self.write_declaration(config, declaration)
        seal_dataset(config)
        return config

    def write_declaration(self, config, declaration, name='feature-origin.json'):
        from . import test_training_sample as infrastructure
        path = Path(config['dataset']['root']) / name
        infrastructure.write_json(path, declaration)
        config['feature_origin'] = {'path': str(path)}
        return path

    def load(self, config):
        from ..issued_training import load_issued_training_metadata
        return load_issued_training_metadata(config)

    def reason(self, config):
        with self.assertRaises(IntakeError) as raised:
            self.load(config)
        return str(raised.exception)

    def declared(self, config):
        return json.loads(Path(config['feature_origin']['path']).read_bytes())

    def test_declared_store_loads_and_the_profile_keeps_its_frozen_cpu_kind(self):
        from ..issued_training import admit_issued_training_metadata
        config = self.scenario()
        plan = self.load(config)
        self.assertEqual(plan.profile.document['policy']['frozen_backend_kind'], CPU_KIND)
        self.assertEqual(plan.config['origin']['backend']['kind'], GPU_KIND)
        admitted = admit_issued_training_metadata(plan)
        self.assertEqual(admitted.config['feature_origin'], config['feature_origin'])

    def test_the_declaration_is_covered_by_the_dataset_digest(self):
        config = self.scenario()
        path = Path(config['feature_origin']['path'])
        declaration = self.declared(config)
        declaration['evidence']['paired_hops'] += 1
        path.write_text(json.dumps(declaration, sort_keys=True), encoding='utf-8')
        self.assertEqual(self.reason(config), 'start_dataset_drift')

    def test_the_declaration_must_lie_inside_the_dataset_directory(self):
        config = self.scenario()
        outside = self.root / 'outside-feature-origin.json'
        shutil.copyfile(config['feature_origin']['path'], outside)
        config['feature_origin'] = {'path': str(outside)}
        self.assertEqual(self.reason(config), 'start_dataset_membership')

    def test_the_binding_is_a_path_only(self):
        config = self.scenario()
        config['feature_origin']['sha256'] = sha('a')
        self.assertEqual(self.reason(config), 'start_config_schema')

    def test_a_declarable_kind_without_a_declaration_is_refused_by_name(self):
        config = self.scenario()
        del config['feature_origin']
        seal_dataset(config)
        self.assertEqual(self.reason(config), 'feature_origin_missing')

    def test_declaration_cannot_relabel_a_cpu_store(self):
        # The run's origin is the frozen CPU kind; the declaration still claims the GPU kind.
        config = self.scenario(kind=CPU_KIND)
        self.assertEqual(self.reason(config), 'feature_origin_mixed_kinds')
        # Declaring the CPU kind itself is not declarable (no budget).
        declaration = self.declared(config)
        declaration['backend_kind'] = CPU_KIND
        self.write_declaration(config, declaration)
        seal_dataset(config)
        self.assertEqual(self.reason(config), 'feature_origin_kind_not_declarable')

    def test_a_cpu_store_without_a_declaration_keeps_the_strict_profile_binding(self):
        config = self.scenario(declare=False, kind=CPU_KIND)
        seal_dataset(config)
        self.assertEqual(self.reason(config), 'sample_profile_binding')

    def test_refusals_of_the_declaration_surface_on_the_issued_route(self):
        rows = [('over budget', ['evidence', 'max_abs_embedding_difference'], 1.0, 'feature_origin_over_budget'),
                ('model', ['models', 'mel', 'sha256'], sha('c'), 'feature_origin_model_mismatch'),
                ('runtime', ['runtime_identity', 'python_version'], '3.0', 'feature_origin_runtime_mismatch'),
                ('projection', ['profile_projection', 'identity'], 'isolated_other', 'feature_origin_profile_mismatch'),
                ('handoff', ['handoff'], None, 'feature_origin_handoff_missing'),
                ('unknown kind', ['backend_kind'], 'unregistered_gpu_kind', 'feature_origin_unknown_kind')]
        for name, path, value, reason in rows:
            with self.subTest(name):
                config = self.scenario()
                self.write_declaration(config, patch(self.declared(config), path, value))
                seal_dataset(config)
                self.assertEqual(self.reason(config), reason)

    def receipt_of(self, config, *, declared):
        """First row and receipt of the store, rewritten as the existing store spells them."""
        index = json.loads(Path(config['cohort']['path']).read_bytes())
        row = deepcopy(index['rows'][0])
        receipt = json.loads((Path(config['transfer']['root']) / row['receipt']['relative']).read_bytes())
        if declared:
            metadata, identity = receipt['metadata'], receipt['metadata']['feature_identity']
            profile_sha256 = config['origin']['receipt_identity']['extraction_profile_sha256']
            receipt['schema'] = RECORDED_RECEIPT_SCHEMA
            identity['schema'] = RECORDED_IDENTITY_SCHEMA
            identity['profile_sha256'] = metadata['profile_sha256'] = profile_sha256
            metadata['backend_identity']['kind'] = GPU_KIND
            row['cache_key'] = metadata['cache_key'] = canonical(identity)
        return row, receipt

    def selected(self, plan, row, receipt):
        return _selected_receipt(plan, row, receipt)

    def test_receipt_in_the_declared_spelling_is_authenticated(self):
        config = self.scenario()
        plan = self.load(config)
        self.assertIsNone(self.selected(plan, *self.receipt_of(config, declared=True)))

    def test_only_the_declared_spellings_are_accepted(self):
        rows = [('receipt kind', ['schema'], 'feature-row-cache', 'start_config_schema'),
                ('identity kind', ['metadata', 'feature_identity', 'schema'], 'feature-object-identity',
                 'sample_receipt_identity')]
        for name, path, value, reason in rows:
            with self.subTest(name):
                config = self.scenario()
                plan = self.load(config)
                row, receipt = self.receipt_of(config, declared=True)
                patch(receipt, path, value)
                if path[-1] == 'schema' and path[0] == 'metadata':
                    # a changed identity spelling changes the key the row and receipt state
                    row['cache_key'] = receipt['metadata']['cache_key'] = canonical(receipt['metadata']['feature_identity'])
                error = self.refusal(lambda: self.selected(plan, row, receipt))
                self.assertEqual(str(error), reason)

    def refusal(self, operation):
        with self.assertRaises(IntakeError) as raised:
            operation()
        return raised.exception

    def test_receipt_of_another_backend_kind_names_the_row(self):
        config = self.scenario()
        plan = self.load(config)
        row, receipt = self.receipt_of(config, declared=True)
        patch(receipt, ['metadata', 'backend_identity', 'kind'], CPU_KIND)
        error = self.refusal(lambda: self.selected(plan, row, receipt))
        self.assertEqual(str(error), 'feature_origin_mixed_kinds')
        self.assertEqual(error.__notes__, ['row ' + row['id']])

    def test_receipt_runtime_identity_must_still_equal_the_origins(self):
        config = self.scenario()
        plan = self.load(config)
        row, receipt = self.receipt_of(config, declared=True)
        patch(receipt, ['metadata', 'feature_identity', 'runtime_identity', 'python_version'], 'other')
        row['cache_key'] = receipt['metadata']['cache_key'] = canonical(receipt['metadata']['feature_identity'])
        self.assertEqual(str(self.refusal(lambda: self.selected(plan, row, receipt))), 'sample_receipt_identity')

    def test_legacy_spellings_are_refused_without_a_declaration(self):
        # A run without a declaration: the strict route, current spellings only.
        plain = self.scenario(plain=True)
        plan = self.load(plain)
        row, receipt = self.receipt_of(plain, declared=False)
        self.assertIsNone(self.selected(plan, row, receipt))
        legacy_receipt = patch(deepcopy(receipt), ['schema'], RECORDED_RECEIPT_SCHEMA)
        self.assertEqual(str(self.refusal(lambda: self.selected(plan, row, legacy_receipt))), 'start_config_schema')
        legacy_identity = deepcopy(receipt)
        patch(legacy_identity, ['metadata', 'feature_identity', 'schema'], RECORDED_IDENTITY_SCHEMA)
        legacy_row = deepcopy(row)
        legacy_row['cache_key'] = legacy_identity['metadata']['cache_key'] = canonical(
            legacy_identity['metadata']['feature_identity'])
        self.assertEqual(str(self.refusal(lambda: self.selected(plan, legacy_row, legacy_identity))),
                         'sample_receipt_identity')
        self.assertNotIn('feature_origin', plain)


if __name__ == '__main__':
    unittest.main()
