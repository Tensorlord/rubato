"""Verify-once issued-index TRAIN reading: per-batch work, re-open reuse and kept checks.

Expected bounds and refusals come from the verify-once case builder; delivered
payloads are checked against the fixture tensor grammar and the stored digests
produced by the baseline reader, never by this reader.
"""

from contextlib import ExitStack, closing
import builtins
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from . import issued_reader_test_config as sizes
    from .issued_reader_cases import digest_scenario, prefetch_scenario, verify_once_case
    from .mapping_cache_test_config import VERIFY_ONCE_PROFILES
except ImportError:
    import issued_reader_test_config as sizes
    from issued_reader_cases import digest_scenario, prefetch_scenario, verify_once_case
    from mapping_cache_test_config import VERIFY_ONCE_PROFILES


FIXTURES = Path(__file__).with_name('fixtures')
CASE = verify_once_case()
# Golden of the baseline reader's delivered batches; its cases name the scenarios they ran on.
DIGESTS = json.loads((FIXTURES / 'reader-batch-digests.json').read_bytes())


def bind_reader_scenario(directory, scenario):
    """Bind a synthetic issued-index plan whose source closure includes the prefetch inputs."""
    from . import test_issued_training as infrastructure
    from . import test_training_sample as binding

    with patch.object(infrastructure, 'CASE', scenario):
        path, config, source = infrastructure.bind_training(Path(directory), scenario[CASE['selection']])
    binding.write_json(path, config)
    return path, config, source


KEPT_MAPPED = 'kept-mapped'
FORMER_LIMITS = 'lru-count-eviction'


def run_driver(action, *arguments, scenario=None, mapping_cache='verify_once'):
    with tempfile.TemporaryDirectory() as directory:
        path, config, source = bind_reader_scenario(directory, scenario or prefetch_scenario())
        result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--driver',
                                 str(path), action, mapping_cache, *arguments], cwd=source, capture_output=True,
                                timeout=CASE['timeout_seconds'])
        if result.returncode != 0:
            raise AssertionError(result.stderr.decode())
        return json.loads(result.stdout)


class VerifyOnceReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.budget = run_driver('budget')

    def test_verified_deliveries_make_no_path_or_verification_calls(self):
        budget = CASE['call_budget']
        first = self.budget['first_epoch'][0]
        # Valid counterpart: the counters do observe the cold first verification.
        self.assertGreaterEqual(first['stat_calls'], budget['first_delivered_batch_minimum_stat_calls'])
        self.assertEqual(first['receipt_parses'], budget['first_delivered_batch_receipt_parses'])
        measured = self.budget['measured_epoch']
        self.assertEqual(len(measured), CASE['expected']['measured_epoch_deliveries'])
        for delivery in measured:
            for key, value in budget['measured_delivered_batch'].items():
                self.assertEqual(delivery[key], value, key)

    def test_reopen_after_eviction_reuses_first_verification(self):
        measured = self.budget['measured_epoch']
        self.assertGreaterEqual(sum(delivery['mappings'] for delivery in measured),
                                CASE['call_budget']['minimum_measured_epoch_mappings'])
        for delivery in measured:
            self.assertEqual(delivery['receipt_parses'], CASE['expected']['zero'])
            self.assertEqual(delivery['finite_scans'], CASE['expected']['zero'])
            self.assertEqual(delivery['opens_outside_mapping'], CASE['expected']['zero'])
        self.assertTrue(self.budget['payload_oracle'])
        self.assertTrue(self.budget['all_mappings_closed'])

    def test_pair_changed_before_first_open_is_refused(self):
        report = run_driver('change-before-first-open')
        self.assertEqual(report['delivery_refusal'], CASE['expected']['pair_refusal'])
        self.assertEqual(report['deliveries'], CASE['expected']['zero'])

    def test_change_after_first_verification_is_refused_at_close_not_mid_run(self):
        report = run_driver('change-after-verification')
        self.assertIsNone(report['delivery_refusal'])
        self.assertEqual(report['deliveries'], CASE['expected']['measured_epoch_deliveries'])
        self.assertEqual(report['close_refusal'], CASE['expected']['pair_refusal'])

    def test_custody_is_checked_at_start(self):
        report = run_driver('custody-at-start')
        self.assertEqual(report['entry_refusal'], CASE['expected']['custody_refusal'])
        self.assertEqual(report['deliveries'], CASE['expected']['zero'])

    def test_custody_change_during_run_is_refused_at_close(self):
        report = run_driver('custody-at-close')
        self.assertIsNone(report['delivery_refusal'])
        self.assertEqual(report['deliveries'], CASE['expected']['measured_epoch_deliveries'])
        self.assertEqual(report['close_refusal'], CASE['expected']['custody_refusal'])

    def test_delivered_batches_match_baseline_reader_digests(self):
        for case in DIGESTS['cases']:
            with self.subTest(case=case['name']):
                self.assertEqual(case['mapping_cache'], VERIFY_ONCE_PROFILES[case['name']])
                report = run_driver('digests', case['name'], mapping_cache=case['name'],
                                    scenario=digest_scenario(case['scenario_fixture'], case['producer_fixture']))
                self.assertEqual([row['size'] for row in report['batches']], case['expected_batch_sizes'])
                self.assertEqual(report['distinct_records'], case['expected_distinct_records'])
                self.assertEqual(report['batches'], case['batches'])


def kept_mapped_scenario():
    case = next(row for row in DIGESTS['cases'] if row['name'] == KEPT_MAPPED)
    return case, digest_scenario(case['scenario_fixture'], case['producer_fixture'])


class KeptMappedReaderTests(unittest.TestCase):
    """Every opened record stays mapped; the batches are those of the former LRU reader."""

    @classmethod
    def setUpClass(cls):
        cls.case, cls.scenario = kept_mapped_scenario()

    def run_kept(self, action, mapping_cache=KEPT_MAPPED, *arguments):
        return run_driver(action, *arguments, scenario=self.scenario, mapping_cache=mapping_cache)

    def test_scenario_is_larger_than_the_former_open_pair_limit(self):
        former = VERIFY_ONCE_PROFILES[FORMER_LIMITS]['maximum_open_pairs']
        self.assertGreater(self.case['expected_distinct_records'], former)

    def test_production_limits_keep_every_opened_pair_mapped_and_never_reopen(self):
        report = self.run_kept('reopen-count')
        self.assertEqual(report['distinct_records'], self.case['expected_distinct_records'])
        # Independent count of np.load mappings per path, not the reader's own counters.
        self.assertEqual(report['reopens_by_epoch'], [sizes.NO_REOPENS] * len(self.case['epochs']))
        self.assertEqual(report['mappings'], report['distinct_paths'])
        self.assertEqual(report['io']['reopens'], sizes.NO_REOPENS)
        self.assertEqual(report['io']['evictions'], sizes.NO_REOPENS)
        self.assertEqual(report['io']['peak_open_pairs'], report['distinct_records'])
        self.assertTrue(report['all_mappings_closed'])

    def test_mapped_bytes_and_retained_heap_stay_within_the_stated_bound(self):
        report = self.run_kept('reopen-count')
        self.assertEqual(report['io']['peak_mapped_bytes'], report['mapped_array_bytes'])
        self.assertLessEqual(report['io']['peak_mapped_bytes'], report['limits']['maximum_mapped_bytes'])
        per_record = max(report['heap_bytes_by_epoch']) / report['distinct_records']
        self.assertLessEqual(per_record, sizes.HEAP_BYTES_PER_RECORD_LIMIT)
        # Retained heap is the ledger of opened records: later epochs add only new records.
        self.assertLessEqual(report['heap_bytes_by_epoch'][-1] - report['heap_bytes_by_epoch'][0],
                             sizes.HEAP_BYTES_PER_RECORD_LIMIT * report['distinct_records'])

    def test_memory_bound_holds_for_the_accepted_store_on_the_vm(self):
        limits = run_driver('limits')
        store_bytes = sizes.STORE_ARRAY_BYTES + sizes.STORE_RECORDS * sizes.NPY_HEADER_BYTES_PER_RECORD
        heap = sizes.STORE_RECORDS * sizes.HEAP_BYTES_PER_RECORD_LIMIT
        self.assertGreaterEqual(limits['maximum_mapped_bytes'], store_bytes)
        self.assertGreaterEqual(limits['maximum_open_pairs'], sizes.STORE_RECORDS)
        self.assertLessEqual(limits['maximum_mapped_bytes'] + heap + sizes.RUNTIME_RESERVE_BYTES,
                             sizes.VM_MEMORY_BYTES)

    def test_restoring_the_former_limits_makes_the_reopen_check_fail(self):
        # Mutation counterpart: with the former 128-pair limit the same check sees reopens.
        report = self.run_kept('reopen-count', FORMER_LIMITS)
        self.assertGreater(report['io']['reopens'], sizes.NO_REOPENS)
        self.assertNotEqual(report['mappings'], report['distinct_paths'])
        self.assertTrue(any(report['reopens_by_epoch']))

    def test_file_handle_limit_is_raised_when_the_hard_limit_allows_it(self):
        report = self.run_kept('handle-limit', KEPT_MAPPED, str(sizes.HANDLE_SOFT_LIMIT),
                               str(sizes.HANDLE_HARD_LIMIT_HIGH))
        needed = report['records_in_plan'] + report['handle_reserve']
        self.assertEqual(report['setrlimit_calls'], [[needed, sizes.HANDLE_HARD_LIMIT_HIGH]])
        self.assertEqual(report['io']['evictions'], sizes.NO_REOPENS)
        self.assertEqual(report['batches'], self.case['batches'])

    def test_low_hard_limit_falls_back_to_eviction_with_identical_batches(self):
        report = self.run_kept('handle-limit', KEPT_MAPPED, str(sizes.HANDLE_SOFT_LIMIT),
                               str(sizes.HANDLE_HARD_LIMIT_LOW))
        capacity = sizes.HANDLE_HARD_LIMIT_LOW - report['handle_reserve']
        self.assertEqual(report['setrlimit_calls'],
                         [[sizes.HANDLE_HARD_LIMIT_LOW, sizes.HANDLE_HARD_LIMIT_LOW]])
        self.assertLessEqual(report['io']['peak_open_pairs'], capacity)
        self.assertGreater(report['io']['evictions'], sizes.NO_REOPENS)
        self.assertEqual(report['batches'], self.case['batches'])

    def test_sufficient_handle_limit_is_left_alone(self):
        report = self.run_kept('handle-limit', KEPT_MAPPED, str(sizes.HANDLE_HARD_LIMIT_HIGH),
                               str(sizes.HANDLE_HARD_LIMIT_HIGH))
        self.assertEqual(report['setrlimit_calls'], [])
        self.assertEqual(report['io']['evictions'], sizes.NO_REOPENS)


class PathCheckTests(unittest.TestCase):
    """Directories on the pair paths are checked once per run, and a link or swap there is still refused."""

    def test_each_directory_on_the_pair_paths_is_checked_once_per_phase(self):
        expected = CASE['path_checks']
        report = run_driver('path-checks')
        # Valid counterpart: every record of the plan was opened for the first time in the counted epoch.
        self.assertGreater(report['records'], 1)
        self.assertEqual(report['first_opens'], report['records'])
        first = report['first_epoch']
        self.assertTrue(first['directories'])
        for directory, count in first['directories'].items():
            self.assertLessEqual(count, expected['directory_checks_per_phase'], directory)
        for path, count in first['files'].items():
            self.assertGreater(count, CASE['expected']['zero'], path)
            self.assertLessEqual(count, expected['file_checks_per_first_open'], path)
        # At close the root and its ancestors are also in the bound-metadata sweep, which checks them on
        # its own; the directories below the root belong to the pair paths only.
        close = report['close']
        self.assertTrue(close['directories_below_root'])
        for directory, count in close['directories_below_root'].items():
            self.assertEqual(count, expected['directory_checks_per_phase'], directory)
        for path, count in close['files'].items():
            self.assertEqual(count, expected['file_checks_at_close'], path)

    def test_a_link_or_a_swapped_directory_on_the_path_is_refused(self):
        for name, change in CASE['directory_changes'].items():
            with self.subTest(change=name):
                report = run_driver('directory-change', name)
                self.assertEqual(report['delivery_refusal'], change['delivery_refusal'])
                self.assertEqual(report['close_refusal'], change['close_refusal'])
                if change['delivery_refusal'] is None:
                    self.assertEqual(report['deliveries'], CASE['expected']['measured_epoch_deliveries'])
                else:
                    self.assertEqual(report['deliveries'], CASE['expected']['zero'])


def path_checks_driver(plan, config):
    """Count stat and lstat calls on every pair file and directory of its path, per source phase."""
    from tool.personal_wake_word.training_data import PersonalTrainingSource

    def key(path):
        return os.path.normcase(os.fspath(path))

    root = Path(config['transfer']['root']).resolve()
    files = {key(root / row[role]['relative']) for row in plan.rows for role in ('array', 'receipt')}
    directories = {key(parent) for path in files for parent in Path(path).parents}
    below_root = {directory for directory in directories
                  if Path(directory) != root and Path(directory).is_relative_to(root)}
    phase, calls = ['load'], {}

    def recorded(function):
        def wrapper(path, *args, **kwargs):
            if isinstance(path, (str, os.PathLike)):
                name = (phase[0], key(path))
                calls[name] = calls.get(name, 0) + 1
            return function(path, *args, **kwargs)
        return wrapper

    with patch.object(os, 'stat', recorded(os.stat)), patch.object(os, 'lstat', recorded(os.lstat)):
        source = PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
        phase[0] = 'entry'
        source.__enter__()
        phase[0] = 'first_epoch'
        with closing(source.batches(CASE['first_verification_epoch'])) as batches:
            for _ in batches:
                pass
        first_opens = len(source.touched)
        phase[0] = 'close'
        source.close()

    def counts(name, paths):
        return {path: calls.get((name, path), 0) for path in sorted(paths)}

    return {'records': len(plan.rows), 'first_opens': first_opens,
            'first_epoch': {'directories': counts('first_epoch', directories),
                            'files': counts('first_epoch', files)},
            'close': {'directories_below_root': counts('close', below_root), 'files': counts('close', files)}}


def _directory_link(link, target):
    """A directory link that needs no privilege: a junction on Windows, a symbolic link elsewhere."""
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def directory_change_driver(plan, config, name):
    """Replace a directory on the pair paths after source entry, then read one epoch and close."""
    from tool.personal_wake_word.training_data import PersonalTrainingSource

    change = CASE['directory_changes'][name]
    root = Path(config['transfer']['root'])
    first_pair = root / plan.rows[0]['array']['relative']
    directory = root if change['target'] == 'root' else first_pair.parent
    source = PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
    source.__enter__()
    moved = directory.with_name(directory.name + '-moved')
    os.rename(directory, moved)
    if change['change'] == 'link':
        _directory_link(directory, moved)
    else:
        directory.mkdir()
        for child in moved.iterdir():
            os.rename(child, directory / child.name)
    delivered = []

    def deliver():
        with closing(source.batches(CASE['first_verification_epoch'])) as batches:
            delivered.extend(batches)

    report = {'delivery_refusal': _refusal(deliver)}
    report.update(deliveries=len(delivered), close_refusal=_refusal(source.close))
    return report


def _payload_matches(delivery, tensors, rows):
    for position, draw in enumerate(delivery.draws):
        tensor = tensors[draw.row_id]
        expected = np.full(tensor['shape'][1:], tensor['position_fill_offset'] + draw.position, dtype=tensor['dtype'])
        if not np.array_equal(delivery.batch.features[position], expected):
            return False
        if delivery.batch.labels[position] != rows[draw.row_id]['label']:
            return False
    return True


def _change_pair(cache, plan, change):
    row = next(row for row in plan.rows if row['id'] == change['row'])
    with builtins.open(cache / row[change['role']]['relative'], 'r+b') as stream:
        stream.seek(change['offset'], os.SEEK_END)
        value = stream.read(1)
        stream.seek(change['offset'], os.SEEK_END)
        stream.write(bytes([value[0] ^ change['xor']]))


def _refusal(operation):
    try:
        operation()
    except Exception as error:
        return str(error)
    return None


def driver():
    path, action, mapping_profile = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    config = json.loads(path.read_bytes())
    sys.path.insert(0, config['source']['root'])
    from tool.personal_wake_word.training_config import load_start_plan
    from tool.personal_wake_word.training_data import PersonalTrainingSource
    from tool.personal_wake_word import issued_training as issued
    from tool.personal_wake_word import training_sample as sample

    if action == 'limits':
        print(json.dumps({key: issued.MAPPING_CACHE_LIMITS[key] for key in ('maximum_open_pairs', 'maximum_mapped_bytes')}))
        return
    if VERIFY_ONCE_PROFILES[mapping_profile] is not None:
        issued.MAPPING_CACHE_LIMITS = VERIFY_ONCE_PROFILES[mapping_profile]

    cache = Path(config['transfer']['root'])
    custody = dict(config['transfer']['custody'])
    counts = {'stat_calls': 0, 'realpath_calls': 0, 'directory_listings': 0, 'opens_outside_mapping': 0,
              'custody_observations': 0, 'receipt_parses': 0, 'finite_scans': 0, 'mappings': 0}
    mapping_depth = [0]
    mappings = []
    real = {'stat': os.stat, 'lstat': os.lstat, 'realpath': os.path.realpath, 'listdir': os.listdir,
                'scandir': os.scandir, 'open': builtins.open, 'io_open': io.open, 'loads': json.loads,
                'load': np.load, 'isfinite': np.isfinite, 'import': builtins.__import__}

    def counted(key, function):
        def wrapper(*args, **kwargs):
            if not mapping_depth[0]:
                counts[key] += 1
            return function(*args, **kwargs)
        return wrapper

    def observed_load(*args, **kwargs):
        mapping_depth[0] += 1
        try:
            value = real['load'](*args, **kwargs)
        finally:
            mapping_depth[0] -= 1
        if isinstance(value, np.memmap):
            counts['mappings'] += 1
            mappings.append(value)
        return value

    def observed_loads(value, *args, **kwargs):
        document = real['loads'](value, *args, **kwargs)
        if isinstance(document, dict) and document.get('schema') == 'feature-row-cache':
            counts['receipt_parses'] += 1
        return document

    def observed_finite(value, *args, **kwargs):
        if isinstance(value, np.memmap):
            counts['finite_scans'] += 1
        return real['isfinite'](value, *args, **kwargs)

    def observe_custody(plan):
        counts['custody_observations'] += 1
        return dict(custody)

    def guard_import(name, *args, **kwargs):
        assert name.split('.')[0] not in CASE['forbidden_imports'], 'model_or_media_import'
        return real['import'](name, *args, **kwargs)

    report = {}
    with ExitStack() as scope:
        scope.enter_context(patch.object(sample, 'observe_custody', side_effect=observe_custody))
        plan = load_start_plan(path)
        rows = {row['id']: row for row in plan.rows}
        if action == 'digests':
            report = digests_driver(plan, config, sys.argv[5], rows)
            print(json.dumps(report))
            return
        if action == 'reopen-count':
            print(json.dumps(reopen_count_driver(plan, config, rows)))
            return
        if action == 'handle-limit':
            print(json.dumps(handle_limit_driver(plan, config, rows, int(sys.argv[5]), int(sys.argv[6]))))
            return
        if action == 'path-checks':
            print(json.dumps(path_checks_driver(plan, config)))
            return
        if action == 'directory-change':
            print(json.dumps(directory_change_driver(plan, config, sys.argv[5])))
            return
        tensors = {row['id']: row['tensor'] for row in prefetch_scenario()['producer']['rows']}
        scope.enter_context(patch.object(os, 'stat', counted('stat_calls', real['stat'])))
        scope.enter_context(patch.object(os, 'lstat', counted('stat_calls', real['lstat'])))
        scope.enter_context(patch.object(os.path, 'realpath', counted('realpath_calls', real['realpath'])))
        scope.enter_context(patch.object(os, 'listdir', counted('directory_listings', real['listdir'])))
        scope.enter_context(patch.object(os, 'scandir', counted('directory_listings', real['scandir'])))
        scope.enter_context(patch.object(builtins, 'open', counted('opens_outside_mapping', real['open'])))
        scope.enter_context(patch.object(io, 'open', counted('opens_outside_mapping', real['io_open'])))
        scope.enter_context(patch.object(np, 'load', side_effect=observed_load))
        scope.enter_context(patch.object(np, 'isfinite', side_effect=observed_finite))
        scope.enter_context(patch.object(json, 'loads', side_effect=observed_loads))
        scope.enter_context(patch.object(builtins, '__import__', side_effect=guard_import))
        source = PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
        if action == 'custody-at-start':
            custody[CASE['custody_change']['field']] = CASE['custody_change']['value']
            refusal = _refusal(source.__enter__)
            print(json.dumps({'entry_refusal': refusal, 'deliveries': 0}))
            return
        payload_ok = True

        def deliver(epoch):
            nonlocal payload_ok
            measured = []
            with closing(source.batches(epoch)) as batches:
                while True:
                    before = dict(counts)
                    try:
                        delivery = next(batches)
                    except StopIteration:
                        break
                    for _ in range(CASE['validations_per_delivery']):
                        source.revalidate_delivery(delivery)
                    measured.append({key: counts[key] - before[key] for key in counts})
                    payload_ok = payload_ok and _payload_matches(delivery, tensors, rows)
            return measured

        with source:
            if action == 'change-before-first-open':
                _change_pair(cache, plan, CASE['pair_change'])
                failure = _refusal(lambda: report.setdefault('first', deliver(CASE['first_verification_epoch'])))
                print(json.dumps({'delivery_refusal': failure, 'deliveries': len(report.get('first', []))}))
                source.close()
                return
            first = deliver(CASE['first_verification_epoch'])
            if action == 'budget':
                measured = deliver(CASE['measured_epoch'])
                report = {'first_epoch': first, 'measured_epoch': measured, 'payload_oracle': payload_ok}
            else:
                if action == 'change-after-verification':
                    _change_pair(cache, plan, CASE['pair_change'])
                else:
                    custody[CASE['custody_change']['field']] = CASE['custody_change']['value']
                delivered = []
                report['delivery_refusal'] = _refusal(
                    lambda: delivered.extend(deliver(CASE['measured_epoch'])))
                report['deliveries'] = len(delivered)
                report['close_refusal'] = _refusal(source.close)
    report['all_mappings_closed'] = all(mapped._mmap.closed for mapped in mappings)
    print(json.dumps(report))


def reopen_count_driver(plan, config, rows):
    """Read the kept-mapped case's epochs and count mappings per path independently of the reader."""
    import tracemalloc
    from tool.personal_wake_word.training_data import PersonalTrainingSource
    from tool.personal_wake_word import issued_training as issued

    case = next(row for row in DIGESTS['cases'] if row['name'] == KEPT_MAPPED)
    paths, mappings = [], []
    real_load = np.load

    def observed_load(*args, **kwargs):
        value = real_load(*args, **kwargs)
        if isinstance(value, np.memmap):
            paths.append(str(args[0]))
            mappings.append(value)
        return value

    reopens_by_epoch, heap_by_epoch, touched = [], [], set()
    tracemalloc.start()
    with patch.object(np, 'load', side_effect=observed_load):
        source = PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
        with source:
            baseline = tracemalloc.get_traced_memory()[0]
            for epoch in case['epochs']:
                with closing(source.batches(epoch)) as batches:
                    for delivery in batches:
                        touched.update(draw.row_id for draw in delivery.draws)
                reopens_by_epoch.append(len(paths) - len(set(paths)))
                heap_by_epoch.append(tracemalloc.get_traced_memory()[0] - baseline)
            io = {key: value for key, value in source.io.items() if key != 'opened_pairs'}
    tracemalloc.stop()
    return {'distinct_records': len(touched), 'mappings': len(paths), 'distinct_paths': len(set(paths)),
            'reopens_by_epoch': reopens_by_epoch, 'heap_bytes_by_epoch': heap_by_epoch, 'io': io,
            'mapped_array_bytes': sum(rows[row_id]['array']['bytes'] for row_id in touched),
            'limits': dict(issued.MAPPING_CACHE_LIMITS),
            'all_mappings_closed': all(mapped._mmap.closed for mapped in mappings)}


class FakeResource:
    """Stand-in for the POSIX resource module with a scripted file-handle limit."""
    RLIMIT_NOFILE = 7
    RLIM_INFINITY = -1

    def __init__(self, soft, hard):
        self.limit, self.calls = (soft, hard), []

    def getrlimit(self, kind):
        assert kind == self.RLIMIT_NOFILE
        return self.limit

    def setrlimit(self, kind, limit):
        assert kind == self.RLIMIT_NOFILE
        self.calls.append(list(limit))
        self.limit = tuple(limit)


def handle_limit_driver(plan, config, rows, soft, hard):
    from tool.personal_wake_word import issued_training as issued

    fake = FakeResource(soft, hard)
    holder = {}
    with patch.object(issued, 'resource', fake):
        report = digests_driver(plan, config, KEPT_MAPPED, rows, holder)
    report.update(setrlimit_calls=fake.calls, handle_reserve=issued.FILE_HANDLE_RESERVE,
                  records_in_plan=len(rows),
                  io={key: value for key, value in holder['source'].io.items() if key != 'opened_pairs'})
    return report


def digests_driver(plan, config, name, rows, holder=None):
    """Drive the real reader through the prefetcher like the digest producer did."""
    from tool.personal_wake_word.training_data import PersonalTrainingSource
    from tool.personal_wake_word.training_prefetch import PrefetchedTrainingSource

    case = next(row for row in DIGESTS['cases'] if row['name'] == name)

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    batches_out = []
    holder = {} if holder is None else holder

    def factory():
        holder['source'] = PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
        return holder['source']

    prefetched = PrefetchedTrainingSource(factory, policy=DIGESTS['prefetch_policy'])
    with prefetched:
        for epoch in case['epochs']:
            with closing(prefetched.batches(epoch)) as batches:
                for delivery in batches:
                    for _ in range(DIGESTS['dispatcher_validations_per_delivery']):
                        prefetched.revalidate_delivery(delivery)
                    batch = delivery.batch
                    batches_out.append({
                        'epoch': epoch, 'size': len(delivery.draws),
                        'draws': [[draw.row_id, draw.position, draw.emitted_end, draw.label,
                                   draw.record_probability, draw.window_probability] for draw in delivery.draws],
                        'features_sha256': sha(batch.features.tobytes()),
                        'labels_sha256': sha(batch.labels.tobytes()),
                        'weights_sha256': sha(batch.weights.tobytes()),
                        'groups_sha256': sha(json.dumps(list(batch.groups)).encode())})
                    prefetched.release_delivery(delivery)
    return {'batches': batches_out,
            'distinct_records': len({draw[0] for row in batches_out for draw in row['draws']})}


if __name__ == '__main__':
    if '--driver' in sys.argv:
        driver()
    else:
        unittest.main()
