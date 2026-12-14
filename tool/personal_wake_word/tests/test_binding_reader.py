"""Raw binding allocation, framing and refusal precedence at the public boundary."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

from ..training_config import read_binding
from ..intake.profile import IntakeError, parse_metadata
from .binding_test_config import (ALLOCATION_LIMIT, ALLOCATION_PEAK_LIMIT,
                                  EXACT_LIMIT, GROWTH_LIMIT, NORMAL_LIMIT, OVERESTIMATED_STAT_BYTES)


def binding_case(name, **changes):
    """An authenticated empty object, optionally changed at one boundary."""
    case = {
        'name': name, 'initial_utf8': '{}', 'limit_bytes': NORMAL_LIMIT,
        'expected_value': {}, 'expected_reason': None,
        'expected_parser_inputs': ['{}'], 'mutation_after_read': None,
        'mutation_mode': 'ab', 'mutation_utf8': '', 'reported_stat_bytes': None,
    }
    case.update(changes)
    # A mismatched binding names the independent original bytes.
    bound = case.pop('bound_utf8', case['initial_utf8'])
    case['binding_sha256'] = hashlib.sha256(bound.encode('utf-8')).hexdigest()
    return case


BINDING_CASES = (
    binding_case('exact_cap_valid',
        limit_bytes=EXACT_LIMIT),
    binding_case('cap_plus_one_wrong_hash',
        initial_utf8='{} ',
        bound_utf8='{}',
        limit_bytes=EXACT_LIMIT,
        expected_value=None,
        expected_reason='start_metadata_budget',
        expected_parser_inputs=[]),
    binding_case('cap_plus_one_invalid_prefix',
        initial_utf8='xxx',
        bound_utf8='{}',
        limit_bytes=EXACT_LIMIT,
        expected_value=None,
        expected_reason='start_metadata_budget',
        expected_parser_inputs=[]),
    binding_case('same_size_drift',
        initial_utf8='{"a":2}',
        bound_utf8='{"a":1}',
        expected_value=None,
        expected_reason='start_binding_drift',
        expected_parser_inputs=[]),
    binding_case('under_cap_invalid_wrong_hash',
        initial_utf8='x',
        bound_utf8='{}',
        expected_value=None,
        expected_reason='start_binding_drift',
        expected_parser_inputs=[]),
    binding_case('duplicate_member',
        initial_utf8='{"a":1,"a":2}',
        expected_value=None,
        expected_reason='metadata_json',
        expected_parser_inputs=['{"a":1,"a":2}']),
    binding_case('nonfinite_number',
        initial_utf8='{"a":NaN}',
        expected_value=None,
        expected_reason='metadata_json',
        expected_parser_inputs=['{"a":NaN}']),
    binding_case('empty_own_hash',
        initial_utf8='',
        expected_value=None,
        expected_reason='metadata_json',
        expected_parser_inputs=['']),
    binding_case('empty_original_hash',
        initial_utf8='',
        bound_utf8='{}',
        expected_value=None,
        expected_reason='start_binding_drift',
        expected_parser_inputs=[]),
    binding_case('truncated_original_hash',
        initial_utf8='{"a":',
        bound_utf8='{"a":1}',
        expected_value=None,
        expected_reason='start_binding_drift',
        expected_parser_inputs=[]),
    binding_case('truncated_own_hash',
        initial_utf8='{"a":',
        expected_value=None,
        expected_reason='metadata_json',
        expected_parser_inputs=['{"a":']),
    binding_case('multiline_lf',
        initial_utf8='{\n"a":1\n}',
        expected_value={'a': 1},
        expected_parser_inputs=['{\n"a":1\n}']),
    binding_case('multiline_crlf',
        initial_utf8='{\r\n"a":1\r\n}',
        expected_value={'a': 1},
        expected_parser_inputs=['{\r\n"a":1\r\n}']),
    binding_case('trailing_lf',
        initial_utf8='{}\n',
        expected_parser_inputs=['{}\n']),
    binding_case('no_final_lf',
        initial_utf8='{"a":1}',
        expected_value={'a': 1},
        expected_parser_inputs=['{"a":1}']),
    binding_case('growth_over_budget_valid_prefix',
        initial_utf8='{}\n',
        limit_bytes=GROWTH_LIMIT,
        expected_value=None,
        expected_reason='start_metadata_budget',
        expected_parser_inputs=[],
        mutation_after_read=1,
        mutation_utf8='12345678',
        reported_stat_bytes=len('{}\n'.encode())),
    binding_case('growth_over_budget_invalid_prefix',
        initial_utf8='x\n',
        bound_utf8='{}',
        limit_bytes=GROWTH_LIMIT,
        expected_value=None,
        expected_reason='start_metadata_budget',
        expected_parser_inputs=[],
        mutation_after_read=1,
        mutation_utf8='xxxxxxxx',
        reported_stat_bytes=len('x\n'.encode())),
    binding_case('growth_under_budget_complete_document',
        initial_utf8='{\n',
        bound_utf8='{\n"a":1}',
        expected_value={'a': 1},
        expected_parser_inputs=['{\n"a":1}'],
        mutation_after_read=1,
        mutation_utf8='"a":1}',
        reported_stat_bytes=len('{\n'.encode())),
    binding_case('truncate_opened_file_original_hash',
        initial_utf8='{"a":1}',
        expected_value=None,
        expected_reason='start_binding_drift',
        expected_parser_inputs=[],
        mutation_after_read=0,
        mutation_mode='wb',
        mutation_utf8='{"a":',
        reported_stat_bytes=len('{"a":1}'.encode())),
    binding_case('truncate_opened_file_own_hash',
        initial_utf8='{"a":1}',
        bound_utf8='{"a":',
        expected_value=None,
        expected_reason='metadata_json',
        expected_parser_inputs=['{"a":'],
        mutation_after_read=0,
        mutation_mode='wb',
        mutation_utf8='{"a":',
        reported_stat_bytes=len('{"a":1}'.encode())),
    binding_case('adversarial_stat_same_length_drift',
        initial_utf8='{"a":2}',
        bound_utf8='{"a":1}',
        expected_value=None,
        expected_reason='start_binding_drift',
        expected_parser_inputs=[],
        reported_stat_bytes=len('{"a":1}'.encode())),
    binding_case('adversarial_stat_oversize_hint_valid_bytes',
        reported_stat_bytes=OVERESTIMATED_STAT_BYTES),
    binding_case('adversarial_stat_underreported_oversize',
        initial_utf8='xxx',
        bound_utf8='{}',
        limit_bytes=EXACT_LIMIT,
        expected_value=None,
        expected_reason='start_metadata_budget',
        expected_parser_inputs=[],
        reported_stat_bytes=EXACT_LIMIT - 1),
)


class BindingReaderTest(unittest.TestCase):
    def test_tiny_binding_does_not_reserve_the_metadata_capacity(self):
        case = binding_case('tiny_valid_large_allowance', limit_bytes=ALLOCATION_LIMIT)
        with tempfile.TemporaryDirectory(prefix='raw-binding-') as temporary:
            path = Path(temporary) / 'binding.json'
            path.write_bytes(case['initial_utf8'].encode('utf-8'))
            binding = {'path': str(path), 'sha256': case['binding_sha256']}
            tracemalloc.start()
            try:
                result = read_binding(binding, case['limit_bytes'])
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(result, case['expected_value'])
            self.assertLessEqual(peak, ALLOCATION_PEAK_LIMIT)
            print(json.dumps({'scenario': case['name'], 'traced_peak_bytes': peak}))

    def test_raw_bytes_budget_hash_and_parser_precedence(self):
        original_open, original_stat = Path.open, Path.stat
        for case in BINDING_CASES:
            with self.subTest(case=case['name']), tempfile.TemporaryDirectory(
                    prefix='raw-binding-') as temporary:
                path = Path(temporary) / 'binding.json'
                path.write_bytes(case['initial_utf8'].encode('utf-8'))
                binding = {'path': str(path), 'sha256': case['binding_sha256']}
                calls = []
                reads = []

                class CoordinatedFile:
                    def __init__(self, stream):
                        self.stream = stream

                    def __enter__(self):
                        self.stream.__enter__()
                        return self

                    def __exit__(self, *args):
                        return self.stream.__exit__(*args)

                    def consume(self, operation, size):
                        raw = getattr(self.stream, operation)(size)
                        reads.append(len(raw))
                        if len(reads) == case['mutation_after_read']:
                            with original_open(path, case['mutation_mode']) as writer:
                                writer.write(case['mutation_utf8'].encode('utf-8'))
                        return raw

                    def read(self, size):
                        return self.consume('read', size)

                    def readline(self, size):
                        return self.consume('readline', size)

                def opened(target, *args, **kwargs):
                    stream = original_open(target, *args, **kwargs)
                    if target == path and args == ('rb',):
                        if case['mutation_after_read'] == 0:
                            with original_open(path, case['mutation_mode']) as writer:
                                writer.write(case['mutation_utf8'].encode('utf-8'))
                        return CoordinatedFile(stream)
                    return stream

                def observed_stat(target, *args, **kwargs):
                    if target == path and case['reported_stat_bytes'] is not None:
                        return SimpleNamespace(st_size=case['reported_stat_bytes'])
                    return original_stat(target, *args, **kwargs)

                def parser(raw, limit):
                    calls.append(raw.decode('utf-8'))
                    return parse_metadata(raw, limit)

                with patch.object(Path, 'open', opened), patch.object(Path, 'stat', observed_stat):
                    if case['expected_reason'] is None:
                        self.assertEqual(read_binding(binding, case['limit_bytes'], parser),
                                         case['expected_value'])
                    else:
                        with self.assertRaises(IntakeError) as refused:
                            read_binding(binding, case['limit_bytes'], parser)
                        self.assertEqual(str(refused.exception), case['expected_reason'])
                self.assertEqual(calls, case['expected_parser_inputs'])
                self.assertLessEqual(sum(reads), case['limit_bytes'] + 1)
                print(json.dumps({'scenario': case['name'], 'returned_read_bytes': sum(reads),
                                  'parser_calls': len(calls)}))


if __name__ == '__main__':
    unittest.main()
