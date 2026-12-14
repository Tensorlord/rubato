"""Independent emitted tensor controls before downstream work."""

from copy import deepcopy
import sys
import unittest
from unittest import mock

import numpy as np

from ..frontend import HistoryStream
from ..profile import IntakeError, parse_authority_metadata, parse_metadata
from ...prepared_runtime.contract import ContractError
from ...prepared_runtime import prepared_contract
from ...prepared_runtime.prepared_contract import parse_document_bytes
from .binding_config import EMISSION_CONFIG, JSON_CONFIG, authority_cases
from .support import pcm, profile


class EmittedFixture:
    def __init__(self, emission):
        self.emission = emission

    def stream(self, chunks):
        for _ in chunks:
            pass
        for value in self.emission:
            spec = value["window"]
            yield value["end"], np.full(spec["shape"], float(spec["fill"]), dtype=spec["dtype"])


class BindingsTest(unittest.TestCase):
    def test_authority_map_and_array_keep_strict_json_and_byte_limits(self):
        valid, invalid = authority_cases()
        maximum = JSON_CONFIG["authority_maximum_bytes"]
        for name, content, expected in valid:
            with self.subTest(case=name):
                self.assertEqual(parse_authority_metadata(content.encode(), maximum), expected)
        for name, content, limit, reason in invalid:
            with self.subTest(case=name), self.assertRaisesRegex(IntakeError, reason):
                parse_authority_metadata(content.encode(), maximum if limit is None else limit)

    def test_strict_json_precedes_field_mapping(self):
        maximum = JSON_CONFIG["maximum_bytes"]
        self.assertEqual(parse_metadata(b'{"authority":{"train_admitted":false}}', maximum),
                         {"authority": {"train_admitted": False}})
        invalid = (
            ("duplicate", b'{"authority":1,"authority":2}'),
            ("nonfinite", b'{"authority":NaN}'),
            ("exponent_overflow", b'{"authority":1e10000}'),
            ("array_root", b'[]'),
            ("malformed", b'{"authority":'),
        )
        for name, content in invalid:
            with self.subTest(case=name), self.assertRaisesRegex(IntakeError, "metadata_json"):
                parse_metadata(content, maximum)

    def test_json_beyond_what_the_parser_can_hold_is_a_named_refusal(self):
        """Nesting past the recursion limit and an integer past the digit limit leave no raw exception."""
        digit_limit = sys.get_int_max_str_digits()
        if digit_limit == 0:
            self.skipTest("this interpreter has no integer digit limit")
        nesting = lambda depth: b'{"authority":' + b"[" * depth + b"]" * depth + b"}"
        cases = {
            "nesting beyond the scanner": (nesting(10 * sys.getrecursionlimit()), "nested too deeply"),
            "integer beyond the digit limit": (b'{"authority":' + b"9" * (digit_limit + 1) + b"}", "invalid JSON"),
        }
        for name, (content, message) in cases.items():
            with self.subTest(case=name):
                with self.assertRaisesRegex(ContractError, message):
                    parse_document_bytes(content, len(content))
                with self.assertRaisesRegex(IntakeError, "^metadata_json$"):
                    parse_metadata(content, len(content))

    def test_nesting_beyond_the_finiteness_check_is_a_named_refusal(self):
        """The check that follows the scan recurses in Python; the scanner's own limit differs by version.

        The parsed value is supplied directly so the row reaches the check on every interpreter.
        """
        deep = []
        for _ in range(2 * sys.getrecursionlimit()):
            deep = [deep]
        with mock.patch.object(prepared_contract.json, "loads", return_value={"authority": deep}):
            with self.assertRaisesRegex(ContractError, "^prepared metadata is nested too deeply$"):
                parse_document_bytes(b"{}", 2)
            with self.assertRaisesRegex(IntakeError, "^metadata_json$"):
                parse_metadata(b"{}", 2)

    def test_repeated_member_and_nonfinite_number_keep_their_own_refusals(self):
        """Pass-through of the hook's own refusal: the message names the cause, not "invalid JSON"."""
        cases = {"duplicate member": (b'{"authority":1,"authority":2}',
                                      "^prepared metadata contains a duplicate member$"),
                 "nonfinite number": (b'{"authority":NaN}', "^prepared metadata contains a nonfinite number$")}
        for name, (content, message) in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(ContractError, message):
                parse_document_bytes(content, len(content))

    def test_actual_emission_phase_count_shape_dtype_finite_controls(self):
        config = EMISSION_CONFIG
        selected = profile(config["profile"])
        generator = {**config["generator"], "frames": config["hop"]}
        base = {"end": config["hop"], "window": {
            "shape": config["shape"], "fill": 1.0, "dtype": "float32"}}
        valid = HistoryStream(selected, EmittedFixture([deepcopy(base)]), config["backend_kind"]).consume(
            [pcm(generator)])
        self.assertEqual(valid.ends, (config["hop"],))
        self.assertEqual(valid.windows.shape, (len(valid.ends), config["history_frames"], config["shape"][1]))
        cases = (
            ("phase", "end", base["end"] + 1, "emitted_phase"),
            ("shape", "shape", (config["shape"][0] + 1, config["shape"][1]), "emitted_tensor"),
            ("dtype", "dtype", "float64", "emitted_tensor"),
            ("nonfinite", "fill", float("nan"), "emitted_tensor"),
            ("missing_complete_hop", None, None, "emitted_count"),
        )
        for name, field, value, reason in cases:
            emission = deepcopy(base)
            if field == "end":
                emission[field] = value
            elif field is not None:
                emission["window"][field] = value
            emissions = [] if field is None else [emission]
            with self.subTest(case=name), self.assertRaisesRegex(IntakeError, reason):
                HistoryStream(selected, EmittedFixture(emissions), config["backend_kind"]).consume(
                    [pcm(generator)])


if __name__ == "__main__":
    unittest.main()
