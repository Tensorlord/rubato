"""A JSON reader that cannot hold a document refuses it by name instead of leaking the parser's exception."""

from pathlib import Path
import sys
import tempfile
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import container_admission as root_admission  # noqa: E402
from contract import ContractError as RootContractError  # noqa: E402
from document_json_spans import JsonTextError, parse_strict  # noqa: E402

from ..prepared_runtime import container_admission as prepared_admission
from ..prepared_runtime.contract import ContractError as PreparedContractError

# The JSON scanner refuses nesting at a generous multiple of the interpreter's recursion limit.
SCANNER_DEPTH_FACTOR = 10


def nested():
    depth = SCANNER_DEPTH_FACTOR * sys.getrecursionlimit()
    return "[" * depth + "]" * depth


def long_integer():
    """An integer one digit beyond the interpreter's limit (the limit is 0 when there is none)."""
    return "9" * (sys.get_int_max_str_digits() + 1)


def defects():
    """Each case is a document text the parser cannot hold, by meaning."""
    cases = {"nesting beyond the scanner": nested()}
    if sys.get_int_max_str_digits():
        cases["integer beyond the digit limit"] = '{"member":' + long_integer() + "}"
    return cases


class JsonReaderTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name).resolve()

    def written(self, text):
        path = self.directory / "document.json"
        path.write_text(text, encoding="utf-8")
        return path

    def test_container_admission_refuses_an_unparsable_file_by_name(self):
        for tree, module, error in (("root", root_admission, RootContractError),
                                    ("prepared", prepared_admission, PreparedContractError)):
            for name, text in defects().items():
                with self.subTest(tree=tree, case=name), self.assertRaisesRegex(
                        error, "^container admission JSON is unreadable$"):
                    module.ContainerAdmissionPolicy.from_file(self.written(text), None)

    def test_document_text_parser_refuses_by_name(self):
        messages = {"nesting beyond the scanner": "^document nesting is too deep$",
                    "integer beyond the digit limit": "^document is not valid JSON: "}
        for name, text in defects().items():
            with self.subTest(case=name), self.assertRaisesRegex(JsonTextError, messages[name]):
                parse_strict(text)

    def test_document_text_parser_keeps_the_refusal_of_a_repeated_key_and_of_nonfinite_numbers(self):
        cases = {"repeated key": ('{"member":1,"member":2}', "^document repeats an object key$"),
                 "non-standard number": ('{"member":NaN}', "^document contains non-standard number NaN$")}
        for name, (text, message) in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(JsonTextError, message):
                parse_strict(text)


if __name__ == "__main__":
    unittest.main()
