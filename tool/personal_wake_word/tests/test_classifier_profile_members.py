"""The classifier profile configures the head; it does not list code files."""

import json
from pathlib import Path
import unittest

from ..prepared_runtime.contract import ContractError
from ..prepared_runtime.head_profile import HeadProfile
from . import head_profile_test_config as CONFIG

PACKAGE = Path(__file__).resolve().parents[1]
# A member an earlier profile carried; no reader consults it any more.
CODE_FILE_LIST_MEMBER = "implementation_files"


class ClassifierProfileMemberTests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads((PACKAGE / CONFIG.PROFILE_FILE).read_text(encoding="utf-8"))

    def test_packaged_profile_lists_no_code_files(self):
        self.assertNotIn(CODE_FILE_LIST_MEMBER, self.document)
        HeadProfile.from_document(self.document)

    def test_profile_that_lists_code_files_is_refused(self):
        self.document[CODE_FILE_LIST_MEMBER] = ["train.py"]
        with self.assertRaisesRegex(ContractError, "classifier_profile"):
            HeadProfile.from_document(self.document)


if __name__ == "__main__":
    unittest.main()
