"""The receipt a pull writes into its destination: what it holds and how it is read.

It needs no store client, so a machine that only reads a receipt (the training route) imports it without one.
"""

from pathlib import Path

from tool.personal_wake_word.prepared_runtime.document_schema import ARTIFACT_PULL_RECEIPT

from .documents import parse_document
from .file_list import MAXIMUM_LISTING_BYTES, require_file_list

SCHEMA_PATH = Path(__file__).with_name("pull-receipt.schema.json")
# The outcomes a receipt states; ``completed`` only when every listed file is verified.
COMPLETED = "completed"
INCOMPLETE = "incomplete"


def parse_receipt(content: bytes) -> dict:
    receipt = parse_document(content, SCHEMA_PATH, ARTIFACT_PULL_RECEIPT, "pull_receipt_invalid",
                             MAXIMUM_LISTING_BYTES)
    require_file_list(receipt["files"], "pull_receipt_invalid")
    return receipt
