"""The text forms a pull receipt may hold: the ids, digests and times its schema states as patterns."""

import json

import pytest

from tool.artifact_store.file_list import MAXIMUM_LISTING_BYTES
from tool.artifact_store.pull_receipt import parse_receipt
from tool.artifact_store.refusal import Refusal

HEX = "0123456789abcdef"
DIGEST = HEX * 4
TIME = "2026-11-29T10:01:00.000000Z"


def receipt(**changes) -> bytes:
    """The receipt of a completed pull of one file."""
    return json.dumps({
        "schema": "artifact-pull-receipt", "version": 1, "operation_id": "pull-" + HEX * 2, "outcome": "completed",
        "content_id": "ds-01234567", "kind": "dataset", "digest": DIGEST, "root": "/stage/training",
        "files": [{"path": "dataset/index.json", "bytes": 3, "sha256": DIGEST}], "bytes": 3,
        "started_at": "2026-11-29T10:00:00.000000Z", "completed_at": TIME,
        "verification": {"method": "sha256", "files": 1, "bytes": 3}, **changes}).encode()


def refused(content):
    with pytest.raises(Refusal) as refusal:
        parse_receipt(content)
    assert refusal.value.name == "pull_receipt_invalid"


ACCEPTED = {
    "operation_id": {"digits": "pull-" + "0" * 32, "letters": "pull-" + "f" * 32},
    "content_id": {"a dataset": "ds-89abcdef", "a model": "model-00000000",
                   "a prefix of two words": "feature-store-89abcdef"},
    "digest": {"digits": "0" * 64, "letters": "f" * 64},
    "started_at": {"the last microsecond of a year": "2026-12-31T23:59:59.999999Z"},
}

REFUSED = {
    "operation_id": {
        "near-match: 31 digits": "pull-" + "0" * 31, "near-match: 33 digits": "pull-" + "0" * 33,
        "near-match: capitals": "pull-" + "A" * 32, "near-match: another word": "push-" + "0" * 32,
        "malformed: no digits": "pull-", "malformed: no hyphen": "pull" + "0" * 32,
        "unicode: full-width digits": "pull-" + "０" * 32,
        "unicode: a non-breaking hyphen": "pull‑" + "0" * 32,
        "adversarial: a trailing newline": "pull-" + "0" * 32 + "\n",
        "adversarial: a line before it": "x\npull-" + "0" * 32,
        "adversarial: very long": "pull-" + "0" * 100_000,
    },
    "content_id": {
        "near-match: 7 digits": "ds-0123456", "near-match: 9 digits": "ds-012345678",
        "near-match: capitals": "ds-ABCDEF01", "near-match: an underscore": "ds_01234567",
        "malformed: no prefix": "-01234567", "malformed: no digits": "ds-",
        "malformed: an empty word": "ds--01234567",
        "unicode: a Cyrillic letter in the prefix": "dѕ-01234567",
        "unicode: Arabic-Indic digits": "ds-" + "١" * 8,
        "adversarial: a trailing newline": "ds-01234567\n", "adversarial: a null character": "ds-01234567\x00",
        "adversarial: many words and no valid end": "a-" * 100_000 + "!",
    },
    "digest": {
        "near-match: 63 digits": DIGEST[:-1], "near-match: 65 digits": DIGEST + "0",
        "near-match: capitals": DIGEST.upper(), "near-match: an algorithm prefix": "sha256:" + DIGEST,
        "malformed: empty": "", "malformed: another letter": "g" + DIGEST[1:],
        "unicode: a full-width digit": "０" + DIGEST[1:], "unicode: a Cyrillic letter": "а" + DIGEST[1:],
        "adversarial: a trailing newline": DIGEST + "\n", "adversarial: very long": "0" * 100_000,
    },
    "started_at": {
        "near-match: no microseconds": "2026-11-29T10:00:00Z", "near-match: an offset": TIME[:-1] + "+00:00",
        "near-match: a space for the T": TIME.replace("T", " "), "near-match: a lower-case z": TIME[:-1] + "z",
        "malformed: a date alone": "2026-11-29", "malformed: empty": "",
        "unicode: an Arabic-Indic digit": "٢" + TIME[1:],
        "unicode: full-width colons": TIME.replace(":", "："),
        "adversarial: a trailing newline": TIME + "\n",
        "adversarial: very long": TIME[:-1] + "0" * 100_000 + "Z",
    },
}


def rows(values):
    return [pytest.param(member, value, id=f"{member} {case}")
            for member, cases in values.items() for case, value in cases.items()]


@pytest.mark.parametrize("member, value", rows(ACCEPTED))
def test_a_receipt_holds_ids_digests_and_times_of_their_forms(member, value):
    assert parse_receipt(receipt(**{member: value}))[member] == value


@pytest.mark.parametrize("member, value", rows(REFUSED))
def test_a_receipt_with_another_form_is_refused(member, value):
    refused(receipt(**{member: value}))


def test_a_receipt_larger_than_such_a_document_may_be_is_refused():
    # Spaces after the document change nothing but its size.
    refused(receipt() + b" " * MAXIMUM_LISTING_BYTES)
