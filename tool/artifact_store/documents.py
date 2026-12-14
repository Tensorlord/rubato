"""The JSON documents the store writes: strict reading against a schema file and one canonical writing."""

from functools import lru_cache
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from tool.personal_wake_word.document_json_spans import JsonTextError, parse_strict

from .refusal import Refusal, require


@lru_cache(maxsize=None)
def load_schema(path: Path) -> dict:
    return json.loads(path.read_bytes())


def parse_document(content: bytes, schema_path: Path, kind, refusal: str, maximum_bytes: int) -> dict:
    """The document of ``content``, which must be strict JSON of ``kind`` and satisfy its schema file."""
    require(len(content) <= maximum_bytes, refusal, "larger than such a document may be")
    try:
        document = parse_strict(content.decode("utf-8"))
    except (UnicodeDecodeError, JsonTextError) as error:
        raise Refusal(refusal, str(error)) from None
    validator = Draft202012Validator(load_schema(schema_path))
    first = next(iter(validator.iter_errors(document)), None)
    # The path and the failed rule only: a message may quote the whole offending value.
    require(first is None, refusal, "" if first is None else f"{first.json_path}: {first.validator}")
    # The schema's ``const`` also accepts ``1.0``; a document version is an integer.
    require(kind.matches(document), refusal, "kind or version of the document")
    return document


def encode_document(document: dict) -> bytes:
    return (json.dumps(document, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
