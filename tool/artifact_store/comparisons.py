"""Stored comparisons: the report of one stream scoring of model versions on an evaluation set, kept in the store.

A comparison is one immutable document in the data bucket under ``comparisons/<creation time>-<token>.json``. It
names the evaluation set and the models by content id and digest, the models in the order of the report's heads,
and holds the scorer's report. It is not a version: it has no content id and lists no object, so ``gc``, which
deletes only the objects and manifests of versions, leaves it in place.
"""

from pathlib import Path
import secrets

from tool.personal_wake_word.prepared_runtime.document_schema import ARTIFACT_COMPARISON

from .documents import encode_document, parse_document
from .identity import content_id
from .refusal import Refusal, require

SCHEMA_PATH = Path(__file__).with_name("comparison.schema.json")
PREFIX = "comparisons/"
# A report holds one entry per set, file, offset and head: a few megabytes at most for the largest evaluation.
MAXIMUM_COMPARISON_BYTES = 64 * 1024 * 1024
_INVALID = "comparison_invalid"
_TOKEN_BYTES = 8
# What the registry records of a set's verdict, besides its name, channel, kind and ``passed``.
_MEASURES = {"non-phrase": ("wakes_after_warmup",),
             "positive": ("lowest_detection_rate", "minimum_detection_rate")}


def _link(version) -> dict:
    return {"content_id": version["content_id"], "digest": version["digest"]}


def parse_comparison(content: bytes) -> dict:
    """Read the bytes of a stored comparison, or refuse them as ``comparison_invalid``.

    Beyond the schema: every linked content id is that of its digest, and the report has one head per model.
    """
    document = parse_document(content, SCHEMA_PATH, ARTIFACT_COMPARISON, _INVALID, MAXIMUM_COMPARISON_BYTES)
    for kind, link in (("eval-set", document["eval_set"]), *(("model", item) for item in document["models"])):
        require(link["content_id"] == content_id(kind, link["digest"]), _INVALID,
                f"a linked {kind} content id is not that of its digest")
    require(len(head_sets(document["report"])) == len(document["models"]), _INVALID,
            "the report does not have one head per model")
    return document


def build_comparison(evaluation_set, models, report, *, created_at, created_on) -> dict:
    """The checked document of a report on ``evaluation_set`` and on ``models``, in the order of its heads."""
    document = {**ARTIFACT_COMPARISON.fields(), "created_at": created_at, "created_on": created_on,
                "eval_set": _link(evaluation_set), "models": [_link(model) for model in models], "report": report}
    return parse_comparison(encode_document(document))


async def publish(client, configuration, document) -> str:
    """Store a comparison under a new key, never replacing one; returns the key."""
    content = encode_document(document)
    key = f"{PREFIX}{document['created_at']}-{secrets.token_hex(_TOKEN_BYTES)}.json"
    bucket = configuration.data_bucket
    if not await client.create(bucket, key, content):
        # The same bytes are this very create, answered "existing" after a repeated request.
        require(await client.read(bucket, key, MAXIMUM_COMPARISON_BYTES) == content, "store_request_failed",
                f"{key} was refused as existing and holds something else")
    return key


async def latest_of(client, configuration, model) -> dict | None:
    """The newest comparison that includes the model version ``model``, or None.

    Keys begin with the creation time, so they are read from the newest back to the first that names the model.
    One that cannot be read on the way refuses: it could be the newest of this model.
    """
    bucket = configuration.data_bucket
    wanted = _link(model)
    for key in sorted(await client.keys(bucket, PREFIX), reverse=True):
        content = await client.read(bucket, key, MAXIMUM_COMPARISON_BYTES)
        require(content is not None, _INVALID, f"{key} is listed and cannot be read")
        try:
            document = parse_comparison(content)
        except Refusal as refusal:
            raise Refusal(refusal.name, f"{key}: {refusal.detail}") from None
        if wanted in document["models"]:
            return document
    return None


def head_sets(report) -> list:
    """The set entries of every head of a stream scorer report, in head order."""
    return [report["sets"], *(head["sets"] for head in report["additional_heads"])]


def metric_summary(document, identifier) -> dict:
    """The registry's ``metrics`` of the model ``identifier``: the evaluation set and the verdict of each set."""
    position = [model["content_id"] for model in document["models"]].index(identifier)
    return {"eval_set": document["eval_set"],
            "sets": [{member: entry[member]
                      for member in ("name", "channel", "kind", "passed", *_MEASURES[entry["kind"]])}
                     for entry in head_sets(document["report"])[position]]}
