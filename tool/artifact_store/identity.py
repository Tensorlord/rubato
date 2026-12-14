"""What makes two versions the same: the identity digest of each kind and the content id taken from it.

Every digest is the sha256 of a canonical JSON encoding (sorted keys, no spaces, UTF-8), so equal values
give equal digests.
"""

import math

from tool.dataset_batch.custody import digest as canonical_digest

from .file_list import SHA256_HEX_DIGITS, is_hex
from .refusal import Refusal, require

CONTENT_ID_PREFIXES = {"source-set": "src", "rendered-set": "rset", "feature-store": "fs", "dataset": "ds",
                       "eval-set": "eval", "model": "model"}
KINDS = tuple(CONTENT_ID_PREFIXES)
CONTENT_ID_HEX_DIGITS = 8

# The kinds whose identity the pipeline computes and the stage documents state: the fact that holds it.
_PIPELINE_DIGEST_FACTS = {"dataset": "dataset_sha256", "feature-store": "store_aggregate_sha256"}
_FRONTEND_MEMBERS = ("mel", "embedding")
_RUNTIME_COUNTS = ("warmupSteps", "cooldownSamples")
_RUNTIME_MEMBERS = ("threshold", *_RUNTIME_COUNTS)
_ROW_MEMBERS = ("id", "label", "prepared_pcm_sha256", "eligible_ends", "indices", "group", "split")
# The row's two lists of whole numbers and the smallest value of each: the samples at which its eligible windows
# end, and the indices of the steps they end at.
_ROW_POSITIONS = {"eligible_ends": 1, "indices": 0}


def file_list_digest(files) -> str:
    """The identity of a file list: every path, size and sha256, whatever order they are listed in."""
    return canonical_digest(sorted(({"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
                                    for item in files), key=lambda item: item["path"]))


def model_identity_digest(facts) -> str:
    """The identity of a model: TFLite model, checkpoint, both frontend files and the three runtime values.

    A change of any one of them is another version. Other facts are not read. A runtime value or a frontend
    file that the rule does not cover is refused, so that nothing it would ignore slips into an identity.
    """
    def required(condition, detail):
        require(condition, "model_identity_invalid", detail)

    for member in ("model_sha256", "checkpoint_sha256"):
        required(is_hex(facts.get(member), SHA256_HEX_DIGITS), f"{member} is not a lowercase sha256")
    frontend = facts.get("frontend_sha256")
    required(isinstance(frontend, dict) and set(frontend) == set(_FRONTEND_MEMBERS)
             and all(is_hex(value, SHA256_HEX_DIGITS) for value in frontend.values()),
             "frontend_sha256 is not exactly a lowercase sha256 for mel and embedding")
    values = facts.get("runtime_values")
    required(isinstance(values, dict) and set(values) == set(_RUNTIME_MEMBERS),
             f"runtime_values are not exactly {', '.join(_RUNTIME_MEMBERS)}")
    required(all(type(value) in (int, float) for value in values.values()), "a runtime value is not a number")
    try:
        # One spelling per value: 1 and 1.0 are one threshold, -0.0 is 0.0.
        threshold = float(values["threshold"]) + 0.0
    except OverflowError:
        raise Refusal("model_identity_invalid", "threshold is out of range") from None
    required(math.isfinite(threshold) and threshold == values["threshold"], "threshold is not a finite number")
    counts = {}
    for member in _RUNTIME_COUNTS:
        value = values[member]
        required(type(value) is int or value.is_integer(), f"{member} is not a whole number")
        required(value >= 0, f"{member} is negative")
        counts[member] = int(value)
    return canonical_digest({"model_sha256": facts["model_sha256"], "checkpoint_sha256": facts["checkpoint_sha256"],
                             "frontend_sha256": dict(frontend),
                             "runtime_values": {"threshold": threshold, **counts}})


def _is_group_value(value) -> bool:
    """Whether a value of a row's ``group`` is text, null, or a list or object of such values.

    The pipeline writes nothing else there. A number is refused because it can be spelt in two ways.
    """
    if value is None or type(value) is str:
        return True
    if type(value) is list:
        return all(_is_group_value(item) for item in value)
    return type(value) is dict and all(type(name) is str and _is_group_value(item) for name, item in value.items())


def rows_digest(rows) -> str:
    """The identity of a dataset's rows, whatever the order of the rows and of the members of an object.

    A row is identified by ``id``, ``label``, ``prepared_pcm_sha256``, ``eligible_ends``, ``indices`` and
    ``group``, as the issued index records them, and by ``split``, which the index does not repeat: the
    reader of a dataset takes it from the entry of the row in the dataset's registry. The order of a list is
    part of its value. Every other member of a row (``row_sha256``, ``cache_key``, ``array``, ``receipt``)
    describes it, so correcting one leaves the digest alone.
    """
    def required(condition, detail):
        require(condition, "rows_digest_invalid", detail)

    identities, ids = [], set()
    for row in rows:
        required(all(member in row for member in _ROW_MEMBERS), f"a row lacks one of {', '.join(_ROW_MEMBERS)}")
        identity = {member: row[member] for member in _ROW_MEMBERS}
        identifier = identity["id"]
        required(type(identifier) is str and bool(identifier) and identifier not in ids,
                 "a row id is empty, not text or repeated")
        required(type(identity["label"]) is int and identity["label"] in (0, 1), f"label of row {identifier!r}")
        required(is_hex(identity["prepared_pcm_sha256"], SHA256_HEX_DIGITS), f"audio digest of row {identifier!r}")
        for member, smallest in _ROW_POSITIONS.items():
            values = identity[member]
            required(type(values) is list and bool(values)
                     and all(type(value) is int and value >= smallest for value in values)
                     and values == sorted(values),
                     f"{member} of row {identifier!r} is not an ascending list of whole numbers from {smallest}")
        group, split = identity["group"], identity["split"]
        required(type(group) is dict and bool(group) and _is_group_value(group), f"group of row {identifier!r}")
        required(type(split) is str and bool(split), f"split of row {identifier!r}")
        ids.add(identifier)
        identities.append(identity)
    required(bool(identities), "there is no row")
    return canonical_digest(sorted(identities, key=lambda identity: identity["id"]))


def identity_digest(kind, files, facts) -> str:
    """The full digest a version of ``kind`` is identified by.

    A model has its own rule, a dataset and a feature store carry the digest the pipeline computed, and
    every other kind is identified by its file list.
    """
    require(kind in CONTENT_ID_PREFIXES, "kind_unknown", repr(kind))
    if kind == "model":
        return model_identity_digest(facts)
    if kind in _PIPELINE_DIGEST_FACTS:
        return facts[_PIPELINE_DIGEST_FACTS[kind]]
    return file_list_digest(files)


def content_id(kind, digest) -> str:
    require(kind in CONTENT_ID_PREFIXES, "kind_unknown", repr(kind))
    require(is_hex(digest, SHA256_HEX_DIGITS), "digest_invalid", "not a lowercase sha256")
    return f"{CONTENT_ID_PREFIXES[kind]}-{digest[:CONTENT_ID_HEX_DIGITS]}"


def kind_of(identifier) -> str:
    """The kind a content id names; anything that is not a content id of this store is refused."""
    prefix, _, short = identifier.rpartition("-")
    kind = next((kind for kind, known in CONTENT_ID_PREFIXES.items() if known == prefix), None)
    require(kind is not None and is_hex(short, CONTENT_ID_HEX_DIGITS), "content_id_invalid", repr(identifier))
    return kind
