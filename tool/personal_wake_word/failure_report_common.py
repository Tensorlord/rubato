"""What the parts of the failure report share: its refusals, its input readers and the keys its tables cut by.

``failure_report`` composes the evaluation side (clips, wakes, the operating curves) and writes the report;
``failure_report_training`` reads the training side (window scores, the run's draws, the gate material and results) and
builds tables 1, 2 and 4. Both refuse with a ``FailureReportRefused`` named ``failure_report_<name>`` and cut by the keys
below, so the keys live here once.
"""

import hashlib
import json
import math
from pathlib import Path

REFUSAL_PREFIX = "failure_report_"
# Rows of the top-K tables (3: clips per evaluation set; 2: training rows per category and channel).
TOP_K = 30
# Width of one level bucket (dB) of the ``level`` key; a level is a continuous measure, a bucket is what joins.
LEVEL_BUCKET_DB = 5
# The keys tables 5 and 6 cut by, and the one table 5 also gives per channel.
DIMENSIONS = ("category", "text_family", "text_id", "voice", "level", "background")
OWNER_PRIVATE = "owner_private"


class FailureReportRefused(ValueError):
    """A refusal named ``failure_report_<name>``; the detail names the input, set or clip at fault."""

    def __init__(self, name, detail=""):
        self.reason = REFUSAL_PREFIX + name
        self.detail = detail
        super().__init__(f"{self.reason}: {detail}" if detail else self.reason)


def require(condition, name, detail=""):
    if not condition:
        raise FailureReportRefused(name, detail)


def sha256_hex(payload):
    return hashlib.sha256(payload).hexdigest()


def read_input(path, name):
    """The bytes of an input file and its pointer (absolute path, sha256)."""
    path = Path(path)
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise FailureReportRefused(name + "_unreadable", str(path)) from error
    return payload, {"path": path.resolve().as_posix(), "sha256": sha256_hex(payload)}


def read_json_input(path, name):
    payload, pointer = read_input(path, name)
    try:
        return json.loads(payload), pointer
    except ValueError as error:
        raise FailureReportRefused(name + "_unreadable", str(path)) from error


def level_bucket(level):
    """The bucket of a level in dBFS as ``"low..high"``; ``None`` for no level."""
    if level is None:
        return None
    low = math.floor(level / LEVEL_BUCKET_DB) * LEVEL_BUCKET_DB
    return f"{low}..{low + LEVEL_BUCKET_DB}"


def dimension_value(row, dimension):
    """The value of one key for a catalogue row; ``None`` where the row states none."""
    if dimension == "level":
        return level_bucket(row["foreground_level_dbfs"])
    if dimension == "background":
        return row["background_id"]
    return row[dimension]


def common_value(values):
    """The one value all ``values`` state, else ``None``."""
    found = set(values)
    return found.pop() if len(found) == 1 else None


def row_members(row):
    """The catalogue members a table row copies; an owner row carries no text."""
    return {"text_id": row["text_id"], "text": None if row["privacy"] == OWNER_PRIVATE else row["text"],
            "text_kind": row["text_kind"], "text_family": row["text_family"], "voice": row["voice"],
            "provider": row["provider"], "category": row["category"], "split_group": row["split_group"],
            "foreground_level_dbfs": row["foreground_level_dbfs"], "level": level_bucket(row["foreground_level_dbfs"]),
            "context": row["context"], "background_id": row["background_id"],
            "background_level_dbfs": row["background_level_dbfs"], "privacy": row["privacy"]}
