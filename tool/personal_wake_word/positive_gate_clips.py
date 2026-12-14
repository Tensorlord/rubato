"""Held-out positive clips of a rendered set directory, with the row attributes the positive gate needs.

A positive gate row is one self-contained clip: a lead-in of at least the warmup plus one step, then the phrase.
The channel-aware dataset renders such rows for the development and final splits and records, per row, the
attributes below. This module reads them; it mixes nothing. A row of the split with a `negative_kind` is a
negative of the same directory and is skipped.

Row members read (the records layout is the one `stream_evaluation_inputs.read_held_out_clips` reads, either the
generated `records` list or the importers' `rows` and `heldout_rows`):

- `id`, `split`, `split_group`;
- `channel`: the closed channel member, whose `id` names the microphone channel;
- `context`, `voice`: text;
- `text_id`, `text_family`: text, or null where the row has no listed text (the dataset states both null for a
  positive: its words are the phrase, no entry of the near-miss list);
- `privacy`: `public`, `synthetic` or `owner_private`;
- `voice_family`, optional: present only where a recorded route's channel passed a synthetic or public voice through a
  family before mixing it over the owner's background (`tool.dataset_batch.row_attributes`); text when present;
- `foreground_span`: `[first, last]`, the first and last sample of the phrase in the rendered file;
- `source` (`path`, `sha256`) and `canonical` (`frames`, `pcm_sha256`), as for every clip.
"""

from dataclasses import dataclass
import json
from pathlib import Path

from .prepared_runtime.contract import ContractError
from .prepared_runtime.stream_evaluation_inputs import (HELD_OUT_SPLITS, RECORDS_FILE, TRAIN_SPLIT, HeldOutClip)

# `HeldOutClip.kind` of a positive clip: the audio is the phrase, not one of the negative kinds.
POSITIVE_KIND = "positive"
PRIVACY_VALUES = ("public", "synthetic", "owner_private")
_TEXT_ATTRIBUTES = ("context", "voice")
# Facts the dataset states as null on a row with no listed text, which a rendered positive is.
_OPTIONAL_TEXT_ATTRIBUTES = ("text_id", "text_family")
# Privacy of a positive whose voice is no one's own recording.
_FOREIGN_VOICE_PRIVACY = ("public", "synthetic")
OWNER_PRIVATE = "owner_private"


@dataclass(frozen=True)
class PositiveClip:
    """One positive clip: the audio record (`clip`) and the row attributes of the dataset."""

    clip: HeldOutClip
    channel: str
    context: str
    voice: str
    text_id: str | None
    text_family: str | None
    privacy: str
    first_sample: int
    last_sample: int
    voice_family: str | None = None

    @property
    def attributes(self):
        """The members of the row that analysis cuts results by (the channel and the span are stored elsewhere)."""
        return {"context": self.context, "voice": self.voice, "text_id": self.text_id,
                "text_family": self.text_family, "privacy": self.privacy}


def _require(condition, reason):
    if not condition:
        raise ContractError("positive_gate_" + reason)


def _text(value):
    return type(value) is str and bool(value.strip())


def _positive(row, directory, source):
    frames = row["canonical"]["frames"]
    span = row["foreground_span"]
    _require(type(span) is list and len(span) == 2 and all(type(sample) is int for sample in span)
             and 0 <= span[0] <= span[1] < frames, "foreground_span")
    channel = row["channel"]
    _require(type(channel) is dict and _text(channel.get("id")), "channel")
    _require(all(_text(row[name]) for name in _TEXT_ATTRIBUTES)
             and all(row[name] is None or _text(row[name]) for name in _OPTIONAL_TEXT_ATTRIBUTES)
             and row["privacy"] in PRIVACY_VALUES and ("voice_family" not in row or _text(row["voice_family"])),
             "attributes")
    clip = HeldOutClip(row["id"], POSITIVE_KIND, row["split_group"], source, directory / row["source"]["path"],
                       frames, row["source"]["sha256"], row["canonical"]["pcm_sha256"])
    return PositiveClip(clip, channel["id"], row["context"], row["voice"], row["text_id"], row["text_family"],
                        row["privacy"], span[0], span[1], row.get("voice_family"))


def is_gate_positive(clip) -> bool:
    """Whether a positive is development and evaluation material rather than the owner's acceptance material.

    A public or synthetic row is. So is an `owner_private` row that states `voice_family`: its voice is
    synthetic or public, passed through a family; only the background is the owner's. A row
    of the owner's own voice is acceptance material.
    """
    return clip.privacy in _FOREIGN_VOICE_PRIVACY or (clip.privacy == OWNER_PRIVATE and clip.voice_family is not None)


def read_positive_clips(directory, split) -> list:
    """The positive clips of `split` in a rendered set directory, each with its attributes.

    A held-out split only; a split group that also trains is refused (it would make the voice known).
    """
    _require(split in HELD_OUT_SPLITS, "split")
    directory = Path(directory)
    try:
        document = json.loads((directory / RECORDS_FILE).read_bytes())
    except (OSError, ValueError) as error:
        raise ContractError("positive_gate_records_unreadable") from error
    try:
        if "records" in document:
            rows, source = [record["row"] for record in document["records"]], document["set"]
        else:
            rows, source = [*document["rows"], *document["heldout_rows"]], document["source"]
        _require(_text(source), "records_layout")
        train_groups = {row["split_group"] for row in rows if row["split"] == TRAIN_SPLIT}
        clips = [_positive(row, directory, source) for row in rows
                 if row["split"] == split and "negative_kind" not in row]
    except (KeyError, TypeError) as error:
        raise ContractError("positive_gate_records_layout") from error
    _require(bool(clips), "no_clips")
    root = directory.resolve()
    _require(all(root in item.clip.path.resolve().parents for item in clips), "clip_path")
    _require(not any(item.clip.split_group in train_groups for item in clips), "group_in_train")
    return clips
