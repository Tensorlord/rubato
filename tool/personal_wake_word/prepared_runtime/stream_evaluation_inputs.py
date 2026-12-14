"""Inputs of the wake stream evaluation: held-out negative clips as context streams, asset root, runtime manifest.

``stream_scoring`` reads a private evaluation manifest, a runtime manifest and an asset root. This module
produces all three from material the repository already writes, and reads the scoring report back per
clip. Two commands::

    python -m tool.personal_wake_word.prepared_runtime.stream_evaluation_inputs build \\
        --output-dir NEW --split final --negatives SET_DIR [--negatives SET_DIR ...] \\
        --context ROOM.wav [--context ROOM.wav ...] --context-budget-seconds 1500 --offsets 0 320 640 960 \\
        --channel CHANNEL [--channel CHANNEL ...] --context-channel CHANNEL \\
        --mel M.tflite --embedding E.tflite --classifier C.tflite \\
        (--runtime-from-report REPORT.json | --threshold T --warmup-steps W --cooldown-samples C)
    python -m tool.personal_wake_word.prepared_runtime.stream_evaluation_inputs summarize \\
        --report stream-scoring-report.json --stream-map STREAM_MAP.json --output-dir NEW
    python -m tool.personal_wake_word.prepared_runtime.stream_evaluation_inputs measure \\
        --context ROOM.wav [--context ROOM.wav ...]

Channels. Every set of the evaluation manifest has the microphone channel its audio was captured through.
``--channel`` names the channels of the build (the vocabulary comes from the operator, until the dataset
states its own). A clip whose record states a channel keeps it and it must be one of those named; a clip
that states none takes the channel only when exactly one is named, and is refused otherwise. A set holds
the clips of one source, kind and channel. ``--context-channel`` is the channel of the room recordings,
which are also scored alone.

Context policy. A held-out clip is short (a Piper clip is 2.8 s), so scored alone it has one step after
warmup, and the detector's history starts from seeded values, not from a room. Clips are therefore
scored inside streams: one stream per split group and kind (a voice, a fold, an artist), each clip
followed by a gap of real room recording, the stream opened by the same length of room recording. The
length is ``(warmup_steps + 1)`` steps: the first clip is scored after warmup at every start offset, and
the warmup is the detector's own span (the window count plus the frontend's rows, ``N + 8``), so the
audio of one clip is out of the history by the time the next one arrives. The room recording is
the owner's (test sessions, never training audio) and must hold no run of exact zeros as long as a step.
Its length is a budget (``--context-budget-seconds``, a cap on the room audio the build uses). The streams
take their context from one tape of the recordings, one take after the other, wrapping at the end, so
no stretch is used a second time before every stretch has been used once and the use counts of any two
stretches differ by at most one. Sets are laid on the tape from the smallest context demand to the largest,
so the sets before the first wrap have stretches of their own and the sets that wrap are the largest. The map
and the notes of every set record how much of its context other streams use as well. Clips are written
unchanged: digital silence stays exactly zero. Each clip's place is kept in the stream map, and a wake is
attributed to the clip whose samples were the last to enter the stream (the context after a clip belongs
to it). The stream map (version 3) also keeps each clip's catalogue members as its record states them
(``null`` where it states none), and the summary gives every wake its logit, its region (``clip``,
``gap_after`` or ``context``) and its time in the clip.
"""

import argparse
from bisect import bisect_right
from dataclasses import dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import wave

import numpy as np

from . import stream_scoring
from .contract import ContractError
from .geometry import backbone_pins

MAP_SCHEMA = "wake-stream-evaluation-streams"
SUMMARY_SCHEMA = "wake-stream-evaluation-summary"
DOCUMENT_VERSION = 3
CLIP_REGION = "clip"
GAP_REGION = "gap_after"
RECORDS_FILE = "records.json"
EVALUATION_FILE = "evaluation.json"
STREAM_MAP_FILE = "stream-map.json"
SUMMARY_FILE = "evaluation-summary.json"
STREAM_DIRECTORY = "streams"
ASSET_ROOT_DIRECTORY = "asset-root"
ASSET_DIRECTORY = "assets/models/personal"
MEL_FILE = "melspectrogram.tflite"
EMBEDDING_FILE = "embedding_model.tflite"
CLASSIFIER_FILE = "classifier.tflite"
RUNTIME_MANIFEST_FILE = "personal_wake_word_runtime.json"
# The splits no training record shares a group with; ``train`` is never an evaluation split.
HELD_OUT_SPLITS = ("development", "final")
TRAIN_SPLIT = "train"
CONTEXT_SET_NAME = "room-context"
# Sources whose split group is the corpus' published split, not a speaker.
PUBLISHED_SPLIT_GROUP_SOURCES = ("fleurs-pl",)
FLEURS_NOTE = ("The speaker groups of these clips are not guaranteed held out: the corpus has no speaker field, so the "
               "split group is the published test split and a speaker may also be in the training split.")
STREAM_NOTE = ("Clips are scored inside streams, each followed by a gap of real room recording and the stream opened "
               "by the same length, so every clip has scored steps and a room-seeded history; a wake belongs to the "
               "clip whose samples entered the stream last (stream map).")
RECALL_NOTE = ("No held-out positives exist in this evaluation: recall is measured only on the owner's test-session "
               "recordings, not here.")
REFUSAL_PREFIX = "stream_evaluation_"
PCM_DTYPE = "<i2"
INT16_FULL_SCALE = 32768.0


def _require(condition, reason):
    if not condition:
        raise ContractError(REFUSAL_PREFIX + reason)


def _sha256(payload) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json_text(document) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


# ----------------------------------------------------------------------------------------------
# Held-out clips from the negatives' records
# ----------------------------------------------------------------------------------------------

def _is_text(value) -> bool:
    return type(value) is str and bool(value.strip())


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_span(value) -> bool:
    return (type(value) in (list, tuple) and len(value) == 2 and all(type(item) is int and item >= 0 for item in value)
            and value[0] <= value[1])


@dataclass(frozen=True)
class ClipCatalogue:
    """The catalogue members a clip's own record states; a member the record does not state is ``None``.

    Nothing is derived or guessed here: text of a FLEURS clip, a family or a channel stay ``None`` until a
    source states them (the row catalogue joins the other documents). ``channel`` is the text id of the closed
    ``channel`` object the channel-aware dataset's rows carry (``{"id": ...}``). ``foreground_span`` is the first
    and last sample of the foreground in the clip's own file.
    """

    provider: str | None = None
    voice: str | None = None
    text_id: str | None = None
    text: str | None = None
    text_kind: str | None = None
    text_group: str | None = None
    text_family: str | None = None
    channel: str | None = None
    context: str | None = None
    background_id: str | None = None
    background_level_dbfs: float | None = None
    foreground_level_dbfs: float | None = None
    foreground_span: tuple | None = None

    def members(self) -> dict:
        """The closed member set as written into the stream map."""
        members = {item.name: getattr(self, item.name) for item in fields(self)}
        if members["foreground_span"] is not None:
            members["foreground_span"] = list(members["foreground_span"])
        return members


CATALOGUE_MEMBERS = tuple(item.name for item in fields(ClipCatalogue))
_CATALOGUE_CHECKS = {"background_level_dbfs": _is_number, "foreground_level_dbfs": _is_number, "foreground_span": _is_span}
# Members that a generated set states in its generator block, under the generator's own name.
_GENERATOR_MEMBERS = {"text_id": "text_id", "text": "text", "text_kind": "text_kind", "foreground_level_dbfs": "level_dbfs"}
# The closed ``attributes`` member of a rendered row of the channel-aware dataset holds these
# catalogue members under their own names (``typed_metadata.ATTRIBUTE_MEMBERS`` also holds split, split_group and privacy,
# which the catalogue reads elsewhere); null there means the row has no such fact.
ATTRIBUTES_MEMBER = "attributes"
ATTRIBUTE_CATALOGUE_MEMBERS = ("channel", "context", "background_id", "background_level_dbfs", "voice", "text_id", "text_group",
                               "text_family", "foreground_span")
# The ``text`` member of a row rendered from a listed text is an object ``{id, group, family}``; a string ``text`` is the words.
TEXT_MEMBER = "text"
TEXT_OBJECT_MEMBERS = {"text_id": "id", "text_group": "group", "text_family": "family"}


def channel_id(channel) -> str:
    """The id of a row's closed ``channel`` member (an object with a text ``id``); any other shape is refused."""
    _require(type(channel) is dict and _is_text(channel.get("id")), "clip_channel_shape")
    return channel["id"]


def _row_attributes(row) -> dict:
    """The closed ``attributes`` member of a row, ``{}`` when it has none; any other shape is refused."""
    attributes = row.get(ATTRIBUTES_MEMBER)
    _require(attributes is None or type(attributes) is dict, "records_layout")
    return attributes or {}


def _row_text_object(row) -> dict:
    """The ``{id, group, family}`` text object of a row, ``{}`` when its ``text`` is not one; a malformed one is refused."""
    text = row.get(TEXT_MEMBER)
    if type(text) is not dict:
        return {}
    _require(set(text) == set(TEXT_OBJECT_MEMBERS.values()) and _is_text(text["id"])
             and all(text[name] is None or _is_text(text[name]) for name in ("group", "family")), "records_layout")
    return text


def _statement(name, value, *, in_attributes=False):
    """One stated value of catalogue member ``name`` in its catalogue form (checked), or ``None`` when it states none.

    The ``channel`` of a row is the dataset's object; in ``attributes`` it is the id text itself.
    """
    if value is None:
        return None
    if name == "channel" and not in_attributes:
        value = channel_id(value)
    _require(_CATALOGUE_CHECKS.get(name, _is_text)(value), "records_layout")
    return tuple(value) if name == "foreground_span" else value


def read_clip_catalogue(row, generator) -> ClipCatalogue:
    """The catalogue of one clip: a member of the row, else of the row's ``attributes``, else of the generator block.

    A row of the channel-aware dataset states its facts in three places: the ``channel`` member (an object, joined as its
    id text), the ``text`` member (an object ``{id, group, family}``, read as ``text_id``, ``text_group`` and
    ``text_family``) and the closed ``attributes`` member. A fact stated by the row and by its ``attributes`` must agree
    (``stream_evaluation_clip_attributes_disagree``); the words of the text (``text``) are never in the row, only in the
    generator block or a transcript table.
    """
    generator = generator if generator is not None else {}
    _require(isinstance(row, dict) and isinstance(generator, dict), "records_layout")
    attributes, text_object = _row_attributes(row), _row_text_object(row)
    found = {}
    for name in CATALOGUE_MEMBERS:
        own = row.get(name)
        if name == TEXT_MEMBER and text_object:
            own = None
        elif name in TEXT_OBJECT_MEMBERS and own is None:
            own = text_object.get(TEXT_OBJECT_MEMBERS[name])
        value = _statement(name, own)
        if name in ATTRIBUTE_CATALOGUE_MEMBERS:
            from_attributes = _statement(name, attributes.get(name), in_attributes=True)
            _require(value is None or from_attributes is None or value == from_attributes, "clip_attributes_disagree")
            value = from_attributes if value is None else value
        if value is None and name in _GENERATOR_MEMBERS:
            value = _statement(name, generator.get(_GENERATOR_MEMBERS[name]))
        if value is not None:
            found[name] = value
    return ClipCatalogue(**found)


@dataclass(frozen=True)
class HeldOutClip:
    """One held-out clip as its set's record states it; the audio is read and checked when a stream is written."""

    clip_id: str
    kind: str
    split_group: str
    source: str
    path: Path
    frames: int
    file_sha256: str
    pcm_sha256: str
    # Absent for a clip rebuilt from a document that does not carry the catalogue (the gate material).
    catalogue: ClipCatalogue = ClipCatalogue()


def read_set_clips(directory, split, *, refusal_prefix=REFUSAL_PREFIX, wanted=None, check_row=None) -> list:
    """``[(HeldOutClip, row)]`` of ``split`` in a set directory (public importer or generated set layout).

    The one reader of a set directory's records: the layout dispatch, the train groups, the containment of every clip
    path in the directory and the refusal of a split group that also trains. ``wanted(row)`` narrows the rows of the
    split (default: all), ``check_row(row)`` states the caller's own attribute checks and runs on each wanted row
    before its clip is built. Refusals are named ``<refusal_prefix><reason>``; an empty result is the caller's to refuse.
    """
    def refuse(reason):
        return ContractError(refusal_prefix + reason)

    if split not in HELD_OUT_SPLITS:
        raise refuse("split")
    directory = Path(directory)
    try:
        document = json.loads((directory / RECORDS_FILE).read_bytes())
    except (OSError, ValueError) as error:
        raise refuse("records_unreadable") from error
    try:
        if "records" in document:
            pairs, source = [(record["row"], record.get("generator")) for record in document["records"]], document["set"]
        else:
            pairs, source = [(row, None) for row in [*document["rows"], *document["heldout_rows"]]], document["source"]
        if not _is_text(source):
            raise refuse("records_layout")
        train_groups = {row["split_group"] for row, _ in pairs if row["split"] == TRAIN_SPLIT}
        selected = [(row, generator) for row, generator in pairs
                    if row["split"] == split and (wanted is None or wanted(row))]
        clips = []
        for row, generator in selected:
            if check_row is not None:
                check_row(row)
            clips.append((HeldOutClip(row["id"], row["negative_kind"], row["split_group"], source,
                                      directory / row["source"]["path"], row["canonical"]["frames"],
                                      row["source"]["sha256"], row["canonical"]["pcm_sha256"],
                                      read_clip_catalogue(row, generator)), row))
    except (KeyError, TypeError, AttributeError) as error:
        raise refuse("records_layout") from error
    root = directory.resolve()
    if not all(root in clip.path.resolve().parents for clip, _ in clips):
        raise refuse("clip_path")
    # A group that also trains would make the clip's speaker, fold or artist known to the head.
    if any(clip.split_group in train_groups for clip, _ in clips):
        raise refuse("group_in_train")
    return clips


def read_held_out_clips(directory, split) -> list:
    """The clips of ``split`` in a negative set directory (public importer or generated set layout)."""
    clips = [clip for clip, _ in read_set_clips(directory, split)]
    _require(bool(clips), "no_clips")
    return clips


def load_clip_pcm(clip: HeldOutClip) -> np.ndarray:
    """The clip's samples, after the file and the PCM match what the record states."""
    try:
        file_sha256 = _sha256(clip.path.read_bytes())
    except OSError as error:
        raise ContractError("stream_evaluation_clip_unreadable") from error
    pcm = stream_scoring.read_wav_int16(clip.path)
    _require(file_sha256 == clip.file_sha256 and len(pcm) == clip.frames
             and _sha256(pcm.tobytes()) == clip.pcm_sha256, "clip_changed")
    return pcm


# ----------------------------------------------------------------------------------------------
# Real room context
# ----------------------------------------------------------------------------------------------

def longest_zero_run(pcm) -> int:
    """Length of the longest run of exact zeros in ``pcm``."""
    nonzero = np.flatnonzero(pcm)
    if nonzero.size == 0:
        return len(pcm)
    return int(np.diff(np.concatenate(([-1], nonzero, [len(pcm)]))).max()) - 1


def budget_samples(budget_seconds) -> int:
    """The budget in whole steps (the tape is cut at a step so that every take starts on one)."""
    _require(type(budget_seconds) in (int, float) and budget_seconds > 0, "context_budget")
    steps = int(round(budget_seconds * stream_scoring.SAMPLE_RATE, 3)) // stream_scoring.STEP_SAMPLES
    _require(steps > 0, "context_budget")
    return steps * stream_scoring.STEP_SAMPLES


def measure_recording(path) -> dict:
    """Length, level and digital-zero content of one recording (nothing of its audio is kept)."""
    pcm = stream_scoring.read_wav_int16(path)
    _require(len(pcm) >= stream_scoring.STEP_SAMPLES, "measure_short")
    floating = pcm.astype(np.float64) / INT16_FULL_SCALE
    step = stream_scoring.STEP_SAMPLES
    steps = len(pcm) // step
    step_rms = np.sqrt(np.mean(np.square(floating[:steps * step].reshape(steps, step)), axis=1))

    def decibels(value):
        return None if value <= 0 else round(20 * float(np.log10(value)), 2)

    zero_run = longest_zero_run(pcm)
    return {"path": Path(path).resolve().as_posix(), "sha256": _sha256(Path(path).read_bytes()),
            "samples": len(pcm), "seconds": round(len(pcm) / stream_scoring.SAMPLE_RATE, 3),
            "rms_dbfs": decibels(float(np.sqrt(np.mean(np.square(floating))))),
            "peak_dbfs": decibels(float(np.abs(floating).max())),
            "step_rms_dbfs": {"minimum": decibels(float(step_rms.min())), "median": decibels(float(np.median(step_rms))),
                              "maximum": decibels(float(step_rms.max()))},
            "zero_samples": int((pcm == 0).sum()), "zero_fraction": round(float((pcm == 0).mean()), 6),
            "longest_zero_run": zero_run, "digital_zero_steps": int((step_rms == 0).sum()),
            "accepted_as_context": zero_run < step}


class ContextPool:
    """Room recordings played back to back as one tape, at most ``budget_seconds`` of it, and cycled.

    The streams take from the tape in turn, each continuing where the previous take stopped, so every stretch
    is used before any is used again. Every sample taken is real recorded audio, and every take is logged
    by owner (a stream) to measure how much context the streams share.
    """

    def __init__(self, paths, warmup_steps, maximum_offset, budget_seconds):
        _require(bool(paths) and len(set(paths)) == len(paths), "context_files")
        budget = budget_samples(budget_seconds)
        arrays, self.files = [], []
        for path in paths:
            pcm = stream_scoring.read_wav_int16(path)
            # Each recording is also scored alone (``room-context`` set): it needs steps after warmup.
            _require((len(pcm) - maximum_offset) // stream_scoring.STEP_SAMPLES > warmup_steps, "context_short")
            _require(longest_zero_run(pcm) < stream_scoring.STEP_SAMPLES, "context_zeros")
            arrays.append(pcm)
            self.files.append({"path": Path(path).resolve().as_posix(), "sha256": _sha256(Path(path).read_bytes()),
                               "samples": len(pcm)})
        tape = np.concatenate(arrays)
        self.delivered_samples = len(tape)
        self.budget_samples = budget
        self._pcm = tape[:min(len(tape), budget) // stream_scoring.STEP_SAMPLES * stream_scoring.STEP_SAMPLES]
        # A tape shorter than one gap would repeat inside a single gap.
        _require(len(self._pcm) >= context_samples(warmup_steps), "context_budget")
        self._cursor = 0
        self.taken = 0
        self.takes = {}

    def take(self, count, owner) -> np.ndarray:
        """The next ``count`` samples (whole steps), continuing where the last call stopped, wrapping at the end."""
        step = stream_scoring.STEP_SAMPLES
        _require(count > 0 and count % step == 0, "context_take")
        out = np.empty(count, np.int16)
        filled = 0
        while filled < count:
            size = min(count - filled, len(self._pcm) - self._cursor)
            out[filled:filled + size] = self._pcm[self._cursor:self._cursor + size]
            self.takes.setdefault(owner, []).append((self._cursor // step, size // step))
            self._cursor = (self._cursor + size) % len(self._pcm)
            filled += size
        self.taken += count
        return out

    @property
    def samples(self) -> int:
        return len(self._pcm)

    def sharing(self) -> dict:
        """How much of the tape each stream and set uses that other streams or sets use as well."""
        return context_sharing(self.takes, len(self._pcm) // stream_scoring.STEP_SAMPLES)


def _stretch_statistics(counts, group_of) -> dict:
    """``{group: figures}`` over the rows of ``counts`` (one per stream, one column per step of the tape).

    A group is one stream or one set. A stretch is shared when a stream of another group uses it too.
    """
    groups = {}
    for row, group in enumerate(group_of):
        groups.setdefault(group, []).append(row)
    used = np.stack([(counts[rows] > 0).any(axis=0) for rows in groups.values()])
    users_per_stretch = used.sum(axis=0)
    result = {}
    for index, (group, rows) in enumerate(groups.items()):
        mine = used[index]
        taken = int(counts[rows].sum())
        distinct = int(mine.sum())
        shared = int((users_per_stretch[mine] > 1).sum())
        result[group] = {"steps_taken": taken, "distinct_steps": distinct, "steps_used_again_inside": taken - distinct,
                         "shared_steps": shared, "shared_fraction": shared / distinct,
                         "shared_with": int(used[:, mine].any(axis=1).sum()) - 1,
                         "most_users_of_one_stretch": int(users_per_stretch[mine].max())}
    return result


def context_sharing(takes, tape_steps) -> dict:
    """Sharing figures from the logged takes ``{(set, file): [(first step, steps)]}``.

    ``streams`` and ``sets`` hold, per stream and per set: the steps taken, the distinct steps of the tape
    they cover, the steps used again inside the group, the fraction of the distinct steps that a stream of
    another group uses as well, how many other groups share any of them, and the most groups on one stretch.
    ``uses`` states how evenly the tape is used (the use count of every step lies between minimum and maximum).
    """
    owners = sorted(takes)
    counts = np.zeros((len(owners), tape_steps), np.int32)
    for row, owner in enumerate(owners):
        for first, steps in takes[owner]:
            counts[row, first:first + steps] += 1
    streams = _stretch_statistics(counts, owners)
    sets = _stretch_statistics(counts, [owner[0] for owner in owners])
    uses = counts.sum(axis=0)
    return {"tape_steps": tape_steps,
            "uses": {"minimum": int(uses.min()), "maximum": int(uses.max())},
            "streams": {f"{owner[0]}/{owner[1]}": value for owner, value in streams.items()},
            "sets": sets}


# ----------------------------------------------------------------------------------------------
# Streams
# ----------------------------------------------------------------------------------------------

def context_samples(warmup_steps) -> int:
    """Lead-in and gap length: every start offset puts the first clip sample on a step after warmup."""
    return (warmup_steps + 1) * stream_scoring.STEP_SAMPLES


def context_demand_steps(groups) -> int:
    """Steps of room recording a set's streams take: a lead-in and one gap per clip, each ``warmup + 1`` steps long
    (in units of that length, the order in which sets are laid on the tape)."""
    return sum(len(members) + 1 for members in groups.values())


def write_stream(path, clips, context: ContextPool, length, owner) -> dict:
    """Write one stream (lead-in, then each clip followed by a gap) and return its map entry.

    ``owner`` names the stream in the context pool's log of takes (``(set name, file name)``).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    digest, position, placed = hashlib.sha256(), 0, []
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(stream_scoring.SAMPLE_WIDTH_BYTES)
        output.setframerate(stream_scoring.SAMPLE_RATE)

        def emit(pcm):
            nonlocal position
            payload = np.ascontiguousarray(pcm, dtype=PCM_DTYPE).tobytes()
            output.writeframes(payload)
            digest.update(payload)
            position += len(pcm)

        emit(context.take(length, owner))
        for clip in clips:
            start = position
            emit(load_clip_pcm(clip))
            placed.append({"id": clip.clip_id, "kind": clip.kind, "start": start, "end": position,
                           "pcm_sha256": clip.pcm_sha256, "catalogue": clip.catalogue.members()})
            emit(context.take(length, owner))
    return {"samples": position, "pcm_sha256": digest.hexdigest(), "clips": placed}


def require_channels(channels) -> tuple:
    """The channels of a build: at least one, each a well-formed id, none repeated."""
    channels = tuple(channels)
    _require(bool(channels) and len(set(channels)) == len(channels)
             and all(stream_scoring.is_channel_id(channel) for channel in channels), "channels")
    return channels


def clip_channel(stated, channels) -> str:
    """The channel of a clip: the one its record states, which must be named, else the only channel named."""
    if stated is None:
        _require(len(channels) == 1, "clip_channel_unstated")
        return channels[0]
    _require(stated in channels, "clip_channel")
    return stated


@dataclass(frozen=True)
class PlannedSet:
    """One set of the evaluation: its channel and its clips per split group, sorted by id."""

    channel: str
    groups: dict


def plan_sets(clips, split, channels) -> dict:
    """``{set name: PlannedSet}``; one set per source, kind and channel, its clips grouped by split group."""
    _require(len({clip.clip_id for clip in clips}) == len(clips), "clip_repeated")
    channels = require_channels(channels)
    sets = {}
    for clip in clips:
        channel = clip_channel(clip.catalogue.channel, channels)
        name = f"{clip.source}-{split}-{clip.kind.replace('_', '-')}-{channel.replace('_', '-')}"
        sets.setdefault(name, (channel, {}))[1].setdefault(clip.split_group, []).append(clip)
    return {name: PlannedSet(channel, {group: sorted(members, key=lambda clip: clip.clip_id)
                                       for group, members in sorted(groups.items())})
            for name, (channel, groups) in sorted(sets.items())}


def context_note(pool, figures) -> str:
    """The sentence stating how much of a set's context streams of other sets use as well."""
    rate, step = stream_scoring.SAMPLE_RATE, stream_scoring.STEP_SAMPLES
    return (f"Room context: {pool.samples / rate:.0f} s of room recording in use (budget {pool.budget_samples / rate:.0f} s, "
            f"delivered {pool.delivered_samples / rate:.0f} s); this set took {figures['steps_taken'] * step / rate:.0f} s "
            f"from {figures['distinct_steps'] * step / rate:.0f} s of distinct room, "
            f"{figures['shared_fraction']:.0%} of which streams of {figures['shared_with']} other set(s) use as well "
            f"(at most {figures['most_users_of_one_stretch']} set(s) on one stretch), and "
            f"{figures['steps_used_again_inside'] * step / rate:.0f} s of it repeats inside the set. "
            "A wake caused by one stretch of the room can recur in the sets that share it, so the sets are not independent evidence.")


def set_notes(clips) -> list:
    notes = [STREAM_NOTE, RECALL_NOTE]
    if any(clip.source in PUBLISHED_SPLIT_GROUP_SOURCES for clip in clips):
        notes.insert(0, FLEURS_NOTE)
    return notes


# ----------------------------------------------------------------------------------------------
# Runtime manifest and asset root
# ----------------------------------------------------------------------------------------------

def runtime_manifest_document(threshold, warmup_steps, cooldown_samples) -> dict:
    """A personal runtime manifest in the form without a ``version`` member, checked by the scorer's own parser."""
    document = {"schema": stream_scoring.UNVERSIONED_RUNTIME_SCHEMA,
                "melAsset": f"{stream_scoring.ASSET_ROOT_PREFIX}{MEL_FILE}",
                "embeddingAsset": f"{stream_scoring.ASSET_ROOT_PREFIX}{EMBEDDING_FILE}",
                "classifierAsset": f"{stream_scoring.ASSET_ROOT_PREFIX}{CLASSIFIER_FILE}",
                "threshold": threshold, "warmupSteps": warmup_steps, "cooldownSamples": cooldown_samples}
    stream_scoring.RuntimeManifest.parse(document)
    return document


def runtime_values_from_report(path) -> dict:
    """The threshold, warmup and cooldown a stream-scoring report recorded."""
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        runtime = report["runtime"]
        _require(report["kind"] == stream_scoring.REPORT_KIND, "runtime_report")
        return {"threshold": runtime["threshold"], "warmup_steps": runtime["warmup_steps"],
                "cooldown_samples": runtime["cooldown_samples"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ContractError("stream_evaluation_runtime_report") from error


def write_asset_root(root, mel, embedding, classifier, runtime_document) -> dict:
    """Create ``<root>/assets/models/personal`` with the three models and the manifest; returns their sha256."""
    pins = backbone_pins()
    models = {"mel": Path(mel), "embedding": Path(embedding), "classifier": Path(classifier)}
    try:
        payloads = {role: path.read_bytes() for role, path in models.items()}
    except OSError as error:
        raise ContractError("stream_evaluation_model_unreadable") from error
    hashes = {role: _sha256(payload) for role, payload in payloads.items()}
    _require(hashes["mel"] == pins["mel"] and hashes["embedding"] == pins["embedding"], "frontend_pin")
    directory = Path(root) / ASSET_DIRECTORY
    directory.mkdir(parents=True)
    for role, name in (("mel", MEL_FILE), ("embedding", EMBEDDING_FILE), ("classifier", CLASSIFIER_FILE)):
        (directory / name).write_bytes(payloads[role])
    (directory / RUNTIME_MANIFEST_FILE).write_text(_json_text(runtime_document), encoding="utf-8")
    return hashes


# ----------------------------------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------------------------------

def _create_destination(output_dir: Path):
    stream_scoring.require_report_destination(output_dir)
    try:
        output_dir.mkdir(parents=True)
    except FileExistsError as error:
        raise ContractError("stream_evaluation_output_exists") from error


def build_inputs(output_dir, *, negatives, split, channels, context_channel, context_files, context_budget_seconds,
                 offsets, models, runtime_values) -> dict:
    """Write the asset root, runtime manifest, context streams, stream map and evaluation manifest."""
    output_dir = Path(output_dir)
    channels = require_channels(channels)
    _require(context_channel in channels, "context_channel")
    runtime_document = runtime_manifest_document(**runtime_values)
    warmup = runtime_document["warmupSteps"]
    length = context_samples(warmup)
    clips = [clip for directory in negatives for clip in read_held_out_clips(directory, split)]
    sets = plan_sets(clips, split, channels)
    context = ContextPool([Path(path) for path in context_files], warmup, max(offsets), context_budget_seconds)
    _create_destination(output_dir)
    try:
        hashes = write_asset_root(output_dir / ASSET_ROOT_DIRECTORY, **models, runtime_document=runtime_document)
        streams, planned = [], []
        # Smallest context demand first: the sets before the first wrap have stretches of their own, and the sets
        # that wrap over them (demand above the tape) are the largest.
        for name, planned_set in sorted(sets.items(), key=lambda item: (context_demand_steps(item[1].groups), item[0])):
            paths = []
            for index, members in enumerate(planned_set.groups.values()):
                relative = f"{STREAM_DIRECTORY}/{name}/{index:03d}.wav"
                entry = write_stream(output_dir / relative, members, context, length, (name, f"{index:03d}.wav"))
                streams.append({"set": name, "file": f"{index:03d}.wav", "channel": planned_set.channel,
                                "split_group": members[0].split_group,
                                "kind": members[0].kind, "source": members[0].source, **entry})
                paths.append(relative)
            members = [clip for group in planned_set.groups.values() for clip in group]
            planned.append((name, planned_set.channel, paths, members))
        planned.sort(key=lambda item: item[0])
        sharing = context.sharing()
        for entry in streams:
            entry["context"] = sharing["streams"][f"{entry['set']}/{entry['file']}"]
        evaluation_sets = [{"name": name, "kind": stream_scoring.SET_KIND_NON_PHRASE,
                            "context": f"{members[0].source} {members[0].kind} clips of split {split} in room context streams",
                            "channel": channel, "paths": paths,
                            "notes": [*set_notes(members), context_note(context, sharing["sets"][name])]}
                           for name, channel, paths, members in planned]
        evaluation_sets.append({"name": CONTEXT_SET_NAME, "kind": stream_scoring.SET_KIND_NON_PHRASE,
                                "context": "the room recordings that fill the streams, scored alone",
                                "channel": context_channel,
                                "paths": [item["path"] for item in context.files], "notes": [STREAM_NOTE, RECALL_NOTE]})
        stream_map = {"schema": MAP_SCHEMA, "version": DOCUMENT_VERSION, "split": split, "offsets": list(offsets),
                      "lead_in_samples": length, "gap_samples": length, "model_sha256": hashes,
                      "context": {"files": context.files, "delivered_samples": context.delivered_samples,
                                  "budget_samples": context.budget_samples, "pool_samples": context.samples,
                                  "samples_used": context.taken, "repeats": context.taken / context.samples,
                                  "uses": sharing["uses"], "sets": sharing["sets"]},
                      "notes": [STREAM_NOTE, RECALL_NOTE], "streams": streams}
        evaluation = {"schema": stream_scoring.EVALUATION_SCHEMA, "version": stream_scoring.EVALUATION_VERSION,
                      "runtime_manifest": f"{ASSET_ROOT_DIRECTORY}/{ASSET_DIRECTORY}/{RUNTIME_MANIFEST_FILE}",
                      "asset_root": ASSET_ROOT_DIRECTORY, "offsets": list(offsets), "sets": evaluation_sets}
        (output_dir / STREAM_MAP_FILE).write_text(_json_text(stream_map), encoding="utf-8")
        (output_dir / EVALUATION_FILE).write_text(_json_text(evaluation), encoding="utf-8")
        # The scorer's own reader must accept what was written.
        stream_scoring.load_evaluation(output_dir / EVALUATION_FILE)
    except BaseException:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise
    return {"evaluation": output_dir / EVALUATION_FILE, "stream_map": output_dir / STREAM_MAP_FILE,
            "sets": {item["name"]: len(item["paths"]) for item in evaluation_sets},
            "context_repeats": stream_map["context"]["repeats"]}


# ----------------------------------------------------------------------------------------------
# Summary: the scoring report read per clip
# ----------------------------------------------------------------------------------------------

CONTEXT_REGION = "context"


def _place(stream, last_sample):
    """``(clip entry, region)`` of the sample that entered the stream last when a wake fired.

    The clip is the one whose samples entered last: its own samples (``clip``) and the room recording after
    them up to the next clip (``gap_after``). Before the first clip there is none (``context``, the lead-in).
    """
    if stream is None:
        return None, CONTEXT_REGION
    starts = [clip["start"] for clip in stream["clips"]]
    index = bisect_right(starts, last_sample) - 1
    if index < 0:
        return None, CONTEXT_REGION
    clip = stream["clips"][index]
    return clip, CLIP_REGION if last_sample < clip["end"] else GAP_REGION


def _wake_entry(offset, file, wake, stream) -> dict:
    """A wake of the report with its clip, region and time in the clip.

    ``time_in_clip_seconds`` is the audio of the stream from the clip's first sample up to and including the
    sample that completed the wake's step (it runs past the clip's length in its gap); ``None`` before the
    first clip.
    """
    wake_sample = round(wake["time_seconds"] * stream_scoring.SAMPLE_RATE)
    clip, region = _place(stream, wake_sample - 1)
    return {"offset": offset, "file": file, "time_seconds": wake["time_seconds"], "logit": wake["logit"],
            "score": wake["score"], "clip": None if clip is None else clip["id"], "region": region,
            "time_in_clip_seconds": None if clip is None else (wake_sample - clip["start"]) / stream_scoring.SAMPLE_RATE}


def _require_stream_channels(streams) -> None:
    """Every stream states its channel, and no clip of it states another."""
    for stream in streams.values():
        _require(stream_scoring.is_channel_id(stream.get("channel")), "map_channel")
        try:
            stated = {clip["catalogue"]["channel"] for clip in stream["clips"]}
        except (KeyError, TypeError) as error:
            raise ContractError("stream_evaluation_map_channel") from error
        _require(stated <= {None, stream["channel"]}, "clip_channel")


def summarize(report, stream_map) -> dict:
    """Per set: verdict, scored steps, clips, and every wake with its clip, region, time in the clip and logit.

    The sets and the verdicts are also grouped by channel. A report set must have the channel of its streams.
    """
    _require(isinstance(report, dict) and report.get("kind") == stream_scoring.REPORT_KIND
             and isinstance(stream_map, dict) and stream_map.get("schema") == MAP_SCHEMA, "summary_inputs")
    _require(stream_map.get("version") == DOCUMENT_VERSION, "map_version")
    warmup = report["runtime"]["warmup_steps"]
    streams = {(item["set"], item["file"]): item for item in stream_map["streams"]}
    _require_stream_channels(streams)
    summary_sets = []
    for entry in report["sets"]:
        _require(stream_scoring.is_channel_id(entry.get("channel")), "report_channel")
        wakes, steps_by_offset, clip_count, shares = [], {}, 0, []
        for file in entry["files"]:
            stream = streams.get((entry["name"], file["file"]))
            _require(stream is not None or entry["name"] == CONTEXT_SET_NAME, "report_mismatch")
            _require(stream is None or (stream["pcm_sha256"] == file["pcm_sha256"]
                                        and stream["samples"] == file["samples"]), "report_mismatch")
            _require(stream is None or stream["channel"] == entry["channel"], "report_mismatch")
            clip_count += len(stream["clips"]) if stream else 0
            if stream:
                shares.append({"file": file["file"], "clips": len(stream["clips"]), **stream["context"]})
            for result in file["offsets"]:
                key = str(result["offset"])
                steps_by_offset[key] = steps_by_offset.get(key, 0) + max(0, result["steps"] - warmup)
                wakes.extend(_wake_entry(result["offset"], file["file"], wake, stream) for wake in result["wakes"])
        item = {"name": entry["name"], "kind": entry["kind"], "context": entry["context"], "channel": entry["channel"],
                "passed": entry["passed"], "clips": clip_count, "scored_steps_by_offset": steps_by_offset, "wakes": wakes,
                "context_sharing": shares, "notes": entry.get("notes", [])}
        if clip_count:
            item["scored_steps_per_clip"] = min(steps_by_offset.values()) / clip_count
        summary_sets.append(item)
    return {"schema": SUMMARY_SCHEMA, "version": DOCUMENT_VERSION, "passed": report["passed"],
            "runtime": report["runtime"], "offsets": report["offsets"], "context": stream_map["context"],
            "notes": stream_map["notes"], "sets": summary_sets, "channels": stream_scoring.channel_groups(summary_sets)}


# ----------------------------------------------------------------------------------------------
# Command
# ----------------------------------------------------------------------------------------------

def _parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the evaluation inputs into a new directory")
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--split", choices=HELD_OUT_SPLITS, required=True)
    build.add_argument("--negatives", type=Path, action="append", required=True, help="negative set directory")
    build.add_argument("--context", type=Path, action="append", required=True, help="room recording (WAV)")
    build.add_argument("--context-budget-seconds", type=float, required=True,
                       help="most room audio the build uses, taken from the recordings in the order given")
    build.add_argument("--offsets", type=int, nargs="+", required=True)
    build.add_argument("--channel", action="append", required=True, help="a channel of the build (repeatable)")
    build.add_argument("--context-channel", required=True, help="the channel of the room recordings")
    for role in ("mel", "embedding", "classifier"):
        build.add_argument(f"--{role}", type=Path, required=True)
    build.add_argument("--runtime-from-report", type=Path)
    build.add_argument("--threshold", type=float)
    build.add_argument("--warmup-steps", type=int)
    build.add_argument("--cooldown-samples", type=int)
    measure = commands.add_parser("measure", help="length, level and digital-zero content of room recordings")
    measure.add_argument("--context", type=Path, action="append", required=True, help="room recording (WAV)")
    summary = commands.add_parser("summarize", help="read a scoring report per clip")
    summary.add_argument("--report", type=Path, required=True)
    summary.add_argument("--stream-map", type=Path, required=True)
    summary.add_argument("--output-dir", type=Path, required=True)
    return parser


def _runtime_values(arguments, parser) -> dict:
    explicit = {"threshold": arguments.threshold, "warmup_steps": arguments.warmup_steps,
                "cooldown_samples": arguments.cooldown_samples}
    if arguments.runtime_from_report is not None:
        if any(value is not None for value in explicit.values()):
            parser.error("--runtime-from-report excludes --threshold, --warmup-steps and --cooldown-samples")
        return runtime_values_from_report(arguments.runtime_from_report)
    if any(value is None for value in explicit.values()):
        parser.error("give --runtime-from-report or all of --threshold, --warmup-steps and --cooldown-samples")
    return explicit


def main(argv=None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "build":
        result = build_inputs(
            arguments.output_dir, negatives=arguments.negatives, split=arguments.split,
            channels=arguments.channel, context_channel=arguments.context_channel,
            context_files=arguments.context, context_budget_seconds=arguments.context_budget_seconds,
            offsets=arguments.offsets,
            models={"mel": arguments.mel, "embedding": arguments.embedding, "classifier": arguments.classifier},
            runtime_values=_runtime_values(arguments, parser))
        print(f"evaluation {result['evaluation']}")
        for name, streams in result["sets"].items():
            print(f"{name}: {streams} stream(s)")
        print(f"room context cycled {result['context_repeats']:.2f} times")
        return 0
    if arguments.command == "measure":
        print(_json_text([measure_recording(path) for path in arguments.context]), end="")
        return 0
    try:
        report = json.loads(arguments.report.read_text(encoding="utf-8"))
        stream_map = json.loads(arguments.stream_map.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContractError("stream_evaluation_summary_inputs") from error
    document = summarize(report, stream_map)
    stream_scoring.require_report_destination(arguments.output_dir)
    try:
        arguments.output_dir.mkdir(parents=True)
    except FileExistsError as error:
        raise ContractError("stream_evaluation_output_exists") from error
    (arguments.output_dir / SUMMARY_FILE).write_text(_json_text(document), encoding="utf-8")
    for item in document["sets"]:
        print(f"{'PASS' if item['passed'] else 'FAIL'} {item['name']}: {len(item['wakes'])} wake(s)")
    return 0 if document["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
