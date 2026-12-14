"""Impulse-response material of the catalogue: the responses the `impulse_response` transform convolves with.

The source configuration names the sets that are on, each with the directory its files were unpacked into, as
`impulse_responses`: `[{"set": "poliphone", "directory": ..., "splits": {<split group>: <split>, ...}},
{"set": "air_phone", "directory": ..., "splits": {...}},
{"set": "slr26", "directory": ..., "split": "train", "maximum_distance_m": ...}]`. The sets are closed: how their files
are named and encoded, their licences, the identity grammar and the splits their material may take are properties of the
sets. A simulated set also states the longest source-to-microphone distance to take, because its rooms were simulated far
beyond speaking distance; the distance of a response is the delay of its direct path (the largest sample) at the speed of
sound.

Every response is a source of its own with its own binding. It is transform material and never a row. Its split group is
the device or the room it describes, and the configuration gives each group one split, so that one acoustic environment
never spans two splits. A measured set states the split of every group it holds in `splits`: a group without one, or a
split for a group the set does not hold, is refused, and no code assigns one. A simulated set states one `split` for all
its rooms and is train material only. Which rows may use a response of a split is the channel step's custody rule
(`channel_step`). `sources.prepare_source` turns it into the samples a chain receives.
"""
from collections import namedtuple
import hashlib
import io
import re
import wave

import numpy as np

from tool.dataset_batch.custody import require, safe_path
from tool.dataset_batch.source_route import PUBLIC_CORPUS
from tool.personal_wake_word.document_kinds import TRAIN_SPLIT
from tool.personal_wake_word.negative_sources.source_configuration import SPLITS

# The member of the source configuration and the catalogue group of the same name.
CATALOG_MEMBER = "impulse_responses"
# The preparation operation of a response and the role of its catalogue row.
OPERATION = "impulse_response"
ROLE = "impulse_response"
ARRAY_ENCODING, WAV_ENCODING = "npy", "wav"
SPEED_OF_SOUND_M_PER_S = 343.0
DISTANCE_MEMBER = "maximum_distance_m"
# The member that assigns splits: one per split group of the set, or one for the whole set.
GROUP_SPLITS_MEMBER, SET_SPLIT_MEMBER = "splits", "split"
SCHEMA = "dataset-source-v1"
OCCASION_PREFIX = "measurement-"
OCCASION_AUTHORITY = "retained_source_occasion"
# The room name AIR misspells in its file names.
AIR_ROOM_NAMES = {"lecutre1": "lecture1"}
# The longest name under a set's directory that is matched against the set's grammar: the length of one file name
# component of NTFS or ext4. The names the sets publish are under 40 characters.
MAX_NAME_CHARACTERS = 255

# `files` finds the candidates under the set's directory and `name` is the grammar each of them must follow (a closed
# grammar of file names, not a judgement of open input);
# `identity` gives `(id, split group)` of a matched name. `sample_rate_hz` is the rate the set was published at.
# `split_member` is the member of the configuration entry that assigns splits, `allowed_splits` the splits it may give.
ResponseSet = namedtuple("ResponseSet", ("files", "name", "identity", "encoding", "sample_rate_hz", "provider",
                                         "license", "limited_by_distance", "split_member", "allowed_splits"))


def _device_identity(match):
    group = "ir-poliphone-" + match.group(1)
    return group, group


def _phone_room_identity(match):
    room, position, first, second = match.groups()
    group = "ir-air-" + AIR_ROOM_NAMES.get(room, room)
    return "%s-%s-%s_%s" % (group, position, first, second), group


def _simulated_room_identity(match):
    size, room, index = match.groups()
    group = "ir-sim-%s-Room%s" % (size, room)
    return "%s-%s" % (group, index), group


SETS = {
    # POLIPHONE `IRs_devices`: one response per phone, a float64 array at 44.1 kHz.
    "poliphone": ResponseSet(
        "IR_*.npy", re.compile(r"IR_([a-z0-9]+(?:_[a-z0-9]+)*)\.npy"), _device_identity, ARRAY_ENCODING, 44100,
        "poliphone", {"id": "CC-BY-4.0", "attribution": "POLIPHONE, doi 10.1109/ACCESS.2025.3545152, "
                                                        "Zenodo 10.5281/zenodo.13903412"}, False,
        GROUP_SPLITS_MEMBER, SPLITS),
    # AIR 1.4 phone mock-up: hand-held and hands-free responses per room, 24-bit at 48 kHz. The binaural files of
    # the same archive are not taken.
    "air_phone": ResponseSet(
        "air_phone_*.wav", re.compile(r"air_phone_([a-z]+[0-9]*)_(hhp|hfrp)_([0-9])_([0-9])\.wav"),
        _phone_room_identity, WAV_ENCODING, 48000, "air",
        {"id": "MIT", "attribution": "M. Jeub et al., Aachen Impulse Response Database v1.4, "
                                     "(c) 2011 RWTH Aachen University"}, False, GROUP_SPLITS_MEMBER, SPLITS),
    # OpenSLR SLR26 simulated room responses, 16-bit at 16 kHz. Train material only: the devices
    # and rooms held back for evaluation are measured ones.
    "slr26": ResponseSet(
        "*room/Room*/*.wav", re.compile(r"(small|medium|large)room/Room([0-9]{3})/Room\2-([0-9]{5})\.wav"),
        _simulated_room_identity, WAV_ENCODING, 16000, "openslr26",
        {"id": "Apache-2.0", "attribution": "OpenSLR SLR26, simulated room impulse responses"}, True,
        SET_SPLIT_MEMBER, (TRAIN_SPLIT,)),
}


def decode_response(content, encoding, sample_rate_hz):
    """The mono float64 samples of one response file: an array as stored, PCM at full scale 1.0.

    A file of another form, channel count or rate than the set's, and a silent or non-finite one, is refused.
    """
    if encoding == ARRAY_ENCODING:
        samples = np.load(io.BytesIO(content), allow_pickle=False)
        require(samples.dtype == np.dtype("<f8") and samples.ndim == 1, "impulse_response_format")
    else:
        require(encoding == WAV_ENCODING, "impulse_response_format")
        with wave.open(io.BytesIO(content), "rb") as stream:
            width, frames = stream.getsampwidth(), stream.getnframes()
            require(stream.getcomptype() == "NONE" and stream.getnchannels() == 1 and width in (2, 3)
                    and stream.getframerate() == sample_rate_hz, "impulse_response_format")
            payload = stream.readframes(frames)
        require(len(payload) == frames * width, "impulse_response_format")
        # Each sample moves to the top bytes of a 32-bit word, which keeps its sign at every width.
        words = np.zeros((frames, 4), dtype=np.uint8)
        words[:, 4 - width:] = np.frombuffer(payload, dtype=np.uint8).reshape(frames, width)
        samples = words.view("<i4")[:, 0] / float(1 << 31)
    require(len(samples) > 0 and np.isfinite(samples).all() and np.any(samples), "impulse_response_silent")
    return samples


def direct_path_index(samples):
    """The sample of the direct path: the first of the largest magnitude."""
    return int(np.argmax(np.abs(samples)))


def _entry_set(entry):
    """The `ResponseSet` of a configuration entry, whose members are closed per set."""
    require(isinstance(entry, dict) and isinstance(entry.get("set"), str), "impulse_responses_invalid")
    name = entry["set"]
    require(name in SETS, "impulse_response_set_unknown: " + name)
    definition = SETS[name]
    members = {"set", "directory", definition.split_member}
    members |= {DISTANCE_MEMBER} if definition.limited_by_distance else set()
    require(set(entry) == members and isinstance(entry["directory"], str) and entry["directory"].strip(),
            "impulse_responses_invalid: " + name)
    if definition.limited_by_distance:
        limit = entry[DISTANCE_MEMBER]
        require(type(limit) in (int, float) and limit > 0, "impulse_responses_invalid: %s.%s" % (name, DISTANCE_MEMBER))
    if definition.split_member == GROUP_SPLITS_MEMBER:
        require(isinstance(entry[GROUP_SPLITS_MEMBER], dict),
                "impulse_responses_invalid: %s.%s" % (name, GROUP_SPLITS_MEMBER))
        stated = sorted(entry[GROUP_SPLITS_MEMBER].items())
    else:
        stated = [(name, entry[SET_SPLIT_MEMBER])]
    for subject, split in stated:
        require(split in definition.allowed_splits, "impulse_response_split_invalid: %s: %s" % (subject, split))
    return definition


def _split_of(entry, definition, group):
    """The split the configuration entry gives the split group; there is none to fall back on."""
    if definition.split_member == SET_SPLIT_MEMBER:
        return entry[SET_SPLIT_MEMBER]
    require(group in entry[GROUP_SPLITS_MEMBER], "impulse_response_split_missing: " + group)
    return entry[GROUP_SPLITS_MEMBER][group]


def _row(identifier, group, split, binding, definition, policy):
    return {"schema": SCHEMA, "id": identifier, "base_id": identifier, "provider": definition.provider,
            "voice": ROLE, "role": ROLE, "split": split, "split_group": group,
            "occasion": {"id": OCCASION_PREFIX + group, "authority": OCCASION_AUTHORITY, "recording_date": None},
            "lineage": [identifier], "aliases": [], "license": dict(definition.license),
            "original": {"route": PUBLIC_CORPUS}, "source": binding,
            "preparation": {"operation": OPERATION, "encoding": definition.encoding,
                            "sample_rate_hz": definition.sample_rate_hz,
                            "max_source_bytes": policy["limits"]["max_source_bytes"],
                            "conversion": {"sample_rate": policy["canonical"]["sample_rate_hz"],
                                           "resampling": policy["resampling"]}}}


def response_identity(set_name, name):
    """`(id, split group)` of a response file of a set, from its `/`-separated name under the set's directory.

    A name longer than `MAX_NAME_CHARACTERS`, which is not matched at all, or outside the set's grammar is refused.
    """
    definition = SETS[set_name]
    match = definition.name.fullmatch(name) if len(name) <= MAX_NAME_CHARACTERS else None
    require(match is not None, "impulse_response_file_name: " + name)
    return definition.identity(match)


def _set_rows(entry, definition, policy):
    root = safe_path(entry["directory"])
    rows = []
    for found in sorted(root.glob(definition.files)):
        name = found.relative_to(root).as_posix()
        identifier, group = response_identity(entry["set"], name)
        path = safe_path(str(found))
        require(path.stat().st_size <= policy["limits"]["max_source_bytes"], "binding_bound")
        content = path.read_bytes()
        if definition.limited_by_distance:
            samples = decode_response(content, definition.encoding, definition.sample_rate_hz)
            distance = direct_path_index(samples) / definition.sample_rate_hz * SPEED_OF_SOUND_M_PER_S
            if distance > entry[DISTANCE_MEMBER]:
                continue
        binding = {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
        rows.append(_row(identifier, group, _split_of(entry, definition, group), binding, definition, policy))
    return rows


def impulse_response_sources(config, sources, policy):
    """The catalogue rows of every set the source configuration turns on, by id; their bindings join `sources`.

    A configuration without `impulse_responses` has none. A set that gives no response (a wrong directory, or a
    distance no response is within) is refused, and so is a split stated for a group the set does not hold, so that a
    held-back group cannot go missing unnoticed.
    """
    entries = config.get(CATALOG_MEMBER, [])
    require(isinstance(entries, list), "impulse_responses_invalid")
    definitions = [_entry_set(entry) for entry in entries]
    names = [entry["set"] for entry in entries]
    require(len(set(names)) == len(names), "impulse_response_set_repeated")
    rows = []
    for entry, definition in zip(entries, definitions):
        found = _set_rows(entry, definition, policy)
        require(bool(found), "impulse_response_set_empty: " + entry["set"])
        unknown = sorted(set(entry.get(GROUP_SPLITS_MEMBER, ())) - {row["split_group"] for row in found})
        require(not unknown, "impulse_response_split_group_unknown: " + ", ".join(unknown))
        rows.extend(found)
    sources.extend(row["source"] for row in rows)
    return sorted(rows, key=lambda row: row["id"])
