"""A set of clips: the form of source sets and evaluation sets.

A directory with a ``records.json`` is the set it describes. Four layouts are read, those of the public
negative importers (``rows`` and ``heldout_rows``), of the generated negative sets (``records``, one ``row``
each, beside ``registry.json``), of the public background recordings (``recordings``, which the dataset
renderer reads as ``public_backgrounds``) and of a set of array and raw PCM sample files (``sample_files``).
The version holds the documents and exactly the clips they name; anything else in the directory (downloads,
partial files) stays behind, except that a WAV file the records of a background set do not name, or a sample
file the records of a sample file set do not list, is refused. Every clip is read and compared with its record
before it is offered.

A directory without ``records.json`` is a plain directory of recordings: the version holds every WAV file in
it, at any depth, and nothing else. The directory is only read.

An evaluation set of either form also holds the directory's ``evaluation.json``, without which it is refused:
the stream scorer's evaluation manifest, which says which clips form which test set and which ``compare`` reads.
"""

import hashlib
import os
from pathlib import Path
import wave

from tool.dataset_batch.cohorts import public_backgrounds
from tool.personal_wake_word.negative_sources import generated_set, negative_records
from tool.personal_wake_word.prepared_runtime.stream_evaluation_inputs import EVALUATION_FILE

from ..file_list import FileEntry, require_relative_path
from ..refusal import Refusal, require
from . import StagedVersion, sample_files
from .stage_files import digest_of, directory_of, file_entry, path_in, read_document, redirected

RECORDS_FILE = negative_records.RECORDS_FILE
REGISTRY_FILE = generated_set.REGISTRY_FILE
REPORT_FILE = generated_set.REPORT_FILE
PUBLIC_LAYOUT = (negative_records.RECORDS_SCHEMA, negative_records.RECORDS_VERSION)
GENERATED_LAYOUT = (generated_set.SET_SCHEMA, generated_set.SET_VERSION)
BACKGROUND_LAYOUT = (public_backgrounds.RECORDS_SCHEMA, public_backgrounds.RECORDS_VERSION)
SAMPLE_FILE_LAYOUT = sample_files.LAYOUT
WAV_SUFFIX = ".wav"
_EVALUATION_KIND = "eval-set"
# The sample format of a PCM sample width in bytes, as the WAV header states it.
SAMPLE_FORMATS = {1: "pcm_u8", 2: "pcm_s16le", 3: "pcm_s24le", 4: "pcm_s32le"}
_LAYOUTS = (PUBLIC_LAYOUT, GENERATED_LAYOUT, BACKGROUND_LAYOUT, SAMPLE_FILE_LAYOUT)
_FRAMES_PER_READ = 65536
# The header of a data chunk written as a stream: its length was not known then, so every bit of its size is set.
_STREAMING_DATA_HEADER = b"data" + (0xFFFFFFFF).to_bytes(4, "little")
_FORMAT_MEMBERS = ("sample_rate_hz", "channels", "sample_width_bytes")


def _wav_format(found_format):
    """``(sample_rate_hz, channel_count, sample_format)`` of a WAV header's (rate, channels, sample width)."""
    rate, channels, width = found_format
    require(width in SAMPLE_FORMATS, "clip_format_unsupported", f"sample width of {width} bytes")
    return rate, channels, SAMPLE_FORMATS[width]


def _audio(path: Path, relative: str):
    """The format, frame count and PCM digest of a WAV file, all of whose samples are read, and whether it holds
    the samples its header declares. A data chunk written as a stream declares those up to the end of the file."""
    pcm = hashlib.sha256()
    try:
        with open(path, "rb") as source, wave.open(source, "rb") as reader:
            # wave leaves the file at the first sample, directly behind the header of the data chunk.
            first_sample = source.tell()
            source.seek(first_sample - len(_STREAMING_DATA_HEADER))
            streamed = source.read(len(_STREAMING_DATA_HEADER)) == _STREAMING_DATA_HEADER
            found_format = (reader.getframerate(), reader.getnchannels(), reader.getsampwidth())
            frames = reader.getnframes()
            received = 0
            while block := reader.readframes(_FRAMES_PER_READ):
                pcm.update(block)
                received += len(block)
    except (wave.Error, EOFError):
        raise Refusal("clip_format_unsupported", f"{relative} is not a PCM WAV file") from None
    frame_bytes = found_format[1] * found_format[2]
    declared = frames * frame_bytes
    if streamed:
        declared = path.stat().st_size - first_sample
        frames = declared // frame_bytes
    complete = received == declared == frames * frame_bytes
    return found_format, frames, pcm.hexdigest(), complete


# ---------------------------------------------------------------------------- a set with records

def _layout(records):
    layout = (records.content.get("schema"), records.content.get("version"))
    records.require(type(layout[1]) is int and layout in _LAYOUTS, f"it is of no known layout: {layout}")
    return layout


def _rows(root: Path, records, layout):
    """The rows of the layouts that state one per clip and the entries of the further documents they consist of."""
    if layout == PUBLIC_LAYOUT:
        return [*records.member("rows", of=list), *records.member("heldout_rows", of=list)], []
    items = records.member("records", of=list)
    records.require(all(isinstance(item, dict) and "row" in item for item in items), "it lacks its records")
    further = [read_document(root, REGISTRY_FILE)[1]]
    if (root / REPORT_FILE).is_file():
        further.append(read_document(root, REPORT_FILE)[1])
    return [item["row"] for item in items], further


def _recorded_clip(root: Path, row):
    """The file entry and audio format of one row, whose file must be what the row records."""
    try:
        source, canonical = row["source"], row["canonical"]
        relative, recorded = source["path"], source["sha256"]
        expected_format = tuple(canonical[member] for member in _FORMAT_MEMBERS)
        frames, pcm_sha256 = canonical["frames"], canonical["pcm_sha256"]
    except (KeyError, TypeError):
        raise Refusal("stage_document_invalid", "a row lacks its source or canonical members") from None
    require_relative_path(relative, "stage_document_invalid")
    require(all(type(value) is int and value > 0 for value in (*expected_format, frames))
            and type(recorded) is str and type(pcm_sha256) is str,
            "stage_document_invalid", f"the record of {relative} states no audio format or digest")
    path = path_in(root, relative)
    size, digest = path.stat().st_size, digest_of(path)
    require(digest == recorded and source.get("bytes", size) == size, "file_digest_mismatch",
            f"{relative} does not hold the recorded bytes")
    found_format, found_frames, found_pcm_sha256, complete = _audio(path, relative)
    require(complete and (found_format, found_frames, found_pcm_sha256) == (expected_format, frames, pcm_sha256),
            "clip_record_mismatch", f"the audio of {relative} is not what its record states")
    return FileEntry(relative, size, digest), _wav_format(found_format)


def _background_clip(root: Path, records, record, kinds):
    """The file entry and audio format of one background recording, whose file must be what the record states."""
    try:
        public_backgrounds.check_record(record, kinds)
    except ValueError as error:
        raise Refusal("stage_document_invalid", f"{RECORDS_FILE}: {error}") from None
    audio, provenance = record["audio"], record["provenance"]
    recorded_bytes, rate, frames = audio["bytes"], provenance.get("sample_rate_hz"), provenance.get("frames")
    records.require(all(type(value) is int and value > 0 for value in (recorded_bytes, rate, frames))
                    and type(audio["sha256"]) is str,
                    f"the record of {record['id']} states no size, sample rate, frame count or digest")
    relative = audio["file"]
    require_relative_path(relative, "stage_document_invalid")
    path = path_in(root, relative)
    size, digest = path.stat().st_size, digest_of(path)
    require(digest == audio["sha256"] and size == recorded_bytes, "file_digest_mismatch",
            f"{relative} does not hold the recorded bytes")
    expected_format = (rate, negative_records.CHANNELS, negative_records.SAMPLE_WIDTH_BYTES)
    found_format, found_frames, _, complete = _audio(path, relative)
    require(complete and (found_format, found_frames) == (expected_format, frames), "clip_record_mismatch",
            f"the audio of {relative} is not what its record states")
    return FileEntry(relative, size, digest), _wav_format(found_format)


def _background_clips(root: Path, records):
    """The clips of a set of background recordings. Every WAV file of the directory must be one of them: the
    records of a version state the licence of what it holds, so a file they do not name would hold none."""
    recordings = records.member("recordings", of=list)
    records.require(bool(recordings), "it describes no recording")
    kinds, clips, identifiers = public_backgrounds.background_kinds(), {}, set()
    for record in recordings:
        entry, audio_format = _background_clip(root, records, record, kinds)
        records.require(record["id"] not in identifiers and entry.path not in clips,
                        f"{record['id']} or {entry.path} is recorded twice")
        identifiers.add(record["id"])
        clips[entry.path] = (entry, audio_format)
    unlisted = [path for path in _files_below(root)[0] if path not in clips]
    if unlisted:
        raise Refusal("stage_file_unlisted", f"{unlisted[0]} is no recording of {RECORDS_FILE}")
    return list(clips.values())


def _recorded_set(root: Path):
    records, records_entry = read_document(root, RECORDS_FILE)
    layout = _layout(records)
    if layout == BACKGROUND_LAYOUT:
        return [records_entry], _background_clips(root, records)
    if layout == SAMPLE_FILE_LAYOUT:
        return [records_entry], sample_files.clips(root, records, _files_below(root)[1])
    rows, further = _rows(root, records, layout)
    records.require(bool(rows), "it describes no clip")
    clips = {}
    for row in rows:
        entry, audio_format = _recorded_clip(root, row)
        records.require(entry.path not in clips, f"{entry.path} is recorded twice")
        clips[entry.path] = (entry, audio_format)
    return [records_entry, *further], list(clips.values())


# ---------------------------------------------------------------------------- a plain directory of recordings

def _files_below(root: Path):
    """The relative paths of the WAV files below ``root``, and those of every other file."""
    recordings, others, pending = [], [], [""]
    while pending:
        below = pending.pop()
        with os.scandir(root / below) as entries:
            for entry in entries:
                relative = f"{below}/{entry.name}" if below else entry.name
                require(not redirected(entry), "stage_file_redirected", relative)
                if entry.is_dir():
                    pending.append(relative)
                elif entry.name.lower().endswith(WAV_SUFFIX):
                    recordings.append(relative)
                else:
                    others.append(relative)
    return sorted(recordings), sorted(others)


def _recording(root: Path, relative: str):
    require_relative_path(relative)
    entry = file_entry(root, relative)
    found_format, frames, _, complete = _audio(root / relative, relative)
    require(complete and frames > 0, "clip_format_unsupported", f"{relative} is cut short or holds no audio")
    return entry, _wav_format(found_format)


def read(kind: str, directory) -> StagedVersion:
    root = directory_of(directory)
    documents, left_out = [], []
    if os.path.lexists(root / RECORDS_FILE):
        documents, clips = _recorded_set(root)
    else:
        recordings, left_out = _files_below(root)
        require(bool(recordings), "stage_document_missing",
                f"{root} holds neither {RECORDS_FILE} nor a WAV file; array and raw PCM files need the "
                f"{RECORDS_FILE} that states their format")
        clips = [_recording(root, relative) for relative in recordings]
    if kind == _EVALUATION_KIND:
        documents = [*documents, read_document(root, EVALUATION_FILE)[1]]
        left_out = [path for path in left_out if path != EVALUATION_FILE]
    formats = {audio_format for _, audio_format in clips}
    require(len(formats) == 1, "clip_formats_differ",
            f"one set has one audio format; found {sorted(formats)} (rate, channels, sample format)")
    sample_rate, channels, sample_format = formats.pop()
    entries = [entry for entry, _ in clips]
    facts = {"sample_rate_hz": sample_rate, "channel_count": channels, "sample_format": sample_format,
             "clip_count": len(entries), "clip_sha256": sorted({entry.sha256 for entry in entries})}
    return StagedVersion(kind, root, [*documents, *entries], facts, left_out=tuple(left_out))
