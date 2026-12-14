"""A set of array and raw PCM sample files, described by the records beside them.

A ``.npy`` file (a NumPy array of one dimension, one sample per element) states no sample rate, and a ``.pcm`` file
(interleaved samples without a header) states no format at all. So the ``records.json`` of such a set states the audio
format of all its files (``sample_rate_hz``, ``channel_count``, ``sample_format``) and lists each file with its
sha256, size and licence. The version holds the records and exactly those files, byte for byte: a render binds these
bytes, so no other encoding of the samples would be the same input. Every array or raw PCM file of the directory must
be listed, because the records state the licence of what the version holds; other files stay behind.

What can be checked against the stated format is checked: an array's header must state the sample type of the format,
one dimension and as many samples as the file holds, and a raw file must hold whole frames. The rate of either form
is only stated, never found in the file.
"""

import math
from pathlib import Path

import numpy
from numpy.lib import format as array_format

from ..file_list import SHA256_HEX_DIGITS, FileEntry, is_hex, require_relative_path
from ..refusal import Refusal, require
from .stage_files import digest_of, path_in

LAYOUT = ("sample-file-records", 1)
ARRAY_SUFFIX = ".npy"
RAW_PCM_SUFFIX = ".pcm"
SUFFIXES = (ARRAY_SUFFIX, RAW_PCM_SUFFIX)
# The sample formats a set may state, named as the WAV reader names the PCM formats it finds: the bytes of one
# sample, and the NumPy type of an array of such samples (none for 24-bit samples, which NumPy has no type for).
SAMPLE_FORMATS = {"pcm_u8": (1, "|u1"), "pcm_s16le": (2, "<i2"), "pcm_s24le": (3, None), "pcm_s32le": (4, "<i4"),
                  "pcm_f32le": (4, "<f4"), "pcm_f64le": (8, "<f8")}
# The array file versions NumPy has a public header reader for; version 3 differs from 2 only in the header's text
# encoding, and NumPy writes it only for field names that need it.
_ARRAY_HEADER_READERS = {(1, 0): array_format.read_array_header_1_0, (2, 0): array_format.read_array_header_2_0}


def _audio_format(records):
    """``(sample_rate_hz, channel_count, sample_format)`` as the records state it for every file of the set."""
    rate = records.member("sample_rate_hz", of=int)
    channels = records.member("channel_count", of=int)
    sample_format = records.member("sample_format", of=str)
    records.require(rate > 0 and channels > 0, "the sample rate and the channel count are not positive")
    records.require(sample_format in SAMPLE_FORMATS, f"no known sample format: {sample_format!r}")
    return rate, channels, sample_format


def _check_array(path: Path, relative: str, channels: int, sample_format: str):
    _, array_type = SAMPLE_FORMATS[sample_format]
    require(array_type is not None, "clip_record_mismatch", f"{relative}: an array holds no {sample_format} samples")
    try:
        with open(path, "rb") as source:
            version = array_format.read_magic(source)
            require(version in _ARRAY_HEADER_READERS, "clip_format_unsupported",
                    f"{relative} is an array file of version {version}")
            shape, _, found_type = _ARRAY_HEADER_READERS[version](source)
            data_offset = source.tell()
    except ValueError:
        raise Refusal("clip_format_unsupported", f"{relative} is not a NumPy array file") from None
    require(len(shape) == 1 and shape[0] > 0, "clip_format_unsupported",
            f"{relative} is not an array of samples in one dimension: shape {shape}")
    require(found_type == numpy.dtype(array_type) and channels == 1, "clip_record_mismatch",
            f"{relative} holds one channel of {found_type.str} samples, not what the records state")
    require(path.stat().st_size - data_offset == math.prod(shape) * found_type.itemsize, "clip_format_unsupported",
            f"{relative} does not hold the samples its header declares")


def _check_raw_pcm(path: Path, relative: str, channels: int, sample_format: str):
    frame_bytes = channels * SAMPLE_FORMATS[sample_format][0]
    size = path.stat().st_size
    require(size > 0 and size % frame_bytes == 0, "clip_format_unsupported",
            f"{relative} does not hold whole frames of {frame_bytes} bytes")


_CHECKS = {ARRAY_SUFFIX: _check_array, RAW_PCM_SUFFIX: _check_raw_pcm}


def _listed_file(root: Path, records, item, audio_format):
    records.require(isinstance(item, dict), "a file entry is not an object")
    relative, recorded, recorded_bytes, licence = (
        item.get(member) for member in ("path", "sha256", "bytes", "licence"))
    require_relative_path(relative, "stage_document_invalid")
    records.require(is_hex(recorded, SHA256_HEX_DIGITS) and type(recorded_bytes) is int and recorded_bytes >= 0,
                    f"the entry of {relative} states no digest or size")
    records.require(type(licence) is str and licence.strip() != "", f"the entry of {relative} states no licence")
    suffix = Path(relative).suffix.lower()
    require(suffix in _CHECKS, "clip_format_unsupported", f"{relative} is neither an array nor a raw PCM file")
    path = path_in(root, relative)
    size, digest = path.stat().st_size, digest_of(path)
    require(digest == recorded and size == recorded_bytes, "file_digest_mismatch",
            f"{relative} does not hold the recorded bytes")
    _, channels, sample_format = audio_format
    _CHECKS[suffix](path, relative, channels, sample_format)
    return FileEntry(relative, size, digest)


def clips(root: Path, records, directory_files) -> list:
    """``(FileEntry, audio format)`` of each listed file. ``directory_files`` are the relative paths of every file
    below ``root`` apart from the WAV files, so that a sample file the records do not list is refused."""
    audio_format = _audio_format(records)
    files = records.member("files", of=list)
    records.require(bool(files), "it lists no file")
    entries = {}
    for item in files:
        entry = _listed_file(root, records, item, audio_format)
        records.require(entry.path.casefold() not in entries, f"{entry.path} is listed twice")
        entries[entry.path.casefold()] = entry
    unlisted = [path for path in directory_files
                if path.lower().endswith(SUFFIXES) and path.casefold() not in entries]
    if unlisted:
        raise Refusal("stage_file_unlisted", f"{unlisted[0]} is not listed in the records")
    return [(entry, audio_format) for entry in entries.values()]
