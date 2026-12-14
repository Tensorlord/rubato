"""Write public background recordings as a set the dataset renderer registers.

    python -m tool.personal_wake_word.negative_sources.background_import \\
        --configuration FILE --destination DIR [--originals DIR]

The configuration (`background_sources.json`) lists the recordings: the publisher, the background kind, the
split, the licence, the source page, where the file is and which channel is the mono signal. The file is one of
three: the original a person downloaded (named in the configuration, read from the `--originals` directory, which
is only read), a URL, or a member of a remote zip archive read by byte range; the last two are downloaded into
`<destination>/downloads`. Each recording is written as mono PCM16 WAV at its native rate into
`<destination>/audio` and described in `<destination>/records.json` (`dataset_batch.cohorts.public_backgrounds`
reads it). A missing original refuses the import with the ids of all that are missing, before anything is
written. A finished download is used again; the records file is written once every recording is there.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import sys
import time
from urllib.parse import urlsplit
import zipfile

import numpy as np
import soundfile as sf

from tool.dataset_batch.cohorts.public_backgrounds import (LICENCE_FIELDS, RECORDS_FILE, RECORDS_SCHEMA,
                                                           RECORDS_VERSION)
from .http_sources import DownloadError, RangeFile, fetch_file, http_range_reader, sha256_of
from .negative_records import ID_CHARACTERS, NegativeSourceError, require, write_canonical_wav
from .source_configuration import PUBLIC_BACKGROUND_PROVIDERS, SPLITS

CONFIGURATION_SCHEMA = "public-background-sources"
CONFIGURATION_VERSION = 1
RECORDING_FIELDS = {"id", "provider", "background", "split", "source_page", "location", "channel", "licence"}
# The mono signal is the mean of the channels, or one channel by its number (the omnidirectional one of ambisonics).
MEAN_OF_CHANNELS = "mean"
DOWNLOADS_DIRECTORY = "downloads"
AUDIO_DIRECTORY = "audio"
# One range request for a zip member of some hundred megabytes; the publisher limits the requests per minute.
MEMBER_BLOCK_BYTES = 16 << 20
COPY_BLOCK_BYTES = 1 << 20
RANGE_ATTEMPTS = 4
RETRY_PAUSE_SECONDS = 20
DECODE_BLOCK_FRAMES = 1 << 20
FULL_SCALE = 32768


def _text(value):
    return type(value) is str and bool(value.strip())


def _https(value):
    return _text(value) and urlsplit(value).scheme == "https" and bool(urlsplit(value).netloc)


def _file_name(value):
    """A file name alone, which cannot lead out of the directory it is read from."""
    return _text(value) and value != ".." and PureWindowsPath(value).name == value


def _check_recording(recording, archives):
    require(type(recording) is dict and set(recording) == RECORDING_FIELDS, "background_recording_members")
    identifier = recording["id"]
    require(_text(identifier) and set(identifier) <= ID_CHARACTERS, "background_recording_id")
    require(recording["provider"] in PUBLIC_BACKGROUND_PROVIDERS, "background_provider: " + identifier)
    require(_text(recording["background"]), "background_kind: " + identifier)
    require(recording["split"] in SPLITS, "background_split: " + identifier)
    licence = recording["licence"]
    require(type(licence) is dict and set(licence) == LICENCE_FIELDS and type(licence["non_commercial"]) is bool
            and all(_text(licence[name]) for name in LICENCE_FIELDS - {"non_commercial"}),
            "background_licence: " + identifier)
    require(_https(recording["source_page"]), "background_source_page: " + identifier)
    location = recording["location"]
    require(type(location) is dict and (
        (set(location) == {"original"} and _file_name(location["original"]))
        or (set(location) == {"url"} and _https(location["url"]))
        or (set(location) == {"archive", "member"} and location["archive"] in archives and _text(location["member"]))),
        "background_location: " + identifier)
    channel = recording["channel"]
    require(channel == MEAN_OF_CHANNELS or (type(channel) is int and channel >= 0), "background_channel: " + identifier)


def validate_configuration(document) -> dict:
    """Return the document when every recording is complete, else raise `NegativeSourceError`."""
    require(type(document) is dict and set(document) == {"schema", "version", "archives", "recordings"}
            and document["schema"] == CONFIGURATION_SCHEMA and document["version"] == CONFIGURATION_VERSION,
            "background_configuration")
    archives = document["archives"]
    require(type(archives) is dict and all(_https(url) for url in archives.values()), "background_archives")
    recordings = document["recordings"]
    require(type(recordings) is list and bool(recordings), "background_recordings")
    for recording in recordings:
        _check_recording(recording, archives)
    for name, values in (("id", [item["id"] for item in recordings]),
                         ("location", [json.dumps(item["location"], sort_keys=True) for item in recordings])):
        require(len(set(values)) == len(values), "background_recording_repeated: " + name)
    return document


def _retried(read_range):
    """The range reader with a few attempts: a gateway error of the publisher passes after a pause."""
    def read(start, stop):
        for attempt in range(1, RANGE_ATTEMPTS):
            try:
                return read_range(start, stop)
            except DownloadError:
                time.sleep(RETRY_PAUSE_SECONDS * attempt)
        return read_range(start, stop)
    return read


def open_remote_zip(url: str):
    read_range, size = http_range_reader(url)
    return zipfile.ZipFile(RangeFile(_retried(read_range), size, MEMBER_BLOCK_BYTES))


def fetch_member(archive: zipfile.ZipFile, member: str, destination: Path):
    """One member of the archive as a file; `zipfile` checks its CRC when the last byte is read."""
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    require(member in archive.namelist(), "background_member_missing: " + member)
    with archive.open(member) as source, partial.open("wb") as output:
        shutil.copyfileobj(source, output, COPY_BLOCK_BYTES)
    partial.replace(destination)


def mono_pcm16(path: Path, channel):
    """The file's mono signal as PCM16 at its native rate, and the facts of the conversion.

    A decoded sample beyond full scale (a lossy codec overshoots) is held at full scale and counted.
    """
    with sf.SoundFile(path) as audio:
        require(channel == MEAN_OF_CHANNELS or channel < audio.channels, "background_channel_missing: " + path.name)
        facts = {"native_channels": audio.channels, "native_subtype": audio.subtype, "channel": channel}
        rate, parts, clipped = audio.samplerate, [], 0
        for block in audio.blocks(blocksize=DECODE_BLOCK_FRAMES, dtype="float64", always_2d=True):
            mono = block.mean(axis=1) if channel == MEAN_OF_CHANNELS else block[:, channel]
            scaled = np.rint(mono * FULL_SCALE)
            clipped += int(np.count_nonzero((scaled < -FULL_SCALE) | (scaled > FULL_SCALE - 1)))
            parts.append(np.clip(scaled, -FULL_SCALE, FULL_SCALE - 1).astype("<i2"))
    require(bool(parts), "background_audio_empty: " + path.name)
    return np.concatenate(parts), rate, {**facts, "clipped_samples": clipped}


def _original_files(recordings, directory):
    """The file of every recording that takes an original, by id, once all of them are there."""
    names = {item["id"]: item["location"]["original"] for item in recordings if "original" in item["location"]}
    require(not names or directory is not None, "background_originals_directory_required")
    files = {identifier: Path(directory) / name for identifier, name in names.items()}
    missing = [identifier for identifier, path in files.items() if not path.is_file()]
    require(not missing, "background_original_missing: " + ", ".join(missing))
    return files


def import_backgrounds(configuration: dict, destination: Path, originals: Path | None = None,
                       open_archive=open_remote_zip, fetch=fetch_file, progress=lambda message: None) -> Path:
    """Write the set of every listed recording under `destination`; returns the records file.

    `originals` is the directory of the files a person downloaded, for the recordings that take one.
    """
    validate_configuration(configuration)
    destination = Path(destination)
    original_files = _original_files(configuration["recordings"], originals)
    archives, records = {}, []
    for recording in configuration["recordings"]:
        identifier, location = recording["id"], recording["location"]
        progress("importing " + identifier)
        if "original" in location:
            source = original_files[identifier]
            origin = {"original_file": location["original"]}
        else:
            named = location.get("member") or urlsplit(location["url"]).path
            source = destination / DOWNLOADS_DIRECTORY / (identifier + PurePosixPath(named).suffix)
            if "url" in location:
                fetch(location["url"], source)
                origin = location
            else:
                name = location["archive"]
                if not source.exists():
                    if name not in archives:
                        archives[name] = open_archive(configuration["archives"][name])
                    fetch_member(archives[name], location["member"], source)
                origin = {"url": configuration["archives"][name], "member": location["member"]}
        pcm, rate, facts = mono_pcm16(source, recording["channel"])
        relative = f"{AUDIO_DIRECTORY}/{identifier}.wav"
        written = write_canonical_wav(destination / relative, pcm, rate)
        records.append({
            **{name: recording[name] for name in ("id", "provider", "background", "split", "source_page", "licence")},
            "audio": {"file": relative, "sha256": written, "bytes": (destination / relative).stat().st_size},
            "provenance": {**origin, "downloaded_sha256": sha256_of(source), **facts,
                           "sample_rate_hz": rate, "frames": int(pcm.size)}})
    path = destination / RECORDS_FILE
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps({"schema": RECORDS_SCHEMA, "version": RECORDS_VERSION, "recordings": records},
                                    indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--originals", type=Path, help="directory of the files a person downloaded")
    options = parser.parse_args(arguments)
    try:
        configuration = json.loads(options.configuration.read_text(encoding="utf-8"))
        path = import_backgrounds(configuration, options.destination.resolve(), originals=options.originals,
                                  progress=lambda message: print(message, file=sys.stderr, flush=True))
    except (NegativeSourceError, DownloadError) as error:
        raise SystemExit("background import refused: " + str(error)) from None
    totals = {}
    for record in json.loads(path.read_text(encoding="utf-8"))["recordings"]:
        facts = record["provenance"]
        entry = totals.setdefault(f"{record['background']} {record['split']}", {"recordings": 0, "seconds": 0.0})
        entry["recordings"] += 1
        entry["seconds"] = round(entry["seconds"] + facts["frames"] / facts["sample_rate_hz"], 1)
    print(json.dumps({"records": str(path), "totals": totals}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
