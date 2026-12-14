"""Public background recordings, as the source catalog reads them.

A public background set is a directory with `records.json` and the mono PCM16 WAV files it describes;
`negative_sources.background_import` writes both. The source configuration lists the directories as
`public_backgrounds` (`[{"directory": ...}]`). A record states the publisher the recording comes from (the
row's provider), its licence, its source page, the background kind and the split. Its route is
`public_corpus`, the one route such a set can have, so a record states none; the recording is its own split
group. The file is checked against the record and `records.json` becomes an authority binding of the dataset.
No record states the phrase absent, so the segments' `target_absence` is `unknown`.
"""
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import wave

from tool.dataset_batch.custody import file_identity, parse_json, read_bound, relative_file, require, safe_path
from tool.dataset_batch.source_route import PUBLIC_CORPUS
from tool.personal_wake_word.intake.typed_metadata import CLEAN_BACKGROUND
from tool.personal_wake_word.negative_sources.source_configuration import PUBLIC_BACKGROUND_PROVIDERS, SPLITS

CATALOG_CONFIG_MEMBER = "public_backgrounds"
RECORDS_FILE = "records.json"
RECORDS_SCHEMA = "public-background-recordings"
RECORDS_VERSION = 1
RECORD_FIELDS = {"id", "provider", "background", "split", "source_page", "audio", "licence", "provenance"}
AUDIO_FIELDS = {"file", "sha256", "bytes"}
LICENCE_FIELDS = {"id", "name", "url", "attribution", "non_commercial"}
# The members of a licence a dataset row carries (`typed_metadata._row_license`).
ROW_LICENCE_FIELDS = ("id", "attribution", "url")


@dataclass(frozen=True)
class PublicBackground:
    """One recording of a set: the original the catalog states a recording from, and what that does not hold."""

    original: dict
    background: str
    split: str
    provider: str
    licence: dict


def _text(value):
    return type(value) is str and bool(value.strip())


def _directories(config):
    entries = config.get(CATALOG_CONFIG_MEMBER, [])
    require(isinstance(entries, list) and all(
        isinstance(entry, dict) and set(entry) == {"directory"} and _text(entry["directory"]) for entry in entries),
        "public_backgrounds_invalid")
    directories = [entry["directory"] for entry in entries]
    require(len(set(directories)) == len(directories), "public_backgrounds_duplicate")
    return [Path(directory) for directory in directories]


def background_kinds():
    selection = parse_json((Path(__file__).parents[1] / "selection-policy.json").read_bytes())
    return {value for value in selection["backgrounds"] if value not in (None, CLEAN_BACKGROUND)}


def check_record(record, kinds):
    require(isinstance(record, dict) and set(record) == RECORD_FIELDS and _text(record["id"])
            and _text(record["source_page"]) and isinstance(record["provenance"], dict), "public_background_record")
    identifier = record["id"]
    require(record["provider"] in PUBLIC_BACKGROUND_PROVIDERS, "public_background_provider: " + identifier)
    require(record["background"] in kinds, "public_background_kind: " + identifier)
    require(record["split"] in SPLITS, "public_background_split: " + identifier)
    licence = record["licence"]
    require(isinstance(licence, dict) and set(licence) == LICENCE_FIELDS
            and all(_text(licence[name]) for name in ROW_LICENCE_FIELDS + ("name",))
            and type(licence["non_commercial"]) is bool, "public_background_licence: " + identifier)
    audio = record["audio"]
    require(isinstance(audio, dict) and set(audio) == AUDIO_FIELDS and _text(audio["file"]),
            "public_background_record_audio: " + identifier)


def _original(record, directory, policy):
    """The record's file, read and checked, as the original of a whole background recording."""
    identifier, audio = record["id"], record["audio"]
    path = relative_file(directory, audio["file"])
    require(path.is_file(), "public_background_audio_missing: " + identifier)
    binding = {"path": str(path), "sha256": audio["sha256"], "bytes": audio["bytes"]}
    content = read_bound(binding, policy["limits"]["max_source_bytes"])
    with wave.open(io.BytesIO(content), "rb") as stream:
        require(stream.getnchannels() == 1 and stream.getsampwidth() == 2 and stream.getcomptype() == "NONE",
                "public_background_audio_format: " + identifier)
        rate, frames = stream.getframerate(), stream.getnframes()
        payload = stream.readframes(frames)
    require(frames > 0 and len(payload) == frames * 2, "public_background_audio_format: " + identifier)
    native = hashlib.sha256(payload).hexdigest()
    return {"source_id": identifier, **binding, "native_pcm_sha256": native, "sample_rate_hz": rate, "channels": 1,
            "sample_width_bytes": 2, "frames": frames, "approved_native_interval": [0, frames],
            "authority_ids": [RECORDS_SCHEMA], "source_session": identifier, "route": PUBLIC_CORPUS,
            "cohort_ancestors": [binding["sha256"], native], "source_header_block_align": 2,
            "historical_listened_intervals": [], "target_absence_intervals": []}


def public_backgrounds(config, sources, authorities, policy):
    """Every recording of every listed set; `sources` and `authorities` receive the audio and records bindings."""
    directories = _directories(config)
    if not directories:
        return []
    kinds, found, audio_seen = background_kinds(), [], {}
    limit = policy["limits"]["max_json_bytes"]
    for directory in directories:
        records = safe_path(str(directory / RECORDS_FILE))
        require(records.is_file(), "public_background_records_missing: " + str(directory))
        binding = file_identity(records, policy["limits"]["hash_read_bytes"])
        document = parse_json(read_bound(binding, limit))
        require(isinstance(document, dict) and set(document) == {"schema", "version", "recordings"}
                and document["schema"] == RECORDS_SCHEMA and document["version"] == RECORDS_VERSION
                and isinstance(document["recordings"], list) and document["recordings"],
                "public_background_records: " + str(directory))
        authorities.append(binding)
        for record in document["recordings"]:
            check_record(record, kinds)
            original = _original(record, directory, policy)
            first = audio_seen.setdefault(original["native_pcm_sha256"], record["id"])
            require(first == record["id"], "public_background_audio_duplicate: %s: %s" % (first, record["id"]))
            sources.append({key: original[key] for key in ("path", "sha256", "bytes")})
            found.append(PublicBackground(original, record["background"], record["split"], record["provider"],
                                          {name: record["licence"][name] for name in ROW_LICENCE_FIELDS}))
    return found
