"""Check that the records of the public negative importers are accepted by the intake.

The check reads each source's `records.json`, confirms that every audio file is the one its record
describes, and runs the intake's own metadata validation over all `train` rows with the registry
entries of every split. The registry is what refuses a split group that sits in two splits.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import wave

from ..document_kinds import INTAKE_DOCUMENT_SCHEMAS
from ..intake.admission import validate_metadata
from ..intake.boundary import validate_document
from ..intake.profile import load_profile
from .negative_records import RECORDS_FILE, RECORDS_SCHEMA, RECORDS_VERSION, require

# Dataset selection the check validates against: the check selects no positives, so only the provider
# list and the background kinds need to be valid members of the intake's closed vocabulary.
SELECTION_VARIANTS = ["clean", "mixed"]
SELECTION_BACKGROUNDS = ["gym", "street6"]


def load_records(path: Path) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    require(type(document) is dict and document.get("schema") == RECORDS_SCHEMA
            and document.get("version") == RECORDS_VERSION, "records_schema")
    return document


def verify_audio(directory: Path, rows: list[dict]) -> None:
    """Every row's file exists, hashes to the row's `source.sha256` and holds the described PCM."""
    for row in rows:
        path = Path(directory) / row["source"]["path"]
        require(path.is_file(), "audio_missing")
        content = path.read_bytes()
        require(hashlib.sha256(content).hexdigest() == row["source"]["sha256"]
                and len(content) == row["source"]["bytes"], "audio_changed")
        with wave.open(str(path), "rb") as source:
            canonical = row["canonical"]
            require((source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getnframes())
                    == (canonical["sample_rate_hz"], canonical["channels"], canonical["sample_width_bytes"],
                        canonical["frames"]), "audio_format")
            require(hashlib.sha256(source.readframes(canonical["frames"])).hexdigest() == canonical["pcm_sha256"],
                    "audio_pcm")


def check_records(destination: Path, sources: list[str], profiles: Path, profile_name: str) -> dict:
    """Validate the records of `sources` (subdirectories of `destination`) together; return a summary."""
    documents = {}
    for source in sources:
        path = Path(destination) / source / RECORDS_FILE
        documents[source] = (path, load_records(path))
    rows, entries, authority = [], [], {}
    for source, (path, document) in documents.items():
        require(document["source"] == source, "records_source")
        verify_audio(path.parent, [*document["rows"], *document["heldout_rows"]])
        rows += document["rows"]
        entries += document["registry_entries"]
        authority[source] = hashlib.sha256(path.read_bytes()).hexdigest()
    registry = {"schema": INTAKE_DOCUMENT_SCHEMAS["registry"][0], "entries": entries}
    validate_document(registry, "registry")
    profile = load_profile(profiles, profile_name)
    selection = {"schema": INTAKE_DOCUMENT_SCHEMAS["selection"][0],
                 "sources": list(profile.document["policy"]["providers"]), "exclude_voices": [],
                 "variants": SELECTION_VARIANTS, "backgrounds": SELECTION_BACKGROUNDS, "sampler_groups": []}
    admitted = validate_metadata(rows, selection, entries, authority, authority, profile)
    return {"rows_admitted": len(admitted), "registry_entries": len(entries),
            "sources": {source: document["report"] for source, (_, document) in documents.items()}}

