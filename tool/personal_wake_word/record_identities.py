"""Build and validate the dataset-bound declared record identities."""

import json
import re
from pathlib import Path

from .intake.profile import require


RECORD_IDENTITIES_FILE = "training_record_identities.json"
RECORD_IDENTITIES_KIND = "training_record_identities"
RECORD_IDENTITIES_VERSION = 1
IDENTITY_KINDS = frozenset({
    "raw_wav", "native_interleaved_pcm", "derived_wav", "derived_canonical_pcm",
})
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


LIFT_MEMBER = "reservation_lifted_by"


def _identity(kind, value, lifted_by=None):
    require(type(kind) is str and kind in IDENTITY_KINDS
            and type(value) is str and _SHA256.fullmatch(value) is not None
            and (lifted_by is None or (type(lifted_by) is str and bool(lifted_by.strip()))),
            "record_identities_invalid")
    return {"kind": kind, "sha256": value, **({} if lifted_by is None else {LIFT_MEMBER: lifted_by})}


def validate_record_identities(document):
    """Validate the closed dataset identity document and return its record rows."""
    require(type(document) is dict
            and document.get("kind") == RECORD_IDENTITIES_KIND
            and type(document.get("version")) is int
            and document.get("version") == RECORD_IDENTITIES_VERSION
            and set(document) == {"kind", "version", "records"}, "record_identities_invalid")
    records = document["records"]
    require(type(records) is list and records, "record_identities_invalid")
    seen_ids = set()
    for record in records:
        require(type(record) is dict and set(record) == {"id", "identities"}
                and type(record["id"]) is str and record["id"] and record["id"] not in seen_ids
                and type(record["identities"]) is list and record["identities"],
                "record_identities_invalid")
        seen_ids.add(record["id"])
        seen = set()
        for identity in record["identities"]:
            require(type(identity) is dict and {"kind", "sha256"} <= set(identity) <= {"kind", "sha256", LIFT_MEMBER},
                    "record_identities_invalid")
            checked = _identity(identity["kind"], identity["sha256"], identity.get(LIFT_MEMBER))
            require((checked["kind"], checked["sha256"]) not in seen, "record_identities_invalid")
            seen.add((checked["kind"], checked["sha256"]))
    return records


def _declared_audio(item):
    """The audio hashes one source row declares, as (kind, sha256) pairs."""
    original = item.get("original")
    source = item.get("source")
    prepared = item.get("prepared_object")
    canonical = item.get("canonical")
    return (
        ("raw_wav", original.get("sha256") if type(original) is dict else None),
        ("native_interleaved_pcm", original.get("source_pcm_sha256") if type(original) is dict else None),
        ("native_interleaved_pcm", original.get("native_pcm_sha256") if type(original) is dict else None),
        ("native_interleaved_pcm", source.get("native_pcm_sha256") if type(source) is dict else None),
        ("derived_wav", source.get("sha256") if type(source) is dict else None),
        ("derived_wav", prepared.get("sha256") if type(prepared) is dict else None),
        ("derived_canonical_pcm", canonical.get("pcm_sha256") if type(canonical) is dict else None),
    )


def derive_record_identities(producer_manifest):
    """Extract declared raw, native and prepared audio identities by record.

    A mixed row holds the audio of its phrase and of the background recording under it, so the
    identities of `background_source` belong to the row. A background recording whose reservation
    the owner lifted (`original.reservation_lifted_by`) carries that statement on its identities;
    an identity the row also declares without a lift stays unlifted.
    """
    manifest = json.loads(Path(producer_manifest).read_text(encoding="utf-8-sig"))         if isinstance(producer_manifest, (str, Path)) else producer_manifest
    require(type(manifest) is dict and type(manifest.get("selection")) is dict,
            "record_identities_manifest_invalid")
    items = manifest["selection"].get("items")
    require(type(items) is list and items, "record_identities_manifest_invalid")
    records = []
    for item in items:
        require(type(item) is dict and type(item.get("id")) is str and item["id"],
                "record_identities_manifest_invalid")
        background = item.get("background_source")
        original = background.get("original") if type(background) is dict else None
        lifted_by = original.get(LIFT_MEMBER) if type(original) is dict else None
        require(lifted_by is None or (type(lifted_by) is str and bool(lifted_by.strip())),
                "record_identities_manifest_invalid")
        declared = [(kind, value, None) for kind, value in _declared_audio(item)]
        if type(background) is dict:
            declared += [(kind, value, lifted_by) for kind, value in _declared_audio(background)]
        found = {}
        for kind, value, lift in declared:
            if value is None:
                continue
            entry = _identity(kind, value, lift)
            key = (kind, value)
            if key not in found or (lift is None and LIFT_MEMBER in found[key]):
                found[key] = entry
        identities = list(found.values())
        require(identities, "record_identities_manifest_invalid")
        records.append({"id": item["id"], "identities": identities})
    document = {"kind": RECORD_IDENTITIES_KIND, "version": RECORD_IDENTITIES_VERSION,
                "records": records}
    validate_record_identities(document)
    return document


def training_identity_hashes(records):
    """Return (hashes the development cohort must not match, {hash: lift statement} of the lifted recordings).

    A hash leaves the first set only when every entry that declares it carries a lift; one unlifted
    declaration anywhere in the dataset keeps it in.
    """
    held = {}
    for record in records:
        for entry in record["identities"]:
            held.setdefault(entry["sha256"], []).append(entry.get(LIFT_MEMBER))
    lifted = {value: lifts[0] for value, lifts in held.items() if all(lift is not None for lift in lifts)}
    return set(held) - set(lifted), lifted


def serialize_record_identities(document):
    """The compact, key-sorted UTF-8 bytes of an identity document, line feed ended."""
    return (json.dumps(document, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")


def write_record_identities(producer_manifest, output_path):
    """Derive a compact identity document and write it to the requested path."""
    document = derive_record_identities(producer_manifest)
    target = Path(output_path)
    target.write_text(json.dumps(document, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    return document
