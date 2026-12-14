"""Row catalogue: one line per training row, gate row and evaluation clip, joined from the documents that state them.

A row of the training store, a row of the development gate and a clip of the stream evaluation each live in a different
document and are keyed differently. This module joins the facts those documents already hold under one closed set of
members (``MEMBERS``), so a text, a voice or a level can be followed across the three. It joins and does not infer: a
member whose source does not state it is ``None`` (the text family before the owner-reviewed list states one, the channel
before the channel rows), and nothing is read from the audio or from the words of a text.

    python -B -m tool.personal_wake_word.row_catalogue build \\
        --index INDEX.json --background-metadata BACKGROUNDS.json --manifest MANIFEST.json --registry REGISTRY.json \\
        [--records SET_DIR ...] [--fleurs-table PUBLISHED_SPLIT=TABLE.tsv ...] \\
        [--gate-material MATERIAL.json] [--stream-map STREAM_MAP.json] --output-dir NEW_DIR

The sources, in the order the rows use them:

* the issued index names the training rows; the producer manifest (the preparation envelope) holds each row's item,
  the registry its split group, the background metadata the category of its background;
* the record sets (a synthetic set, a public importer's set) hold the clips; a row resolves its text, voice, speaker and
  level through its foreground's record (the foreground's ``base_id``, or the clip a cut excerpt came from), and a FLEURS
  clip resolves its transcript through the native id in the FLEURS transcript table;
* the gate material names the gate rows (the streams of the development gate) and the stream map the clips of the
  evaluation. Both are checked against the records of their clips.

Members that are joined by a rule. ``category`` is ``positive`` or the row's ``negative_kind``. ``context`` is the category
the background metadata states for the row's background. ``background_level_dbfs`` is the row's grid level
(``background_target_dbfs``), ``foreground_level_dbfs`` the level the row's mix drew for its foreground
(``foreground_target_dbfs``), else the level the foreground's record states. ``foreground_span`` is
``[start, end)`` in the rendered file: the phrase's ``target_interval.samples`` for a positive, else the placement's
``leading_frames`` and the foreground's frames (the renderer's ``foreground_start_frame`` and ``foreground_end_frame``).
``audio`` is the clip's file and digest from its record; a row rendered over a background has no file of its own (``None``).
``speaker`` is the synthetic voice's ``speaker_id``, or the FLEURS table's gender (the corpus has no speaker field).

A gate row is a stream of clips and joins every member that all its clips' records state, else ``None`` (a stream of
several texts has no ``text_id``); its ``category`` is ``positive`` for a positive stream. ``foreground_span`` and ``audio``
are in one clip's own file, so a gate row has them only for a stream of one clip (every positive stream is). A positive
stream's ``attributes`` and ``foreground_span`` were copied from its clip's record when the material was planned: a
difference is ``row_catalogue_gate_material_stale``.

Privacy. A row is ``owner_private`` when its provider or voice is the owner's, or its background is an owner recording,
and then it carries no ``text`` (its ``text_id``, which names an entry of the approved list, stays). Otherwise it is
``public`` when its foreground or background is a public source's and ``synthetic`` when all of it is generated; a
provider this module does not know is refused. A ``privacy`` that a row of the sources states (the channel-aware
dataset's row attribute) is validated (``row_catalogue_privacy_unknown``) and the row takes the strictest of the stated
and the computed class: a stated ``owner_private`` is kept without text, and a stated class never lowers the computed one.
The writer takes a destination outside every repository or one Git ignores and does not track.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

from .development_gate import POSITIVE as POSITIVE_SET_KIND, SET_KIND_MEMBER
from .document_kinds import DEVELOPMENT_GATE_MATERIAL, INTAKE_DOCUMENT_SCHEMAS, has_kind
from .intake.typed_metadata import FOREGROUND_TARGET, NEGATIVE_KINDS
from .negative_sources import fleurs_polish
from .negative_sources.source_configuration import PUBLIC_BACKGROUND_PROVIDERS
from .prepared_runtime import stream_evaluation_inputs as evaluation_inputs
from .prepared_runtime import stream_scoring
from .prepared_runtime.contract import ContractError

CATALOGUE_FILE = "row-catalogue.jsonl"
REFUSED_EXIT = 2
REFUSAL_PREFIX = "row_catalogue_"
MEMBERS = ("id", "split", "role", "category", "provider", "voice", "speaker",
           "text_id", "text", "text_kind", "text_group", "text_family",
           "channel", "context", "background_id", "background_level_dbfs", "foreground_level_dbfs", "foreground_span",
           "split_group", "occasion", "audio", "privacy")
SPEAKER_MEMBERS = ("kind", "value")
AUDIO_MEMBERS = ("path", "sha256")
PRIVACY_PUBLIC, PRIVACY_SYNTHETIC, PRIVACY_OWNER = "public", "synthetic", "owner_private"
PRIVACY_VALUES = (PRIVACY_PUBLIC, PRIVACY_SYNTHETIC, PRIVACY_OWNER)
# From the least to the most restrictive class; a row takes the strictest of its stated and computed classes.
PRIVACY_STRICTNESS = (PRIVACY_SYNTHETIC, PRIVACY_PUBLIC, PRIVACY_OWNER)
# Providers of the intake rows (the cohort policy's labels and the profile's provider list, and the importers' sources).
OWNER_PROVIDERS = frozenset({"owner_recorded", "redmi"})
OWNER_VOICES = frozenset({"owner"})
SYNTHETIC_PROVIDERS = frozenset({"piper", "azure", "openai", "elevenlabs", "generated_signal"})
PUBLIC_PROVIDERS = frozenset({"fleurs-pl", "esc50", "fma", *PUBLIC_BACKGROUND_PROVIDERS})
POSITIVE_ROLE = "positive"
POSITIVE_CATEGORY = "positive"
SPEAKER_ID_KIND, GENDER_KIND = "speaker_id", "gender"
# A record of a FLEURS clip states the published split and the native id its transcript is found under.
PUBLISHED_SPLIT_MEMBER, NATIVE_ID_MEMBER, SENTENCE_ID_MEMBER = "published_split", "native_id", "sentence_id"
SHA256_HEX_DIGITS = 64


class RowCatalogueRefused(ValueError):
    """A refusal named ``row_catalogue_<name>``; the detail names the row, member or document at fault."""

    def __init__(self, name, detail=""):
        self.reason = REFUSAL_PREFIX + name
        self.detail = detail
        super().__init__(f"{self.reason}: {detail}" if detail else self.reason)


def _require(condition, name, detail=""):
    if not condition:
        raise RowCatalogueRefused(name, detail)


def _is_text(value):
    return type(value) is str and bool(value.strip())


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _member(document, name, where):
    """A required member of an upstream document; a missing one is refused by its place and name."""
    _require(isinstance(document, dict) and name in document and document[name] is not None, "member_missing",
             f"{where}.{name}")
    return document[name]


def _text_member(document, name, where):
    value = _member(document, name, where)
    _require(_is_text(value), "member_layout", f"{where}.{name}")
    return value


# ----------------------------------------------------------------------------------------------
# Records of the clips: synthetic sets, public sets, the FLEURS transcript table
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ClipRecord:
    """One clip as its set's records state it; ``generator`` is a synthetic set's block, ``provenance`` a public one's."""

    directory: Path
    row: dict
    generator: dict | None
    provenance: dict | None

    @property
    def clip_id(self):
        return self.row["id"]


def read_record_set(directory):
    """The clips of one set directory (generated layout or public importer layout), every split."""
    directory = Path(directory)
    try:
        document = json.loads((directory / evaluation_inputs.RECORDS_FILE).read_bytes())
    except (OSError, ValueError) as error:
        raise RowCatalogueRefused("records_unreadable", str(directory)) from error
    try:
        if "records" in document:
            entries = [(entry["row"], entry.get("generator"), None) for entry in document["records"]]
        else:
            provenance = document.get("provenance", {})
            entries = [(row, None, provenance.get(row["id"])) for row in [*document["rows"], *document["heldout_rows"]]]
        _require(all(isinstance(row, dict) and _is_text(row["id"]) for row, _, _ in entries), "records_layout",
                 str(directory))
    except (KeyError, TypeError, AttributeError) as error:
        raise RowCatalogueRefused("records_layout", str(directory)) from error
    return [ClipRecord(directory, row, generator, provenance) for row, generator, provenance in entries]


def read_fleurs_table(path):
    """File name to transcript row of a FLEURS table (the importer's own reader)."""
    try:
        return fleurs_polish.read_table(Path(path))
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise RowCatalogueRefused("fleurs_table_unreadable", str(path)) from error


def _record_index(record_sets):
    records = {}
    for record in record_sets:
        _require(record.clip_id not in records, "record_repeated", record.clip_id)
        records[record.clip_id] = record
    return records


def _stated_members(row, generator, where):
    """The catalogue members a row (and a synthetic set's generator block) state; the rest are ``None``."""
    try:
        return evaluation_inputs.read_clip_catalogue(row, generator).members()
    except ContractError as error:
        raise RowCatalogueRefused("record_layout", where) from error


def _record_members(record, tables):
    """``(catalogue members, speaker)`` the record, and for a FLEURS clip the transcript table, state."""
    where = record.clip_id
    members = _stated_members(record.row, record.generator, where)
    generator = record.generator or {}
    for name in ("text_group", "text_family"):
        value = generator.get(name)
        if members[name] is None and value is not None:
            _require(_is_text(value), "record_layout", f"{where}.{name}")
            members[name] = value
    speaker = None
    speaker_id = generator.get("speaker_id")
    if speaker_id is not None:
        _require(type(speaker_id) is int or _is_text(speaker_id), "record_layout", f"{where}.speaker_id")
        speaker = {"kind": SPEAKER_ID_KIND, "value": speaker_id}
    provenance = record.provenance
    if provenance is None:
        return members, speaker
    level = provenance.get("level")
    if members["foreground_level_dbfs"] is None and isinstance(level, dict) and "result_dbfs" in level:
        _require(evaluation_inputs._is_number(level["result_dbfs"]), "record_layout", f"{where}.level")
        members["foreground_level_dbfs"] = level["result_dbfs"]
    if PUBLISHED_SPLIT_MEMBER in provenance:
        published, native = provenance[PUBLISHED_SPLIT_MEMBER], provenance.get(NATIVE_ID_MEMBER)
        _require(published in tables, "fleurs_table_missing", f"{where}: {published}")
        entry = tables[published].get(native)
        _require(entry is not None, "fleurs_id_unknown", f"{where}: {native}")
        _require(provenance.get(SENTENCE_ID_MEMBER) in (None, entry["sentence_id"]), "fleurs_sentence_mismatch", where)
        members["text_id"] = members["text_id"] or entry["sentence_id"]
        members["text"] = members["text"] or entry["raw"]
        if _is_text(entry["gender"]):
            speaker = {"kind": GENDER_KIND, "value": entry["gender"]}
    return members, speaker


def _record_audio(record):
    source = record.row.get("source")
    if not isinstance(source, dict) or not _is_text(source.get("path")) or not _is_text(source.get("sha256")):
        return None
    return {"path": (record.directory / source["path"]).resolve().as_posix(), "sha256": source["sha256"]}


def _check_negative_kind(kind, where):
    _require(kind is None or kind in NEGATIVE_KINDS, "negative_kind_unknown", f"{where}: {kind!r}")
    return kind


def _occasion_id(row, where):
    occasion = _member(row, "occasion", where)
    _require(isinstance(occasion, dict) and _is_text(occasion.get("id")), "member_layout", f"{where}.occasion")
    return occasion["id"]


# ----------------------------------------------------------------------------------------------
# Privacy
# ----------------------------------------------------------------------------------------------

def _provider_privacy(provider, where):
    if provider in OWNER_PROVIDERS:
        return PRIVACY_OWNER
    if provider in PUBLIC_PROVIDERS:
        return PRIVACY_PUBLIC
    _require(provider in SYNTHETIC_PROVIDERS, "provider_unknown", f"{where}: {provider!r}")
    return PRIVACY_SYNTHETIC


def _stated_privacy(row, where):
    """The ``privacy`` a row states (the channel-aware dataset's row attribute), validated; ``None`` when it
    states none.

    Rows of that dataset state it in their ``attributes`` member; a row may also state it at the top level. When both
    state one, the strictest counts (a stated class never lowers another).
    """
    attributes = row.get(evaluation_inputs.ATTRIBUTES_MEMBER)
    _require(attributes is None or isinstance(attributes, dict), "member_layout", f"{where}.attributes")
    stated = [value for value in (row.get("privacy"), (attributes or {}).get("privacy")) if value is not None]
    _require(all(value in PRIVACY_VALUES for value in stated), "privacy_unknown", f"{where}: {stated!r}")
    return max(stated, key=PRIVACY_STRICTNESS.index) if stated else None


def _privacy(providers, voices, where, stated=()):
    """The class of a row: the strictest of the class it states and the class computed from its sources.

    Computed: the owner's when any provider, voice or background of it is; else public when any of it is. A stated class
    never lowers the computed one, and a computed one never lowers a stated one (a disagreement is not refused).
    """
    classes = {_provider_privacy(provider, where) for provider in providers}
    if PRIVACY_OWNER in classes or any(voice in OWNER_VOICES for voice in voices):
        computed = PRIVACY_OWNER
    else:
        computed = PRIVACY_PUBLIC if PRIVACY_PUBLIC in classes else PRIVACY_SYNTHETIC
    return max([computed, *(value for value in stated if value is not None)], key=PRIVACY_STRICTNESS.index)


def _finish(members, privacy):
    """The row in the closed member order; an owner-private row states no text."""
    row = {name: members[name] for name in MEMBERS if name != "privacy"}
    row["privacy"] = privacy
    if privacy == PRIVACY_OWNER:
        row["text"] = None
    return validate_row(row)


def validate_row(row):
    """The closed shape of a catalogue line; returns the row."""
    _require(isinstance(row, dict) and set(row) == set(MEMBERS), "members", str(sorted(set(row) ^ set(MEMBERS)))
             if isinstance(row, dict) else "not an object")
    where = str(row["id"])
    _require(_is_text(row["id"]) and row["privacy"] in PRIVACY_VALUES, "member_layout", where)
    _require(row["privacy"] != PRIVACY_OWNER or row["text"] is None, "owner_row_text", where)
    speaker, audio, span = row["speaker"], row["audio"], row["foreground_span"]
    _require(speaker is None or (isinstance(speaker, dict) and set(speaker) == set(SPEAKER_MEMBERS)), "member_layout",
             where + ".speaker")
    _require(audio is None or (isinstance(audio, dict) and set(audio) == set(AUDIO_MEMBERS)), "member_layout",
             where + ".audio")
    _require(span is None or evaluation_inputs._is_span(span), "member_layout", where + ".foreground_span")
    return row


def _empty():
    return {name: None for name in MEMBERS}


# ----------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CatalogueInputs:
    """The parsed sources. The two digests are those of the exact bytes of the manifest and the registry file."""

    index: dict
    background_metadata: dict
    manifest: dict
    manifest_sha256: str
    registry: dict
    registry_sha256: str
    records: tuple = ()
    fleurs_tables: dict | None = None
    gate_material: dict | None = None
    stream_map: dict | None = None


def _read_json(path, name):
    try:
        payload = Path(path).read_bytes()
        return json.loads(payload), _sha256(payload)
    except (OSError, ValueError) as error:
        raise RowCatalogueRefused("input_unreadable", f"{name}: {path}") from error


def load_inputs(*, index, background_metadata, manifest, registry, record_directories=(), fleurs_tables=None,
                gate_material=None, stream_map=None):
    """Read the source files; ``fleurs_tables`` maps a published split to the path of its FLEURS table."""
    manifest_document, manifest_sha256 = _read_json(manifest, "manifest")
    registry_document, registry_sha256 = _read_json(registry, "registry")
    records = tuple(record for directory in record_directories for record in read_record_set(directory))
    return CatalogueInputs(
        index=_read_json(index, "index")[0], background_metadata=_read_json(background_metadata, "background_metadata")[0],
        manifest=manifest_document, manifest_sha256=manifest_sha256, registry=registry_document,
        registry_sha256=registry_sha256, records=records,
        fleurs_tables={split: read_fleurs_table(path) for split, path in (fleurs_tables or {}).items()},
        gate_material=None if gate_material is None else _read_json(gate_material, "gate_material")[0],
        stream_map=None if stream_map is None else _read_json(stream_map, "stream_map")[0])


def _check_dataset(inputs):
    """The index was derived from exactly this manifest and this registry file."""
    origin = _member(inputs.index, "origin", "index")
    for name, digest in (("manifest_sha256", inputs.manifest_sha256), ("registry_sha256", inputs.registry_sha256)):
        _require(_member(origin, name, "index.origin") == digest, "dataset_mismatch", name)


def _manifest_items(manifest):
    _require(isinstance(manifest, dict) and manifest.get("schema") == INTAKE_DOCUMENT_SCHEMAS["envelope"][0],
             "manifest_layout", "schema")
    items = _member(_member(manifest, "selection", "manifest"), "items", "manifest.selection")
    _require(type(items) is list, "manifest_layout", "items")
    by_id = {}
    for position, item in enumerate(items):
        identifier = _text_member(item, "id", f"manifest.items[{position}]")
        _require(identifier not in by_id, "manifest_item_repeated", identifier)
        by_id[identifier] = item
    return by_id


def _registry_groups(registry):
    """``{identity: split groups of the entries that list it}``; an entry without a group states none."""
    _require(isinstance(registry, dict) and registry.get("schema") == INTAKE_DOCUMENT_SCHEMAS["registry"][0]
             and type(registry.get("entries")) is list, "registry_layout")
    groups = {}
    for entry in registry["entries"]:
        group = entry.get("split_group") if isinstance(entry, dict) else None
        if group is not None:
            for identity in entry.get("identities", ()):
                groups.setdefault(identity, set()).add(group)
    return groups


def _background_categories(metadata):
    entries = _member(metadata, "backgrounds", "background_metadata")
    _require(type(entries) is list, "background_layout")
    categories = {}
    for position, entry in enumerate(entries):
        where = f"background_metadata.backgrounds[{position}]"
        categories[_text_member(entry, "background_id", where)] = _text_member(entry, "category", where)
    return categories


# ----------------------------------------------------------------------------------------------
# Training rows
# ----------------------------------------------------------------------------------------------

def _foreground_record(item, records, providers_with_records):
    """The record of the clip a negative row was made from, or ``None`` when no record set holds the row's provider."""
    if item["role"] == POSITIVE_ROLE:
        return None
    origin = item.get("foreground_source") or item
    names = [origin.get("base_id"), origin.get("id"), *(origin.get("lineage") or ())]
    found = {records[name].clip_id for name in names if isinstance(name, str) and name in records}
    _require(len(found) <= 1, "record_ambiguous", f"{item['id']}: {sorted(found)}")
    if found:
        return records[found.pop()]
    _require(item["provider"] not in providers_with_records, "record_missing", item["id"])
    return None


def _rendered_foreground_span(item):
    """Where the phrase (a positive) or the foreground (a negative over a background) is in the rendered file."""
    target = item.get("target_interval")
    if item["role"] == POSITIVE_ROLE and isinstance(target, dict) and evaluation_inputs._is_span(target.get("samples")):
        return list(target["samples"])
    source, placement = item.get("foreground_source"), item.get("placement")
    if isinstance(source, dict) and isinstance(placement, dict):
        start = _member(placement, "leading_frames", f"{item['id']}.placement")
        frames = _member(_member(source, "canonical", f"{item['id']}.foreground_source"), "frames",
                         f"{item['id']}.foreground_source.canonical")
        return [start, start + frames]
    return None


def _split_group(item, registry_groups):
    """The item's split group, else the registry's for the row (by id, then by base id); the two must not disagree."""
    where = item["id"]
    stated = item.get("split_group")
    listed = registry_groups.get(where) or registry_groups.get(item.get("base_id")) or set()
    _require(len(listed) <= 1 and (stated is None or listed <= {stated}), "registry_disagrees", where)
    return stated or (next(iter(listed)) if listed else None)


def _training_row(item, record, tables, categories, registry_groups):
    where = item["id"]
    kind = _check_negative_kind(item.get("negative_kind"), where)
    composite = "background_source" in item
    stated = _stated_members(item, None, where)
    from_record, speaker = _record_members(record, tables) if record is not None else (_empty(), None)
    if composite:
        # The record's span is in the foreground clip's own file; the rendered file is placed around it.
        from_record["foreground_span"] = None
    members = _empty()
    members.update({name: stated[name] if stated[name] is not None else from_record[name]
                    for name in evaluation_inputs.CATALOGUE_MEMBERS})
    if FOREGROUND_TARGET in item:
        # The mix scaled the foreground to this level, whatever level its record states.
        members["foreground_level_dbfs"] = item[FOREGROUND_TARGET]
    providers, voices = [item["provider"]], [item["voice"]]
    background_id = item.get("background_id")
    if background_id is not None:
        category = categories.get(background_id)
        _require(category is not None, "background_unknown", f"{where}: {background_id}")
        _require(item.get("background") in (None, category), "background_category", where)
        source = _member(item, "background_source", where)
        providers.append(_text_member(source, "provider", where + ".background_source"))
        members["context"] = members["context"] or category
        members["background_id"] = background_id
        if members["background_level_dbfs"] is None:
            members["background_level_dbfs"] = item.get("background_target_dbfs")
    if members["foreground_span"] is None or composite:
        members["foreground_span"] = _rendered_foreground_span(item)
    if composite:
        audio = None
    elif record is not None and record.clip_id == where:
        audio = _record_audio(record)
    else:
        source = item.get("source")
        audio = None if not isinstance(source, dict) else {"path": source.get("path"), "sha256": source.get("sha256")}
    members.update(
        id=where, split=_text_member(item, "split", where), role=item["role"],
        category=POSITIVE_CATEGORY if item["role"] == POSITIVE_ROLE else kind,
        provider=item["provider"], voice=item["voice"], speaker=speaker,
        split_group=_split_group(item, registry_groups), occasion=_occasion_id(item, where), audio=audio)
    stated = [_stated_privacy(item, where)] + ([_stated_privacy(record.row, record.clip_id)] if record else [])
    return _finish(members, _privacy(providers, voices, where, stated))


def _training_rows(inputs, records, tables):
    items = _manifest_items(inputs.manifest)
    categories = _background_categories(inputs.background_metadata)
    registry_groups = _registry_groups(inputs.registry)
    index_rows = _member(inputs.index, "rows", "index")
    _require(type(index_rows) is list, "index_layout", "rows")
    providers_with_records = {record.row.get("provider") for record in records.values()}
    rows = []
    for position, index_row in enumerate(index_rows):
        identifier = _text_member(index_row, "id", f"index.rows[{position}]")
        item = items.get(identifier)
        _require(item is not None, "manifest_item_missing", identifier)
        for name in ("role", "provider", "voice"):
            _text_member(item, name, identifier)
        record = _foreground_record(item, records, providers_with_records)
        rows.append(_training_row(item, record, tables, categories, registry_groups))
    return rows


# ----------------------------------------------------------------------------------------------
# Gate rows and evaluation clips
# ----------------------------------------------------------------------------------------------

def _clip_record(clip_id, records, where):
    record = records.get(clip_id)
    _require(record is not None, "clip_unknown", f"{where}: {clip_id}")
    return record


def _common(values):
    """The one value all ``values`` state, else ``None`` (by equality: a span and a speaker are not hashable)."""
    values = list(values)
    return values[0] if values and all(value == values[0] for value in values[1:]) else None


# Members of a positive stream's ``attributes`` that name the catalogue member of its clip's record.
GATE_ATTRIBUTE_MEMBERS = ("context", "voice", "text_id", "text_family")


def _check_positive_stream(stream, clips, identifier):
    """A positive stream is one clip, and its attributes and span were copied from that clip's record when planned."""
    _require(len(clips) == 1, "gate_material_layout", identifier)
    record, facts, _ = clips[0]
    attributes = stream.get("attributes")
    _require(isinstance(attributes, dict) and "foreground_span" in stream, "gate_material_layout", identifier)
    stated = [(name, attributes.get(name), facts[name]) for name in GATE_ATTRIBUTE_MEMBERS]
    stated += [("privacy", attributes.get("privacy"), _stated_privacy(record.row, identifier)),
               ("foreground_span", stream["foreground_span"], facts["foreground_span"])]
    for name, in_material, in_record in stated:
        _require(in_material == in_record, "gate_material_stale", f"{identifier}.{name}")


def _gate_rows(material, records, tables):
    _require(has_kind(material, DEVELOPMENT_GATE_MATERIAL) and type(material.get("sets")) is list, "gate_material_layout")
    rows = []
    for entry in material["sets"]:
        for stream in _member(entry, "streams", "gate_material.sets"):
            identifier = _text_member(stream, "id", "gate_material.streams")
            clips = []
            for clip in _member(stream, "clips", identifier):
                record = _clip_record(_text_member(clip, "id", identifier), records, identifier)
                canonical = record.row.get("canonical") or {}
                source = record.row.get("source") or {}
                _require(clip.get("file_sha256") == source.get("sha256") and clip.get("pcm_sha256") == canonical.get("pcm_sha256"),
                         "clip_changed", f"{identifier}: {record.clip_id}")
                clips.append((record, *_record_members(record, tables)))
            _require(clips, "gate_material_layout", identifier)
            if entry.get(SET_KIND_MEMBER) == POSITIVE_SET_KIND:
                _check_positive_stream(stream, clips, identifier)
            splits = {record.row.get("split") for record, _, _ in clips}
            _require(len(splits) == 1 and None not in splits, "gate_split", identifier)
            providers = [_text_member(record.row, "provider", record.clip_id) for record, _, _ in clips]
            voices = [_text_member(record.row, "voice", record.clip_id) for record, _, _ in clips]
            kinds = [_check_negative_kind(record.row.get("negative_kind"), record.clip_id) for record, _, _ in clips]
            role = _common(record.row.get("role") for record, _, _ in clips)
            members = _empty()
            # Every member that all the clips state; a span and a file are in one clip's own coordinates.
            members.update({name: _common(facts[name] for _, facts, _ in clips) for name in evaluation_inputs.CATALOGUE_MEMBERS})
            one_clip = len(clips) == 1
            members.update(
                id=identifier, split=splits.pop(), role=role,
                category=POSITIVE_CATEGORY if role == POSITIVE_ROLE else _common(kinds),
                provider=_common(providers), voice=_common(voices), speaker=_common(speaker for _, _, speaker in clips),
                foreground_span=clips[0][1]["foreground_span"] if one_clip else None,
                split_group=_text_member(stream, "split_group", identifier),
                occasion=_common(_occasion_id(record.row, record.clip_id) for record, _, _ in clips),
                audio=_record_audio(clips[0][0]) if one_clip else None)
            stated = [_stated_privacy(record.row, record.clip_id) for record, _, _ in clips]
            rows.append(_finish(members, _privacy(providers, voices, identifier, stated)))
    return rows


def _evaluation_rows(stream_map, records, tables):
    _require(isinstance(stream_map, dict) and stream_map.get("schema") == evaluation_inputs.MAP_SCHEMA,
             "stream_map_layout", "schema")
    _require(stream_map.get("version") == evaluation_inputs.DOCUMENT_VERSION, "stream_map_version",
             str(stream_map.get("version")))
    split = _text_member(stream_map, "split", "stream_map")
    rows = []
    for stream in _member(stream_map, "streams", "stream_map"):
        where = f"{stream.get('set')}/{stream.get('file')}"
        for clip in _member(stream, "clips", where):
            identifier = _text_member(clip, "id", where)
            record = _clip_record(identifier, records, where)
            row = record.row
            canonical = row.get("canonical") or {}
            kind = _check_negative_kind(row.get("negative_kind"), identifier)
            _require(clip.get("pcm_sha256") == canonical.get("pcm_sha256") and row.get("split") == split
                     and clip.get("kind") == kind and row.get("split_group") == stream.get("split_group"),
                     "clip_changed", f"{where}: {identifier}")
            members, speaker = _record_members(record, tables)
            stated = clip.get("catalogue") or {}
            _require(all(stated.get(name) is None or stated[name] == value for name, value in members.items()),
                     "stream_map_stale", f"{where}: {identifier}")
            provider, voice = _text_member(row, "provider", identifier), _text_member(row, "voice", identifier)
            combined = _empty()
            combined.update(members)
            combined.update(id=identifier, split=split, role=_text_member(row, "role", identifier), category=kind,
                            provider=provider, voice=voice, speaker=speaker,
                            split_group=_text_member(row, "split_group", identifier),
                            occasion=_occasion_id(row, identifier), audio=_record_audio(record))
            rows.append(_finish(combined, _privacy([provider], [voice], identifier, [_stated_privacy(row, identifier)])))
    return rows


def build_rows(inputs):
    """Every catalogue row: the training rows, then the gate rows, then the evaluation clips."""
    _check_dataset(inputs)
    records = _record_index(inputs.records)
    tables = inputs.fleurs_tables or {}
    rows = _training_rows(inputs, records, tables)
    if inputs.gate_material is not None:
        rows += _gate_rows(inputs.gate_material, records, tables)
    if inputs.stream_map is not None:
        rows += _evaluation_rows(inputs.stream_map, records, tables)
    seen = set()
    for row in rows:
        _require(row["id"] not in seen, "id_repeated", row["id"])
        seen.add(row["id"])
    return rows


# ----------------------------------------------------------------------------------------------
# Writing and reading the catalogue
# ----------------------------------------------------------------------------------------------

def write_catalogue(output_dir, rows):
    """Write ``row-catalogue.jsonl`` into a new directory that is outside every repository or ignored and untracked."""
    output_dir = Path(output_dir)
    try:
        stream_scoring.require_report_destination(output_dir, "row_catalogue_destination")
    except ContractError as error:
        raise RowCatalogueRefused("destination", str(output_dir)) from error
    lines = [json.dumps(validate_row(row), sort_keys=True, allow_nan=False) + "\n" for row in rows]
    try:
        output_dir.mkdir(parents=True)
    except FileExistsError as error:
        raise RowCatalogueRefused("output_exists", str(output_dir)) from error
    path = output_dir / CATALOGUE_FILE
    with path.open("x", encoding="utf-8") as stream:
        stream.writelines(lines)
    return path


def read_catalogue(path):
    """The rows of a catalogue file, each checked against the closed member set."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return [validate_row(json.loads(line)) for line in lines if line.strip()]
    except (OSError, ValueError) as error:
        raise RowCatalogueRefused("catalogue_unreadable", str(path)) from error


# ----------------------------------------------------------------------------------------------
# Command
# ----------------------------------------------------------------------------------------------

def _table_argument(text):
    published, separator, path = text.partition("=")
    if not separator or not published or not path:
        raise argparse.ArgumentTypeError("expected PUBLISHED_SPLIT=TABLE.tsv")
    return published, Path(path)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="join the sources into a new row catalogue")
    for name in ("index", "background-metadata", "manifest", "registry"):
        build.add_argument(f"--{name}", type=Path, required=True)
    build.add_argument("--records", type=Path, action="append", default=[], help="record set directory")
    build.add_argument("--fleurs-table", type=_table_argument, action="append", default=[])
    build.add_argument("--gate-material", type=Path)
    build.add_argument("--stream-map", type=Path)
    build.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv=None):
    arguments = _parser().parse_args(argv)
    try:
        inputs = load_inputs(
            index=arguments.index, background_metadata=arguments.background_metadata, manifest=arguments.manifest,
            registry=arguments.registry, record_directories=arguments.records,
            fleurs_tables=dict(arguments.fleurs_table), gate_material=arguments.gate_material,
            stream_map=arguments.stream_map)
        rows = build_rows(inputs)
        path = write_catalogue(arguments.output_dir, rows)
    except RowCatalogueRefused as refusal:
        print(f"row catalogue refused: {refusal}", file=sys.stderr)
        return REFUSED_EXIT
    counts = {value: sum(row["privacy"] == value for row in rows) for value in PRIVACY_VALUES}
    print(json.dumps({"rows": len(rows), "privacy": counts, "output": str(path)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
