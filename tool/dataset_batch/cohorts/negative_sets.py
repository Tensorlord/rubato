"""Imported and generated negative sets join the catalog's negatives.

A negative set is a directory with `records.json` and the canonical WAV files it describes, written by a
public importer (`rows`, `heldout_rows`, `registry_entries`) or a generator (`records`, one `row` each, and a
`registry.json`). The source configuration lists the directories as `additional_negatives`, each with the
source route of its clips (`route`: a public corpus is `public_corpus`, generated clips are `synthetic`).

- **Public layout.** Only the rows of split `train` become catalog rows; the development and final clips are registry
  entries alone.
- **Generated layout.** The negative clips of every split become catalog rows of their split, as the positive clips do
  (`generated_positives`); a set may hold positive clips alone. A held-out clip's row is named by its provider
  (`<provider>-<clip id>`), so the registry entries, which list the plain clip ids, stay apart from the rows and two
  providers may name their clips alike; a train clip keeps its id. The plan leaves out the rows of a split the
  selection does not take (`selection.leave_out_unselected_negatives`); `additional_negatives` names them for that.
- The registry entries of the development and final clips are returned in every case, so the split-group rule still
  sees them.

The clips of a held-out text (generated sets) carry the identity `text:<id>` in their lineage, whatever their split, and
the held-out registry entries list it, so the issued route's ancestry check refuses a train row of that text, and the
plan and the verification do too (`text_custody`). A control or train text has none. The audio is read and checked
against the record before a row is offered. The file `records.json` becomes an authority binding of the dataset.

Two facts that the rows downstream resolve their attributes from (`row_attributes`): a generated row carries the member
`text` (`id`, `group`, `family`, the generator's recorded facts, null where it records none; never read from the text), and
every registry entry of a development or final clip carries `privacy`, the class of the set's route (`privacy_of_route`),
so that nothing needs to guess it from the catalog rows of the same provider.
"""
import hashlib
from pathlib import Path

from tool.dataset_batch.custody import file_identity, parse_json, read_bound, require, safe_path
from tool.dataset_batch.source_route import declared_route, privacy_of_route, with_route
from tool.personal_wake_word.negative_sources.speech_texts import HELDOUT_GROUP, text_identity

RECORD_FILE = "records.json"
GENERATED_REGISTRY_FILE = "registry.json"
SET_FIELDS = {"directory", "route"}
TRAIN = "train"
SCHEMA = "dataset-source-v1"


def listed_sets(config):
    """The sets the source configuration lists as `additional_negatives`, each `{directory, route}`."""
    entries = config.get("additional_negatives", [])
    require(isinstance(entries, list), "additional_negatives_invalid")
    for entry in entries:
        if isinstance(entry, dict):
            declared_route(entry, entry.get("directory"))
        require(isinstance(entry, dict) and set(entry) == SET_FIELDS
                and isinstance(entry["directory"], str) and entry["directory"].strip(), "additional_negatives_invalid")
    directories = [entry["directory"] for entry in entries]
    require(len(set(directories)) == len(directories), "additional_negatives_duplicate")
    return entries


def _entry_key(item):
    return (item["provider"], item["voice"], item["role"], item["split"])


def _heldout_text_identity(record):
    """`text:<id>` of the text a generated record was rendered from when that text is held out, else None."""
    generator = record.get("generator", {})
    return text_identity(generator["text_id"]) if generator.get("text_group") == HELDOUT_GROUP else None


def text_member(generator):
    """The `text` member of a clip rendered from a listed text: its id and the group and family the list declares."""
    return {"id": generator["text_id"], "group": generator.get("text_group"), "family": generator.get("text_family")}


def _with_text_identities(records, entries):
    """The rows of `records` and the registry `entries`, with the held-out text identities stated.

    A row of any split lists the identity in its lineage and carries its `text` member; the registry entry of a
    held-out clip lists the identity as an identity.
    """
    rows, entries = [], [{**entry, "identities": list(entry["identities"])} for entry in entries]
    for record in records:
        row, identity = record["row"], _heldout_text_identity(record)
        if "text_id" in record.get("generator", {}):
            row = {**row, "text": text_member(record["generator"])}
        if identity is not None:
            row = {**row, "lineage": list(dict.fromkeys([*row["lineage"], identity]))}
        if identity is not None and row["split"] != TRAIN:
            holders = [entry for entry in entries if _entry_key(entry) == _entry_key(row)]
            require(holders, "negative_set_registry")
            for entry in holders:
                if identity not in entry["identities"]:
                    entry["identities"].append(identity)
        rows.append(row)
    return rows, entries


def set_document(directory, policy):
    """`(binding, document)` of the set's `records.json`."""
    safe_path(str(directory))
    binding = file_identity(directory / RECORD_FILE, policy["limits"]["hash_read_bytes"])
    return binding, parse_json(read_bound(binding, 4 * policy["limits"]["max_json_bytes"]))


def _read_set(directory, policy):
    """`(binding, rows, registry entries of every split, whether the set has positive clips, whether it is generated)`.

    The rows are those of every split of a generated set and the train rows of a public one.
    """
    limit = policy["limits"]["max_json_bytes"]
    binding, document = set_document(directory, policy)
    generated = "rows" not in document
    if not generated:
        require("registry_entries" in document, "negative_set_registry")
        rows, entries = [row for row in document["rows"] if row["split"] == TRAIN], list(document["registry_entries"])
    else:
        require(isinstance(document.get("records"), list), "negative_set_layout")
        registry_path = directory / GENERATED_REGISTRY_FILE
        registry = parse_json(read_bound(file_identity(registry_path, policy["limits"]["hash_read_bytes"]), 4 * limit))
        rows, entries = _with_text_identities(document["records"], list(registry["entries"]))
    return binding, rows, entries, bool(document.get("positive_records")), generated


def _row(row, directory, policy, route):
    """The catalog row of one clip: audio checked against the record, preparation stated, route declared."""
    require(row["role"] == "negative" and row["variant"] == "negative" and row["target_interval"] is None,
            "negative_set_row: " + row["id"])
    path = safe_path(str(directory / row["source"]["path"]))
    require(path.is_file() and directory.resolve() in path.resolve().parents, "negative_set_audio_path: " + row["id"])
    binding = file_identity(path, policy["limits"]["hash_read_bytes"])
    require(binding["sha256"] == row["source"]["sha256"], "negative_set_audio_changed: " + row["id"])
    frames = row["canonical"]["frames"]
    canonical = {**policy["canonical"], "frames": frames, "pcm_sha256": row["canonical"]["pcm_sha256"]}
    require(all(row["canonical"][key] == value for key, value in policy["canonical"].items() if key != "encoding"),
            "negative_set_format: " + row["id"])
    named = {} if row["split"] == TRAIN else dict.fromkeys(("id", "base_id"), "%s-%s" % (row["provider"], row["id"]))
    catalog_row = {**row, "schema": SCHEMA, **named, "canonical": canonical, "source": binding,
                   "original": with_route(row.get("original", {}), route),
                   "preparation": {"operation": "canonical_reuse", "native_interval": [0, frames],
                                   "max_source_bytes": policy["limits"]["max_source_bytes"]}}
    return catalog_row, binding


def additional_negatives(config, sources, authorities, policy, by_split=None):
    """The rows of every listed set and the registry entries of the development and final splits.

    The rows are those of the train split and, of a generated set, those of the other splits too. `sources` and
    `authorities` receive the audio and `records.json` bindings, and `by_split`, when given, the ids of the rows of the
    generated sets: the rows whose split a selection decides (`selection.leave_out_unselected_negatives`). The entries
    of the train split are not returned: the dataset's registry binds the rendered rows instead.
    """
    rows, held_out = [], []
    for entry in listed_sets(config):
        directory = Path(entry["directory"])
        binding, set_rows, registry_entries, positives, generated = _read_set(directory, policy)
        require(set_rows or positives, "negative_set_empty: " + str(directory))
        authorities.append(binding)
        for row in set_rows:
            catalog_row, audio = _row(row, directory, policy, entry["route"])
            rows.append(catalog_row)
            sources.append(audio)
            if generated and by_split is not None:
                by_split.append(catalog_row["id"])
        privacy = privacy_of_route(entry["route"])
        held_out.extend({**item, "privacy": privacy} for item in registry_entries if item["split"] != TRAIN)
    require(len({row["id"] for row in rows}) == len(rows), "duplicate_source_id")
    return rows, held_out
