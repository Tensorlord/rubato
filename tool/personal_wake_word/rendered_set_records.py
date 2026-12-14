"""Held-out rows of a rendered set as set directories that the development gate and the evaluation read.

The development gate (`development_gate_material`), the rendered-row evaluation (`rendered_row_evaluation`) and the
context-stream inputs (`stream_evaluation_inputs`) read a *set directory*: a `records.json` in the generated-set layout
(`set`, and `records`, one `row` each) and the clips it names, all inside the directory. A complete render of
`tool.dataset_batch` keeps its rows in `manifest.json` (bound by `completion.json`) and its audio under `audio/`, in
another shape. This module writes, for each set the operator names, such a directory from a complete render:

    python -B -m tool.personal_wake_word.rendered_set_records write --render RENDER_DIR \\
        --selection SELECTION.json --output-root NEW_DIR

`SELECTION.json` (private, outside the repository; nothing defaulted) names the sets::

    {"schema": "rendered-set-records-selection", "version": 1, "sets": [
        {"name": "dev-phone-near-miss-control", "split": "development", "kinds": ["near_miss"],
         "channels": ["phone_microphone"], "contexts": ["room_tone", "clean"], "text_groups": ["control"]}]}

`name`, `split` (`development` or `final`: a train row is never written) and `kinds` are required; `kinds` lists
`positive` and negative kinds (`near_miss`, `speech`, `background_only`, ...). The optional filters `channels`,
`contexts` (`null` is the context of a row in none), `text_groups` and `background_sources` (the `source_id` of the
recording under the row) narrow the rows; a filter that is absent does not narrow. A set that selects no row is refused.

Each set becomes `<output root>/<name>/records.json` and `<name>/audio/<file>`: the rendered file, hard-linked (copied
where a link cannot be made), never re-encoded. A written row holds the facts of the rendered row's `attributes`, flattened
the way the readers take them (`channel` as `{"id": ...}`), `negative_kind` for a negative, the background's source id and
the file's `source` and `canonical` members. `foreground_span` is written as the first and the last sample of the phrase
or foreground (both inclusive, the readers' form); the rendered attributes state it half-open, so the last sample is the
stated end minus one. A row without a span (a background alone) is written without one. `report.json` in the output root
counts the rows per set by channel, context and kind.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import shutil
import sys

from .prepared_runtime.contract import ContractError

SELECTION_SCHEMA = "rendered-set-records-selection"
RECORDS_SCHEMA = "rendered-set-records"
REPORT_SCHEMA = "rendered-set-records-report"
DOCUMENT_VERSION = 1
RECORDS_FILE = "records.json"
REPORT_FILE = "report.json"
COMPLETION_FILE = "completion.json"
MANIFEST_FILE = "manifest.json"
AUDIO_DIRECTORY = "audio"
REFUSAL_PREFIX = "rendered_set_records_"
REFUSED_EXIT = 2
HELD_OUT_SPLITS = ("development", "final")
POSITIVE_KIND = "positive"
POSITIVE_ROLE = "positive"
REQUIRED_SET_MEMBERS = {"name", "split", "kinds"}
FILTER_MEMBERS = {"channels": "channel", "contexts": "context", "text_groups": "text_group",
                  "background_sources": "background_source"}
# The facts of a rendered row's `attributes` that a written row repeats under the same name.
ATTRIBUTE_FACTS = ("split", "split_group", "context", "voice", "text_id", "text_group", "text_family", "privacy",
                   "background_id", "background_level_dbfs")
CANONICAL_MEMBERS = ("frames", "pcm_sha256", "sample_rate_hz", "channels", "sample_width_bytes")
HASH_BLOCK_BYTES = 1 << 20


def _require(condition, reason, detail=""):
    if not condition:
        raise ContractError(REFUSAL_PREFIX + reason + (f": {detail}" if detail else ""))


def _text(value):
    return type(value) is str and bool(value.strip())


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(HASH_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------------
# The selection
# ----------------------------------------------------------------------------------------------

def parse_selection(document) -> list:
    """The sets of a selection document, each checked; the operator's values, none defaulted."""
    _require(type(document) is dict and set(document) == {"schema", "version", "sets"}
             and document["schema"] == SELECTION_SCHEMA and document["version"] == DOCUMENT_VERSION
             and type(document["sets"]) is list and bool(document["sets"]), "selection")
    names = set()
    for entry in document["sets"]:
        _require(type(entry) is dict and REQUIRED_SET_MEMBERS <= set(entry)
                 and set(entry) <= REQUIRED_SET_MEMBERS | set(FILTER_MEMBERS), "selection_set", repr(entry)[:200])
        name = entry["name"]
        _require(_text(name) and name not in names and name == name.strip() and "/" not in name and "\\" not in name
                 and name not in (".", ".."), "selection_set_name", str(name))
        _require(entry["split"] in HELD_OUT_SPLITS, "selection_split", name)
        kinds = entry["kinds"]
        _require(type(kinds) is list and bool(kinds) and all(_text(kind) for kind in kinds)
                 and len(set(kinds)) == len(kinds), "selection_set", name)
        for member in FILTER_MEMBERS:
            if member in entry:
                values = entry[member]
                nullable = member == "contexts"
                _require(type(values) is list and bool(values) and len(set(values)) == len(values)
                         and all(_text(value) or (nullable and value is None) for value in values),
                         "selection_set", f"{name}: {member}")
        names.add(name)
    return document["sets"]


# ----------------------------------------------------------------------------------------------
# The render
# ----------------------------------------------------------------------------------------------

def read_render_rows(render_dir) -> list:
    """The rows of a complete render: the manifest's items, after the manifest is the one the completion binds."""
    render = Path(render_dir)
    try:
        completion = json.loads((render / COMPLETION_FILE).read_bytes())
    except (OSError, ValueError):
        raise ContractError(REFUSAL_PREFIX + "render_incomplete: " + str(render)) from None
    manifest_path = render / MANIFEST_FILE
    try:
        bound = completion["manifest"]
        _require(manifest_path.stat().st_size == bound["bytes"] and _sha256_file(manifest_path) == bound["sha256"],
                 "manifest_changed")
        items = json.loads(manifest_path.read_bytes())["selection"]["items"]
    except (OSError, ValueError, KeyError, TypeError):
        raise ContractError(REFUSAL_PREFIX + "manifest_unreadable") from None
    _require(type(items) is list and len(items) == completion.get("counts", {}).get("total"), "manifest_counts")
    return items


def row_kind(item) -> str:
    """`positive` for a positive row, else the row's negative kind."""
    if item.get("role") == POSITIVE_ROLE:
        return POSITIVE_KIND
    kind = item.get("negative_kind")
    _require(_text(kind), "row_kind", str(item.get("id")))
    return kind


def background_source(item):
    """The `source_id` of the recording a row sits on, or None for a row without a background."""
    background = item.get("background_source")
    if background is None:
        return None
    source = background.get("original", {}).get("source_id")
    _require(_text(source), "row_background_source", str(item.get("id")))
    return source


def _facts(item) -> dict:
    attributes = item.get("attributes")
    _require(type(attributes) is dict, "row_attributes", str(item.get("id")))
    return {"channel": attributes.get("channel"), "context": attributes.get("context"),
            "text_group": attributes.get("text_group"), "background_source": background_source(item)}


def selects(entry, item) -> bool:
    """Whether a set entry takes a rendered row: its split, its kind and every filter the entry names."""
    attributes = item.get("attributes") or {}
    if attributes.get("split") != entry["split"] or row_kind(item) not in entry["kinds"]:
        return False
    facts = _facts(item)
    return all(facts[fact] in entry[member] for member, fact in FILTER_MEMBERS.items() if member in entry)


def record_row(item, relative_path) -> dict:
    """The row a set directory's reader takes, from a rendered row (see the module doc for the span)."""
    identifier = item.get("id")
    attributes = item["attributes"]
    _require(_text(identifier) and _text(attributes.get("split_group")) and _text(attributes.get("channel"))
             and attributes.get("privacy") in ("public", "synthetic", "owner_private"), "row_attributes",
             str(identifier))
    prepared, canonical = item.get("prepared_object") or {}, item.get("canonical") or {}
    _require(all(member in canonical for member in CANONICAL_MEMBERS) and canonical["frames"] == prepared.get("frames")
             and _text(prepared.get("sha256")), "row_audio", identifier)
    row = {"id": identifier, "channel": {"id": attributes["channel"]},
           **{fact: attributes.get(fact) for fact in ATTRIBUTE_FACTS},
           "background_source": background_source(item),
           "source": {"path": relative_path, "sha256": prepared["sha256"], "bytes": prepared["bytes"]},
           "canonical": {member: canonical[member] for member in CANONICAL_MEMBERS}}
    if "voice_family" in attributes:
        row["voice_family"] = attributes["voice_family"]
    if _text(item.get("provider")):
        row["provider"] = item["provider"]
    if row_kind(item) != POSITIVE_KIND:
        row["negative_kind"] = row_kind(item)
    span = attributes.get("foreground_span")
    if span is not None:
        _require(type(span) is list and len(span) == 2 and all(type(sample) is int for sample in span)
                 and 0 <= span[0] < span[1] <= canonical["frames"], "row_span", identifier)
        row["foreground_span"] = [span[0], span[1] - 1]
    else:
        _require(row_kind(item) != POSITIVE_KIND, "row_span", identifier)
    return row


def _place(source, destination):
    """The rendered file at `destination`: a hard link, or a copy where the file system refuses one."""
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


# ----------------------------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------------------------

def write_sets(render_dir, sets, output_root) -> dict:
    """Write one set directory per entry below a new `output_root`; returns the report (also written there)."""
    render, output = Path(render_dir), Path(output_root)
    items = read_render_rows(render)
    chosen = {}
    for entry in sets:
        rows = [item for item in items if selects(entry, item)]
        _require(bool(rows), "set_empty", entry["name"])
        chosen[entry["name"]] = (entry, sorted(rows, key=lambda item: item["id"]))
    try:
        output.mkdir(parents=False, exist_ok=False)
    except OSError:
        raise ContractError(REFUSAL_PREFIX + "output_exists: " + str(output)) from None
    report_sets = []
    try:
        for name, (entry, rows) in chosen.items():
            directory = output / name
            (directory / AUDIO_DIRECTORY).mkdir(parents=True)
            records = []
            for item in rows:
                source = render / item["prepared_object"]["path"]
                _require(source.is_file() and source.stat().st_size == item["prepared_object"]["bytes"],
                         "row_audio_missing", item["id"])
                relative = f"{AUDIO_DIRECTORY}/{source.name}"
                _require(not (directory / relative).exists(), "file_name_repeated", f"{name}: {source.name}")
                _place(source, directory / relative)
                records.append({"row": record_row(item, relative)})
            (directory / RECORDS_FILE).write_text(json.dumps(
                {"schema": RECORDS_SCHEMA, "version": DOCUMENT_VERSION, "set": name, "render": render.resolve().as_posix(),
                 "selection": entry, "records": records}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            counts = Counter((row["row"]["channel"]["id"], row["row"]["context"], row["row"].get("negative_kind",
                              POSITIVE_KIND)) for row in records)
            report_sets.append({"name": name, "split": entry["split"], "rows": len(records),
                                "by_channel_context_kind": [{"channel": channel, "context": context, "kind": kind,
                                                             "rows": count}
                                                            for (channel, context, kind), count in sorted(
                                                                counts.items(), key=lambda pair: tuple(map(str, pair[0])))]})
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise
    report = {"schema": REPORT_SCHEMA, "version": DOCUMENT_VERSION, "render": render.resolve().as_posix(),
              "sets": report_sets}
    (output / REPORT_FILE).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write", help="write the set directories into a new output root")
    write.add_argument("--render", type=Path, required=True, help="complete dataset_batch output root")
    write.add_argument("--selection", type=Path, required=True, help="selection document (private)")
    write.add_argument("--output-root", type=Path, required=True, help="new directory")
    return parser


def main(argv=None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        sets = parse_selection(json.loads(arguments.selection.read_bytes()))
        report = write_sets(arguments.render, sets, arguments.output_root)
    except ContractError as error:
        print(f"refused: {error}", file=sys.stderr)
        return REFUSED_EXIT
    except (OSError, ValueError) as error:
        print(f"refused: {REFUSAL_PREFIX}selection_unreadable: {error}", file=sys.stderr)
        return REFUSED_EXIT
    for entry in report["sets"]:
        print(f"{entry['name']}: {entry['rows']} rows ({entry['split']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
