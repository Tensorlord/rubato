"""Write the issued sampling index and the background metadata of an extracted feature store.

A feature extraction (`feature_extraction extract`) leaves the store, an extraction handoff (the origin
block and one index row per record) and a feature-origin declaration. `dataset_issue` adopts such a
store but reads the issued index, the registry and the background metadata as inputs. This command
derives the index and the background metadata from the handoff and the preparation the extraction
was admitted with. It computes no embedding and reads no store file: the pairs are authenticated by
`dataset_issue`, which scans the store against the rows written here.

Nothing is invented. The preparation (manifest envelope, registry, authority) is admitted again with
the intake's own admission and must reproduce the digests the receipts carry. The rows, geometry,
groups and cache keys are the handoff's. The members the handoff does not hold are digests of
the documents named on the command line.

The layout of the store is checked and described too: a per-hop store (`hop_layout`) must state the profile's
layout in its handoff and pin, for every row, an array of the size its eligible windows need; the index
carries the layout on its `origin` block (`store_layout`) and the result prints it.

The default is a dry run: every check runs and nothing is written. `--apply --output DIR` writes
the two documents into a new or empty directory outside every Git work tree (or in an ignored one).
The result states whether the issued route admits the rows against the registry; when it does not the
documents are still derived and the exit status is 3.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from . import issued_training
from . import training_sample as transferred
from .feature_extraction.store_extension import require_complete_store
from .feature_extraction.store_producer import HANDOFF_KIND, HANDOFF_VERSION, refuse_publishable_destination
from .hop_layout import declared_layout, layout_description, require_profile_layout, require_row_array_sizes
from .intake.admission import validate_preparation_document
from .intake.profile import IntakeError, digest, file_digest, load_profile, parse_authority_metadata, parse_metadata, require
from .intake.typed_metadata import BACKGROUND_KINDS, CLEAN_BACKGROUND
from .training_config import EXTERNAL_DOCUMENT_KINDS
from .training_data import no_alias_path
from .training_progress import ProgressReporter

MAXIMUM_DOCUMENT_BYTES = transferred.SAMPLE_MAXIMUM_METADATA_BYTES
# Names of the files this command writes.
INDEX_FILE = "index.json"
BACKGROUND_FILE = "background-metadata.json"
HANDOFF_MEMBERS = frozenset({"kind", "version", "origin", "store", "extraction", "rows"})
PARTITION = "TRAIN"
TRAIN_SPLIT = "train"
POSITIVE_LABEL = 1
POSITIVE_ROLE = "positive"
MIXED_VARIANT = "mixed"
# The documents are derived (and written with --apply) but the issued route refuses the registry.
ROUTE_REFUSED_EXIT = 3


def _read(path, parse=parse_metadata, limit=None):
    """The parsed document and the sha256 of the exact bytes of a bounded input file.

    `limit` defaults to the bound of every document the VM reads; the producer manifest has its own.
    """
    limit = MAXIMUM_DOCUMENT_BYTES if limit is None else limit
    try:
        resolved = no_alias_path(path, existing=True)
    except OSError as error:
        raise IntakeError("issued_index_input_missing") from error
    require(resolved.is_file(), "issued_index_input_missing")
    require(resolved.stat().st_size <= limit, "issued_index_input_size")
    data = resolved.read_bytes()
    return parse(data, limit), hashlib.sha256(data).hexdigest()


def _json_bytes(document):
    data = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    require(len(data) <= MAXIMUM_DOCUMENT_BYTES, "issued_index_input_size")
    return data


def _handoff(document):
    require(type(document) is dict and set(document) == HANDOFF_MEMBERS
            and document["kind"] == HANDOFF_KIND and document["version"] == HANDOFF_VERSION
            and type(document["origin"]) is dict and type(document["rows"]) is list
            and bool(document["rows"]) and type(document["store"]) is dict
            and type(document["store"].get("directory")) is str, "issued_index_handoff")
    return document


def _store_layout(handoff, profile):
    """The layout the extraction wrote, from the origin's storage projection, checked against its own statement.

    A per-hop store carries the layout in its handoff (`store.layout`); the index carries it on the origin
    block (`store_layout`), where the transfer and the dataset issue read it. The layout must be the profile's
    window of its embedding vectors, and every row must pin an array of exactly the size its eligible windows
    need. A packed-window store states no layout.
    """
    stated = handoff["store"].get("layout")
    origin = {**handoff["origin"], **({"store_layout": stated} if stated is not None else {})}
    layout = declared_layout(origin, "issued_index_layout")
    require_profile_layout(layout, profile, "issued_index_layout")
    try:
        require_row_array_sizes(layout, handoff["rows"], "issued_index_layout")
    except (KeyError, TypeError) as error:
        raise IntakeError("issued_index_layout") from error
    return layout


def _admit_preparation(manifest, registry, authority, profile, origin):
    """Admit the preparation as the extraction did, and require the digests the origin block states."""
    require(type(registry) is dict and type(registry.get("entries")) is list, "issued_index_registry")
    require(type(manifest) is dict and type(manifest.get("selection")) is dict, "issued_index_manifest")
    selection = manifest["selection"]
    plan = validate_preparation_document(manifest, selection.get("manifest_sha256"), registry["entries"],
                                         authority, profile)
    bindings = origin.get("receipt_identity", {}).get("qualification_intake_bindings", {})
    stated = {"manifest_sha256": plan.manifest_sha256, "registry_sha256": plan.registry_sha256,
              "authority_sha256": plan.authority_sha256}
    require(all(origin.get(name) == value and bindings.get(name) == value for name, value in stated.items())
            and origin.get("receipt_identity", {}).get("full_profile_sha256") == profile.fingerprint,
            "issued_index_preparation_drift")
    return selection


def _items(selection, handoff_rows, profile):
    """The manifest item of every handoff row; a row the preparation does not hold, or holds as another class, is refused.

    So is a handoff that lacks a row of the preparation that has windows (`extraction_store_partial`): an index of a store that
    covers only part of its manifest would be a dataset of fewer rows than the manifest says, with nothing to show it. And so is
    a row whose `row_sha256` is not the digest of the manifest's item of its id (`extraction_store_row_changed`): a record of
    another rendering of the same id, which the reader would accept, since it binds receipts to these very rows.
    """
    by_id = {item["id"]: item for item in selection["items"]}
    items = []
    for row in handoff_rows:
        item = by_id.get(row.get("id") if type(row) is dict else None)
        require(item is not None, "issued_index_row_unknown")
        require(item.get("split") == TRAIN_SPLIT, "issued_index_row_partition")
        require((row["label"] == POSITIVE_LABEL) == (item["role"] == POSITIVE_ROLE), "issued_index_row_label")
        items.append(item)
    require_complete_store(selection["items"], handoff_rows, "the handoff", profile)
    return items


def _background_metadata(items):
    """One record per background recording the rows use, with the category the manifest states for it.

    Every row counts, whatever its class: the negative contexts of a dataset use backgrounds no positive uses,
    and the row catalogue joins the category of each row's background from this document. A row without a
    background recording (the clean context, a plain clip) has no record to describe.
    """
    categories = {}
    for item in items:
        background_id, category = item.get("background_id"), item.get("background")
        if category == CLEAN_BACKGROUND:
            # The clean context has no background recording, so no record to describe.
            require(background_id is None, "issued_index_background")
            continue
        if background_id is None and item["variant"] != MIXED_VARIANT:
            # A plain row (a clip rendered over nothing) has no background recording, so no record, whatever its
            # `background` states: a plain clip of loud ambience names its own negative kind there.
            # A mixed row must name a recording.
            continue
        require(type(background_id) is str and bool(background_id) and category in BACKGROUND_KINDS,
                "issued_index_background")
        require(categories.setdefault(background_id, category) == category, "issued_index_background")
    return {"backgrounds": [{"background_id": name, "category": categories[name]} for name in sorted(categories)]}


def _index(handoff, selection, profile, registry_sha256, manifest_sha256, evidence_sha256, layout):
    rows = handoff["rows"]
    origin = {**handoff["origin"], "manifest_sha256": manifest_sha256, "registry_sha256": registry_sha256}
    if layout is not None:
        origin["store_layout"] = layout
    protection = {"partition": PARTITION, "evidence_sha256": evidence_sha256}
    resolved_ids = [row["id"] for row in rows]
    sampler = digest(selection["sampler"])
    admission = {"manifest_sha256": manifest_sha256, "registry_sha256": registry_sha256,
                 "authority_sha256": handoff["origin"]["authority_sha256"],
                 "protection_sha256": digest(protection),
                 "selection_resolution_sha256": digest(resolved_ids), "sampler_decision_sha256": sampler}
    index = {"schema": EXTERNAL_DOCUMENT_KINDS["transferred_sampling_index"],
             "projection": transferred.SAMPLE_PROJECTION, "resolved_ids": resolved_ids, "origin": origin,
             "protection": protection, "selection_sha256": selection["selection_policy_sha256"],
             "sampling_sha256": sampler, "profile_sha256": profile.fingerprint, "rows": rows,
             "admission": admission}
    try:
        transferred._validate(index, "index")
        transferred._row_plans(index, profile)
    except IntakeError as error:
        refusal = IntakeError("issued_index_invalid")
        refusal.add_note(str(error))
        raise refusal from error
    return index


def _route_admission(index, entries, backgrounds, profile):
    """Whether the issued route will admit these rows against the registry, and the first reason when it will not.

    The route reads the registry when the run is planned, long after `dataset_issue` has written the
    dataset. A registry it refuses (an owner negative whose recording is also listed under a positive) is
    reported here, with the documents, instead of at the start of a training run. The documents stay
    derivable: the refusal is about the registry, which this command only reads.
    """
    try:
        issued_training._selection_rows(index, entries, backgrounds, profile)
    except IntakeError as error:
        return {"admitted": False, "reason": str(error)}
    return {"admitted": True, "reason": None}


def derive_issued_documents(handoff_path, manifest_path, registry_path, authority_path,
                            protection_evidence_path, profiles_path, profile_id, *, reporter=None):
    """The issued index and background metadata, with the digests that describe them. Nothing is written."""
    reporter = reporter or ProgressReporter()
    started = reporter.clock()

    def phase(name):
        nonlocal started
        now = reporter.clock()
        reporter.phase(name, seconds=now - started)
        started = now

    handoff = _handoff(_read(handoff_path)[0])
    profile = load_profile(no_alias_path(profiles_path, existing=True), profile_id)
    manifest, manifest_sha256 = _read(manifest_path, limit=transferred.MAXIMUM_PRODUCER_MANIFEST_BYTES)
    registry, registry_sha256 = _read(registry_path)
    authority = _read(authority_path, parse_authority_metadata)[0]
    evidence_sha256 = file_digest(no_alias_path(protection_evidence_path, existing=True))
    phase("inputs")
    layout = _store_layout(handoff, profile)
    selection = _admit_preparation(manifest, registry, authority, profile, handoff["origin"])
    phase("preparation_admission")
    items = _items(selection, handoff["rows"], profile)
    backgrounds = _background_metadata(items)
    index = _index(handoff, selection, profile, registry_sha256, manifest_sha256, evidence_sha256, layout)
    phase("index")
    route = _route_admission(index, registry["entries"], backgrounds, profile)
    phase("route_admission")
    return {"index": index, "background_metadata": backgrounds, "store_directory": handoff["store"]["directory"],
            "layout": layout_description(layout), "route_admission": route}


def _write_exclusive(path, data):
    with Path(path).open("xb") as destination:
        destination.write(data)
        destination.flush()
        os.fsync(destination.fileno())


def _destination(output):
    refuse_publishable_destination(output)
    path = no_alias_path(output)
    if path.exists():
        require(path.is_dir() and not any(path.iterdir()), "issued_index_output")
    else:
        require(path.parent.is_dir(), "issued_index_output")
    return path


def issue_documents(handoff_path, manifest_path, registry_path, authority_path, protection_evidence_path,
                    profiles_path, profile_id, *, output=None, reporter=None):
    """Dry run, or with `output` write the two documents; returns the result the command prints."""
    destination = _destination(output) if output is not None else None
    derived = derive_issued_documents(handoff_path, manifest_path, registry_path, authority_path,
                                      protection_evidence_path, profiles_path, profile_id, reporter=reporter)
    index, backgrounds = derived["index"], derived["background_metadata"]
    documents = {INDEX_FILE: _json_bytes(index), BACKGROUND_FILE: _json_bytes(backgrounds)}
    result = {"mode": "applied" if destination else "dry_run", "records": len(index["rows"]),
              "positives": sum(row["label"] == POSITIVE_LABEL for row in index["rows"]),
              "backgrounds": len(backgrounds["backgrounds"]),
              "files": [{"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                        for name, data in documents.items()],
              "origin": {name: index["origin"][name] for name in ("manifest_sha256", "registry_sha256")},
              "layout": derived["layout"], "route_admission": derived["route_admission"]}
    if destination is None:
        return result
    destination.mkdir(exist_ok=True)
    created = []
    try:
        for name, data in documents.items():
            _write_exclusive(destination / name, data)
            created.append(destination / name)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    # The members of the `dataset-issue-config` this command decides; the rest are the operator's.
    result["issue_configuration"] = {
        "index": {"path": str(destination / INDEX_FILE), "recorded_schema": index["schema"]},
        "background_metadata": str(destination / BACKGROUND_FILE),
        "registry": str(no_alias_path(registry_path, existing=True)),
        "producer_manifest": str(no_alias_path(manifest_path, existing=True)),
        "store": {"cache_directory": derived["store_directory"]}}
    return result


def _command_line():
    parser = argparse.ArgumentParser(prog="issued-index", description=__doc__.split("\n\n")[0])
    for name, text in (("handoff", "extraction-handoff.json of the extraction"),
                       ("manifest", "preparation manifest envelope the extraction was admitted with"),
                       ("registry", "partition registry of that preparation"),
                       ("authority", "authority document of that preparation"),
                       ("protection-evidence", "protection evidence document of that preparation"),
                       ("profiles", "intake profiles file the extraction ran under")):
        parser.add_argument("--" + name, type=Path, required=True, help=text)
    parser.add_argument("--profile", required=True, help="profile id in the profiles file")
    parser.add_argument("--apply", action="store_true", help="write the documents; the default is a dry run")
    parser.add_argument("--output", type=Path, help="new or empty directory for the documents (required with --apply)")
    return parser


def main(argv=None):
    parser = _command_line()
    arguments = parser.parse_args(argv)
    if arguments.apply != (arguments.output is not None):
        parser.error("--apply and --output go together")
    try:
        result = issue_documents(arguments.handoff, arguments.manifest, arguments.registry, arguments.authority,
                                 arguments.protection_evidence, arguments.profiles, arguments.profile,
                                 output=arguments.output)
    except (IntakeError, OSError) as error:
        notes = "".join(f" [{note}]" for note in getattr(error, "__notes__", ()))
        print(f"issued index refused: {error}{notes}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["route_admission"]["admitted"]:
        print(f"issued index: the issued route refuses this registry: {result['route_admission']['reason']}",
              file=sys.stderr)
        return ROUTE_REFUSED_EXIT
    return 0


if __name__ == "__main__":
    sys.exit(main())
