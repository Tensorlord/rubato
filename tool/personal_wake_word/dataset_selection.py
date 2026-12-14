"""Metadata-only cohort projection of an already admitted TRAIN preparation.

The caller authenticates and admits the complete parent before invoking this
projection. A profile can remove membership; it cannot supply admission authority.
"""

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from .intake.admission import _ancestry, identity_tokens, row_identities
from .intake.profile import digest, parse_metadata, require
from .prepared_runtime.document_schema import DATASET_SELECTION


PACKAGE = Path(__file__).resolve().parent


def validate_dataset_selection(document):
    schema = json.loads((PACKAGE / "dataset-selection.schema.json").read_bytes())
    # A selection that names its kind must also name the revision this code reads;
    # the earlier files carried no version member and are migrated, not accepted.
    require(not (isinstance(document, dict) and document.get("schema") == DATASET_SELECTION.name)
            or DATASET_SELECTION.matches(document), "dataset_selection_version")
    require(not list(Draft202012Validator(schema).iter_errors(document)),
            "dataset_selection_schema")
    return document


def selection_filter_sha256(selection):
    """Identity of the cohort filter: the selection without its format revision.

    The ``version`` member says how to read the document, not which records it
    keeps, so it is not part of the filter identity. Every recorded filter hash
    from before the member existed stays valid.
    """
    if isinstance(selection, dict):
        selection = {key: value for key, value in selection.items() if key != "version"}
    return digest(selection)


def load_dataset_selection(path):
    """Load the explicit JSON profile without importing audio or model runtimes."""
    content = Path(path).read_bytes()
    return validate_dataset_selection(parse_metadata(content, len(content)))


def row_channel(row):
    """The channel id of a row: a manifest row's `channel` member holds it as `id`; the issued route's rows carry the id."""
    channel = row.get("channel")
    return channel["id"] if isinstance(channel, dict) else channel


def select_dataset_rows(rows, registry_entries, selection):
    """Return selected IDs in admitted order using directed, authenticated ancestry."""
    validate_dataset_selection(selection)
    registry, occasions = {}, set()
    for entry in registry_entries:
        occasions.update(identity_tokens(item["id"]) for item in entry["occasions"])
        for identity in entry["identities"]:
            registry.setdefault(identity_tokens(identity), []).append(entry)
    excluded = {identity_tokens(identity) for identity in selection["exclude_sources"]}
    voices = {(item["provider"], item["voice"]) for item in selection["exclude_voices"]}
    selected = []
    for row in rows:
        identities = row_identities(row)
        ancestry = list(_ancestry(identities, registry, occasions))
        lineage = identities | {identity for identity, _ in ancestry}
        if any(identity_tokens(identity) in excluded for identity in lineage):
            continue
        positive_sources = [entry for _, entry in ancestry if entry["role"] == "positive"]
        if any(entry["provider"] not in selection["sources"]
               or (entry["provider"], entry["voice"]) in voices for entry in positive_sources):
            continue
        if "channels" in selection and row_channel(row) not in selection["channels"]:
            # A channel list narrows every row; a row rendered for no channel belongs to no listed one.
            continue
        if row["role"] == "negative":
            # A kind list narrows the negatives; a negative without a kind (issued before
            # the kinds existed) belongs to no listed category.
            if not selection["include_negatives"] or (
                    "negative_kinds" in selection
                    and row.get("negative_kind") not in selection["negative_kinds"]):
                continue
        else:
            if (row["provider"] not in selection["sources"]
                    or (row["provider"], row["voice"]) in voices
                    or row["variant"] not in selection["variants"]
                    or row["variant"] == "mixed" and row["background"] not in selection["backgrounds"]):
                continue
        selected.append(row["id"])
    return selected


def resolve_dataset_selection(preparation, selection):
    """Resolve a cohort while retaining full admitted authority in the parent plan."""
    rows = preparation.manifest_view["items"]
    identities = select_dataset_rows(rows, json.loads(preparation.registry_json), selection)
    membership = set(identities)
    selected = [row for row in rows if row["id"] in membership]
    return {"profile": selection, "filter_sha256": selection_filter_sha256(selection),
            "selected_ids": identities, "accounting": dataset_accounting(rows, selected)}


def dataset_accounting(admitted, selected):
    """Describe selected contribution without changing the accepted sampler."""
    accounting = {
        "admitted_records": len(admitted), "selected_records": len(selected),
        "excluded_records": len(admitted) - len(selected),
        "positive_records": sum(row["role"] == "positive" for row in selected),
        "negative_records": sum(row["role"] == "negative" for row in selected),
        "by_source": {source: sum(row["provider"] == source for row in selected)
                      for source in sorted({row["provider"] for row in admitted})},
        "by_variant": {variant: sum(row["variant"] == variant for row in selected)
                       for variant in sorted({row["variant"] for row in admitted})},
        "by_background": {background: sum(row["background"] == background for row in selected)
                          for background in sorted({row["background"] for row in admitted
                                                    if row["background"] is not None})}}
    channels = sorted({row_channel(row) for row in selected if row_channel(row)})
    if channels:
        accounting["by_channel"] = {channel: sum(row_channel(row) == channel for row in selected) for channel in channels}
    kinds = sorted({row["negative_kind"] for row in selected if row.get("negative_kind")})
    if kinds:
        accounting["by_negative_kind"] = {kind: sum(row.get("negative_kind") == kind for row in selected)
                                          for kind in kinds}
    return accounting
