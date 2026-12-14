"""Builders for the public metadata boundary cases (data: `metadata_validation_cases`)."""

from copy import deepcopy

from .metadata_validation_cases import CASES as VALIDATION_CASES
from .metadata_validation_cases import VALID_DOCUMENTS


def build_valid_document(kind):
    """Return a fresh copy of the one valid document recorded for a kind."""
    return deepcopy(VALID_DOCUMENTS[kind])


def build_case_document(case):
    """Build a case from its valid document by applying its single recorded change."""
    document = build_valid_document(case["kind"])
    change = case.get("change")
    if change is None:
        return document

    operation = change["operation"]
    if operation == "replace_document":
        return deepcopy(change["value"])

    *parents, member = change["path"]
    target = document
    for step in parents:
        target = target[step]
    if operation in {"add", "replace"}:
        target[member] = deepcopy(change["value"])
    elif operation == "remove":
        del target[member]
    else:
        raise ValueError(f"Unknown metadata case operation: {operation}")
    return document
