"""Declared origin of a feature store that the current code did not extract.

A store of features that an earlier build of the program produced (another receipt
spelling, another profile projection, a backend kind other than the frozen CPU one)
is admitted from a typed declaration, never by relabelling it as the frozen CPU kind.
The declaration is a data document inside the dataset directory, so `dataset.sha256`
covers it. Admission reads and compares; it loads no frontend model and computes no
embedding.

The declaration names the backend kind, the model identities, the runtime identity of
the environment that produced the store, the spellings of its receipts, the way its
extraction-profile digest was projected, the extraction handoff and the numerical
evidence. The numerical budget is not in the declaration: it is configuration owned by
the owner, `policy.numerical_budgets` of the intake profile, and the evidence must be
inside it. A kind without a budget cannot be declared, which excludes the frozen CPU
kind and the synthetic kind (`load_profile` refuses a budget for either).
"""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

from .document_kinds import FEATURE_ORIGIN, schema_value
from .feature_store_rekey import PRE_EPIC_FRONTEND_NAMES, PRE_EPIC_SELECTED_ADDITIONS
from .intake.profile import IntakeError, digest, require


DECLARATION_MEMBERS = frozenset({
    "schema", "version", "backend_kind", "models", "runtime_identity", "receipt_spellings",
    "profile_projection", "handoff", "evidence"})
EVIDENCE_MEMBERS = frozenset({"max_abs_embedding_difference", "paired_hops", "input", "source"})
SPELLING_MEMBERS = frozenset({"receipt_schema", "identity_schema"})
BUDGET_MEMBER = "max_abs_embedding_difference"
HEX_DIGITS = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class AdmittedOrigin:
    """What an admitted declaration lets the issued route accept; nothing else."""

    backend_kind: str
    receipt_schema: str
    identity_schema: str
    max_abs_embedding_difference: float
    budget: float
    handoff_sha256: str


def _text(value, reason):
    require(type(value) is str and bool(value.strip()), reason)


def _hash(value, reason):
    require(type(value) is str and len(value) == 64 and HEX_DIGITS.issuperset(value), reason)


def _object(value, members, reason):
    require(type(value) is dict and set(value) == set(members), reason)


def _binding(value, reason):
    """A file the declaration points at: its path and the sha256 of its bytes."""
    _object(value, {"path", "sha256"}, reason)
    _text(value["path"], reason)
    _hash(value["sha256"], reason)


def file_binding(path):
    """The binding of an existing file, for the producer that writes a declaration."""
    with Path(path).open("rb") as source:
        return {"path": str(path), "sha256": hashlib.file_digest(source, "sha256").hexdigest()}


def declaration_document(*, backend_kind, models, runtime_identity, receipt_spellings,
                         profile_projection, handoff, evidence):
    """A declaration with its kind and version written from the registry."""
    return {"schema": schema_value(FEATURE_ORIGIN), "version": FEATURE_ORIGIN.version,
            "backend_kind": backend_kind, "models": models, "runtime_identity": runtime_identity,
            "receipt_spellings": receipt_spellings, "profile_projection": profile_projection,
            "handoff": handoff, "evidence": evidence}


def recorded_profile_projection_sha256(profile, projection):
    """Digest of the extraction-profile projection an earlier build recorded in its receipts.

    It is recomputed from the current profile (by the rules the re-key tool applies to
    stores written before the key definition changed) and so refuses a store extracted under other frontend, model or
    selection settings.
    """
    document = profile.document
    selected = {name: value for name, value in document["selected"].items()
                if name not in PRE_EPIC_SELECTED_ADDITIONS}
    frontend = {PRE_EPIC_FRONTEND_NAMES.get(name, name): value
                for name, value in document["frontend"].items()}
    return digest({"identity": projection["identity"], "selected": selected,
                   "frontend": frontend, "models": document["models"]})


def _declaration(document):
    require(type(document) is dict, "feature_origin_schema")
    # A declaration without its handoff binding is a named refusal of its own: the
    # store's provenance would be unattested.
    _binding(document.get("handoff"), "feature_origin_handoff_missing")
    _object(document, DECLARATION_MEMBERS, "feature_origin_schema")
    require(document["schema"] == schema_value(FEATURE_ORIGIN), "feature_origin_schema")
    require(type(document["version"]) is int and document["version"] == FEATURE_ORIGIN.version,
            "feature_origin_version")
    _text(document["backend_kind"], "feature_origin_schema")
    models = document["models"]
    require(type(models) is dict and bool(models), "feature_origin_schema")
    for model in models.values():
        _object(model, {"sha256"}, "feature_origin_schema")
        _hash(model["sha256"], "feature_origin_schema")
    require(type(document["runtime_identity"]) is dict and bool(document["runtime_identity"]),
            "feature_origin_schema")
    _object(document["receipt_spellings"], SPELLING_MEMBERS, "feature_origin_schema")
    for spelling in document["receipt_spellings"].values():
        _text(spelling, "feature_origin_schema")
    _object(document["profile_projection"], {"identity"}, "feature_origin_schema")
    _text(document["profile_projection"]["identity"], "feature_origin_schema")
    evidence = document["evidence"]
    _object(evidence, EVIDENCE_MEMBERS, "feature_origin_evidence")
    difference = evidence[BUDGET_MEMBER]
    require(type(difference) in (int, float) and math.isfinite(difference) and difference >= 0,
            "feature_origin_evidence")
    require(type(evidence["paired_hops"]) is int and evidence["paired_hops"] > 0,
            "feature_origin_evidence")
    _text(evidence["input"], "feature_origin_evidence")
    _binding(evidence["source"], "feature_origin_evidence")
    return document


def _origin_member(origin, *path):
    value = origin
    for key in path:
        # A plan holds its configuration as read-only dict subclasses: accept those too.
        value = value.get(key) if isinstance(value, dict) else None
    return value


def admit_feature_origin(document, profile, origin):
    """Admit a declaration against the profile (configuration) and the run's origin block.

    `origin` is the `origin` section of the issued run configuration, the same block the
    issued index carries and the receipts are authenticated against.
    """
    declaration = _declaration(document)
    policy = profile.document["policy"]
    kind = declaration["backend_kind"]
    require(kind in policy["backend_kinds"], "feature_origin_unknown_kind")
    # Only a kind with a budget is declarable. The frozen CPU kind and the synthetic kind
    # never have one (`load_profile`), so a CPU store cannot be declared as an origin.
    require(kind in policy["numerical_budgets"], "feature_origin_kind_not_declarable")
    require(_origin_member(origin, "backend", "kind") == kind, "feature_origin_mixed_kinds")
    require(declaration["models"] == profile.document["models"], "feature_origin_model_mismatch")
    require(declaration["runtime_identity"] == _origin_member(origin, "receipt_identity", "runtime_identity"),
            "feature_origin_runtime_mismatch")
    require(_origin_member(origin, "receipt_identity", "extraction_profile_sha256")
            == recorded_profile_projection_sha256(profile, declaration["profile_projection"]),
            "feature_origin_profile_mismatch")
    budget = policy["numerical_budgets"][kind][BUDGET_MEMBER]
    measured = declaration["evidence"][BUDGET_MEMBER]
    require(measured <= budget, "feature_origin_over_budget")
    spellings = declaration["receipt_spellings"]
    return AdmittedOrigin(kind, spellings["receipt_schema"], spellings["identity_schema"],
                          measured, budget, declaration["handoff"]["sha256"])


def require_declared_kind(admitted, metadata, row_id):
    """Refuse a receipt of another backend kind than the declared one, naming the row."""
    identity = metadata.get("backend_identity")
    kind = identity.get("kind") if type(identity) is dict else None
    if kind != admitted.backend_kind:
        error = IntakeError("feature_origin_mixed_kinds")
        error.add_note("row " + str(row_id))
        raise error
