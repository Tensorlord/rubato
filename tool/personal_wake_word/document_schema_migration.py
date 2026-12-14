"""One-time migration of persisted documents with versioned ids to kind plus version, with re-binding.

Documents written before the rename carry ``"schema": "<kind>-v<N>"``. Current readers
expect ``"schema": "<kind>"`` and a separate integer ``"version"`` (the registry is
``prepared_runtime/document_schema.py``). Rewriting a document changes its SHA-256, so
every document that holds that digest is rewritten with the new one, and every document
that holds the digest of one of those in turn, until no file holds a stale digest.

The command is a dry run unless ``--apply`` is given. It computes the whole change set
before it touches a file and blocks, with a reason, whatever it cannot rewrite exactly:
a record issued by a producing run, a document that is not strict JSON, a digest held
in a position the tool cannot replace (a key, a longer string, a text file), a binding
cycle, or a file it could not read. A document whose rewrite would leave a blocked
binder holding a stale digest is blocked too. ``--apply`` writes nothing while anything
is blocked unless ``--skip-blocked`` is given; the blocked files and everything they
depend on then stay exactly as they were.

Before it searches anything the command checks that ``--report``, ``--manifest`` and (with
``--apply``) ``--backup-dir`` can be written, and refuses otherwise.

``--apply`` copies every file it replaces to ``--backup-dir``, writes a change manifest
to ``--manifest`` before the first replacement, replaces each file atomically and reads
it back. ``--restore MANIFEST`` puts the backed-up bytes back.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys

from . import document_json_spans as spans
from .document_json_spans import JsonTextError, apply_edits, edit_rows, parse_strict, restore
from .document_rebinding import (
    SCANNED_SUFFIXES, cyclic_nodes, dependency_order, display_path, files_mentioning, find_holders, fs_path,
    list_files, path_key)
from .prepared_runtime import document_schema
from .prepared_runtime.document_schema import (
    ARTIFACT_COMPARISON, ARTIFACT_PULL_RECEIPT, ARTIFACT_REGISTRY_MANIFEST, ARTIFACT_VERSION_MANIFEST,
    DATASET_SELECTION, DOCUMENT_MIGRATION_MANIFEST, SHARED_NEGATIVE_POLICY, Schema)


class MigrationError(ValueError):
    """A document or the plan does not satisfy a migration precondition."""


SCHEMA_KEY = "schema"
# Members that hold a kind, and the sibling member that holds its version.
# ``corpus_schema`` and ``receipt_schema`` occur only in the retired reviewed-positive preparation policy.
KIND_MEMBERS = {"schema": "version", "corpus_schema": "corpus_version", "receipt_schema": "receipt_version"}
MAXIMUM_REWRITE_BYTES = 64 * 1024 * 1024
BACKUP_SUFFIXES = {".json", ".jsonl"}
TEMPORARY_MARKER = ".migrating-"
CANONICAL_VARIANTS = {"canonical-ascii": True, "canonical-utf8": False}

# Kinds that a run issues and that bind the code identity of that run (source set, run
# configuration, ledgers). They record what ran, so they are neither rewritten as
# documents nor re-bound; the producing run issues them again.
REISSUED_KINDS = frozenset({
    "spc-gpu-container-admission", "spc-custom-source", "spc-bounded-two-arm-experiment",
    "spc-fit-reservation", "spc-private-cpu-feature-extraction-profile",
    "spc-private-cpu-profile-stage-status", "spc-private-personal-hey-spotify-run",
    "spc-private-hey-spotify-provenance", "spc-frozen-final-candidate", "spc-final-use",
    "spc-final-evaluation", "spc-private-development-diagnostics", "spc-private-learning-curve",
    "spc-private-learning-curve-artifact",
})
# Experiment documents of both earlier trainers share one kind and differ in version.
_UNREGISTERED_SCHEMAS = (Schema("spc-bounded-two-arm-experiment", 1), Schema("spc-bounded-two-arm-experiment", 2))
# Kinds no program reads or writes any more whose earlier documents may still lie in the owner's data. They
# stay recognised so that a tree written before the kind was retired migrates exactly as it did, and the
# documents that bind them follow. The preparation policy became code constants in reviewed_positive_corpus.py.
_RETIRED_SCHEMAS = (Schema("reviewed-positive-preparation-policy", 1),)
# Kinds whose earlier documents named the kind and no version at all (never an id with a suffix): the
# document keeps its kind and gains the ``version`` member. The shared-negative policy is not listed
# as a candidate: its earliest files named neither kind nor version, so no document can be recognised
# as one, and its version 1 files must also lose the members that became code in version 2, which is
# not a rename. The owner edits those files by hand.
UNVERSIONED_KINDS = {schema.name: schema for schema in (DATASET_SELECTION,)}
# The artifact store's documents were introduced with separate kind and version members, so they have no earlier
# id either.
KINDS_WITHOUT_EARLIER_ID = frozenset({*UNVERSIONED_KINDS, SHARED_NEGATIVE_POLICY.name,
                                      ARTIFACT_REGISTRY_MANIFEST.name, ARTIFACT_VERSION_MANIFEST.name,
                                      ARTIFACT_PULL_RECEIPT.name, ARTIFACT_COMPARISON.name})
# Field values that carried a version suffix, by the field that holds them.
VALUE_RENAMES = {
    "label_origin": {"machine_asr_consensus_v1": "machine_asr_consensus",
                     "machine_acoustic_crop_v1": "machine_acoustic_crop"},
    "kind": {"isolated_acoustic_crop_v1": "isolated_acoustic_crop"},
    "integration_status": {
        "frozen_preparation_input_pending_comparison_integration_and_independent_epic_review":
            "frozen_preparation_input"},
}


def _earlier_ids():
    """Earlier id of every current, unregistered and retired kind. This is the only place the old grammar lives."""
    result = {}
    for schema in (*document_schema.REGISTERED.values(), *_UNREGISTERED_SCHEMAS, *_RETIRED_SCHEMAS):
        if schema.name in KINDS_WITHOUT_EARLIER_ID:
            continue
        for separator in ("-", "_"):
            result[f"{schema.name}{separator}v{schema.version}"] = schema
    return result


EARLIER_IDS = _earlier_ids()


def _marker_pattern(markers):
    return re.compile(b"|".join(re.escape(marker.encode()) for marker in sorted(markers, key=len, reverse=True)))


# What marks a file as a candidate in the first pass: an earlier id, or a quoted kind that lacked its version.
# A file that carries only the quoted kind is read in full to see whether it lacks the version; unless it does
# it is a current document and is not reported (only a file with an earlier id "quotes an earlier id").
CANDIDATE_MARKERS = [*EARLIER_IDS, *(json.dumps(name) for name in UNVERSIONED_KINDS)]
CANDIDATE_PATTERN = _marker_pattern(CANDIDATE_MARKERS)
CANDIDATE_OVERLAP = max(len(marker) for marker in CANDIDATE_MARKERS)
EARLIER_ID_PATTERN = _marker_pattern(EARLIER_IDS)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def canonical_digests(document):
    """SHA-256 of the canonical JSON of a document, by variant."""
    return {label: sha256_bytes(json.dumps(document, sort_keys=True, separators=(",", ":"),
                                           ensure_ascii=ascii_only, allow_nan=False).encode("utf-8"))
            for label, ascii_only in CANONICAL_VARIANTS.items()}


# ---------------------------------------------------------------- rewriting one file

class Rewrite:
    """The result of rewriting one file: new bytes, how to undo each edit and what was replaced."""

    def __init__(self, data, rows, replaced, unrewritable, kind_edits, byte_order_mark):
        self.data, self.rows, self.replaced = data, rows, replaced
        self.unrewritable, self.kind_edits, self.byte_order_mark = unrewritable, kind_edits, byte_order_mark


def _plan_edits(text, root, kinds, digests):
    """Edits ``(start, end, replacement)`` for one JSON text, the digests replaced and the kind edits made."""
    edits, replaced, kind_edits = [], Counter(), [0]

    def replace_string(node, replacement):
        edits.append((node["start"], node["end"], json.dumps(replacement)))

    def leaf(node, key, in_list):
        current = node["value"]
        if kinds and current in EARLIER_IDS:
            raise MigrationError("earlier id inside a list" if in_list
                                 else f"earlier id under unsupported member {key!r}")
        if kinds and not in_list and key in VALUE_RENAMES and current in VALUE_RENAMES[key]:
            replace_string(node, VALUE_RENAMES[key][current])
            kind_edits[0] += 1
        elif current in digests:
            replace_string(node, digests[current])
            replaced[current] += 1

    def insert_version(node, index, member, sibling, schema):
        insertion = (f",{spans.whitespace_before_inserted_member(text, node, index)}{json.dumps(sibling)}"
                     f"{member['separator']}{schema.version}")
        edits.append((member["value"]["end"], member["value"]["end"], insertion))

    def kind_member(node, index, member):
        schema = EARLIER_IDS[member["value"]["value"]]
        sibling = KIND_MEMBERS[member["key"]]
        replace_string(member["value"], schema.name)
        found = [other for other in node["members"] if other["key"] == sibling]
        if found:
            version = found[0]["value"]
            if version["type"] != "other" or text[version["start"]:version["end"]] != str(schema.version):
                raise MigrationError(f"{sibling} disagrees with the earlier id")
        else:
            insert_version(node, index, member, sibling, schema)
        kind_edits[0] += 1

    def unversioned_member(node, index, member):
        insert_version(node, index, member, KIND_MEMBERS[SCHEMA_KEY], UNVERSIONED_KINDS[member["value"]["value"]])
        kind_edits[0] += 1

    def visit(node, key=None, in_list=False):
        if node["type"] == "array":
            for item in node["items"]:
                visit(item, None, True)
        elif node["type"] == "object":
            for index, member in enumerate(node["members"]):
                value = member["value"]
                if kinds and member["key"] in EARLIER_IDS:
                    raise MigrationError("earlier id used as a member name")
                if (kinds and member["key"] in KIND_MEMBERS and value["type"] == "string"
                        and value["value"] in EARLIER_IDS):
                    kind_member(node, index, member)
                elif (kinds and member["key"] == SCHEMA_KEY and value["type"] == "string"
                        and value["value"] in UNVERSIONED_KINDS
                        and not any(other["key"] == KIND_MEMBERS[SCHEMA_KEY] for other in node["members"])):
                    unversioned_member(node, index, member)
                else:
                    visit(value, member["key"], False)
        elif node["type"] == "string":
            leaf(node, key, in_list)

    visit(root)
    return edits, replaced, kind_edits[0]


def _expected(value, kinds, digests, key=None, in_list=False):
    """The parsed text the rewrite must produce, derived from the parsed input alone."""
    if isinstance(value, list):
        return [_expected(item, kinds, digests, None, True) for item in value]
    if isinstance(value, dict):
        result = {}
        for name, item in value.items():
            if kinds and name in KIND_MEMBERS and isinstance(item, str) and item in EARLIER_IDS:
                result[name] = EARLIER_IDS[item].name
                result[KIND_MEMBERS[name]] = EARLIER_IDS[item].version
            elif (kinds and name == SCHEMA_KEY and isinstance(item, str) and item in UNVERSIONED_KINDS
                    and KIND_MEMBERS[SCHEMA_KEY] not in value):
                result[name] = item
                result[KIND_MEMBERS[name]] = UNVERSIONED_KINDS[item].version
            elif name not in result:
                result[name] = _expected(item, kinds, digests, name, False)
        return result
    if isinstance(value, str):
        if kinds and not in_list and key in VALUE_RENAMES and value in VALUE_RENAMES[key]:
            return VALUE_RENAMES[key][value]
        return digests.get(value, value)
    return value


def _split_documents(text, jsonl):
    """``(offset, text)`` of each JSON document in a file: the whole text, or each non-blank line."""
    if not jsonl:
        return [(0, text)]
    pieces, offset = [], 0
    for line in text.split("\n"):
        if line.strip():
            pieces.append((offset, line))
        offset += len(line) + 1
    return pieces


def _decode(data):
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise MigrationError("document is not UTF-8") from error
    if text.startswith("﻿"):
        return True, text[1:]
    return False, text


def rewrite_bytes(data, *, kinds, digests, jsonl=False):
    """Rewrite one file. ``kinds`` moves earlier ids to kind plus version; ``digests`` maps old to new digest.

    Raises ``MigrationError`` unless the rewrite is exactly the intended one and reversible. A digest that
    occurs in the file where only part of its occurrences could be replaced is reported in ``unrewritable``.
    """
    byte_order_mark, text = _decode(data)
    edits, replaced, kind_edits = [], Counter(), 0
    try:
        for offset, piece in _split_documents(text, jsonl):
            parsed = parse_strict(piece)
            piece_edits, piece_replaced, piece_kinds = _plan_edits(piece, spans.read_spans(piece), kinds, digests)
            migrated = apply_edits(piece, piece_edits)
            if parse_strict(migrated) != _expected(parsed, kinds, digests):
                raise MigrationError("rewritten document differs from the intended document")
            edits.extend((start + offset, end + offset, replacement) for start, end, replacement in piece_edits)
            replaced.update(piece_replaced)
            kind_edits += piece_kinds
    except JsonTextError as error:
        raise MigrationError(str(error)) from error
    migrated_text = apply_edits(text, edits)
    rows = edit_rows(text, edits)
    if restore(migrated_text, rows) != text:
        raise MigrationError("rewrite does not reverse to the original bytes")
    counts = spans.digest_counts(text)
    unrewritable = {digest for digest in digests if counts.get(digest) and counts[digest] != replaced[digest]}
    migrated_bytes = (("﻿" if byte_order_mark else "") + migrated_text).encode("utf-8")
    return Rewrite(migrated_bytes, rows, replaced, unrewritable, kind_edits, byte_order_mark)


# ---------------------------------------------------------------- reading files into nodes

class Node:
    """One file of the change set: a document to migrate, or a file that binds one by SHA-256."""

    def __init__(self, path, role):
        self.path, self.key, self.role = display_path(path), path_key(path), role
        self.size = self.data = self.sha256 = None
        self.jsonl = Path(self.path).suffix.lower() == ".jsonl"
        self.kind = None
        self.migrating = False
        self.blockers = []
        self.unrewritable = set()
        self.digests = {}
        self.rewrite = self.new_sha256 = None
        self.new_digests = {}

    def block(self, code, message):
        self.blockers.append((code, message))

    def forget_data(self):
        self.data = None


def _top_level_kind(text):
    document = parse_strict(text)
    value = document.get(SCHEMA_KEY) if isinstance(document, dict) else None
    return document, value if isinstance(value, str) else None


def _read_node(node, *, rewrite_records):
    """Read, decode and classify a file. Anything not rewritable exactly becomes a blocker on the node."""
    try:
        node.size = os.stat(fs_path(node.path)).st_size
        if node.size > MAXIMUM_REWRITE_BYTES:
            node.block("too_large", f"larger than the {MAXIMUM_REWRITE_BYTES}-byte limit of what can be rewritten")
            return
        with open(fs_path(node.path), "rb") as stream:
            node.data = stream.read()
    except OSError as error:
        node.block("unreadable", str(error))
        return
    node.sha256 = sha256_bytes(node.data)
    try:
        _, text = _decode(node.data)
        if node.jsonl:
            for _, piece in _split_documents(text, True):
                parse_strict(piece)
            document, top = None, None
        else:
            document, top = _top_level_kind(text)
    except (MigrationError, JsonTextError) as error:
        node.block("unparseable", str(error))
        return
    earlier = EARLIER_IDS.get(top)
    node.kind = earlier.name if earlier else top
    unversioned = (top in UNVERSIONED_KINDS and isinstance(document, dict)
                   and KIND_MEMBERS[SCHEMA_KEY] not in document)
    node.migrating = earlier is not None or unversioned
    if node.kind in REISSUED_KINDS and (node.migrating or (node.role == "binder" and not rewrite_records)):
        node.block("record_of_a_run", f"{node.kind} is issued again by the run that produced it")
    if node.migrating and not node.blockers:
        try:
            rewrite_bytes(node.data, kinds=True, digests={}, jsonl=node.jsonl)
        except MigrationError as error:
            node.block("unsupported_content", str(error))


def _load_binder(path, nodes, outside_documents, rewrite_records):
    node = Node(path, "binder")
    suffix = Path(node.path).suffix.lower()
    if suffix not in (".json", ".jsonl"):
        node.block("not_json", f"a {suffix or 'file without suffix'} file holds the digest; "
                               "only JSON documents can be rewritten exactly")
    else:
        _read_node(node, rewrite_records=rewrite_records)
        if node.migrating:
            outside_documents.append(node.path)
            node.migrating = False
    if node.blockers:
        node.forget_data()
    nodes[node.key] = node
    return node


def _document_files(documents):
    """``(named, found)``: files named directly, and every ``*.json`` under a named directory."""
    named, found, missing = [], [], []
    for entry in documents:
        entry = Path(entry)
        if entry.is_dir():
            found.extend(sorted(list_files([entry], suffixes={".json"}).files))
        elif entry.exists() or entry.is_symlink():
            named.append(os.fspath(entry))
        else:
            missing.append(str(entry))
    if missing:
        raise MigrationError(f"{', '.join(missing)} does not exist")
    return named, found


def _load_seed(path, nodes, quoting, rewrite_records):
    """Read a file the first pass found: a document to migrate, a blocked one, a current one, or one that only quotes.

    Only a file that holds an earlier id and is not rewritten is listed as quoting one; a current document that
    merely names a kind (a selection, or a record embedding one) is neither rewritten nor reported."""
    key = path_key(path)
    if key in nodes:
        return
    node = Node(path, "document")
    try:
        regular = stat.S_ISREG(os.lstat(fs_path(path)).st_mode)
    except OSError as error:
        node.block("unreadable", str(error))
        nodes[key] = node
        return
    if not regular:
        node.block("not_regular", "not a regular file")
        nodes[key] = node
        return
    _read_node(node, rewrite_records=rewrite_records)
    if node.migrating or node.blockers:
        nodes[key] = node
    elif EARLIER_ID_PATTERN.search(node.data):
        quoting.append(node.path)


# ---------------------------------------------------------------- the change set

class Plan:
    """Everything the command decided, before anything is written."""

    def __init__(self):
        self.nodes = {}
        self.edges = {}            # node key -> digests it holds
        self.targets = {}          # digest -> [(node key, digest kind)]
        self.rewrites = []         # nodes to rewrite, binding targets first
        self.blocked = {}          # node key -> [(code, message)]
        self.quoting = []
        self.outside_documents = []
        self.unchecked = []
        self.skipped_suffixes = Counter()
        self.symlinks = 0
        self.files_scanned = 0
        self.passes = 0

    @property
    def clean(self):
        return not self.blocked and not self.unchecked


def _digest_set(node):
    """The digests under which other files may bind this node: raw, and canonical JSON when it parses."""
    result = {node.sha256: "file"}
    if not node.jsonl:
        try:
            _, text = _decode(node.data)
            document = parse_strict(text)
        except (MigrationError, JsonTextError):
            return result
        for label, digest in canonical_digests(document).items():
            result.setdefault(digest, label)
    return result


def _changed_set(plan, blocked):
    """Nodes that change: unblocked documents, and unblocked binders of a changed node."""
    changed = {key for key, node in plan.nodes.items() if node.migrating and key not in blocked}
    grew = True
    while grew:
        grew = False
        for key, digests in plan.edges.items():
            if key in changed or key in blocked:
                continue
            if any(target in changed for digest in digests for target, _ in plan.targets.get(digest, ())):
                changed.add(key)
                grew = True
    return changed


def _settle(plan):
    """Block what cannot change exactly, until the set of changed nodes depends only on rewritable binders."""
    blocked = {key: list(node.blockers) for key, node in plan.nodes.items() if node.blockers}
    held = {key: {target for digest in digests for target, _ in plan.targets.get(digest, ())}
            for key, digests in plan.edges.items()}
    for key in cyclic_nodes(held):
        blocked.setdefault(key, []).append(("cycle", "digest bindings between documents form a cycle"))
    while True:
        changed = _changed_set(plan, blocked)
        newly = {}
        for key, digests in plan.edges.items():
            for digest in sorted(digests):
                affected = [target for target, _ in plan.targets.get(digest, ()) if target in changed]
                if not affected:
                    continue
                holder = plan.nodes[key]
                if key in blocked:
                    reason = ("bound_by_blocked",
                              f"{holder.path} holds its digest and cannot be rewritten: {blocked[key][0][1]}")
                elif digest in holder.unrewritable:
                    reason = ("binding_position",
                              f"{holder.path} holds its digest where it cannot be replaced exactly")
                elif len({label for target, label in plan.targets[digest] if target in changed}) > 1:
                    reason = ("ambiguous_binding", f"{holder.path} holds a digest that names two different things")
                else:
                    continue
                for target in affected:
                    newly.setdefault(target, reason)
        if not newly:
            return changed, blocked
        for key, reason in newly.items():
            blocked.setdefault(key, []).append(reason)


def _new_digests(plan, key):
    """Old digest -> new digest for every digest the node holds whose target changes."""
    result = {}
    for digest in plan.edges.get(key, ()):
        values = {plan.nodes[target].new_digests[label] for target, label in plan.targets.get(digest, ())
                  if plan.nodes[target].rewrite is not None}
        if len(values) == 1:
            result[digest] = values.pop()
        elif values:
            raise MigrationError("digest names two different rewritten documents")
    return result


def _rewrite_in_order(plan, changed):
    """Rewrite changed nodes, the ones they bind first. Returns the nodes that failed."""
    held = {key: {target for digest in digests for target, _ in plan.targets.get(digest, ())}
            for key, digests in plan.edges.items()}
    failed = {}
    for key in dependency_order(changed, held):
        node = plan.nodes[key]
        try:
            digests = _new_digests(plan, key)
            result = rewrite_bytes(node.data, kinds=node.migrating, digests=digests, jsonl=node.jsonl)
            if result.unrewritable:
                raise MigrationError("a digest is held where it cannot be replaced exactly")
        except MigrationError as error:
            failed[key] = ("rewrite_failed", str(error))
            continue
        node.rewrite = result
        node.new_sha256 = sha256_bytes(result.data)
        node.new_digests = {"file": node.new_sha256}
        if not node.jsonl:
            _, text = _decode(result.data)
            node.new_digests.update(canonical_digests(parse_strict(text)))
    return failed


def build_plan(documents, roots=(), *, rewrite_records=False, workers=1, progress=None):
    """Compute the whole change set for ``documents`` without writing anything.

    ``documents`` are files or directories whose ``*.json`` files are migrated. ``roots`` are further
    directories searched for files that bind a changed file by SHA-256; the directories among ``documents``
    are searched too.
    """
    plan = Plan()
    named, found = _document_files(documents)
    mentioning, unreadable = files_mentioning(found, CANDIDATE_PATTERN, CANDIDATE_OVERLAP, workers=workers,
                                              progress=progress)
    plan.unchecked.extend(f"{path}: {reason}" for path, reason in unreadable)
    for path in [*named, *sorted(mentioning)]:
        _load_seed(path, plan.nodes, plan.quoting, rewrite_records)
    searched = [Path(entry) for entry in documents if Path(entry).is_dir()] + [Path(entry) for entry in roots]
    listing = list_files(searched, suffixes=SCANNED_SUFFIXES)
    plan.skipped_suffixes, plan.symlinks = listing.skipped_suffixes, listing.symlinks
    plan.files_scanned = len(listing.files)
    plan.unchecked.extend(f"{path}: {reason}" for path, reason in listing.unreadable_directories)
    frontier = [key for key, node in plan.nodes.items() if node.migrating and not node.blockers]
    while frontier:
        plan.passes += 1
        wanted = {}
        for key in frontier:
            node = plan.nodes[key]
            for digest, label in _digest_set(node).items():
                plan.targets.setdefault(digest, []).append((key, label))
                wanted[digest] = None
        found, unchecked = find_holders(listing.files, wanted, workers=workers, progress=progress)
        plan.unchecked.extend(f"{path}: {reason}" for path, reason in unchecked)
        frontier = []
        for digest, holders in sorted(found.items()):
            for holder in sorted(holders):
                key = path_key(holder)
                if key not in plan.nodes:
                    node = _load_binder(holder, plan.nodes, plan.outside_documents, rewrite_records)
                    if not node.blockers:
                        frontier.append(key)
                plan.edges.setdefault(key, set()).add(digest)
    for key, digests in plan.edges.items():
        node = plan.nodes[key]
        if node.data is not None and not node.blockers:
            probe = {digest: sha256_bytes(digest.encode()) for digest in digests}
            try:
                node.unrewritable = rewrite_bytes(node.data, kinds=node.migrating, digests=probe,
                                                  jsonl=node.jsonl).unrewritable
            except MigrationError as error:
                node.block("unsupported_content", str(error))
    while True:
        changed, blocked = _settle(plan)
        failed = _rewrite_in_order(plan, changed)
        if not failed:
            break
        for key, reason in failed.items():
            plan.nodes[key].block(*reason)
        for node in plan.nodes.values():
            node.rewrite = None
    plan.blocked = {key: reasons for key, reasons in blocked.items()}
    plan.rewrites = [plan.nodes[key] for key in dependency_order(changed, {
        key: {target for digest in digests for target, _ in plan.targets.get(digest, ())}
        for key, digests in plan.edges.items()})]
    for node in plan.nodes.values():
        if node.key not in changed:
            node.forget_data()
    return plan


# ---------------------------------------------------------------- report

def _bound_by(plan):
    """Node key -> paths of the files that hold a digest of it."""
    result = {}
    for holder, digests in plan.edges.items():
        for digest in digests:
            for target, _ in plan.targets.get(digest, ()):
                if target != holder:
                    result.setdefault(target, set()).add(plan.nodes[holder].path)
    return result


def _rebinds(plan, node):
    rows = []
    for digest in sorted(node.rewrite.replaced):
        for target, label in plan.targets[digest]:
            if plan.nodes[target].rewrite is None:
                continue
            rows.append({"target": plan.nodes[target].path, "digest_kind": label, "old": digest,
                         "new": plan.nodes[target].new_digests[label], "count": node.rewrite.replaced[digest]})
    return rows


def report(plan, *, applied=False):
    """The plan as a JSON-able document."""
    bound_by = _bound_by(plan)
    rewrites = []
    for node in plan.rewrites:
        rewrites.append({
            "path": node.path, "role": node.role, "kind": node.kind, "old_sha256": node.sha256,
            "new_sha256": node.new_sha256, "old_bytes": node.size, "new_bytes": len(node.rewrite.data),
            "kind_edits": node.rewrite.kind_edits, "rebinds": _rebinds(plan, node),
            "bound_by": sorted(bound_by.get(node.key, ()))})
    blocked = []
    for key, reasons in sorted(plan.blocked.items(), key=lambda item: plan.nodes[item[0]].path):
        node = plan.nodes[key]
        blocked.append({"path": node.path, "role": node.role, "kind": node.kind, "sha256": node.sha256,
                        "reasons": [{"code": code, "message": message} for code, message in reasons],
                        "bound_by": sorted(bound_by.get(node.key, ()))})
    reasons = Counter(code for entry in blocked for code in {reason["code"] for reason in entry["reasons"]})
    counts = {
        "documents_to_rewrite": sum(node.role == "document" for node in plan.rewrites),
        "binders_to_rewrite": sum(node.role == "binder" for node in plan.rewrites),
        "digests_rebound": sum(sum(node.rewrite.replaced.values()) for node in plan.rewrites),
        "blocked_documents": sum(entry["role"] == "document" for entry in blocked),
        "blocked_binders": sum(entry["role"] == "binder" for entry in blocked),
        "blocked_by_reason": dict(sorted(reasons.items())),
        "documents_quoting_an_earlier_id": len(plan.quoting),
        "unchecked_files": len(plan.unchecked),
        "files_searched": plan.files_scanned,
        "search_passes": plan.passes,
    }
    return {"mode": "apply" if applied else "dry_run", "clean": plan.clean, "applied": applied, "counts": counts,
            "rewrites": rewrites, "blocked": blocked, "quoting_an_earlier_id": sorted(plan.quoting),
            "binder_documents_outside_the_plan": sorted(plan.outside_documents),
            "unchecked": plan.unchecked,
            "unsearched_suffixes": dict(sorted(plan.skipped_suffixes.items())), "symlinks_not_followed": plan.symlinks}


# ---------------------------------------------------------------- writing

def _write_exclusive(path, data):
    with open(fs_path(path), "xb") as destination:
        destination.write(data)
        destination.flush()
        os.fsync(destination.fileno())


def _replace_atomically(path, data):
    temporary = fs_path(path) + TEMPORARY_MARKER + secrets.token_hex(4)
    try:
        _write_exclusive(temporary, data)
        os.replace(temporary, fs_path(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _backup_name(node):
    suffix = Path(node.path).suffix.lower()
    return node.sha256 + (suffix if suffix in BACKUP_SUFFIXES else ".json")


def _check_outside_roots(paths, roots):
    for path in paths:
        resolved = Path(path).resolve()
        for root in roots:
            root = Path(root).resolve()
            if root.is_dir() and (resolved == root or root in resolved.parents):
                raise MigrationError(f"{path} must lie outside the searched directories")


def _probe_writable(directory):
    """Create and remove a file in ``directory``; raises OSError when nothing can be written there."""
    probe = os.path.join(fs_path(directory), TEMPORARY_MARKER + "probe." + secrets.token_hex(4))
    _write_exclusive(probe, b"")
    os.unlink(probe)


def check_destinations(*, report=None, manifest=None, backup_dir=None, applying=False):
    """Refuse, before anything is searched, an output that the end of the run could not write.

    A report and a manifest are new files in an existing, writable directory; with ``applying`` the
    backup directory must exist and be writable. Nothing is created: a directory that is missing is
    the operator's typo, not a request.
    """
    outputs = {"--report": report, "--manifest": manifest}
    seen = {}
    for option, path in outputs.items():
        if path is None:
            continue
        key = path_key(Path(path).absolute())
        if key in seen:
            raise MigrationError(f"{option} and {seen[key]} name the same file")
        seen[key] = option
        parent = Path(path).absolute().parent
        if os.path.lexists(fs_path(parent)) and not Path(fs_path(parent)).is_dir():
            raise MigrationError(f"{option}: {parent} is a file, not a directory; choose a path in a directory")
        if not Path(fs_path(parent)).is_dir():
            raise MigrationError(f"{option}: the directory {parent} does not exist; create it first")
        if os.path.lexists(fs_path(Path(path).absolute())):
            raise MigrationError(f"{option}: {path} already exists; it is never overwritten")
        try:
            _probe_writable(parent)
        except OSError as error:
            raise MigrationError(f"{option}: cannot write in {parent}: {error}") from error
    if applying and backup_dir is not None:
        if not Path(fs_path(Path(backup_dir).absolute())).is_dir():
            raise MigrationError(f"--backup-dir: {backup_dir} is not an existing directory; create it first")
        try:
            _probe_writable(Path(backup_dir).absolute())
        except OSError as error:
            raise MigrationError(f"--backup-dir: cannot write in {backup_dir}: {error}") from error


def apply_plan(plan, backup_dir, manifest_path, *, skip_blocked=False):
    """Back up and replace every file of the plan. Nothing is written when a check fails."""
    if plan.unchecked:
        raise MigrationError("some files could not be searched; nothing is written")
    if plan.blocked and not skip_blocked:
        raise MigrationError("plan is blocked; nothing is written")
    backup_dir = Path(backup_dir)
    if not backup_dir.is_dir():
        raise MigrationError("backup directory must already exist")
    for node in plan.rewrites:
        if sha256_bytes(Path(fs_path(node.path)).read_bytes()) != node.sha256:
            raise MigrationError(f"{node.path} changed after the plan was made")
        existing = backup_dir / _backup_name(node)
        if existing.exists() and sha256_bytes(existing.read_bytes()) != node.sha256:
            raise MigrationError(f"{existing} exists and holds other bytes")
    manifest = {**DOCUMENT_MIGRATION_MANIFEST.fields(), "files": [
        {"path": node.path, "role": node.role, "old_sha256": node.sha256, "new_sha256": node.new_sha256,
         "backup": _backup_name(node), "byte_order_mark": node.rewrite.byte_order_mark,
         "edits": node.rewrite.rows, "rebinds": _rebinds(plan, node)} for node in plan.rewrites]}
    _write_exclusive(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    for node in plan.rewrites:
        target = backup_dir / _backup_name(node)
        if not target.exists():
            original = Path(fs_path(node.path)).read_bytes()
            _write_exclusive(target, original)
            if target.read_bytes() != original:
                raise MigrationError(f"backup of {node.path} does not match")
    replaced = []
    try:
        for node in plan.rewrites:
            _replace_atomically(node.path, node.rewrite.data)
            replaced.append(node)
        for node in plan.rewrites:
            if sha256_bytes(Path(fs_path(node.path)).read_bytes()) != node.new_sha256:
                raise MigrationError(f"{node.path} does not read back as planned")
    except BaseException:
        for node in replaced:
            _replace_atomically(node.path, (backup_dir / _backup_name(node)).read_bytes())
        raise
    return [node.path for node in plan.rewrites]


def restore_manifest(manifest_path, backup_dir):
    """Put every file of an applied manifest back to its backed-up bytes; refuses when a file has since changed."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not DOCUMENT_MIGRATION_MANIFEST.matches(manifest):
        raise MigrationError("not a document migration manifest")
    backup_dir = Path(backup_dir)
    plan = []
    for entry in manifest["files"]:
        current = sha256_bytes(Path(fs_path(entry["path"])).read_bytes())
        if current == entry["old_sha256"]:
            continue
        if current != entry["new_sha256"]:
            raise MigrationError(f"{entry['path']} is neither the original nor the migrated file")
        original = (backup_dir / entry["backup"]).read_bytes()
        if sha256_bytes(original) != entry["old_sha256"]:
            raise MigrationError(f"backup {entry['backup']} does not hold the original bytes")
        plan.append((entry["path"], original))
    for path, original in plan:
        _replace_atomically(path, original)
    return [path for path, _ in plan]


def _command_line():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--document", action="append", default=[], type=Path,
                        help="document or directory of .json documents to migrate")
    parser.add_argument("--root", action="append", default=[], type=Path,
                        help="further directory searched for files that bind a changed file by SHA-256")
    parser.add_argument("--apply", action="store_true", help="write the migration; the default is a dry run")
    parser.add_argument("--skip-blocked", action="store_true",
                        help="with --apply, migrate what is not blocked and leave the blocked files untouched")
    parser.add_argument("--rewrite-records", action="store_true",
                        help="also re-bind records issued by a run (they are left alone by default)")
    parser.add_argument("--backup-dir", type=Path, help="existing, writable directory outside the searched ones")
    parser.add_argument("--manifest", type=Path, help="new file recording every change (required with --apply)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="processes that search files (searching is CPU bound)")
    parser.add_argument("--report", type=Path, help="write the full plan here (a new file in an existing directory)")
    parser.add_argument("--restore", type=Path, help="manifest of an applied migration to undo (needs --backup-dir)")
    return parser


def main(argv=None):
    parser = _command_line()
    arguments = parser.parse_args(argv)
    if arguments.restore is not None:
        if arguments.backup_dir is None:
            parser.error("--restore requires --backup-dir")
        try:
            restored = restore_manifest(arguments.restore, arguments.backup_dir)
        except (MigrationError, OSError, ValueError) as error:
            print(f"restore refused: {error}", file=sys.stderr)
            return 2
        print(json.dumps({"restored": restored}, indent=2))
        return 0
    if not arguments.document:
        parser.error("--document is required")
    if arguments.apply and (arguments.manifest is None or arguments.backup_dir is None):
        parser.error("--apply requires --backup-dir and --manifest")

    def progress(done, total):
        if done % 20480 < 256 or done == total:
            print(f"searched {done} of {total} files", file=sys.stderr, flush=True)

    try:
        _check_outside_roots([path for path in (arguments.backup_dir, arguments.manifest, arguments.report)
                              if path is not None], [*arguments.document, *arguments.root])
        check_destinations(report=arguments.report, manifest=arguments.manifest, backup_dir=arguments.backup_dir,
                           applying=arguments.apply)
        plan = build_plan(arguments.document, arguments.root, rewrite_records=arguments.rewrite_records,
                          workers=arguments.workers, progress=progress)
        applied = False
        if arguments.apply and (plan.clean or (arguments.skip_blocked and not plan.unchecked)):
            apply_plan(plan, arguments.backup_dir, arguments.manifest, skip_blocked=arguments.skip_blocked)
            applied = True
    except (MigrationError, OSError) as error:
        print(f"migration refused: {error}", file=sys.stderr)
        return 2
    output = report(plan, applied=applied)
    if arguments.report is not None:
        try:
            _write_exclusive(arguments.report, (json.dumps(output, indent=2) + "\n").encode("utf-8"))
        except OSError as error:
            note = f"; the migration was applied, its manifest is {arguments.manifest}" if applied else ""
            print(f"migration refused: the report {arguments.report} could not be written: {error}{note}",
                  file=sys.stderr)
            return 2
        print(json.dumps({key: output[key] for key in ("mode", "clean", "applied", "counts")}, indent=2))
    else:
        print(json.dumps(output, indent=2))
    return 0 if plan.clean else 2


if __name__ == "__main__":
    sys.exit(main())
