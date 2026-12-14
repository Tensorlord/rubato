"""Builders for the document migration tests: files the earlier tools wrote, and a temporary workspace."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile

from .. import document_schema_migration as migration
from ..document_rebinding import fs_path
from . import document_schema_test_config as CONFIG

def earlier_id_for(kind):
    return next(earlier for earlier, (current, _) in CONFIG.EARLIER_ID_TO_KIND.items() if current == kind)


REVIEW_EARLIER_ID = earlier_id_for("spc-reviewed-phrases")
LOCK_EARLIER_ID = earlier_id_for("spc-frozen-partitions")
OVERLAY_EARLIER_ID = earlier_id_for("spc-frozen-training-overlay")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encode(document, newline="\n", indent=CONFIG.INDENT):
    """A document laid out the way the earlier tools wrote it."""
    return (json.dumps(document, indent=indent) + "\n").replace("\n", newline).encode("utf-8")


def earlier_document(earlier_id, **fields):
    """A valid document of the given earlier id; each negative case changes one thing."""
    return {"schema": earlier_id, **CONFIG.PLAIN_FIELDS, **fields}


def holder_of(digest, **fields):
    """A document of no migrating kind that binds a file by its digest."""
    return {"schema": "unrelated-record", "bound": {"sha256": digest}, "note": "kept as written", **fields}


def canonical_sha256(document):
    """Digest of the canonical JSON of a document, written down from the convention."""
    return sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def build_chain(space, length=CONFIG.BINDER_CHAIN_LENGTH):
    """A review and ``length`` documents after it, each holding the digest of the file before it."""
    review = space.put("review.json", encode(earlier_document(REVIEW_EARLIER_ID)))
    files, previous = [review], review
    for index in range(length):
        previous = space.put(f"binder-{index}.json", encode(holder_of(sha256(previous.read_bytes()))))
        files.append(previous)
    return files


class Workspace:
    """A temporary tree: ``data`` is searched and migrated, ``outside`` receives backups, manifests and reports."""

    def __init__(self, test):
        self.directory = tempfile.TemporaryDirectory()
        test.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.data = self.root / "data"
        self.outside = self.root / "outside"
        self.backups = self.outside / "backups"
        self.manifest = self.outside / "manifest.json"
        for directory in (self.data, self.backups):
            directory.mkdir(parents=True)

    def put(self, name, data, directory=None):
        path = (directory or self.data) / name
        with open(fs_path(path), "wb") as stream:
            stream.write(data)
        return path

    def snapshot(self):
        """Every file under the workspace by relative path, with its bytes."""
        return {str(path.relative_to(self.root)): path.read_bytes()
                for path in sorted(self.root.rglob("*")) if path.is_file()}

    def plan(self, **options):
        return migration.build_plan([self.data], **options)

    def apply(self, plan, **options):
        return migration.apply_plan(plan, self.backups, self.manifest, **options)

    def run(self, *arguments):
        """The command line; returns exit code, standard output and standard error."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = migration.main(["--document", str(self.data), *arguments])
        return code, out.getvalue(), err.getvalue()
