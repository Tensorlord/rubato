"""Re-binding: a rewritten document changes its digest, so every file that holds it follows, transitively."""

import json
import os
from pathlib import Path
import shutil
import unittest
from unittest import mock

from .. import document_rebinding
from .. import document_schema_migration as migration
from . import document_schema_test_config as CONFIG
from .document_migration_builders import (
    LOCK_EARLIER_ID, REVIEW_EARLIER_ID, Workspace, build_chain, canonical_sha256, earlier_document, encode, holder_of,
    sha256)


def new_digest_of(document_bytes):
    """Digest of a document after its kind moved: the earlier id replaced by kind and version, nothing else."""
    return sha256(migration.rewrite_bytes(document_bytes, kinds=True, digests={}).data)


class ChainTest(unittest.TestCase):
    """A document, then documents that bind it, then documents that bind those."""

    def setUp(self):
        self.space = Workspace(self)

    def test_binder_is_rebound_to_the_migrated_digest_and_nothing_else_changes(self):
        document, binder = build_chain(self.space, 1)
        old_digest, binder_before = sha256(document.read_bytes()), binder.read_bytes()
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.space.apply(plan)
        new_digest = sha256(document.read_bytes())
        self.assertNotEqual(old_digest, new_digest)
        self.assertEqual(binder_before.replace(old_digest.encode(), new_digest.encode()), binder.read_bytes())

    def test_every_binder_in_the_chain_holds_the_current_digest_of_the_one_before(self):
        files = build_chain(self.space, )
        before = [path.read_bytes() for path in files]
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertEqual(len(files), len(plan.rewrites))
        self.space.apply(plan)
        for index in range(1, len(files)):
            expected = before[index].replace(sha256(before[index - 1]).encode(),
                                             sha256(files[index - 1].read_bytes()).encode())
            self.assertEqual(expected, files[index].read_bytes(), f"link {index}")

    def test_the_plan_orders_what_a_file_binds_before_the_file(self):
        files = build_chain(self.space, )
        order = [Path(node.path) for node in self.space.plan().rewrites]
        self.assertEqual(files, order)

    def test_a_rewrite_is_recorded_per_file_with_its_rebinds(self):
        document, binder = build_chain(self.space, 1)
        report = migration.report(self.space.plan())
        by_name = {Path(row["path"]).name: row for row in report["rewrites"]}
        self.assertEqual(sha256(binder.read_bytes()), by_name["binder-0.json"]["old_sha256"])
        rebind, = by_name["binder-0.json"]["rebinds"]
        self.assertEqual((str(document), sha256(document.read_bytes()), "file"),
                         (rebind["target"], rebind["old"], rebind["digest_kind"]))
        self.assertEqual(new_digest_of(document.read_bytes()), rebind["new"])
        self.assertEqual([str(binder)], by_name["review.json"]["bound_by"])

    def test_a_binder_of_several_changed_files_follows_each_of_them(self):
        documents = [self.space.put(f"lock-{index}.json", encode(earlier_document(LOCK_EARLIER_ID, index=index)))
                     for index in range(CONFIG.IDENTICAL_COPIES + 1)]
        binder = self.space.put("binder.json", encode(
            holder_of(sha256(documents[0].read_bytes()),
                      others=[sha256(path.read_bytes()) for path in documents[1:]])))
        before = binder.read_bytes()
        olds = [sha256(path.read_bytes()) for path in documents]
        self.space.apply(self.space.plan())
        expected = before
        for old, path in zip(olds, documents):
            expected = expected.replace(old.encode(), sha256(path.read_bytes()).encode())
        self.assertEqual(expected, binder.read_bytes())

    def test_a_document_that_binds_another_document_gets_both_rewrites_once(self):
        inner = self.space.put("inner.json", encode(earlier_document(LOCK_EARLIER_ID)))
        outer_before = encode(earlier_document(REVIEW_EARLIER_ID, bound=sha256(inner.read_bytes())))
        outer = self.space.put("outer.json", outer_before)
        self.space.apply(self.space.plan())
        migrated = json.loads(outer.read_bytes())
        self.assertEqual(("spc-reviewed-phrases", 1), (migrated["schema"], migrated["version"]))
        self.assertEqual(sha256(inner.read_bytes()), migrated["bound"])

    def test_identical_copies_move_together_and_a_binder_follows_their_one_new_digest(self):
        data = encode(earlier_document(LOCK_EARLIER_ID))
        copies = [self.space.put(f"copy-{index}.json", data) for index in range(CONFIG.IDENTICAL_COPIES)]
        binder = self.space.put("binder.json", encode(holder_of(sha256(data))))
        self.space.apply(self.space.plan())
        new_digests = {sha256(path.read_bytes()) for path in copies}
        self.assertEqual(1, len(new_digests))
        self.assertEqual(new_digests, {json.loads(binder.read_bytes())["bound"]["sha256"]})

    def test_a_binder_in_a_directory_beyond_the_classic_path_limit_is_found(self):
        document = self.space.put("review.json", encode(earlier_document(REVIEW_EARLIER_ID)))
        directory = self.space.data
        while len(str(directory)) < CONFIG.LONG_PATH_CHARACTERS:
            directory = directory / ("d" * 40)
        os.makedirs(document_rebinding.fs_path(directory))
        self.addCleanup(shutil.rmtree, document_rebinding.fs_path(self.space.data / ("d" * 40)), True)
        binder = self.space.put("binder.json", encode(holder_of(sha256(document.read_bytes()))), directory)
        plan = self.space.plan()
        self.assertTrue(plan.clean)
        self.assertIn(str(binder), [node.path for node in plan.rewrites])

    def test_searching_with_several_processes_gives_the_same_plan(self):
        files = build_chain(self.space)
        sequential = migration.report(self.space.plan())
        parallel = migration.report(self.space.plan(workers=CONFIG.SEARCH_WORKERS))
        self.assertEqual(len(files), len(parallel["rewrites"]))
        self.assertEqual(sequential["rewrites"], parallel["rewrites"])

    def test_a_file_that_holds_a_digest_of_nothing_that_changes_is_left_alone(self):
        self.space.put("review.json", encode(earlier_document(REVIEW_EARLIER_ID)))
        stranger = self.space.put("stranger.json", encode(holder_of(CONFIG.DIGEST_A)))
        plan = self.space.plan()
        self.assertEqual(["review.json"], [Path(node.path).name for node in plan.rewrites])
        self.assertTrue(plan.clean)
        self.assertEqual(encode(holder_of(CONFIG.DIGEST_A)), stranger.read_bytes())

    def test_a_line_file_is_rebound_line_by_line(self):
        document = self.space.put("review.json", encode(earlier_document(REVIEW_EARLIER_ID)))
        digest = sha256(document.read_bytes())
        lines = [json.dumps({"n": 0}), json.dumps(holder_of(digest)), "", json.dumps({"n": 1, "ref": digest})]
        ledger = self.space.put("ledger.jsonl", ("\r\n".join(lines) + "\r\n").encode())
        before = ledger.read_bytes()
        self.space.apply(self.space.plan())
        self.assertEqual(before.replace(digest.encode(), sha256(document.read_bytes()).encode()), ledger.read_bytes())

    def test_a_binder_by_canonical_digest_follows_the_canonical_digest_of_the_new_document(self):
        document = self.space.put("review.json", encode(earlier_document(REVIEW_EARLIER_ID)))
        binder = self.space.put("binder.json", encode(holder_of(canonical_sha256(json.loads(document.read_bytes())))))
        self.space.apply(self.space.plan())
        self.assertEqual(canonical_sha256(json.loads(document.read_bytes())),
                         json.loads(binder.read_bytes())["bound"]["sha256"])


class BlockedTest(unittest.TestCase):
    """What the tool cannot rewrite exactly blocks the files that depend on it, and nothing is written."""

    BINDERS = {
        "text file": ("notes.md", lambda digest: f"checked {digest}\n".encode()),
        "unparseable json": ("binder.json", lambda digest: f'{{"bound": "{digest}"'.encode()),
        "digest as object key": ("binder.json", lambda digest: encode({digest: 1})),
        "digest inside a longer string": ("binder.json", lambda digest: encode({"bound": f"sha256:{digest}"})),
        "digest in capital letters": ("binder.json", lambda digest: encode({"bound": digest.upper()})),
        "digest held once whole and once inside a path": (
            "binder.json", lambda digest: encode({"bound": digest, "path": f"files/{digest}.json"})),
        "digest held by a record of a run": (
            "binder.json", lambda digest: encode({"schema": CONFIG.RECORD_OF_A_RUN_KIND, "bound": digest})),
    }

    def setUp(self):
        self.space = Workspace(self)
        self.document = self.space.put("review.json", encode(earlier_document(REVIEW_EARLIER_ID)))

    def assertNothingWritten(self, before, plan):
        self.assertFalse(plan.clean)
        with self.assertRaises(migration.MigrationError):
            self.space.apply(plan)
        self.assertEqual(before, self.space.snapshot())

    def test_each_binding_the_tool_cannot_rewrite_blocks_the_document(self):
        digest = sha256(self.document.read_bytes())
        for name, (filename, build) in self.BINDERS.items():
            with self.subTest(name):
                binder = self.space.put(filename, build(digest))
                before = self.space.snapshot()
                plan = self.space.plan()
                self.assertNothingWritten(before, plan)
                blocked = {Path(entry["path"]).name for entry in migration.report(plan)["blocked"]}
                self.assertIn("review.json", blocked)
                binder.unlink()

    def test_the_report_names_the_holder_and_the_reason(self):
        digest = sha256(self.document.read_bytes())
        self.space.put("notes.md", f"checked {digest}\n".encode())
        blocked = {Path(entry["path"]).name: entry for entry in migration.report(self.space.plan())["blocked"]}
        self.assertEqual({"review.json", "notes.md"}, set(blocked))
        self.assertEqual("not_json", blocked["notes.md"]["reasons"][0]["code"])
        self.assertEqual("bound_by_blocked", blocked["review.json"]["reasons"][0]["code"])
        self.assertEqual([str(self.space.data / "notes.md")], blocked["review.json"]["bound_by"])

    def test_a_record_of_a_run_is_rebound_only_when_asked(self):
        digest = sha256(self.document.read_bytes())
        record = self.space.put("record.json", encode({"schema": CONFIG.RECORD_OF_A_RUN_KIND, "bound": digest}))
        self.assertFalse(self.space.plan().clean)
        plan = self.space.plan(rewrite_records=True)
        self.assertTrue(plan.clean)
        self.space.apply(plan)
        self.assertEqual(sha256(self.document.read_bytes()), json.loads(record.read_bytes())["bound"])

    def test_a_blocked_binder_far_up_the_chain_blocks_every_file_below_it(self):
        files = build_chain(self.space)
        self.space.put("notes.md", f"{sha256(files[-1].read_bytes())}\n".encode())
        unrelated = self.space.put("other.json", encode(earlier_document(LOCK_EARLIER_ID)))
        before = self.space.snapshot()
        plan = self.space.plan()
        blocked = {Path(entry["path"]).name for entry in migration.report(plan)["blocked"]}
        self.assertEqual({path.name for path in files} | {"notes.md"}, blocked)
        self.assertEqual([unrelated], [Path(node.path) for node in plan.rewrites])
        self.assertNothingWritten(before, plan)

    def test_skipping_blocked_files_migrates_the_rest_and_leaves_the_blocked_chain_untouched(self):
        digest = sha256(self.document.read_bytes())
        self.space.put("notes.md", f"{digest}\n".encode())
        unrelated = self.space.put("other.json", encode(earlier_document(LOCK_EARLIER_ID)))
        before = self.space.snapshot()
        plan = self.space.plan()
        self.space.apply(plan, skip_blocked=True)
        after = self.space.snapshot()
        changed = {name for name in after if name.startswith("data") and after[name] != before[name]}
        self.assertEqual({str(unrelated.relative_to(self.space.root))}, changed)

    def test_a_cycle_of_bindings_blocks_every_file_on_it(self):
        other = self.space.put("lock.json", encode(earlier_document(LOCK_EARLIER_ID)))
        key_document, key_other = (document_rebinding.path_key(path) for path in (self.document, other))
        digests = {key_document: sha256(self.document.read_bytes()), key_other: sha256(other.read_bytes())}
        pretend = {digests[key_document]: {str(other)}, digests[key_other]: {str(self.document)}}
        with mock.patch.object(migration, "find_holders", return_value=(pretend, [])):
            plan = self.space.plan()
        self.assertFalse(plan.clean)
        self.assertEqual({"cycle"}, {reason[0] for reasons in plan.blocked.values() for reason in reasons})
        self.assertEqual({key_document, key_other}, set(plan.blocked))

    def test_a_file_that_holds_its_own_digest_is_a_cycle(self):
        pretend = {sha256(self.document.read_bytes()): {str(self.document)}}
        with mock.patch.object(migration, "find_holders", return_value=(pretend, [])):
            plan = self.space.plan()
        self.assertEqual("cycle", next(iter(plan.blocked.values()))[0][0])

    def test_a_file_that_could_not_be_searched_stops_the_apply(self):
        self.space.put("other.json", encode(holder_of(CONFIG.DIGEST_A)))
        before = self.space.snapshot()
        with mock.patch.object(document_rebinding, "digest_tokens", side_effect=PermissionError("denied")):
            plan = self.space.plan()
        self.assertTrue(plan.unchecked)
        self.assertNothingWritten(before, plan)

    def test_cycle_detection_finds_cycles_and_self_loops_and_ignores_chains(self):
        chain = {"a": {"b"}, "b": {"c"}, "c": set()}
        self.assertEqual(set(), document_rebinding.cyclic_nodes(chain))
        self.assertEqual({"b", "c"}, document_rebinding.cyclic_nodes({**chain, "c": {"b"}}))
        self.assertEqual({"a"}, document_rebinding.cyclic_nodes({"a": {"a"}}))


class DigestSearchTest(unittest.TestCase):
    def setUp(self):
        self.space = Workspace(self)
        self.digest = CONFIG.DIGEST_A

    def tokens(self, content, chunk=CONFIG.SMALL_READ_CHUNK):
        path = self.space.put("binder.txt", content)
        with mock.patch.object(document_rebinding, "CHUNK_BYTES", chunk):
            return document_rebinding.digest_tokens(path)

    def test_a_digest_is_found_wherever_it_falls_relative_to_the_reads(self):
        for position in range(2 * CONFIG.SMALL_READ_CHUNK + 1):
            with self.subTest(position=position):
                found = self.tokens(b"x" * position + self.digest.upper().encode() + b" tail")
                self.assertEqual({self.digest}, found)

    def test_a_longer_hex_run_is_not_a_digest(self):
        whole_file = document_rebinding.CHUNK_BYTES
        self.assertEqual(set(), self.tokens(b"0" + self.digest.encode(), whole_file))
        self.assertEqual(set(), self.tokens(self.digest.encode() + b"f", whole_file))

    def test_only_wanted_digests_are_returned(self):
        path = self.space.put("binder.txt", f"{self.digest} {'b' * 64}".encode())
        self.assertEqual({self.digest}, document_rebinding.digest_tokens(path, {self.digest}))


class ApplyTest(unittest.TestCase):
    def setUp(self):
        self.space = Workspace(self)
        self.document = self.space.put("review.json", encode(earlier_document(REVIEW_EARLIER_ID), "\r\n"))
        self.binder = self.space.put("binder.json", encode(holder_of(sha256(self.document.read_bytes()))))
        self.before = self.space.snapshot()

    def relative(self, path):
        return str(path.relative_to(self.space.root))

    def test_dry_run_is_the_default_and_writes_nothing(self):
        code, out, _ = self.space.run()
        self.assertEqual(0, code)
        report = json.loads(out)
        self.assertEqual("dry_run", report["mode"])
        self.assertEqual(len(self.before), len(report["rewrites"]))
        self.assertEqual(self.before, self.space.snapshot())

    def test_every_replaced_file_is_kept_under_its_old_digest_and_listed_in_the_manifest(self):
        plan = self.space.plan()
        self.space.apply(plan)
        manifest = json.loads(self.space.manifest.read_text(encoding="utf-8"))
        self.assertEqual(len(self.before), len(manifest["files"]))
        for entry in manifest["files"]:
            original = (self.space.backups / entry["backup"]).read_bytes()
            self.assertEqual(entry["old_sha256"], sha256(original))
            self.assertEqual(original, self.before[str(Path(entry["path"]).relative_to(self.space.root))])
            self.assertEqual(entry["new_sha256"], sha256(Path(entry["path"]).read_bytes()))
        self.assertFalse([name for name in os.listdir(self.space.data) if migration.TEMPORARY_MARKER in name])

    def test_a_failed_replacement_puts_back_the_files_already_replaced(self):
        calls = []
        real = os.replace

        def failing_second(source, destination):
            calls.append(destination)
            if len(calls) == 2:
                raise OSError("disk full")
            return real(source, destination)

        with mock.patch.object(migration.os, "replace", side_effect=failing_second), self.assertRaises(OSError):
            self.space.apply(self.space.plan())
        data = {name: content for name, content in self.space.snapshot().items() if name.startswith("data")}
        self.assertEqual({name: content for name, content in self.before.items() if name.startswith("data")}, data)

    def test_a_file_changed_after_planning_is_never_replaced_and_no_manifest_is_written(self):
        plan = self.space.plan()
        self.binder.write_bytes(self.binder.read_bytes() + b"\n")
        with self.assertRaisesRegex(migration.MigrationError, "changed after the plan"):
            self.space.apply(plan)
        self.assertFalse(self.space.manifest.exists())
        self.assertEqual(self.before[self.relative(self.document)], self.document.read_bytes())

    def test_an_existing_manifest_is_never_overwritten(self):
        self.space.manifest.write_text("{}")
        before = self.space.snapshot()
        with self.assertRaises(FileExistsError):
            self.space.apply(self.space.plan())
        self.assertEqual(before, self.space.snapshot())

    def test_a_backup_that_holds_other_bytes_stops_the_apply(self):
        (self.space.backups / (sha256(self.document.read_bytes()) + ".json")).write_bytes(b"earlier")
        before = self.space.snapshot()
        with self.assertRaises(migration.MigrationError):
            self.space.apply(self.space.plan())
        self.assertEqual(before, self.space.snapshot())

    def test_second_run_finds_nothing_left_to_do(self):
        self.space.apply(self.space.plan())
        again = self.space.plan()
        self.assertTrue(again.clean)
        self.assertEqual([], again.rewrites)

    def test_restore_puts_every_file_back(self):
        self.space.apply(self.space.plan())
        restored = migration.restore_manifest(self.space.manifest, self.space.backups)
        self.assertEqual(len(self.before), len(restored))
        data = {name: content for name, content in self.space.snapshot().items() if name.startswith("data")}
        self.assertEqual({name: content for name, content in self.before.items() if name.startswith("data")}, data)
        self.assertEqual([], migration.restore_manifest(self.space.manifest, self.space.backups))

    def test_restore_refuses_a_file_that_changed_since_the_migration(self):
        self.space.apply(self.space.plan())
        self.binder.write_bytes(b"edited later")
        migrated = self.document.read_bytes()
        with self.assertRaises(migration.MigrationError):
            migration.restore_manifest(self.space.manifest, self.space.backups)
        self.assertEqual(migrated, self.document.read_bytes())

    def test_command_line_apply_and_restore(self):
        code, _, _ = self.space.run("--apply", "--backup-dir", str(self.space.backups),
                                    "--manifest", str(self.space.manifest))
        self.assertEqual(0, code)
        self.assertNotEqual(self.before, self.space.snapshot())
        out, err = self.space.run("--restore", str(self.space.manifest), "--backup-dir", str(self.space.backups))[1:]
        self.assertEqual(len(self.before), len(json.loads(out)["restored"]))

    def test_command_line_refuses_backups_inside_the_searched_directory(self):
        inside = self.space.data / "backups"
        inside.mkdir()
        code, _, err = self.space.run("--apply", "--backup-dir", str(inside), "--manifest", str(self.space.manifest))
        self.assertEqual(2, code)
        self.assertIn("outside the searched", err)
        self.assertEqual(self.before, {name: content for name, content in self.space.snapshot().items()})

    def test_command_line_apply_needs_a_backup_directory_and_a_manifest(self):
        with self.assertRaises(SystemExit):
            self.space.run("--apply")

    def test_command_line_report_is_created_exclusively(self):
        report = self.space.outside / "report.json"
        self.assertEqual(0, self.space.run("--report", str(report))[0])
        self.assertEqual(len(self.before), len(json.loads(report.read_text(encoding="utf-8"))["rewrites"]))
        written = report.read_bytes()
        code, _, err = self.space.run("--report", str(report))
        self.assertEqual(2, code)
        self.assertIn("already exists", err)
        self.assertEqual(written, report.read_bytes())


if __name__ == "__main__":
    unittest.main()
