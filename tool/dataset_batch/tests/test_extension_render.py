"""Rendering and verifying an extension: the rows it adds are the rows a full build gives, and the base is not touched.

Expected behaviour: a part holds only the delta, its rows are
those of the full build of the same configuration over the same catalog, the base's root is read and never written, the
set-wide checks run over the ledger of the base and the delta together, a part is verified by re-render and its base by the
digests it recorded, and a part can be extended in turn.
"""
from collections import Counter
from copy import deepcopy
import json
import re
from pathlib import Path
import shutil
import unittest

from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.custody import canonical, digest
from tool.dataset_batch.extension import Extension
from tool.dataset_batch.extension_base import derive_ledger, load_base
from tool.dataset_batch.row_ledger import LEDGER_FILE, ledger_bytes, parse_ledger
from tool.dataset_batch.tests.extension_support import (BASE_ROWS, DELTA_ROWS, FULL_ROWS, NEW_NEGATIVES, ExtensionCase,
                                                        NEW_POSITIVES, negative_clip)
from tool.dataset_batch.tests.support import catalog_negative


class RenderedExtensionCase(ExtensionCase):
    """The class renders the full set once, and the extension of the base once; tests read both."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        full_path, _, cls.full_root = cls.render_set("full", cls.full_catalog)
        cls.full_ledger = cls.directory / "full-ledger.jsonl"
        derive_ledger(load_runtime(full_path), cls.full_ledger)
        cls.before = cls.tree_digest(cls.base_root)
        cls.part_path, cls.part_config, cls.part_root = cls.write_extension("part")
        cls.report = cls.run_with(cls.full_catalog, cls.part_path, "render")

    @classmethod
    def write_extension(cls, name, **changes):
        extends = {"base_root": str(cls.base_root), "base_ledger": str(cls.base_ledger), "canary": {"seed": 1, "clips": 3, "segments": 2}}
        return cls.write_config(name, **{"extends": extends, **changes})


class RenderTests(RenderedExtensionCase):
    def test_extension_leaves_base_rows_unchanged(self):
        self.assertEqual(self.tree_digest(self.base_root), self.before)
        self.assertEqual(self.report["rendered"], DELTA_ROWS)

    def test_extension_row_equals_full_build_row(self):
        part = {row["id"]: row for row in self.items_of(self.part_root)}
        full = {row["id"]: row for row in self.items_of(self.full_root)}
        base = {row["id"]: row for row in self.items_of(self.base_root)}
        self.assertEqual((len(part), len(base), len(full)), (DELTA_ROWS, BASE_ROWS, FULL_ROWS))
        self.assertEqual(set(part) | set(base), set(full))
        self.assertFalse(set(part) & set(base))
        directory = self.directory
        for identifier, row in {**base, **part}.items():
            # A row names the files it was rendered into; the rest of it, and the bytes of its audio, are the full build's.
            self.assertEqual(digest(self.without_roots(row)), digest(self.without_roots(full[identifier])), identifier)
            root = self.part_root if identifier in part else self.base_root
            self.assertEqual((root / row["prepared_object"]["path"]).read_bytes(),
                             (self.full_root / full[identifier]["prepared_object"]["path"]).read_bytes(), identifier)

    def without_roots(self, row):
        """The row with the output root cut off its paths, so rows of two roots compare."""
        text = json.dumps(row)
        for root in (self.part_root, self.base_root, self.full_root):
            text = text.replace(json.dumps(str(root))[1:-1], "")
        return json.loads(text)

    def test_the_ledger_of_a_part_is_the_ledger_a_full_build_gives_for_its_rows(self):
        header, lines = parse_ledger((self.part_root / LEDGER_FILE).read_bytes())
        _, full_lines = parse_ledger(self.full_ledger.read_bytes())
        by_id = {line["id"]: line for line in full_lines}
        self.assertEqual(len(lines), DELTA_ROWS)
        self.assertEqual(lines, [by_id[line["id"]] for line in lines])
        base_header, _ = parse_ledger(self.base_ledger.read_bytes())
        self.assertEqual(header["rules"], base_header["rules"])
        self.assertEqual(header["rules_sha256"], base_header["rules_sha256"])
        self.assertEqual(header["extends"]["identity"], load_base({"base_root": str(self.base_root),
                         "base_ledger": str(self.base_ledger)}, self.config["limits"]).identity)
        self.assertTrue(header["pool_complete"])

    def test_the_completion_record_binds_the_ledger_and_the_manifest_names_its_base(self):
        completion = json.loads((self.part_root / "completion.json").read_text())
        self.assertEqual(completion["ledger"]["sha256"], digest_of_file(self.part_root / LEDGER_FILE))
        extension = json.loads((self.part_root / "manifest.json").read_text())["extension"]
        self.assertEqual(extension["delta"], {"clips": 5, "rows": DELTA_ROWS})
        self.assertEqual(extension["base"]["rows"], BASE_ROWS)

    def test_the_manifest_names_its_base_by_identity_and_digests_and_by_no_location(self):
        base = json.loads((self.part_root / "manifest.json").read_text())["extension"]["base"]
        loaded = load_base({"base_root": str(self.base_root), "base_ledger": str(self.base_ledger)}, self.config["limits"])
        self.assertEqual(set(base), {"identity", "rows", "completion", "manifest", "ledger"})
        self.assertEqual(base["identity"], loaded.identity)
        self.assertEqual(base["manifest"]["sha256"], digest_of_file(self.base_root / "manifest.json"))
        self.assertEqual(base["ledger"]["sha256"], digest_of_file(self.base_ledger))
        self.assertNotIn("path", base["ledger"])
        # Nor does the recipe of the part's rows hold where the base was, or how its canary was tuned.
        recipe = json.loads((self.part_root / "manifest.json").read_text())["selection"]["recipe"]
        self.assertNotIn("extends", recipe["config"])

    def test_a_part_has_the_delta_only_in_its_manifest_and_audio(self):
        audio = [path for path in (self.part_root / "audio").rglob("*") if path.is_file()]
        self.assertEqual(len(audio), DELTA_ROWS)
        self.assertEqual(self.report["counts"]["total"], DELTA_ROWS)

    def test_the_part_identity_follows_the_base_and_the_rules_not_the_rows_alone(self):
        base = load_base({"base_root": str(self.base_root), "base_ledger": str(self.base_ledger)}, self.config["limits"])
        completion = json.loads((self.part_root / "completion.json").read_text())
        self.assertNotEqual(completion["identity"], base.identity)
        again = self.run_with(self.full_catalog, self.part_path, "plan")
        self.assertEqual(again["identity"], completion["identity"])
        # The same delta over a base of another identity is another part.
        other_path, _, _ = self.extension_config(self.own("-other"), clips=2)
        self.assertEqual(self.run_with(self.full_catalog, other_path, "plan")["identity"], completion["identity"],
                         "the canary decides no row, so it is not part of the identity")


def digest_of_file(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class UnionTests(RenderedExtensionCase):
    def test_extension_negatives_only_delta_passes_union_checks(self):
        catalog = self.catalog_of(("redmi-0", "tts-0", "tts-1"), (("speech", 0), ("speech", 1), ("near_miss", 0),
                                                                    ("near_miss", 1)) + NEW_NEGATIVES)
        path, _, root = self.extension_config(self.own())
        report = self.run_with(catalog, path, "render")
        self.assertEqual(report["status"], "rendered")
        self.assertEqual({row["role"] for row in self.items_of(root)}, {"negative"})
        # The same catalog as a set of its own has no positive: the whole-set check says so, the union does not.
        alone, _, alone_root = self.write_config(self.own("-alone"))
        with self.assertRaisesRegex(ValueError, "class"):
            self.run_with(self.catalog_of((), NEW_NEGATIVES), alone, "plan")
        self.assertFalse(alone_root.exists())

    def test_a_delta_without_clips_is_a_plan_of_no_rows(self):
        path, _, _ = self.extension_config(self.own())
        with self.assertRaisesRegex(ValueError, "extension_delta_empty"):
            self.run_with(self.base_catalog, path, "plan")


class VerifyTests(RenderedExtensionCase):
    def test_a_part_is_verified_by_re_render_and_its_base_by_recorded_digests(self):
        report = self.run_with(self.full_catalog, self.part_path, "verify")
        self.assertEqual(report["status"], "verified_resume")
        self.assertEqual(report["extension"]["base_verified"]["parts"], 1)
        self.assertEqual(self.tree_digest(self.base_root), self.before)

    def test_a_changed_audio_file_of_the_part_is_found(self):
        root = self.directory / (self.own() + "-output")
        path, config, _ = self.write_extension(self.own())
        self.run_with(self.full_catalog, path, "render")
        victim = next(path for path in (root / "audio").rglob("*") if path.is_file())
        victim.write_bytes(victim.read_bytes() + b"\0")
        with self.assertRaises(ValueError):
            self.run_with(self.full_catalog, path, "verify")

    def test_a_ledger_that_is_not_the_one_the_rows_give_is_found(self):
        path, _, root = self.write_extension(self.own())
        self.run_with(self.full_catalog, path, "render")
        header, lines = parse_ledger((root / LEDGER_FILE).read_bytes())
        lines[0] = {**lines[0], "row_sha256": "0" * 64}
        (root / LEDGER_FILE).write_bytes(b"".join(canonical(entry) + b"\n" for entry in (header, *lines)))
        with self.assertRaisesRegex(ValueError, "^resume_ledger_changed$"):
            self.run_with(self.full_catalog, path, "verify")

    def test_the_base_is_checked_by_digests_and_its_audio_on_request(self):
        base_root, ledger = self.copy_of_base(self.own())
        extends = {"base_root": str(base_root), "base_ledger": str(ledger), "canary": {"seed": 1, "clips": 3, "segments": 2}}
        path, _, _ = self.write_config(self.own(), extends=extends)
        self.run_with(self.full_catalog, path, "render")
        self.assertEqual(self.run_with(self.full_catalog, path, "verify", recheck_base_files=True)["status"], "verified_resume")
        victim = next(path for path in (base_root / "audio").rglob("*") if path.is_file())
        victim.write_bytes(victim.read_bytes() + b"\0")
        # The digests of the documents are as recorded; only the recheck reads the audio.
        self.assertEqual(self.run_with(self.full_catalog, path, "verify")["status"], "verified_resume")
        with self.assertRaisesRegex(ValueError, "^extension_base_changed: "):
            self.run_with(self.full_catalog, path, "verify", recheck_base_files=True)

    def test_a_base_that_moved_is_the_same_base_and_a_tuned_canary_changes_nothing(self):
        base_root, ledger = self.copy_of_base(self.own())
        extends = {"base_root": str(base_root), "base_ledger": str(ledger), "canary": {"seed": 1, "clips": 3, "segments": 2}}
        path, config, _ = self.write_config(self.own(), extends=extends)
        self.run_with(self.full_catalog, path, "render")
        moved = self.directory / (self.own() + "-moved")
        moved.mkdir()
        shutil.move(str(base_root), str(moved / "base"))
        shutil.move(str(ledger), str(moved / "ledger.jsonl"))
        config["extends"] = {"base_root": str(moved / "base"), "base_ledger": str(moved / "ledger.jsonl"),
                             "canary": {"seed": 7, "clips": 2, "segments": 1}}
        path.write_text(json.dumps(config))
        self.assertEqual(self.run_with(self.full_catalog, path, "verify", recheck_base_files=True)["status"], "verified_resume")

    def test_a_derived_ledger_is_verified_against_the_lines_its_manifest_gives(self):
        # The plan trusts a derived ledger's lines: one row moved to another clip of the base, with that clip's source and
        # clip digests, is planned and rendered over. Verify derives the lines again and finds it.
        base_root, ledger = self.copy_of_base(self.own())

        def sample(base_ledger, seed):
            base = load_base({"base_root": str(base_root), "base_ledger": str(base_ledger)}, self.config["limits"])
            canary = {"seed": seed, "clips": 1, "segments": 1}
            return set(Extension(self.config | {"extends": {"canary": canary}}, base, {}).canary_clips())

        # The canary would see the row under another clip: both clips are ones no seed samples.
        seeds = range(1, 20)
        sampled = set().union(*(sample(ledger, seed) for seed in seeds))
        header, lines = parse_ledger(ledger.read_bytes())
        rows_of = Counter(line["clip"] for line in lines if line["clip"] is not None)
        unsampled = [line for line in lines if line["clip"] is not None and line["clip"] not in sampled]
        victim = next(lines.index(line) for line in unsampled if rows_of[line["clip"]] > 1)
        donor = next(line for line in unsampled if line["clip"] != lines[victim]["clip"])
        edited_line = {**lines[victim], **{key: donor[key] for key in ("clip", "source_sha256", "clip_sha256")}}
        edited = self.directory / (self.own() + "-edited-ledger.jsonl")
        edited.write_bytes(ledger_bytes(header, [*lines[:victim], edited_line, *lines[victim + 1:]]))
        for name, base_ledger in (("unedited", ledger), ("edited", edited)):
            with self.subTest(name):
                seed = next(seed for seed in seeds if not {lines[victim]["clip"], donor["clip"]} & sample(base_ledger, seed))
                extends = {"base_root": str(base_root), "base_ledger": str(base_ledger),
                           "canary": {"seed": seed, "clips": 1, "segments": 1}}
                path, _, _ = self.write_config(self.own("-" + name), extends=extends)
                self.assertEqual(self.run_with(self.full_catalog, path, "render")["status"], "rendered")
                if name == "unedited":
                    report = self.run_with(self.full_catalog, path, "verify")
                    self.assertEqual(report["status"], "verified_resume")
                    self.assertEqual(report["extension"]["base_verified"]["derived_ledgers"], 1)
                else:
                    with self.assertRaisesRegex(ValueError, "^extension_base_ledger_invalid: lines: %s \\(1 of %d " % (
                            re.escape(lines[victim]["id"]), len(lines))):
                        self.run_with(self.full_catalog, path, "verify")

    def test_a_changed_manifest_of_the_base_is_found_by_the_digests_alone(self):
        base_root, ledger = self.copy_of_base(self.own())
        extends = {"base_root": str(base_root), "base_ledger": str(ledger), "canary": {"seed": 1, "clips": 3, "segments": 2}}
        path, _, _ = self.write_config(self.own(), extends=extends)
        self.run_with(self.full_catalog, path, "render")
        with (base_root / "manifest.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "^extension_base_changed: manifest.json"):
            self.run_with(self.full_catalog, path, "verify")


class ChainTests(RenderedExtensionCase):
    def family(self, name):
        """A base, its ledger and a part over them, side by side in one directory; returns the directory and the part's root."""
        family = self.directory / name
        family.mkdir()
        shutil.copytree(self.base_root, family / "base")
        shutil.copyfile(self.base_ledger, family / "ledger.jsonl")
        extends = {"base_root": str(family / "base"), "base_ledger": str(family / "ledger.jsonl"),
                   "canary": {"seed": 1, "clips": 3, "segments": 2}}
        path, _, root = self.write_config(name + "-config", extends=extends, output_root=str(family / "part"))
        self.run_with(self.full_catalog, path, "render")
        return family, family / "part"

    def test_a_family_of_parts_that_moved_together_is_found_again(self):
        family, part = self.family(self.own())
        moved = self.directory / (self.own() + "-moved")
        shutil.move(str(family), str(moved))
        base = load_base({"base_root": str(moved / "part")}, self.config["limits"])
        self.assertEqual([entry["root"] for entry in base.chain], [str(moved / "base"), str(moved / "part")])

    def test_a_part_whose_base_moved_apart_is_refused_by_name(self):
        family, part = self.family(self.own())
        shutil.move(str(family / "base"), str(self.directory / (self.own() + "-elsewhere")))
        with self.assertRaisesRegex(ValueError, "^extension_base_changed: the part [0-9a-f]+ below .+ is not at "):
            load_base({"base_root": str(part)}, self.config["limits"])

    def test_a_part_can_be_extended_in_turn_and_gives_the_rows_of_the_full_build(self):
        subdirectory = self.directory / "later"
        subdirectory.mkdir(exist_ok=True)
        occasion = self.full_catalog["negatives"][1]["occasion"]
        later = catalog_negative(subdirectory, "speech-9", "speech", negative_clip(9), occasion=occasion)
        later_catalog = deepcopy(self.full_catalog)
        later_catalog["negatives"].append(later)
        later_catalog["source_bindings"].append(later["source"])
        extends = {"base_root": str(self.part_root), "canary": {"seed": 2, "clips": 4, "segments": 2}}
        path, _, root = self.write_config(self.own(), extends=extends)
        report = self.run_with(later_catalog, path, "render")
        self.assertEqual(report["extension"]["reused"]["rows"], FULL_ROWS)
        self.assertEqual(self.run_with(later_catalog, path, "verify", recheck_base_files=True)["status"], "verified_resume")
        full_path, _, full_root = self.render_set(self.own("-full"), later_catalog)
        full = {row["id"]: row for row in self.items_of(full_root)}
        added = self.items_of(root)
        self.assertGreater(len(added), 0)
        for row in added:
            self.assertEqual((root / row["prepared_object"]["path"]).read_bytes(),
                             (full_root / full[row["id"]]["prepared_object"]["path"]).read_bytes(), row["id"])
        self.assertEqual(len(full), FULL_ROWS + len(added))


if __name__ == "__main__":
    unittest.main()
