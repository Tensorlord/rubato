"""Imported and generated negative sets, moved source files and the catalog sample.

Expected behaviour: public and synthetic negatives enter, test-split groups never do, and the records have the intake's
format for negatives. The
audio is seeded noise written to temporary WAV files; the sets are built here in both layouts.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tool.dataset_batch.catalog_sample import sample_catalog
from tool.dataset_batch.cohorts.negative_sets import additional_negatives
from tool.dataset_batch.cohorts.relocation import relocate, relocation_map
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.support import noise_pcm, write_wav

POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
SPLITS = ("train", "development", "final")
HELD_OUT = SPLITS[1:]


def negative_row(directory, name, split, kind="speech", seed=1):
    pcm = noise_pcm(16000, -30.0, seed)
    # Not a directory named like the split: a path part `final` is protected (`custody.safe_path`).
    path = Path(directory) / "audio" / ("clips-" + split) / (name + ".wav")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(path, pcm)
    return {"id": name, "base_id": name, "provider": "test-source", "voice": "voice-" + split,
            "role": "negative", "variant": "negative", "background": None, "split": split,
            "source": {"path": "audio/clips-%s/%s.wav" % (split, name),
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size},
            "canonical": {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "frames": len(pcm),
                          "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()},
            "target_interval": None,
            "occasion": {"id": "occasion-" + split, "authority": "test", "recording_date": None},
            "lineage": ["occasion-" + split], "aliases": [], "train_admitted": False,
            "status": "prepared_not_admitted", "negative_kind": kind,
            "license": {"id": "CC0-1.0", "attribution": "test"}, "split_group": "group-" + split}


def registry_entry(row):
    return {"identities": [row["id"]], "split": row["split"], "ancestors": [], "provider": row["provider"],
            "voice": row["voice"], "role": "negative", "occasions": [row["occasion"]],
            "split_group": row["split_group"]}


def public_set(directory):
    rows = {split: negative_row(directory, "clip-" + split, split, seed=index) for index, split in enumerate(SPLITS)}
    document = {"rows": [rows["train"]], "heldout_rows": [rows[split] for split in HELD_OUT],
                "registry_entries": [registry_entry(row) for row in rows.values()]}
    (Path(directory) / "records.json").write_text(json.dumps(document), encoding="utf-8")
    return rows


def generated_set(directory):
    rows = {split: negative_row(directory, "generated-" + split, split, kind="digital_silence", seed=5 + index)
            for index, split in enumerate(SPLITS)}
    (Path(directory) / "records.json").write_text(json.dumps({"records": [{"row": row} for row in rows.values()]}),
                                                  encoding="utf-8")
    (Path(directory) / "registry.json").write_text(
        json.dumps({"entries": [registry_entry(row) for row in rows.values()]}), encoding="utf-8")
    return rows


# The route of each set the tests build: a public importer's set and a generator's set.
ROUTES = {"public": "public_corpus", "generated": "synthetic", "texts": "synthetic"}

def text_generator(text_id, group):
    return {"text_id": text_id, "text_group": group, "text_split": "development" if group == "heldout" else None}


def text_set(directory, texts):
    """A generated set with a train clip and a development clip per `{name: (text id, group)}` of `texts`."""
    records, entries = [], []
    for index, (name, (text_id, group)) in enumerate(texts.items()):
        for split in ("train", "development"):
            if split == "train" and group == "heldout":
                continue
            row = negative_row(directory, "%s-%s" % (name, split), split, seed=40 + 2 * index + (split == "train"))
            row["voice"] += "-" + name  # one registry entry per text, as the generator writes one per voice
            records.append({"row": row, "generator": text_generator(text_id, group)})
            entries.append(registry_entry(row))
    if "heldout" in {group for _, group in texts.values()}:
        # A train clip of a held-out text, which generation refuses and the downstream checks must still refuse.
        text_id = next(text_id for text_id, group in texts.values() if group == "heldout")
        row = negative_row(directory, "planted-train", "train", seed=90)
        row["voice"] += "-planted"
        records.append({"row": row, "generator": text_generator(text_id, "heldout")})
    (Path(directory) / "records.json").write_text(json.dumps({"records": records}), encoding="utf-8")
    (Path(directory) / "registry.json").write_text(json.dumps({"entries": entries}), encoding="utf-8")


class NegativeSetTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def make(self, name, builder):
        (self.directory / name).mkdir()
        return builder(self.directory / name)

    def load(self, *names):
        sources, authorities = [], []
        config = {"additional_negatives": [{"directory": str(self.directory / name), "route": ROUTES[name]}
                                           for name in names]}
        rows, held_out = additional_negatives(config, sources, authorities, POLICY)
        return rows, held_out, sources, authorities

    def test_a_public_set_gives_its_train_rows_and_a_generated_set_the_rows_of_every_split(self):
        self.make("public", public_set)
        self.make("generated", generated_set)
        rows, held_out, sources, authorities = self.load("public", "generated")
        # A held-out clip of a generated set is named by its provider: the registry entries list the plain id.
        self.assertEqual({(row["id"], row["split"]) for row in rows},
                         {("clip-train", "train"), ("generated-train", "train"),
                          ("test-source-generated-development", "development"),
                          ("test-source-generated-final", "final")})
        # Every split's registry entries stay, whether or not their clips are rows.
        self.assertEqual(sorted((item["split"], item["voice"]) for item in held_out),
                         sorted((split, "voice-" + split) for split in HELD_OUT for _ in range(2)))
        self.assertEqual(len(sources), 4)
        self.assertEqual([Path(binding["path"]).name for binding in authorities], ["records.json", "records.json"])

    def test_a_row_is_preparable_as_canonical_audio_and_keeps_its_intake_members(self):
        original = self.make("public", public_set)["train"]
        (row,), _, (audio,), _ = self.load("public")
        self.assertEqual((row["negative_kind"], row["license"], row["split_group"]),
                         (original["negative_kind"], original["license"], original["split_group"]))
        self.assertEqual(audio, row["source"])
        self.assertEqual(prepare_source(row).metadata["canonical"]["pcm_sha256"], original["canonical"]["pcm_sha256"])

    def test_a_held_out_text_is_listed_on_its_held_out_entries_and_on_a_train_row_and_a_control_text_is_not(self):
        self.make("texts", lambda directory: text_set(directory, {"held": ("aaaa", "heldout"),
                                                                  "control": ("bbbb", "control"),
                                                                  "trained": ("cccc", "train")}))
        rows, held_out, _, _ = self.load("texts")
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(by_id["planted-train"]["lineage"], ["occasion-train", "text:aaaa"])
        for name in ("control-train", "trained-train"):
            self.assertEqual(by_id[name]["lineage"], ["occasion-train"], name)
        # The held-out clip's own row keeps the identity too, and every row of a listed text says which one.
        self.assertEqual(by_id["test-source-held-development"]["lineage"], ["occasion-development", "text:aaaa"])
        self.assertEqual(by_id["test-source-control-development"]["lineage"], ["occasion-development"])
        self.assertEqual({row["text"]["id"] for row in rows}, {"aaaa", "bbbb", "cccc"})
        listed = {identity for entry in held_out for identity in entry["identities"] if identity.startswith("text:")}
        self.assertEqual(listed, {"text:aaaa"})
        development = next(entry for entry in held_out if "held-development" in entry["identities"])
        self.assertIn("text:aaaa", development["identities"])
        control = next(entry for entry in held_out if "control-development" in entry["identities"])
        self.assertEqual(control["identities"], ["control-development"])

    def test_a_held_out_text_clip_without_a_registry_entry_is_refused(self):
        self.make("texts", lambda directory: text_set(directory, {"held": ("aaaa", "heldout")}))
        registry = json.loads((self.directory / "texts" / "registry.json").read_bytes())
        registry["entries"] = []
        (self.directory / "texts" / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "negative_set_registry"):
            self.load("texts")

    def test_audio_that_differs_from_the_record_is_refused(self):
        original = self.make("public", public_set)["train"]
        write_wav(self.directory / "public" / original["source"]["path"], noise_pcm(16000, -30.0, 99))
        with self.assertRaisesRegex(ValueError, "negative_set_audio_changed"):
            self.load("public")

    def test_a_set_listed_twice_or_with_an_unknown_member_is_refused(self):
        self.make("public", public_set)
        directory = str(self.directory / "public")
        route = "public_corpus"
        for entries in ([{"directory": directory, "route": route}, {"directory": directory, "route": route}],
                        [{"directory": directory, "route": route, "kinds": []}]):
            with self.subTest(entries=entries), self.assertRaisesRegex(ValueError, "additional_negatives"):
                additional_negatives({"additional_negatives": entries}, [], [], POLICY)


class RelocationTests(unittest.TestCase):
    def test_a_moved_file_is_read_from_its_current_path_in_any_path_spelling(self):
        with TemporaryDirectory() as temporary:
            current = Path(temporary) / "moved.wav"
            current.write_bytes(b"x")
            mapping = relocation_map({"relocated_files": [{"recorded": "D:/old/place/a.wav", "current": str(current)}]})
            document = {"a": {"path": "D:\\OLD\\place\\a.wav", "sha256": "0" * 64}, "b": [{"path": "D:/other.wav"}]}
            self.assertEqual(relocate(document, mapping),
                             {"a": {"path": str(current), "sha256": "0" * 64}, "b": [{"path": "D:/other.wav"}]})

    def test_a_mapping_to_a_missing_file_or_a_repeated_path_is_refused(self):
        with TemporaryDirectory() as temporary:
            current = Path(temporary) / "moved.wav"
            with self.assertRaisesRegex(ValueError, "relocated_file_missing"):
                relocation_map({"relocated_files": [{"recorded": "D:/old/a.wav", "current": str(current)}]})
            current.write_bytes(b"x")
            first = {"recorded": "D:/old/a.wav", "current": str(current)}
            with self.assertRaisesRegex(ValueError, "relocated_files_duplicate"):
                relocation_map({"relocated_files": [first, {**first, "recorded": "d:\\OLD\\a.wav"}]})


class CatalogSampleTests(unittest.TestCase):
    CATALOG = {"positives": [{"id": "p%d" % number} for number in range(20)],
               "negatives": [{"id": "n%d" % number, "negative_kind": "speech" if number % 2 else "music"}
                             for number in range(20)], "backgrounds": ["kept"]}

    def test_the_sample_has_the_requested_size_per_kind_and_is_reproducible(self):
        sample = {"seed": 3, "positives": 4, "negatives_per_kind": 2}
        first, second = sample_catalog(self.CATALOG, sample), sample_catalog(self.CATALOG, sample)
        self.assertEqual(first, second)
        self.assertEqual(len(first["positives"]), 4)
        kinds = [row["negative_kind"] for row in first["negatives"]]
        self.assertEqual((kinds.count("speech"), kinds.count("music")), (2, 2))
        self.assertEqual(first["backgrounds"], ["kept"])

    def test_another_seed_picks_other_records_and_a_bad_sample_is_refused(self):
        one = sample_catalog(self.CATALOG, {"seed": 1, "positives": 4, "negatives_per_kind": 2})
        other = sample_catalog(self.CATALOG, {"seed": 2, "positives": 4, "negatives_per_kind": 2})
        self.assertNotEqual(one["positives"], other["positives"])
        for bad in ({"seed": 1, "positives": 0, "negatives_per_kind": 2}, {"seed": 1, "positives": 1}):
            with self.assertRaisesRegex(ValueError, "catalog_sample_invalid"):
                sample_catalog(self.CATALOG, bad)


if __name__ == "__main__":
    unittest.main()
