"""A small catalog and configuration for the tests of an extension: contexts with hashed levels, a fixed and a sampled
channel, drawn foreground levels, negatives of two kinds over background recordings, and helpers that render a set and
extend it.

The catalog is a builder (tones and seeded noise written to temporary WAV files). `ExtensionCase` renders one base set,
once for the class, from the first clips of the catalog and keeps the ledger derived from it; a test extends that base with
the clips the base lacks, or changes one thing of the valid case and expects the refusal.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

import numpy as np

from tool.dataset_batch import cli
from tool.dataset_batch.preparation_documents import write_preparation_documents
from tool.dataset_batch.custody import file_identity
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.support import catalog_negative, recording_row, tone_pcm
from tool.dataset_batch.tests.test_channel_rows import ALL, headset, phone
from tool.dataset_batch.tests.test_family_rows import entry, noise
from tool.dataset_batch.tests.test_preparation_documents import settings_document

LEVELS = [-30.0, -50.0]
DRAWN_FOREGROUND = {"seed": 3, "level_dbfs": {"uniform": [-35.0, -20.0]}}
# Segments of 6 s hold the 44,800 samples of context on each side and 6,400 samples of foreground between them.
SEGMENT_SECONDS = 6.0
# The recordings of the base, and a recording only an extension holds.
BASE_RECORDINGS = ("gym2", "gym3", "street6")
NEW_RECORDING = "gym5"
BASE_POSITIVES = ("redmi-0", "tts-0", "tts-1")
NEW_POSITIVES = ("redmi-1", "tts-2")
BASE_NEGATIVES = (("speech", 0), ("speech", 1), ("near_miss", 0), ("near_miss", 1))
NEW_NEGATIVES = (("speech", 2), ("near_miss", 2), ("near_miss", 3))
# The counts of the fixture, written out: rows of the set rendered whole, of its base, and of what an extension adds.
FULL_ROWS, BASE_ROWS, DELTA_ROWS = 54, 37, 17


def wired_family():
    """A channel that samples its chain per row: a noise floor of a drawn level, and an optional soft clip."""
    return {**headset(seed=2), "id": "wired",
            "chain": [noise(), {**entry("soft_clip", drive_db={"uniform": [0.0, 6.0]}), "probability": 0.5}]}


def negative_clip(index):
    """The samples of a negative clip: a tone burst between two stretches of digital zero, as the generators write one."""
    return np.concatenate((np.zeros(6400), tone_pcm(2500 + 300 * index, 0.15, 300 + 40 * index),
                           np.zeros(2000))).astype("<i2")


def without_directory(value, directory):
    """`value` with the directory the fixture lives in cut off every path, so that two runs compare."""
    prefix = str(directory)
    if isinstance(value, dict):
        return {key: without_directory(item, directory) for key, item in value.items()}
    if isinstance(value, list):
        return [without_directory(item, directory) for item in value]
    if isinstance(value, str) and value.startswith(prefix):
        return value[len(prefix):].replace("\\", "/")
    return value


def leaf_members(value, path=()):
    """`(path, value)` of every leaf of a row: a value that is not a dict or a list, or an empty one. A path is a tuple of
    keys and list indices."""
    if isinstance(value, dict) and value:
        return [found for key, item in value.items() for found in leaf_members(item, (*path, key))]
    if isinstance(value, list) and value:
        return [found for index, item in enumerate(value) for found in leaf_members(item, (*path, index))]
    return [(path, value)]


def member_name(path):
    """`preparation.native_interval[1]`: a leaf path as `plan_identity.first_difference` names a member."""
    text = ""
    for part in path:
        text += "[%d]" % part if isinstance(part, int) else ("." if text else "") + part
    return text


def changed_value(value):
    """Another value of the same kind: a string with a suffix, a positive number one less and any other one more (an
    interval stays inside its clip), a flag flipped, an empty container with one element, a null made a string."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value - 1 if value > 0 else value + 1
    if isinstance(value, str):
        return value + "-changed"
    if isinstance(value, list):
        return ["changed"]
    if isinstance(value, dict):
        return {"changed": True}
    return "changed"


def with_member(row, path, value):
    """`row` changed in place at `path` to `value`."""
    target = row
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value


class CatalogCase(unittest.TestCase):
    """A directory holding every source of the catalog, and builders of catalogs, configurations and renders over it.

    It uses nothing an extension adds, so a test of what a set was before extensions renders it with the code of that time.
    """

    @classmethod
    def setUpClass(cls):
        cls.build_sources()

    @classmethod
    def build_sources(cls):
        fixture = test_plan_contract.PlanContractTests("test_typed_cohort_plan_render_preserves_authority")
        fixture.setUp()
        cls.addClassCleanup(fixture.doCleanups)
        cls.directory = Path(fixture.config["output_root"]).parent
        cls.typed = fixture
        occasion = fixture.catalog["negatives"][0]["occasion"]
        templates = {"redmi": fixture.rows[0], "tts": fixture.rows[1]}
        cls.sources = {name: cls._positive(templates[name.split("-")[0]], name)
                       for name in (*BASE_POSITIVES, *NEW_POSITIVES)}
        for kind, index in (*BASE_NEGATIVES, *NEW_NEGATIVES):
            name = "%s-%d" % (kind, index)
            cls.sources[name] = catalog_negative(cls.directory, name, kind, negative_clip(index), occasion=occasion)
        for index, name in enumerate((*BASE_RECORDINGS, NEW_RECORDING)):
            cls.sources[name] = recording_row(cls.directory, name, 20, seed=index)
        cls.config = cls.configuration(fixture.config)
        cls.base_catalog = cls.catalog_of()
        cls.full_catalog = cls.catalog_of(BASE_POSITIVES + NEW_POSITIVES, BASE_NEGATIVES + NEW_NEGATIVES)

    @classmethod
    def _positive(cls, template, name):
        row = deepcopy(template)
        path = cls.directory / (name + ".wav")
        path.write_bytes(Path(template["source"]["path"]).read_bytes())
        row.update(id=name, base_id=name, lineage=[name + "-original", *template["lineage"][1:]],
                   source=file_identity(path, 1 << 20))
        return row

    # --- the configuration ----------------------------------------------------------------------

    @classmethod
    def configuration(cls, config):
        """The runtime configuration of the fixture, from the typed fixture's one."""
        config = deepcopy(config)
        config.pop("background_levels_dbfs")
        config.update(
            background_segmentation={"segment_seconds": SEGMENT_SECONDS, "maximum_segments_per_recording": 2, "seed": 3},
            channels={"plain_rows_policy": ALL, "definitions": [phone(), wired_family()]},
            foreground_level=DRAWN_FOREGROUND,
            contexts=[{"id": "room", "backgrounds": ["gym", "street6"], "levels_dbfs": LEVELS,
                       "background_pairing": {"draws_per_level": 2, "seed": 9},
                       "channel_policy": {"kind": "one", "seed": 5},
                       "negative_rendering": {"seed": 4, "rows_per_clip": {"speech": 1, "near_miss": 2},
                                              "background_only": True, "level_assignment": "hashed"}}],
            expected_counts=None)
        return config

    @classmethod
    def write_config(cls, name, **changes):
        """Write the fixture's configuration under `name` with an output root of its own and `changes` (None removes a
        member); returns the config path, the document and the output root."""
        config = {**cls.config, "output_root": str(cls.directory / (name + "-output")),
                  **{member: value for member, value in changes.items() if value is not None}}
        for member in [member for member, value in changes.items() if value is None]:
            config.pop(member, None)
        path = cls.directory / (name + ".json")
        path.write_text(json.dumps(config))
        return path, config, Path(config["output_root"])

    def own(self, suffix=""):
        """A name no other test of the class uses."""
        return self._testMethodName + suffix

    # --- the catalog ----------------------------------------------------------------------------

    @classmethod
    def catalog_of(cls, positives=BASE_POSITIVES, negatives=BASE_NEGATIVES, recordings=BASE_RECORDINGS):
        """The catalog holding the named clips and recordings, and the plain negative of the typed fixture."""
        catalog = deepcopy(cls.typed.catalog)
        catalog["backgrounds"] = []
        catalog["negatives"] = [deepcopy(cls.typed.catalog["negatives"][0])]
        catalog["positives"] = [deepcopy(cls.sources[name]) for name in positives]
        catalog["negatives"] += [deepcopy(cls.sources["%s-%d" % pair]) for pair in negatives]
        catalog["recordings"] = [deepcopy(cls.sources[name]) for name in recordings]
        catalog["source_bindings"] = [row["source"] for group in ("positives", "negatives", "recordings")
                                      for row in catalog[group]]
        catalog["negatives_by_split"] = []
        return catalog

    @classmethod
    def run_with(cls, catalog, config_path, operation, **options):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=deepcopy(catalog)):
            return cli.execute(config_path, operation, **options)

    @classmethod
    def render_set(cls, name, catalog, **changes):
        """Render `catalog` whole into a root of its own; returns the config path, the config and the root."""
        path, config, root = cls.write_config(name, **changes)
        cls.run_with(catalog, path, "render")
        return path, config, root

    @staticmethod
    def items_of(root):
        return json.loads((Path(root) / "manifest.json").read_bytes())["selection"]["items"]

    @staticmethod
    def tree_digest(root):
        """The digest of every file of a directory, by relative path: equal before and after means nothing was touched."""
        return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(Path(root).rglob("*")) if path.is_file()}


class ExtensionCase(CatalogCase):
    """The catalog's directory, and a base set rendered from the first clips of it with the ledger derived from it."""

    @classmethod
    def setUpClass(cls):
        from tool.dataset_batch.config import load_runtime
        from tool.dataset_batch.extension_base import derive_ledger
        super().setUpClass()
        cls.base_config_path, cls.base_config, cls.base_root = cls.render_set("base", cls.base_catalog)
        cls.base_ledger = cls.directory / "base-ledger.jsonl"
        derive_ledger(load_runtime(cls.base_config_path), cls.base_ledger)

    def extension_config(self, name=None, base_root=None, ledger=None, clips=3, segments=2, seed=1, host_memory_bytes=None,
                         **changes):
        """The configuration of an extension (of the class's base unless told otherwise); returns path, config, root."""
        extends = {"base_root": str(base_root or self.base_root), "canary": {"seed": seed, "clips": clips, "segments": segments},
                   "base_ledger": str(ledger or self.base_ledger),
                   **({} if host_memory_bytes is None else {"host_memory_bytes": host_memory_bytes})}
        return self.write_config(name or self.own(), **{"extends": extends, **changes})

    def copy_of_base(self, name):
        """A copy of the base's root and ledger that a test may damage; returns the root and the ledger."""
        root = self.directory / (name + "-base")
        shutil.copytree(self.base_root, root)
        ledger = self.directory / (name + "-ledger.jsonl")
        shutil.copyfile(self.base_ledger, ledger)
        return root, ledger


DATASET = "dataset"


def read(path):
    return json.loads(Path(path).read_bytes())


class PreparedExtensionCase(ExtensionCase):
    """The base, the extension and the full build are rendered and prepared once; tests read the documents."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.settings = cls.directory / "settings.json"
        cls.settings.write_text(json.dumps(settings_document()), encoding="utf-8")
        cls.base_prepared = cls.directory / "base-prepared"
        cls.prepare(cls.base_config_path, cls.base_prepared, cls.base_catalog)
        cls.full_path, _, cls.full_root = cls.render_set("full", cls.full_catalog)
        cls.full_prepared = cls.directory / "full-prepared"
        cls.prepare(cls.full_path, cls.full_prepared, cls.full_catalog)
        cls.part_path, cls.part_config, cls.part_root = cls.write_extension("part")
        cls.run_with(cls.full_catalog, cls.part_path, "render")
        cls.part_prepared = cls.directory / "part-prepared"
        cls.summary = cls.prepare(cls.part_path, cls.part_prepared, cls.full_catalog)

    @classmethod
    def prepare(cls, config_path, destination, catalog):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=deepcopy(catalog)):
            return write_preparation_documents(config_path, cls.settings, destination)

    @classmethod
    def write_extension(cls, name, **changes):
        extends = {"base_root": str(cls.base_root), "base_ledger": str(cls.base_ledger),
                   "base_registry": str(cls.base_prepared / DATASET / "registry.json"), "canary": {"seed": 1, "clips": 3, "segments": 2}}
        return cls.write_config(name, **{"extends": extends, **changes})

    def documents(self, prepared):
        return {name: read(prepared / DATASET / (name + ".json")) for name in ("manifest", "registry", "assets")}


