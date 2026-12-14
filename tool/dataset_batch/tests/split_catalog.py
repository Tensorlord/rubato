"""The plan-contract catalog with sources of the development and final splits, built in the test.

The plan-contract catalog holds two train positives, one train background of the phone and one train negative. A source
added here copies one of them with audio, identities, an occasion and a split of its own, as the catalog reader would
hand over a recording of another session.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from tool.dataset_batch import cli
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.custody import file_identity
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.storage import pcm_wav_bytes
from tool.dataset_batch.tests.support import noise_pcm
from tool.dataset_batch.tests.test_preparation_documents import RenderedSetTestCase

TRAIN_BACKGROUND, TRAIN_NEGATIVE, TRAIN_POSITIVE = "sanitized-gym", "sanitized-negative", "sanitized-tts"
GROUPS = {"positive": "positives", "negative": "negatives", "background": "backgrounds"}


def occasion(session):
    return {"id": session, "authority": "retained_source_occasion", "recording_date": None}


class SplitCatalogTestCase(RenderedSetTestCase):
    def configure(self, splits=None, **settings):
        """The runtime configuration with `settings`, and the selection profile naming `splits` when they are given."""
        self.config.update(expected_counts=None)
        self.config.update(settings)
        self.config_path.write_text(json.dumps(self.config))
        path = Path(self.config["selection_profile"])
        profile = json.loads(path.read_bytes())
        profile.pop("splits", None)
        if splits is not None:
            profile["splits"] = list(splits)
        path.write_text(json.dumps(profile))

    def catalog_row(self, identifier):
        return next(row for group in GROUPS.values() for row in self.catalog[group] if row["id"] == identifier)

    def add_source(self, identifier, template, split, session=None, level=-30.0, frames=None, **changes):
        """A source like the catalog row `template` with audio of its own, of `split` and of the session `session`.

        `frames` is the length of a background's recording when it differs from the template's.
        """
        row = deepcopy(self.catalog_row(template))
        if frames is not None:
            row["preparation"]["native_interval"] = [0, frames]
        frames = row["canonical"]["frames"] if row["role"] != "background" else row["preparation"]["native_interval"][1]
        pcm = noise_pcm(frames, level, seed=int.from_bytes(hashlib.sha256(identifier.encode()).digest()[:4], "big"))
        path = self.root / (identifier + ".wav")
        path.write_bytes(pcm_wav_bytes(pcm, self.config["recipe"]))
        row.update(id=identifier, base_id=identifier, lineage=[identifier + "-original"], split=split,
                   split_group=identifier + "-group", source=file_identity(path, self.config["limits"]["hash_read_bytes"]),
                   occasion=occasion(session or identifier + "-session"))
        row.update(changes)
        if row["role"] == "background":
            del row["canonical"]
            row = prepare_source(row).metadata
        else:
            row["canonical"] = {**self.case["canonical"], "frames": len(pcm),
                                "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()}
        self.catalog[GROUPS[row["role"]]].append(row)
        self.catalog["source_bindings"].append(row["source"])
        return row

    @contextmanager
    def sources(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            yield

    def run_command(self, operation):
        with self.sources():
            return cli.execute(self.config_path, operation)

    def planned(self):
        with self.sources():
            return cli.create_plan(load_runtime(self.config_path))


def sources_of(row):
    """The row's own sources: those of a mix, or the row itself."""
    return [row[key] for key in ("foreground_source", "background_source") if key in row] or [row]
