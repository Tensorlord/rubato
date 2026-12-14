"""The configuration of the public negative importers is validated before any work depends on it."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from ..negative_sources.source_configuration import ConfigurationError, load_configuration, validate_configuration
from .public_negative_test_config import configuration

SHIPPED = Path(__file__).resolve().parents[1] / "negative_sources" / "public_sources.json"
DELETE = object()


def change(path, value):
    """A copy of the valid configuration with one member replaced (or deleted)."""
    document = configuration()
    target = document
    for key in path[:-1]:
        target = target[key]
    if value is DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return document


# (name, the configuration with one change, the reason the loader must give)
REFUSED = [
    ("unknown version", change(["version"], 2), "configuration_version"),
    ("extra top-level member", {**configuration(), "extra": 1}, "configuration_members"),
    ("missing level kind", change(["levels", "music"], DELETE), "levels_kinds"),
    ("unknown measure", change(["levels", "speech", "measure"], "loudness"), "levels_measure:speech"),
    ("empty target list", change(["levels", "speech", "targets_dbfs"], []), "levels_targets:speech"),
    ("repeated target", change(["levels", "mouse", "targets_dbfs"], [-20.0, -20.0]), "levels_targets:mouse"),
    ("target above the ceiling", change(["levels", "knock_tap", "targets_dbfs"], [-1.0]), "levels_range:knock_tap"),
    ("non-numeric target", change(["levels", "keyboard", "targets_dbfs"], ["loud"]), "levels_range:keyboard"),
    ("unknown intake split", change(["fleurs_polish", "splits"], {"train": "train", "test": "evaluation"}),
     "fleurs_splits"),
    ("no train split for FLEURS", change(["fleurs_polish", "splits"], {"test": "final"}), "fleurs_train_split"),
    ("dropped split also used", change(["fleurs_polish", "dropped_splits"], ["train"]), "fleurs_dropped_splits"),
    ("fold with an unknown split", change(["esc50", "fold_splits"], {"1": "validation"}), "esc50_fold_splits"),
    ("unknown negative kind for a category", change(["esc50", "categories"], {"dog": "bark"}), "esc50_categories"),
    ("no train fold", change(["esc50", "fold_splits"], {"4": "development"}), "esc50_train_split"),
    ("track quota for another split set", change(["licensed_music", "tracks_per_split"], {"train": 3}),
     "music_tracks_per_split"),
    ("zero tracks per artist", change(["licensed_music", "max_tracks_per_artist"], 0), "music_max_tracks_per_artist"),
    ("negative request interval", change(["licensed_music", "page_request_interval_seconds"], -1),
     "music_page_request_interval"),
]


class ConfigurationTest(unittest.TestCase):
    def test_the_shipped_configuration_is_valid(self):
        self.assertEqual(load_configuration(SHIPPED)["schema"], "public-negative-sources")

    def test_the_valid_builder_is_accepted(self):
        self.assertEqual(validate_configuration(configuration()), configuration())

    def test_each_single_change_is_refused_with_its_reason(self):
        for name, document, reason in REFUSED:
            with self.subTest(name=name), self.assertRaisesRegex(ConfigurationError, f"^{reason}$"):
                validate_configuration(deepcopy(document))

    def test_a_file_with_a_repeated_member_a_non_finite_number_or_broken_json_is_refused(self):
        text = json.dumps(configuration())
        cases = {"configuration_duplicate_member": text.replace('"selection_seed"', '"version": 1, "selection_seed"', 1),
                 "configuration_nonfinite": text.replace('"selection_seed": 20261110', '"selection_seed": NaN', 1),
                 "configuration_unreadable": text[:-5]}
        with tempfile.TemporaryDirectory() as directory:
            for reason, content in cases.items():
                path = Path(directory) / "configuration.json"
                path.write_text(content, encoding="utf-8")
                with self.subTest(reason=reason), self.assertRaisesRegex(ConfigurationError, f"^{reason}$"):
                    load_configuration(path)


if __name__ == "__main__":
    unittest.main()
