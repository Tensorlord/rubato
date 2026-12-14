"""Labeling and derived code take sample rate and isolated padding from the configured frontend geometry."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ..prepared_runtime.geometry import FrontendGeometry
from . import labeling_geometry_test_config as CONFIG

PACKAGE = Path(__file__).resolve().parents[1]
REPOSITORY = PACKAGE.parents[1]
PROFILES = json.loads((PACKAGE / "intake" / "profiles.json").read_text(encoding="utf-8"))

# Points the geometry at another profiles document before the labeling modules are imported, then prints
# the constants those modules derived from it.
PROBE = """
import importlib, inspect, json, sys
from pathlib import Path
profiles_path, geometry_name, prefix, import_root = sys.argv[1:5]
sys.path.insert(0, import_root)
importlib.import_module(geometry_name).PROFILES_PATH = Path(profiles_path)
load = lambda name: importlib.import_module(prefix + name)
machine_labels, dataset, segmentation, augment, auto_label, annotation, training_cache = (
    load(name) for name in
    ("machine_labels", "dataset", "segmentation", "augment", "auto_label", "annotation", "training_cache"))
print(json.dumps({
    "sample_rate": dataset.FORMAT["sample_rate"],
    "segmentation_rate": inspect.signature(segmentation.propose_intervals).parameters["sample_rate"].default,
    "machine_rate": machine_labels.SAMPLE_RATE,
    "prefix": machine_labels.ISOLATED_POLICY["prefix_samples"],
    "suffix": machine_labels.ISOLATED_POLICY["suffix_samples"],
    "longest_unit": machine_labels.ISOLATED_POLICY["max_unit_samples"],
    "longest_augmented": augment.MAX_SAMPLES,
    "longest_source": auto_label.MAX_SOURCE_SAMPLES,
    "longest_labeled_total": auto_label.MAX_TOTAL_SAMPLES,
    "review_rate": annotation.SAMPLE_RATE,
    "cache_rate": training_cache.SAMPLE_RATE,
}))
"""


def frontend_and_window(document):
    return document["frontend"], document["profiles"][CONFIG.SOURCE_WINDOW_PROFILE]


def padding_of(frontend, window):
    """Zeros per side by the intake profile rule: the uncertain history rounded up to whole hops."""
    hop = frontend["hop_samples"]
    uncertain = (window["input_shape"][1] + frontend["conservative_extra_hops"]) * hop + frontend["steady_input_samples"]
    return -(-uncertain // hop) * hop


def changed_document():
    """The packaged profiles with another sample rate and history, the source window kept consistent."""
    document = json.loads(json.dumps(PROFILES))
    frontend, window = frontend_and_window(document)
    frontend["sample_rate_hz"] = CONFIG.CHANGED_SAMPLE_RATE_HZ
    frontend["conservative_extra_hops"] += CONFIG.EXTRA_CONSERVATIVE_HOPS
    positive = (window["input_shape"][1] + frontend["conservative_extra_hops"]) * frontend["hop_samples"]
    window["positive_history_samples"] = positive
    window["uncertain_history_samples"] = positive + frontend["steady_input_samples"]
    window["zero_samples_each_side"] = padding_of(frontend, window)
    return document


class IsolatedPaddingTests(unittest.TestCase):
    def test_padding_equals_the_padding_the_intake_profile_configures(self):
        frontend, window = frontend_and_window(PROFILES)
        geometry = FrontendGeometry.from_documents(frontend, window, source_window=True)
        self.assertEqual(geometry.zero_padding_samples, window["zero_samples_each_side"])

    def test_padding_follows_the_history_and_the_hop(self):
        document = changed_document()
        frontend, window = frontend_and_window(document)
        geometry = FrontendGeometry.from_documents(frontend, window, source_window=True)
        self.assertEqual(geometry.zero_padding_samples, padding_of(frontend, window))
        self.assertNotEqual(geometry.zero_padding_samples, PROFILES["profiles"][CONFIG.SOURCE_WINDOW_PROFILE]["zero_samples_each_side"])


class LabelingFollowsGeometryTests:
    """The labeling modules of one copy read rate and padding from the configured geometry."""

    geometry_name = prefix = import_root = None

    def constants(self, document):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            result = subprocess.run([sys.executable, "-B", "-c", PROBE, str(path), self.geometry_name,
                                     self.prefix, self.import_root], capture_output=True, text=True, cwd=REPOSITORY)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def expected(self, document):
        frontend, window = frontend_and_window(document)
        rate = frontend["sample_rate_hz"]
        padding = padding_of(frontend, window)
        return {"sample_rate": rate, "segmentation_rate": rate, "machine_rate": rate, "prefix": padding,
                "suffix": padding, "longest_unit": CONFIG.LONGEST_RECORDING_SECONDS * rate,
                "longest_augmented": CONFIG.LONGEST_RECORDING_SECONDS * rate,
                "longest_source": CONFIG.LONGEST_RECORDING_SECONDS * rate,
                "longest_labeled_total": CONFIG.LONGEST_RECORDING_SECONDS * rate,
                "review_rate": rate, "cache_rate": rate}

    def test_constants_equal_the_packaged_configuration(self):
        self.assertEqual(self.constants(PROFILES), self.expected(PROFILES))

    def test_constants_follow_a_changed_configuration(self):
        document = changed_document()
        self.assertEqual(self.constants(document), self.expected(document))
        self.assertNotEqual(self.expected(document), self.expected(PROFILES))


class RootLabelingFollowsGeometryTests(LabelingFollowsGeometryTests, unittest.TestCase):
    geometry_name = "prepared_runtime.geometry"
    prefix = ""
    import_root = str(PACKAGE)


class PreparedLabelingFollowsGeometryTests(LabelingFollowsGeometryTests, unittest.TestCase):
    geometry_name = "tool.personal_wake_word.prepared_runtime.geometry"
    prefix = "tool.personal_wake_word.prepared_runtime."
    import_root = str(REPOSITORY)


if __name__ == "__main__":
    unittest.main()
