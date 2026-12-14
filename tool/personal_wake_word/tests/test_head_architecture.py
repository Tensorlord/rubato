"""The head architecture is a member of the classifier profile: what each one admits, its weights and its reference.

Runs without TensorFlow. Expected weight layouts are written down here from the architecture's definition (Keras
lists a layer's kernel, bias, then the layer normalization's scale and offset), and the analytic fixtures' scores
come from `tests/fixtures/regenerate_head_analytic.py`, not from the module under test.
"""

import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ..head_qualification import fixture_values
from ..prepared_runtime import head_export
from ..prepared_runtime.contract import ContractError
from ..prepared_runtime.head_profile import HeadProfile
from . import head_export_cases as cases
from . import head_export_test_config as CONFIG

PACKAGE = Path(__file__).resolve().parents[1]
DENSE_PROFILE = PACKAGE / "prepared_runtime" / "manifests" / "classifier.json"
CONVOLUTION_PROFILE = PACKAGE / "prepared_runtime" / "manifests" / "temporal-convolution-classifier.json"
FIXTURES = PACKAGE / "tests" / "fixtures"
# Each packaged profile and the analytic fixture the start qualification checks it with.
ANALYTIC_PAIRS = ((DENSE_PROFILE, FIXTURES / "head-analytic.json"),
                  (CONVOLUTION_PROFILE, FIXTURES / "temporal-convolution-head-analytic.json"))
WINDOW = 25
FEATURES = 96
FILTERS = 64
KERNEL = 3
# A convolution kernel is (taps, input channels, filters).
KERNEL_RANK = 3


def valid_document():
    return json.loads(CONVOLUTION_PROFILE.read_text(encoding="utf-8"))


def with_layers(layers, seeds=None):
    document = valid_document()
    document["convolution_layers"] = layers
    count = len(layers) + 1 if seeds is None else seeds
    document["kernel_initializers"] = [{"class_name": "GlorotUniform", "config": {"seed": seed}}
                                       for seed in range(count)]
    return document


def changed(**members):
    return {**valid_document(), **members}


def without(member):
    document = valid_document()
    del document[member]
    return document


def layer(filters=FILTERS, kernel_size=KERNEL, dilation_rate=1, **extra):
    return {"filters": filters, "kernel_size": kernel_size, "dilation_rate": dilation_rate, **extra}


class TemporalConvolutionProfileTest(unittest.TestCase):
    def test_the_packaged_profile_is_three_convolutions_of_64_filters_over_25_steps(self):
        profile = HeadProfile.load(CONVOLUTION_PROFILE)
        self.assertEqual(profile.architecture, CONFIG.TEMPORAL_CONVOLUTION_ARCHITECTURE)
        self.assertEqual(profile.input_shape, (1, WINDOW, FEATURES))
        self.assertEqual(profile.output_shape, (1, 1))
        per_layer = [(KERNEL, FEATURES, FILTERS), (FILTERS,), (FILTERS,), (FILTERS,)]
        later_layer = [(KERNEL, FILTERS, FILTERS), (FILTERS,), (FILTERS,), (FILTERS,)]
        self.assertEqual(profile.weight_shapes,
                         tuple(per_layer + later_layer + later_layer + [(FILTERS, 1), (1,)]))

    def test_a_receptive_field_of_exactly_the_window_is_admitted(self):
        # 1 + 2*4 + 2*8 = 25 steps: one output step.
        HeadProfile.from_document(with_layers([layer(dilation_rate=4), layer(dilation_rate=8)]))

    def test_refused_documents(self):
        rows = {
            "unknown architecture": changed(architecture="recurrent"),
            "dense member in a convolution profile": changed(hidden_units=32),
            "no convolution layers member": without("convolution_layers"),
            "no layers": with_layers([]),
            "receptive field longer than the window": with_layers([layer(dilation_rate=4), layer(dilation_rate=9)]),
            "zero filters": with_layers([layer(filters=0)]),
            "zero dilation": with_layers([layer(dilation_rate=0)]),
            "boolean kernel size": with_layers([layer(kernel_size=True)]),
            "unknown layer member": with_layers([layer(padding="same")]),
            "missing layer member": with_layers([{"filters": FILTERS, "kernel_size": KERNEL}]),
            "one initializer too few": with_layers([layer(), layer()], seeds=2),
            "one initializer too many": with_layers([layer(), layer()], seeds=4),
            "window without a step axis": changed(input_shape=[1, WINDOW * FEATURES]),
        }
        for name, document in rows.items():
            with self.subTest(name), self.assertRaisesRegex(ContractError, "classifier_profile"):
                HeadProfile.from_document(document)

    def test_a_dense_profile_with_convolution_layers_is_refused(self):
        document = json.loads(DENSE_PROFILE.read_text(encoding="utf-8"))
        HeadProfile.from_document(document)
        document["convolution_layers"] = [layer()]
        with self.assertRaisesRegex(ContractError, "classifier_profile"):
            HeadProfile.from_document(document)


class AnalyticFixtureTest(unittest.TestCase):
    def test_each_packaged_profile_reproduces_its_analytic_fixture_scores(self):
        for profile_path, fixture_path in ANALYTIC_PAIRS:
            with self.subTest(profile_path.name):
                profile = HeadProfile.load(profile_path)
                fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
                self.assertEqual(fixture["profile_file"], profile_path.relative_to(PACKAGE).as_posix())
                arrays, features = fixture_values(profile, fixture)
                scores = 1.0 / (1.0 + np.exp(-head_export.reference_logits(profile, arrays, features)))
                np.testing.assert_allclose(scores, [row["expected_score"] for row in fixture["samples"]],
                                           atol=fixture["expected"]["absolute_score_tolerance"], rtol=0)

    def test_an_analytic_fixture_of_the_other_architecture_does_not_expand(self):
        dense_fixture = json.loads(ANALYTIC_PAIRS[0][1].read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ContractError, "classifier_fixture_weight_count"):
            fixture_values(HeadProfile.load(CONVOLUTION_PROFILE), dense_fixture)


def convolution_scores(layers, weights, windows, *, epsilon, padding="valid", pooling="max"):
    """Test oracle of the temporal-convolution head with the geometry as arguments, float64.

    `padding="same"` pads each layer's input with zeros on both sides so the steps keep their count, as Keras does.
    """
    values = np.asarray(windows, dtype=np.float64)
    for index, (kernel_size, dilation) in enumerate(layers):
        kernel, bias, scale, shift = (np.asarray(array, dtype=np.float64) for array in weights[4 * index:4 * index + 4])
        reach = (kernel_size - 1) * dilation
        if padding == "same":
            values = np.pad(values, ((0, 0), (reach // 2, reach - reach // 2), (0, 0)))
        steps = values.shape[1] - reach
        convolved = bias + sum(values[:, tap * dilation:tap * dilation + steps, :] @ kernel[tap]
                               for tap in range(kernel_size))
        deviation = convolved - convolved.mean(axis=-1, keepdims=True)
        normalized = deviation / np.sqrt((deviation ** 2).mean(axis=-1, keepdims=True) + epsilon)
        values = np.maximum(0.0, normalized * scale + shift)
    pooled = values.max(axis=1) if pooling == "max" else values.mean(axis=1)
    logits = pooled @ np.asarray(weights[-2], dtype=np.float64) + np.asarray(weights[-1], dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-logits[:, 0]))


class TemporalConvolutionFixtureSensitivityTest(unittest.TestCase):
    """The start qualification passes a model whose scores of the analytic fixture lie within the fixture's tolerance
    of the expected ones. Any other geometry must therefore move at least one score well beyond that tolerance."""

    # A wrong geometry must move a score by this many tolerances, so float32 rounding cannot hide it.
    DETECTION_MARGIN = 100

    def setUp(self):
        self.profile = HeadProfile.load(CONVOLUTION_PROFILE)
        self.fixture = json.loads(ANALYTIC_PAIRS[1][1].read_text(encoding="utf-8"))
        self.weights, self.windows = fixture_values(self.profile, self.fixture)
        self.expected = np.asarray([row["expected_score"] for row in self.fixture["samples"]])
        self.tolerance = self.fixture["expected"]["absolute_score_tolerance"]
        self.layers = [(row["kernel_size"], row["dilation_rate"]) for row in self.profile.document["convolution_layers"]]
        self.epsilon = self.profile.document["layer_norm_epsilon"]

    def scores(self, layers=None, weights=None, windows=None, **geometry):
        return convolution_scores(self.layers if layers is None else layers,
                                  self.weights if weights is None else weights,
                                  self.windows if windows is None else windows, epsilon=self.epsilon, **geometry)

    def assert_detected(self, scores):
        self.assertGreater(np.max(np.abs(scores - self.expected)), self.DETECTION_MARGIN * self.tolerance)

    def test_the_test_oracle_reproduces_the_fixture_scores_at_the_profile_geometry(self):
        np.testing.assert_allclose(self.scores(), self.expected, atol=self.tolerance, rtol=0)

    def test_every_other_dilation_the_window_admits_changes_the_scores(self):
        kernel_sizes = [kernel_size for kernel_size, _ in self.layers]
        reaches = [kernel_size - 1 for kernel_size in kernel_sizes]
        window = self.profile.input_shape[1]
        candidates = [dilations for dilations in itertools.product(range(1, window), repeat=len(self.layers))
                      if 1 + sum(r * d for r, d in zip(reaches, dilations)) <= window]
        self.assertIn((1, 1, 1), candidates)
        self.assertIn((4, 2, 1), candidates)
        for dilations in candidates:
            if list(dilations) == [d for _, d in self.layers]:
                continue
            with self.subTest(dilations=dilations):
                self.assert_detected(self.scores(layers=list(zip(kernel_sizes, dilations))))

    def test_flipped_taps_same_padding_mean_pooling_and_reversed_steps_change_the_scores(self):
        flipped = [array[::-1] if array.ndim == KERNEL_RANK else array for array in self.weights]
        rows = {"flipped taps (true convolution)": self.scores(weights=flipped),
                "same padding": self.scores(padding="same"),
                "mean pooling": self.scores(pooling="mean"),
                "steps in reverse order": self.scores(windows=self.windows[:, ::-1, :])}
        for name, scores in rows.items():
            with self.subTest(name):
                self.assert_detected(scores)


class CheckpointAdmissionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.profile = cases.build_temporal_convolution_profile(CONFIG.THIRD_WINDOW_COUNT)

    def test_a_personal_checkpoint_of_the_convolution_profile_is_admitted_with_its_weights(self):
        weights = cases.analytic_weights(self.profile)
        path = cases.write_personal_checkpoint(self.profile, self.directory / "convolution.npz", weights)
        admitted = head_export.admit_head_checkpoint(self.profile, path, for_installation=True)
        for expected, actual in zip(weights, admitted.arrays, strict=True):
            np.testing.assert_array_equal(expected, actual)

    def test_dense_weights_under_the_convolution_profile_hash_are_refused_by_their_first_layer(self):
        # The test profile has two convolution layers: ten arrays, as many as the dense head has.
        dense_weights = cases.analytic_weights(cases.build_profile(CONFIG.THIRD_WINDOW_COUNT))
        self.assertEqual(len(dense_weights), len(self.profile.weight_shapes))
        path = cases.write_checkpoint_members(self.directory / "dense.npz", cases.personal_metadata(self.profile),
                                              dense_weights)
        with self.assertRaisesRegex(ContractError, "head_export_first_layer_shape"):
            head_export.admit_head_checkpoint(self.profile, path)


if __name__ == "__main__":
    unittest.main()
