import unittest

from . import feature_identity_test_config as TEST_CONFIG

from tool.personal_wake_word.contract import (
    ContractError,
    SourceSplit,
    classifier_configuration,
    choose_threshold,
    grouped_source_split,
    require_exact_sha256,
    require_source_sessions,
    validate_gate0_tensor_signatures,
    validate_tensor_detail,
)


class ContractTest(unittest.TestCase):
    def test_grouped_split_is_deterministic_and_disjoint(self):
        split = grouped_source_split(["s6", "s2", "s1", "s3", "s5", "s4"])
        self.assertEqual(("s1", "s2", "s3", "s4"), split.train)
        self.assertEqual(("s5",), split.development)
        self.assertEqual(("s6",), split.held_out)
        split.validate()

    def test_rejects_source_leakage(self):
        with self.assertRaises(ContractError):
            SourceSplit(("a",), ("a",), ("b",)).validate()

    def test_threshold_uses_conservative_development_result(self):
        threshold = choose_threshold([0.5, 0.8], [0.1, 0.4])
        self.assertGreater(threshold, 0.4)
        self.assertLess(threshold, 0.5)

    def test_rejects_wrong_tensor_contract(self):
        with self.assertRaises(ContractError):
            validate_tensor_detail({"shape": TEST_CONFIG.CHANGED_TRAINING_INPUT_SHAPE,
                                    "dtype": type("d", (), {"__name__": "float32"})},
                                   TEST_CONFIG.TRAINING_INPUT_SHAPE)

    def test_training_configuration_preserves_android_frames(self):
        config = classifier_configuration()
        self.assertEqual(TEST_CONFIG.TRAINING_INPUT_SHAPE, config["input_shape"])
        self.assertEqual(32, config["hidden_units"])
        self.assertEqual(25, config["epochs"])

    def test_rejects_missing_explicit_source_session(self):
        with self.assertRaises(ContractError):
            require_source_sessions([{"name": "private.wav", "role": "speech_negative"}])

    def test_rejects_insufficient_independent_negative_sessions(self):
        with self.assertRaises(ContractError):
            grouped_source_split(["speech_session", "ambient_session"])

    def test_rejects_unpinned_backbone_hash(self):
        with self.assertRaises(ContractError):
            require_exact_sha256("not-the-approved-bytes", "approved-bytes", "mel backbone")

    def test_rejects_wrong_mel_signature(self):
        float32 = type("dtype", (), {"__name__": "float32"})
        with self.assertRaises(ContractError):
            validate_gate0_tensor_signatures(
                {"shape_signature": [-1, -1], "dtype": float32},
                {"shape_signature": [-1, 1, -1, 64], "dtype": float32},
                {"shape": [1, 76, 32, 1], "dtype": float32},
                {"shape": [1, 1, 1, 96], "dtype": float32},
            )


if __name__ == "__main__":
    unittest.main()
