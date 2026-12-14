"""The synthetic smoke fixture configuration: its values, its selection and each refusal of its validation."""

import unittest

from ..prepared_runtime.contract import ContractError
from ..prepared_runtime.fixture_configuration import (
    fixture_configuration,
    fixture_document,
    select_fixture_configuration,
    validate_fixture_configuration,
    validate_safe_leaf_name,
)
from . import synthetic_fixture_test_config as expected

REMOVE = object()
SAFE_LEAF = "synthetic fixture {} must render a safe leaf name"


def changed(path, value):
    """The valid document with the member at `path` replaced by `value` (or removed with `REMOVE`)."""
    document = fixture_document()
    parent = document
    for key in path[:-1]:
        parent = parent[key]
    if value is REMOVE:
        del parent[path[-1]]
    else:
        parent[path[-1]] = value
    return document


def refusal(path, value, message):
    return path, value, message


# Each row is one change to the valid document and the refusal it must cause, by meaning.
REFUSALS = {
    "extra root member": refusal(("unexpected",), 1, "synthetic fixture configuration has an invalid schema"),
    "missing audio": refusal(("audio",), REMOVE, "synthetic fixture configuration has an invalid schema"),
    "extra selection member": refusal(("selection", "extra"), 1, "synthetic fixture profile selection has an invalid schema"),
    "empty default profile": refusal(("selection", "default_profile"), "", "synthetic fixture default profile must be a non-empty string"),
    "default profile not configured": refusal(("selection", "default_profile"), "absent", "synthetic fixture default profile is not configured"),
    "alias to an absent profile": refusal(("selection", "profile_aliases"), {"x": "absent"}, "synthetic fixture profile aliases are invalid"),
    "no profiles": refusal(("profiles",), {}, "synthetic fixture profiles are incomplete"),
    "unnamed profile": refusal(("profiles",), {"": expected.PROFILES["standard"]}, "synthetic fixture profiles are incomplete"),
    "zero splits": refusal(("scenario", "split_count"), 0, "synthetic fixture split count must be a positive integer"),
    "other cold-run seeds": refusal(("scenario", "cold_run_seeds"), ["0"], "synthetic fixture cold-run seeds must preserve the 0/random harness pair"),
    "extra scenario member": refusal(("scenario", "extra"), 1, "synthetic fixture scenario has an invalid schema"),
    "other sample rate": refusal(("audio", "sample_rate"), 8000, "synthetic fixture audio must match the dataset PCM16 mono 16k format"),
    "other channel count": refusal(("audio", "channels"), 2, "synthetic fixture audio must match the dataset PCM16 mono 16k format"),
    "other sample width": refusal(("audio", "sample_width_bytes"), 4, "synthetic fixture audio must match the dataset PCM16 mono 16k format"),
    "zero sample rate": refusal(("audio", "sample_rate"), 0, "synthetic fixture sample rate must be a positive integer"),
    "zero duration": refusal(("audio", "duration_seconds"), 0, "synthetic fixture duration must be a positive integer"),
    "extra audio member": refusal(("audio", "extra"), 1, "synthetic fixture audio configuration has an invalid schema"),
    "zero seed base": refusal(("randomness", "seed_base"), 0, "synthetic fixture randomness seed_base must be a positive integer"),
    "boolean seed step": refusal(("randomness", "split_seed_step"), True, "synthetic fixture randomness split_seed_step must be a positive integer"),
    "missing seed offset": refusal(("randomness", "positive_seed_offset"), REMOVE, "synthetic fixture randomness has an invalid schema"),
    "zero attempts": refusal(("phrase", "attempt_count"), 0, "synthetic fixture attempt count must be a positive integer"),
    "negative phrase start": refusal(("phrase", "start_offset_seconds"), -1, "synthetic fixture phrase start offset is outside its configured range"),
    "negative phrase spacing": refusal(("phrase", "spacing_seconds"), -1, "synthetic fixture phrase spacing is outside its configured range"),
    "non-finite phrase duration": refusal(("phrase", "duration_seconds"), float("nan"), "synthetic fixture phrase duration is outside its configured range"),
    "empty phrase label": refusal(("phrase", "label"), "", "synthetic fixture phrase label must be a non-empty string"),
    "other phrase label": refusal(("phrase", "label"), "other_phrase", "synthetic fixture phrase label is unsupported"),
    "phrase shorter than a sample": refusal(("phrase", "duration_seconds"), 0.00001, "synthetic fixture phrase duration must map to whole samples"),
    "phrases beyond the recording": refusal(("phrase", "attempt_count"), 100, "synthetic fixture phrase attempts exceed recording duration"),
    "phrase start between samples": refusal(("phrase", "start_offset_seconds"), 0.00001, "synthetic fixture phrase timing must map to whole samples"),
    "overlapping phrases": refusal(("phrase", "spacing_seconds"), 0.5, "synthetic fixture phrase intervals violate the dataset contract"),
    "missing metadata member": refusal(("metadata", "condition"), REMOVE, "synthetic fixture metadata has an invalid schema"),
    "empty microphone route": refusal(("metadata", "microphone_route"), "", "synthetic fixture metadata microphone_route must be a non-empty string"),
    "non-string condition": refusal(("metadata", "condition"), 5, "synthetic fixture metadata condition must be a non-empty string"),
    "fewer split names": refusal(("metadata", "split_names"), ["train", "development"], "synthetic fixture split metadata is invalid"),
    "unknown split name": refusal(("metadata", "split_names"), ["train", "development", "other"], "synthetic fixture split metadata is invalid"),
    "fewer negative roles": refusal(("metadata", "negative_roles_by_split"), ["ambient_negative"], "synthetic fixture split metadata is invalid"),
    "other positive class": refusal(("metadata", "positive_class"), "other", "synthetic fixture class metadata is invalid"),
    "other negative class": refusal(("metadata", "negative_class"), "other", "synthetic fixture class metadata is invalid"),
    "other source kind": refusal(("metadata", "source_kind"), "other", "synthetic fixture source authority metadata is invalid"),
    "other positive role": refusal(("metadata", "positive_role"), "other", "synthetic fixture source authority metadata is invalid"),
    "other manifest schema": refusal(("metadata", "manifest_schema"), "other", "synthetic fixture manifest schema is unsupported"),
    "other positive machine role": refusal(("metadata", "positive_machine_role"), "other", "synthetic fixture positive machine role is unsupported"),
    "other machine label origin": refusal(("metadata", "machine_label_origin"), "other", "synthetic fixture machine label origin is unsupported"),
    "unknown negative role": refusal(("metadata", "negative_roles_by_split"), ["ambient_negative", "speech_negative", "bogus"], "synthetic fixture negative roles are unsupported"),
    "template without the class field": refusal(("metadata", "filename_template"), "synthetic-{split_index}.wav", "synthetic fixture filename template must use all permitted expansion fields"),
    "template with an unknown field": refusal(("metadata", "filename_template"), "{split_index}-{class_name}-{other}.wav", "synthetic fixture filename template uses an unknown expansion field"),
    "template with a format spec": refusal(("metadata", "filename_template"), "{split_index:03}-{class_name}.wav", "synthetic fixture filename template does not permit conversions or format specs"),
    "template with a conversion": refusal(("metadata", "filename_template"), "{split_index!r}-{class_name}.wav", "synthetic fixture filename template does not permit conversions or format specs"),
    "template with broken braces": refusal(("metadata", "filename_template"), "{split_index-{class_name}.wav", "synthetic fixture filename template has invalid format syntax"),
    "template with a path separator": refusal(("metadata", "filename_template"), "a/{split_index}-{class_name}.wav", SAFE_LEAF.format("filename template")),
    "template with a reserved name": refusal(("metadata", "filename_template"), "CON.{split_index}{class_name}", SAFE_LEAF.format("filename template")),
    "template ending in a dot": refusal(("metadata", "filename_template"), "{split_index}{class_name}.", SAFE_LEAF.format("filename template")),
    "template beyond the length limit": refusal(("metadata", "filename_template"), "a" * 300 + "{split_index}{class_name}", "synthetic fixture filename template exceeds the template length limit"),
    "session template without the split": refusal(("metadata", "session_template"), "synthetic-group-{positive}", "synthetic fixture session template must use all permitted expansion fields"),
    "annotation name equal to a fixture name": refusal(("metadata", "machine_annotation_filename"), "SYNTHETIC-0-POSITIVE.WAV", "synthetic fixture filenames collide case-insensitively"),
    "annotation name with a path separator": refusal(("metadata", "machine_annotation_filename"), "a/b.json", SAFE_LEAF.format("machine annotation filename")),
    "profile with a missing member": refusal(("profiles", "standard", "phrase_amplitude"), REMOVE, "synthetic fixture profile standard has an invalid schema"),
    "negative noise level": refusal(("profiles", "standard", "negative_noise_std"), -1, "standard negative noise is outside its configured range"),
    "amplitude below one": refusal(("profiles", "standard", "phrase_amplitude"), 0.5, "standard phrase amplitude is outside its configured range"),
    "amplitude beyond PCM16": refusal(("profiles", "standard", "phrase_amplitude"), 40000, "synthetic fixture profile standard exceeds PCM16 range"),
    "noise beyond PCM16": refusal(("profiles", "standard", "positive_noise_std"), 40000, "synthetic fixture profile standard exceeds PCM16 range"),
    "base frequency beyond Nyquist": refusal(("profiles", "standard", "frequency_base_hz"), 9000, "synthetic fixture profile standard exceeds Nyquist frequency"),
    "frequency steps beyond Nyquist": refusal(("profiles", "standard", "frequency_step_hz"), 4000, "synthetic fixture profile standard exceeds Nyquist frequency"),
}


class FixtureDocumentTest(unittest.TestCase):
    def test_document_holds_the_recorded_values(self):
        document = fixture_document()
        for member, value in (("audio", expected.AUDIO), ("randomness", expected.RANDOMNESS), ("phrase", expected.PHRASE),
                              ("metadata", expected.METADATA), ("profiles", expected.PROFILES),
                              ("scenario", expected.SCENARIO)):
            with self.subTest(member=member):
                self.assertEqual(document[member], value)
        self.assertEqual(document["selection"], {"default_profile": expected.DEFAULT_PROFILE,
                                                 "profile_aliases": {expected.PROFILE_ALIAS: expected.ALIASED_PROFILE}})

    def test_document_has_no_member_that_is_not_generation_or_selection_input(self):
        self.assertEqual(set(fixture_document()),
                         {"audio", "randomness", "phrase", "metadata", "profiles", "selection", "scenario"})

    def test_a_caller_cannot_change_the_constants_through_the_document(self):
        document = fixture_document()
        document["profiles"]["standard"]["phrase_amplitude"] = 1
        document["metadata"]["split_names"].append("other")
        self.assertEqual(fixture_document()["profiles"], expected.PROFILES)
        self.assertEqual(fixture_document()["metadata"]["split_names"], expected.METADATA["split_names"])

    def test_the_valid_document_is_accepted_unchanged(self):
        self.assertEqual(validate_fixture_configuration(fixture_document()), fixture_document())

    def test_templates_render_the_recorded_names(self):
        metadata = fixture_document()["metadata"]
        names, sessions = [], []
        for index in range(len(metadata["split_names"])):
            for positive in (True, False):
                class_name = metadata["positive_class"] if positive else metadata["negative_class"]
                names.append(metadata["filename_template"].format(split_index=index, class_name=class_name))
                sessions.append(metadata["session_template"].format(split_index=index, positive=positive))
        self.assertEqual(names, expected.RENDERED_FILE_NAMES)
        self.assertEqual(sessions, expected.RENDERED_SESSIONS)


class FixtureSelectionTest(unittest.TestCase):
    def test_the_default_profile_is_selected_without_an_argument(self):
        selected = fixture_configuration()
        self.assertEqual(selected["profile"], expected.DEFAULT_PROFILE)
        self.assertEqual(selected["parameters"], expected.PROFILES[expected.DEFAULT_PROFILE])

    def test_each_profile_is_selected_by_name(self):
        for name, parameters in expected.PROFILES.items():
            with self.subTest(profile=name):
                selected = fixture_configuration(profile=name)
                self.assertEqual((selected["profile"], selected["parameters"]), (name, parameters))

    def test_an_alias_selects_its_profile(self):
        selected = fixture_configuration(alias=expected.PROFILE_ALIAS)
        self.assertEqual(selected["profile"], expected.ALIASED_PROFILE)
        self.assertEqual(selected["parameters"], expected.PROFILES[expected.ALIASED_PROFILE])

    def test_selection_carries_the_generation_inputs_and_the_scenario(self):
        selected = fixture_configuration()
        self.assertEqual(selected["generation"], {"audio": expected.AUDIO, "randomness": expected.RANDOMNESS,
                                                  "phrase": expected.PHRASE, "metadata": expected.METADATA})
        self.assertEqual(selected["scenario"], expected.SCENARIO)

    def test_profile_identity_differs_between_profiles_and_repeats_for_one(self):
        first, second = (fixture_configuration(profile=name)["profile_config_sha256"] for name in expected.PROFILES)
        self.assertNotEqual(first, second)
        self.assertEqual(first, fixture_configuration(profile=expected.DEFAULT_PROFILE)["profile_config_sha256"])

    def test_selection_refusals(self):
        cases = {
            "unknown profile": ({"profile": "absent"}, "unknown synthetic fixture profile: absent"),
            "unknown alias": ({"alias": "absent"}, "synthetic fixture profile alias is not configured"),
            "profile and alias": ({"profile": expected.DEFAULT_PROFILE, "alias": expected.PROFILE_ALIAS},
                                  "synthetic fixture profile selection is ambiguous"),
        }
        for name, (arguments, message) in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(ContractError, f"^{message}$"):
                fixture_configuration(**arguments)

    def test_selection_refuses_an_incomplete_document(self):
        document = fixture_document()
        document["selection"] = []
        with self.assertRaisesRegex(ContractError, "^synthetic fixture configuration selection is incomplete$"):
            select_fixture_configuration(document)


class FixtureValidationTest(unittest.TestCase):
    def test_each_change_to_the_valid_document_is_refused_by_meaning(self):
        for name, (path, value, message) in REFUSALS.items():
            with self.subTest(case=name), self.assertRaises(ContractError) as caught:
                validate_fixture_configuration(changed(path, value))
            self.assertEqual(str(caught.exception), message)

    def test_a_configured_leaf_name_that_is_not_a_string_is_refused(self):
        with self.assertRaisesRegex(ContractError, "^output name must be a string$"):
            validate_safe_leaf_name(5, "output name")


if __name__ == "__main__":
    unittest.main()
