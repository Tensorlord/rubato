"""The owner-accepted sampler and schedule values: shipped file, validation and run members.

Expected values are those of the accepted sampler configuration, written down here
independently of the shipped file and of the code under test.
"""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from ..class_balance import draw_probabilities, draw_strata
from ..intake.profile import IntakeError
from ..intake.typed_metadata import NEGATIVE_KINDS
from ..sampler_settings import (SETTINGS_PATH, load_sampler_settings, run_members, run_seeds,
                                sampler_status_trains, validate_sampler_settings)

ACCEPTED_CATEGORY_MASSES = {"speech": 0.23, "near_miss": 0.10, "music": 0.08, "background_only": 0.05,
                            "gym": 0.05, "street6": 0.03, "quiet_room": 0.05, "keyboard": 0.03,
                            "mouse": 0.04, "knock_tap": 0.02, "digital_silence": 0.02}
DELETE = object()


def valid_settings():
    """A small valid case; each negative case changes one member of it."""
    return {"version": 2,
            "sampler": {"status": "owner_accepted", "positive_mass": 0.4, "negative_mass": 0.6,
                        "negative_category_masses": {"keyboard": 0.2, "music": 0.4},
                        "draws_per_epoch": 1000, "seed": 3},
            "schedule": {"batch_size": 8, "learning_rate": 0.01},
            "runs": {"full": {"epochs": 5}, "short": {"epochs": 2}}}


def changed(path, value):
    document = valid_settings()
    target = document
    for key in path[:-1]:
        target = target[key]
    if value is DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return document


REFUSED = {
    "version": (["version"], 3),
    "version_before_seeds": (["version"], 1),
    "extra_member": (["extra"], 1),
    "missing_runs": (["runs"], DELETE),
    "status_unresolved": (["sampler", "status"], "unresolved"),
    "status_technical_qualification": (["sampler", "status"], "technical_qualification"),
    "status_unknown": (["sampler", "status"], "approved"),
    "status_not_text": (["sampler", "status"], None),
    "positive_mass_zero": (["sampler", "positive_mass"], 0),
    "negative_mass_text": (["sampler", "negative_mass"], "0.6"),
    "negative_mass_not_finite": (["sampler", "negative_mass"], float("inf")),
    "categories_missing": (["sampler", "negative_category_masses"], DELETE),
    "categories_empty": (["sampler", "negative_category_masses"], {}),
    "categories_not_summing": (["sampler", "negative_category_masses"], {"keyboard": 0.2, "music": 0.3}),
    "category_unknown_kind": (["sampler", "negative_category_masses"], {"keyboard": 0.2, "birdsong": 0.4}),
    "category_mass_zero": (["sampler", "negative_category_masses"], {"keyboard": 0.0, "music": 0.6}),
    "draws_zero": (["sampler", "draws_per_epoch"], 0),
    "draws_fraction": (["sampler", "draws_per_epoch"], 1000.5),
    "seed_negative": (["sampler", "seed"], -1),
    "seed_boolean": (["sampler", "seed"], True),
    "batch_zero": (["schedule", "batch_size"], 0),
    "rate_zero": (["schedule", "learning_rate"], 0),
    "rate_not_finite": (["schedule", "learning_rate"], float("nan")),
    "runs_empty": (["runs"], {}),
    "run_without_epochs": (["runs", "full"], {}),
    "run_epochs_zero": (["runs", "full"], {"epochs": 0}),
    "run_extra_member": (["runs", "full"], {"epochs": 3, "draws": 1}),
    "seeds_empty": (["runs", "full"], {"epochs": 3, "seeds": []}),
    "seeds_duplicate": (["runs", "full"], {"epochs": 3, "seeds": [4, 7, 4]}),
    "seeds_not_a_list": (["runs", "full"], {"epochs": 3, "seeds": 4}),
    "seeds_negative": (["runs", "full"], {"epochs": 3, "seeds": [4, -1]}),
    "seeds_boolean": (["runs", "full"], {"epochs": 3, "seeds": [True]}),
    "seeds_fraction": (["runs", "full"], {"epochs": 3, "seeds": [1.5]}),
    "seeds_text": (["runs", "full"], {"epochs": 3, "seeds": ["4"]}),
    "band_share_zero": (["sampler", "phrase_end_band_shares"], {"keyboard": 0}),
    "band_share_one": (["sampler", "phrase_end_band_shares"], {"keyboard": 1}),
    "band_share_text": (["sampler", "phrase_end_band_shares"], {"keyboard": "0.5"}),
    "band_kind_without_category": (["sampler", "phrase_end_band_shares"], {"near_miss": 0.5}),
    "band_empty": (["sampler", "phrase_end_band_shares"], {}),
    "band_not_an_object": (["sampler", "phrase_end_band_shares"], 0.5),
}


class SamplerSettingsTests(unittest.TestCase):
    def test_shipped_settings_hold_the_owner_accepted_values(self):
        settings = load_sampler_settings()
        self.assertEqual(SETTINGS_PATH.name, "training-sampler.json")
        sampler = settings["sampler"]
        self.assertEqual((sampler["status"], sampler["positive_mass"], sampler["negative_mass"],
                          sampler["draws_per_epoch"]), ("owner_accepted", 0.30, 0.70, 400000))
        self.assertEqual(sampler["negative_category_masses"], ACCEPTED_CATEGORY_MASSES)
        self.assertEqual(settings["schedule"], {"batch_size": 64, "learning_rate": 0.001})
        self.assertEqual({name: run["epochs"] for name, run in settings["runs"].items()},
                         {"full": 12, "comparison": 4, "trial": 2})

    def test_every_negative_kind_has_a_mass(self):
        self.assertEqual(set(load_sampler_settings()["sampler"]["negative_category_masses"]),
                         set(NEGATIVE_KINDS))

    def test_the_tracked_default_is_owner_accepted_and_keeps_its_run_configuration_members(self):
        # The accepted values, written down here and not read from the shipped file: the members the
        # run configuration received before seeds and experiments existed, serialised byte for byte.
        expected = json.dumps({"sampler": {
            "status": "owner_accepted", "policy": "balanced_classes",
            "window_normalization": "record_mass_divided_by_all_eligible_windows",
            "positive_mass": 0.30, "negative_mass": 0.70, "record_masses": {},
            "negative_category_masses": ACCEPTED_CATEGORY_MASSES,
            "draw": {"algorithm": "class_record_window_v1", "record_choice": "uniform_within_class",
                     "window_choice": "uniform_eligible", "replacement": True, "bit_generator": "PCG64",
                     "sample_weight": "inverse_epoch_draw_count",
                     "execution_choices_status": "implementation_proposal",
                     "seed": 0, "draws_per_epoch": 400000}},
            "schedule": {"batch_size": 64, "epochs": 12, "order": "class_record_window_draw",
                         "learning_rate": 0.001}}, indent=1)
        self.assertEqual(json.dumps(run_members(load_sampler_settings(), "full"), indent=1), expected)

    def test_run_members_are_the_sampler_and_schedule_of_a_run_configuration(self):
        settings = load_sampler_settings()
        full = run_members(settings, "full")
        self.assertEqual(full["schedule"], {"batch_size": 64, "epochs": 12,
                                            "order": "class_record_window_draw", "learning_rate": 0.001})
        self.assertEqual(run_members(settings, "comparison")["schedule"]["epochs"], 4)
        sampler = full["sampler"]
        self.assertEqual((sampler["status"], sampler["policy"], sampler["record_masses"]),
                         ("owner_accepted", "balanced_classes", {}))
        self.assertEqual(sampler["negative_category_masses"], ACCEPTED_CATEGORY_MASSES)
        self.assertEqual(sampler["draw"], {
            "algorithm": "class_record_window_v1", "record_choice": "uniform_within_class",
            "window_choice": "uniform_eligible", "replacement": True, "bit_generator": "PCG64",
            "seed": 0, "draws_per_epoch": 400000, "sample_weight": "inverse_epoch_draw_count",
            "execution_choices_status": "implementation_proposal"})

    def test_unknown_run_is_refused(self):
        with self.assertRaises(IntakeError) as raised:
            run_members(valid_settings(), "missing")
        self.assertEqual(str(raised.exception), "sampler_settings_run")

    def test_valid_case_is_accepted(self):
        self.assertEqual(validate_sampler_settings(valid_settings()), valid_settings())

    def test_each_invalid_member_is_refused(self):
        for name, (path, value) in REFUSED.items():
            with self.subTest(name):
                with self.assertRaises(IntakeError) as raised:
                    validate_sampler_settings(changed(path, value))
                self.assertEqual(str(raised.exception), "sampler_settings_schema")

    def test_loader_refuses_duplicate_members_and_reads_a_valid_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(valid_settings()).replace('"seed"', '"seed": 1, "seed"'),
                            encoding="utf-8")
            with self.assertRaises(IntakeError):
                load_sampler_settings(path)
            path.write_text(json.dumps(valid_settings()), encoding="utf-8")
            self.assertEqual(load_sampler_settings(path), valid_settings())

    def test_an_experiment_file_and_an_owner_accepted_file_are_both_accepted(self):
        for status in ("experiment", "owner_accepted"):
            with self.subTest(status=status):
                document = changed(["sampler", "status"], status)
                self.assertEqual(validate_sampler_settings(document), document)
                self.assertEqual(run_members(document, "full")["sampler"]["status"], status)

    def test_the_shared_predicate_admits_only_the_two_training_statuses(self):
        self.assertEqual({status: sampler_status_trains(status) for status in
                          ("owner_accepted", "experiment", "unresolved", "technical_qualification",
                           "approved", "", None)},
                         {"owner_accepted": True, "experiment": True, "unresolved": False,
                          "technical_qualification": False, "approved": False, "": False, None: False})

    def test_a_run_may_list_seeds_and_they_are_read_back_in_order(self):
        document = changed(["runs", "full"], {"epochs": 5, "seeds": [11, 7, 0]})
        self.assertEqual(validate_sampler_settings(document), document)
        self.assertEqual(run_seeds(document, "full"), [11, 7, 0])

    def test_a_run_without_seeds_runs_the_sampler_seed_alone(self):
        self.assertEqual(run_seeds(valid_settings(), "full"), [3])
        self.assertEqual(run_seeds(load_sampler_settings(), "full"), [0])

    def test_seeds_do_not_change_the_members_of_the_run_configuration(self):
        with_seeds = changed(["runs", "full"], {"epochs": 5, "seeds": [11, 7]})
        self.assertEqual(run_members(with_seeds, "full"), run_members(valid_settings(), "full"))

    def test_the_seeds_of_an_unknown_run_are_refused(self):
        with self.assertRaises(IntakeError) as raised:
            run_seeds(valid_settings(), "missing")
        self.assertEqual(str(raised.exception), "sampler_settings_run")

    def test_phrase_end_band_shares_travel_into_the_run_configuration_and_change_nothing_else(self):
        document = changed(["sampler", "phrase_end_band_shares"], {"music": 0.5})
        self.assertEqual(validate_sampler_settings(document), document)
        members = run_members(document, "full")
        self.assertEqual(members["sampler"].pop("phrase_end_band_shares"), {"music": 0.5})
        self.assertEqual(members["sampler"]["draw"].pop("window_choice"), "phrase_end_band_share_then_uniform")
        plain = run_members(valid_settings(), "full")
        self.assertEqual(plain["sampler"]["draw"].pop("window_choice"), "uniform_eligible")
        self.assertEqual(members, plain)

    def test_run_members_leave_their_input_unchanged(self):
        document = valid_settings()
        run_members(document, "full")["sampler"]["negative_category_masses"]["keyboard"] = 9
        self.assertEqual(document, valid_settings())


class ShippedProbabilitiesTests(unittest.TestCase):
    def test_probabilities_are_the_configured_shares_of_all_draws(self):
        shares = draw_probabilities(run_members(load_sampler_settings(), "full")["sampler"])
        self.assertAlmostEqual(shares["class_probabilities"]["positive"], 0.30)
        self.assertAlmostEqual(shares["class_probabilities"]["negative"], 0.70)
        self.assertEqual(set(shares["negative_category_probabilities"]), set(ACCEPTED_CATEGORY_MASSES))
        for kind, mass in ACCEPTED_CATEGORY_MASSES.items():
            self.assertAlmostEqual(shares["negative_category_probabilities"][kind], mass)
        self.assertAlmostEqual(sum(shares["negative_category_probabilities"].values()), 0.70)

    def test_a_dataset_with_all_eleven_kinds_is_drawn_by_the_configured_strata(self):
        sampler = run_members(load_sampler_settings(), "full")["sampler"]
        rows = [{"label": 0, "group": {"negative_kind": kind}} for kind in ACCEPTED_CATEGORY_MASSES]
        rows.append({"label": 1, "group": {}})
        strata = {(members[0]["group"].get("negative_kind") or "positive"): probability
                  for members, probability in draw_strata(sampler, rows)}
        self.assertEqual(set(strata), set(ACCEPTED_CATEGORY_MASSES) | {"positive"})
        self.assertAlmostEqual(strata["positive"], 0.30)
        self.assertAlmostEqual(strata["speech"], 0.23)
        self.assertAlmostEqual(sum(strata.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
