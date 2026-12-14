"""Sampler and schedule values of a TRAIN run, and the one rule for which sampler statuses may train.

The owner tunes these values between runs and keeps them in `manifests/training-sampler.json`
(status `owner_accepted`); an experiment keeps its own file of the same shape outside the
repository (status `experiment`). The file holds the class and negative category masses, optionally
the phrase-end band shares of some categories (`phrase_end_band_shares`), the draws per epoch, the
draw seed, the batch size, the learning rate and, for each named run, its epochs and optionally the
seeds of a seed sequence. This module loads and validates the file and gives it the
shape the run configuration expects. It supplies no value of its own; the closed members of the
run configuration (policy, draw algorithm, order) are fixed by the trainer and are constants here.
The run configuration carries the values, so an experiment file never has to exist on the VM.
"""

import math
from pathlib import Path

from .class_balance import validate_class_masses
from .intake.profile import parse_metadata, require
from .phrase_end_band import SHARES_MEMBER, WINDOW_CHOICE, validate_band_shares
from .prepared_runtime.sampler_status import ACCEPTED_STATUS

SETTINGS_PATH = Path(__file__).resolve().parent / "manifests" / "training-sampler.json"
SETTINGS_BYTES = 64 * 1024
SETTINGS_REASON = "sampler_settings_schema"
RUN_REASON = "sampler_settings_run"

SETTINGS_VERSION = 2
POLICY = "balanced_classes"
EXPERIMENT_STATUS = "experiment"
TRAINING_STATUSES = frozenset({ACCEPTED_STATUS, EXPERIMENT_STATUS})
WINDOW_NORMALIZATION = "record_mass_divided_by_all_eligible_windows"
SCHEDULE_ORDER = "class_record_window_draw"
DRAW_MEMBERS = {"algorithm": "class_record_window_v1", "record_choice": "uniform_within_class",
                "window_choice": "uniform_eligible", "replacement": True, "bit_generator": "PCG64",
                "sample_weight": "inverse_epoch_draw_count",
                "execution_choices_status": "implementation_proposal"}


def sampler_status_trains(status):
    """Whether a sampler of this status may drive a fit-authorized personal training run.

    The single place that decides it: the settings file, the run configuration, the plans and the
    sample route all ask here. Which statuses may be installed on the phone is
    `prepared_runtime.sampler_status.sampler_status_installable`, asked by head export.
    """
    return status in TRAINING_STATUSES


def _closed(value, members, optional=()):
    require(type(value) is dict and set(members) <= set(value) <= set(members) | set(optional),
            SETTINGS_REASON)


def _integer(value, minimum):
    require(type(value) is int and value >= minimum, SETTINGS_REASON)


def validate_sampler_settings(document):
    """Closed members, types, relations and the owner's acceptance; returns the document."""
    _closed(document, {"version", "sampler", "schedule", "runs"})
    require(document["version"] == SETTINGS_VERSION, SETTINGS_REASON)
    sampler = document["sampler"]
    _closed(sampler, {"status", "positive_mass", "negative_mass", "negative_category_masses",
                      "draws_per_epoch", "seed"}, optional={SHARES_MEMBER})
    require(sampler_status_trains(sampler["status"]), SETTINGS_REASON)
    # The issued route draws by category: the category masses are required and add up to the
    # negative mass (`validate_class_masses` also checks every kind is a known negative kind).
    require(type(sampler["negative_category_masses"]) is dict, SETTINGS_REASON)
    validate_class_masses(sampler, SETTINGS_REASON)
    validate_band_shares(sampler, SETTINGS_REASON)
    _integer(sampler["draws_per_epoch"], 1)
    _integer(sampler["seed"], 0)
    schedule = document["schedule"]
    _closed(schedule, {"batch_size", "learning_rate"})
    _integer(schedule["batch_size"], 1)
    rate = schedule["learning_rate"]
    require(type(rate) in (int, float) and math.isfinite(rate) and rate > 0, SETTINGS_REASON)
    runs = document["runs"]
    require(type(runs) is dict and bool(runs), SETTINGS_REASON)
    for name, run in runs.items():
        require(type(name) is str and bool(name.strip()), SETTINGS_REASON)
        _closed(run, {"epochs"}, optional={"seeds"})
        _integer(run["epochs"], 1)
        if "seeds" in run:
            seeds = run["seeds"]
            require(type(seeds) is list and bool(seeds), SETTINGS_REASON)
            for seed in seeds:
                _integer(seed, 0)
            require(len(seeds) == len(set(seeds)), SETTINGS_REASON)
    return document


def load_sampler_settings(path=SETTINGS_PATH):
    """Read and validate the settings file."""
    return validate_sampler_settings(parse_metadata(Path(path).read_bytes(), SETTINGS_BYTES))


def run_seeds(settings, run):
    """The seeds of the named run: its own list, or the sampler's single draw seed."""
    validate_sampler_settings(settings)
    require(run in settings["runs"], RUN_REASON)
    return list(settings["runs"][run].get("seeds", [settings["sampler"]["seed"]]))


def run_members(settings, run):
    """The `sampler` and `schedule` members of a run configuration for the named run."""
    validate_sampler_settings(settings)
    require(run in settings["runs"], RUN_REASON)
    sampler = settings["sampler"]
    members = {"status": sampler["status"], "policy": POLICY,
               "window_normalization": WINDOW_NORMALIZATION,
               "positive_mass": sampler["positive_mass"],
               "negative_mass": sampler["negative_mass"], "record_masses": {},
               "negative_category_masses": dict(sampler["negative_category_masses"]),
               "draw": {**DRAW_MEMBERS, "seed": sampler["seed"],
                        "draws_per_epoch": sampler["draws_per_epoch"]}}
    if SHARES_MEMBER in sampler:
        members[SHARES_MEMBER] = dict(sampler[SHARES_MEMBER])
        members["draw"]["window_choice"] = WINDOW_CHOICE
    return {"sampler": members,
            "schedule": {"batch_size": settings["schedule"]["batch_size"],
                         "epochs": settings["runs"][run]["epochs"], "order": SCHEDULE_ORDER,
                         "learning_rate": settings["schedule"]["learning_rate"]}}
