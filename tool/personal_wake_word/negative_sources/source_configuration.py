"""Load and validate the configuration of the public negative importers.

The file holds what the owner or the environment sets differently: source endpoints and revisions,
the split each published group goes to, how many tracks a held-out set gets and the target levels of
each negative kind. Code owns the rest (licence rules, record layout, refusal bounds) and reads
nothing from here without validating it first.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA = "public-negative-sources"
VERSION = 1
# Split names of the intake registry; the last one ("final") is the test split.
SPLITS = ("train", "development", "final")
LEVEL_MEASURES = ("rms", "peak")
# Negative kinds a public source can produce (`intake.typed_metadata.NEGATIVE_KINDS` holds the full list).
LEVELLED_KINDS = ("speech", "keyboard", "mouse", "knock_tap", "music")
# Largest target level: a record is never normalized above this, so a target cannot ask for clipping.
MAXIMUM_TARGET_DBFS = -3.0
SECTIONS = ("fleurs_polish", "esc50", "licensed_music")
# Publishers a public background recording may come from: the provider of its catalog row (`background_import`).
PUBLIC_BACKGROUND_PROVIDERS = ("ace", "eigenscape", "freesound")


class ConfigurationError(ValueError):
    """A stable, sanitized refusal of a configuration document."""


def _require(condition, reason):
    if not condition:
        raise ConfigurationError(reason)


def _text(value):
    return type(value) is str and bool(value.strip())


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _positive_int(value):
    return type(value) is int and value > 0


def _members(document, names, reason):
    _require(type(document) is dict and set(document) == set(names), reason)


def _validate_levels(levels):
    _require(type(levels) is dict and set(levels) == set(LEVELLED_KINDS), "levels_kinds")
    for kind, level in levels.items():
        _members(level, ("measure", "targets_dbfs"), f"levels_members:{kind}")
        _require(level["measure"] in LEVEL_MEASURES, f"levels_measure:{kind}")
        targets = level["targets_dbfs"]
        _require(type(targets) is list and targets and len(set(targets)) == len(targets), f"levels_targets:{kind}")
        _require(all(_number(target) and target <= MAXIMUM_TARGET_DBFS for target in targets), f"levels_range:{kind}")


def _validate_fleurs(section):
    _members(section, ("file_base_url", "tree_api_url", "revision", "language_directory", "splits", "dropped_splits"),
             "fleurs_members")
    _require(all(_text(section[name]) for name in ("file_base_url", "tree_api_url", "revision", "language_directory")),
             "fleurs_text")
    splits = section["splits"]
    _require(type(splits) is dict and bool(splits) and all(_text(name) and value in SPLITS
                                                           for name, value in splits.items()), "fleurs_splits")
    dropped = section["dropped_splits"]
    _require(type(dropped) is list and all(_text(name) for name in dropped) and not set(dropped) & set(splits),
             "fleurs_dropped_splits")
    _require("train" in splits.values(), "fleurs_train_split")


def _validate_esc50(section):
    _members(section, ("raw_base_url", "commit", "categories", "fold_splits", "excluded_clip_licences"),
             "esc50_members")
    _require(_text(section["raw_base_url"]) and _text(section["commit"]), "esc50_text")
    categories = section["categories"]
    _require(type(categories) is dict and bool(categories)
             and all(_text(name) and kind in LEVELLED_KINDS for name, kind in categories.items()), "esc50_categories")
    folds = section["fold_splits"]
    _require(type(folds) is dict and bool(folds) and all(_text(fold) and split in SPLITS
                                                         for fold, split in folds.items()), "esc50_fold_splits")
    _require("train" in folds.values(), "esc50_train_split")
    excluded = section["excluded_clip_licences"]
    _require(type(excluded) is list and all(_text(name) for name in excluded), "esc50_excluded_licences")


def _validate_music(section):
    _members(section, ("archive_url", "archive_directory", "metadata_url", "subsets", "split_names",
                       "tracks_per_split", "max_tracks_per_artist", "excluded_genres", "excluded_file_prefixes",
                       "page_request_interval_seconds"), "music_members")
    _require(all(_text(section[name]) for name in ("archive_url", "archive_directory", "metadata_url")), "music_text")
    for name in ("subsets", "excluded_genres", "excluded_file_prefixes"):
        _require(type(section[name]) is list and all(_text(value) for value in section[name]), f"music_{name}")
    _require(bool(section["subsets"]), "music_subsets")
    names = section["split_names"]
    _require(type(names) is dict and bool(names) and all(_text(name) and split in SPLITS
                                                         for name, split in names.items()), "music_split_names")
    counts = section["tracks_per_split"]
    _require(type(counts) is dict and set(counts) == set(names.values())
             and all(_positive_int(count) for count in counts.values()), "music_tracks_per_split")
    _require(_positive_int(section["max_tracks_per_artist"]), "music_max_tracks_per_artist")
    interval = section["page_request_interval_seconds"]
    _require(_number(interval) and interval >= 0, "music_page_request_interval")


def validate_configuration(document) -> dict:
    """Return the document when it is complete and consistent, else raise `ConfigurationError`."""
    _members(document, ("schema", "version", "normalization_policy", "selection_seed", "levels", *SECTIONS),
             "configuration_members")
    _require(document["schema"] == SCHEMA and document["version"] == VERSION, "configuration_version")
    _require(_text(document["normalization_policy"]), "normalization_policy")
    _require(type(document["selection_seed"]) is int, "selection_seed")
    _validate_levels(document["levels"])
    _validate_fleurs(document["fleurs_polish"])
    _validate_esc50(document["esc50"])
    _validate_music(document["licensed_music"])
    return document


def load_configuration(path: Path) -> dict:
    """Read, parse and validate a configuration file (UTF-8, no duplicate or non-finite members)."""
    def reject_duplicates(pairs):
        keys = [key for key, _ in pairs]
        _require(len(keys) == len(set(keys)), "configuration_duplicate_member")
        return dict(pairs)

    def reject_constant(name):
        raise ConfigurationError("configuration_nonfinite")

    try:
        text = Path(path).read_text(encoding="utf-8-sig")
        document = json.loads(text, object_pairs_hook=reject_duplicates, parse_constant=reject_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ConfigurationError("configuration_unreadable") from error
    return validate_configuration(document)
