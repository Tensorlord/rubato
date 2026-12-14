"""Validate all runtime policy before source discovery or output effects."""
from pathlib import Path

import jsonschema
from jsonschema.validators import extend

from tool.personal_wake_word.intake.profile import load_profile
from tool.personal_wake_word.intake.typed_metadata import CLEAN_BACKGROUND

from .channel_holdout import validate_holdout
from .channel_rows import validate_channel_configuration
from .custody import parse_json, safe_path
from .foreground_level import SETTING as FOREGROUND_LEVEL, validate_foreground_level


def level_token(level_dbfs):
    """Spelling of a grid level inside record identifiers."""
    return format(level_dbfs, ".1f") + "dbfs"


# The members that describe one context at the top level of a configuration; a `contexts` list replaces them.
TOP_LEVEL_CONTEXT_MEMBERS = ("background_levels_dbfs", "background_pairing", "negative_rendering", "channel_policy")
# How `negative_rendering.level_assignment` assigns levels to the renderings of a clip (`background_contexts`).
RANKED_ASSIGNMENT = "ranked"


def _validate_clean_context(context):
    """A clean context has no background recording, so nothing to level, draw or render alone.

    It holds both classes (`clean_context_without_negatives` otherwise) and renders each negative clip once per
    kind: a second rendering would have the same bytes.
    """
    name = context["id"]
    for member, refusal in (("levels_dbfs", "clean_context_with_levels"),
                            ("background_pairing", "clean_context_with_pairing")):
        if member in context:
            raise ValueError(refusal + ": " + name)
    if context["backgrounds"] != [CLEAN_BACKGROUND]:
        raise ValueError("clean_context_mixes_backgrounds: " + name)
    rendering = context.get("negative_rendering")
    if rendering is None:
        raise ValueError("clean_context_without_negatives: " + name)
    if "level_assignment" in rendering:
        raise ValueError("clean_context_with_levels: " + name + ": level_assignment")
    if rendering["background_only"]:
        raise ValueError("clean_context_background_only: " + name)
    for kind, count in rendering["rows_per_clip"].items():
        if count != 1:
            raise ValueError("clean_context_rows_per_clip_above_one: " + name + ": " + kind)


def _validate_leveled_context(context):
    """A context over background recordings has levels, draws per level and, for its negatives, a level assignment."""
    name = context["id"]
    for member in ("levels_dbfs", "background_pairing"):
        if member not in context:
            raise ValueError("context_%s_required: %s" % ("levels" if member == "levels_dbfs" else "pairing", name))
    if "negative_rendering" not in context:
        # Every context holds both classes; a class that only one side of the data has is a cue for the head.
        raise ValueError("context_without_negatives: " + name)
    if "level_assignment" not in context["negative_rendering"]:
        raise ValueError("context_level_assignment_required: " + name)
    levels = context["levels_dbfs"]
    if len({level_token(level) for level in levels}) != len(levels):
        raise ValueError("background_levels_not_distinct: " + name)
    for kind, count in context["negative_rendering"]["rows_per_clip"].items():
        # With ranked levels a clip meets each level at most once; hashed levels let it meet one more than once.
        if count > len(levels) and context["negative_rendering"]["level_assignment"] == RANKED_ASSIGNMENT:
            raise ValueError("negative_rows_per_clip_above_levels: " + name + ": " + kind)


def validate_contexts(config):
    """Refuse a `contexts` list that mixes with the top-level members, repeats an id or a kind, or has a bad grid.

    A context names either background kinds with their levels or `clean` with none: a clean context with a level
    is refused, and so is a context over recordings without one.
    """
    mixed = [name for name in TOP_LEVEL_CONTEXT_MEMBERS if name in config]
    if mixed:
        raise ValueError("contexts_replace_top_level_members: " + ", ".join(mixed))
    identifiers = [context["id"] for context in config["contexts"]]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("context_ids_not_distinct")
    # A background belongs to one context, which keeps a row's id (foreground, background, level) unique.
    owner = {}
    for context in config["contexts"]:
        for kind in context["backgrounds"]:
            if owner.setdefault(kind, context["id"]) != context["id"]:
                raise ValueError("context_backgrounds_overlap: " + kind + ": " + owner[kind] + ", " + context["id"])
        if CLEAN_BACKGROUND in context["backgrounds"]:
            _validate_clean_context(context)
        else:
            _validate_leveled_context(context)


def configured_levels(config):
    """Every grid level the configuration renders at, once, in order of first appearance."""
    if "contexts" not in config:
        return list(config["background_levels_dbfs"])
    return list(dict.fromkeys(level for context in config["contexts"] for level in context.get("levels_dbfs", ())))


def validate_runtime(config):
    schema = parse_json(Path(__file__).with_name("runtime.schema.json").read_bytes())
    try:
        # Worker/frame/capacity fields bind to exact runtime integers. JSON
        # Schema's default integral-float admission is too broad at this seam.
        checker = jsonschema.Draft202012Validator.TYPE_CHECKER.redefine(
            "integer", lambda validator, value: type(value) is int)
        extend(jsonschema.Draft202012Validator, type_checker=checker)(schema).validate(config)
    except jsonschema.ValidationError as error:
        raise ValueError("invalid_runtime_config: " + error.json_path) from error
    limits = config["limits"]
    if limits["inflight"] < limits["workers"]:
        raise ValueError("inflight_below_workers")
    if "contexts" in config:
        validate_contexts(config)
    else:
        levels = config["background_levels_dbfs"]
        if len({level_token(level) for level in levels}) != len(levels):
            raise ValueError("background_levels_not_distinct")
        for kind, count in config.get("negative_rendering", {}).get("rows_per_clip", {}).items():
            # A clip meets each level at most once, so it cannot have more rows than the grid has levels.
            if count > len(levels):
                raise ValueError("negative_rows_per_clip_above_levels: " + kind)
    if FOREGROUND_LEVEL in config:
        validate_foreground_level(config[FOREGROUND_LEVEL])
    validate_channel_configuration(config)
    validate_holdout(config)
    sources = [entry["id"] for entry in config.get("excluded_sources", [])]
    if len(set(sources)) != len(sources):
        raise ValueError("excluded_sources_not_distinct")
    for field in ("output_root", "source_config", "selection_profile"):
        safe_path(config[field])
    safe_path(config["input_profile"]["path"])
    for binding in config["live_authorities"]:
        safe_path(binding["path"])
    if "extends" in config:
        extends = config["extends"]
        for member in ("base_root", "base_ledger", "base_registry"):
            if member in extends:
                safe_path(extends[member])
        base, output = safe_path(extends["base_root"]), safe_path(config["output_root"])
        if base == output:
            raise ValueError("extends_base_is_output_root")
        # A part written inside its base would add files to a set that is read and never written; a base inside the part's
        # root would be taken for its own output.
        if output.is_relative_to(base) or base.is_relative_to(output):
            raise ValueError("extends_output_root_overlaps_base")
    return config


def load_runtime(path):
    return validate_runtime(parse_json(safe_path(str(path)).read_bytes()))


def context_frames(config):
    """Samples of real background each side of a positive, derived from the input profile.

    The classifier input spans the profile's windows plus its conservative extra hops and the
    steady frontend input; the intake profile owns that arithmetic as the zero padding of its
    isolated representation, so the continuous representation needs the same length.
    """
    selected = config["input_profile"]
    return load_profile(selected["path"], selected["identity"]).padding
