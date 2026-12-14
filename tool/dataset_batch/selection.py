"""Declarative membership selection over canonical prepared audio references."""
from collections import defaultdict, deque
from copy import deepcopy
import math
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from tool.dataset_batch.channel_rows import validate_channel_member
from tool.dataset_batch.custody import HELD_OUT_SPLITS, canonical, digest, parse_json, require
from tool.dataset_batch.row_attributes import validate_attributes_member
from tool.personal_wake_word.document_kinds import INTAKE_DOCUMENT_SCHEMAS, TRAIN_SPLIT
from tool.personal_wake_word.intake.typed_metadata import CLEAN_BACKGROUND, FOREGROUND_TARGET


def _document(name):
    return parse_json((Path(__file__).parent / name).read_bytes())


SPLITS = (TRAIN_SPLIT, *HELD_OUT_SPLITS)
SPLIT_NOT_SELECTED = "split_not_selected"
POSITIVE_SPLIT_NOT_SELECTED = "positive_split_not_selected"
NEGATIVE_SPLIT_NOT_SELECTED = "negative_split_not_selected"


def selected_splits(profile):
    """The splits a selection profile takes: those it names in `splits`, else the one split of the selection policy."""
    return tuple(profile["splits"]) if "splits" in profile else (_document("selection-policy.json")["split"],)


def unselected_split(row, splits):
    """Whether the row is of a split the dataset has and `splits` do not take. Any other value is not one to leave out:
    the metadata contract refuses it (`selection_split`)."""
    return row.get("split") in SPLITS and row["split"] not in splits


def leave_out_unselected_positives(positives, profile):
    """The catalogue positives of the profile's splits, and the record of those of another split."""
    splits = selected_splits(profile)
    left_out = [{"id": row["id"], "split": row["split"], "reason": POSITIVE_SPLIT_NOT_SELECTED}
                for row in sorted(positives, key=lambda value: value["id"]) if unselected_split(row, splits)]
    return [row for row in positives if not unselected_split(row, splits)], left_out


def leave_out_unselected_negatives(negatives, by_split, profile):
    """The catalogue negatives of the profile's splits, and the record of those of another split.

    Only the negatives `by_split` names (the rows of the generated negative sets) are left out for their split: any
    other negative of a split the profile does not take still refuses the plan (`selection_split`).
    """
    splits, named = selected_splits(profile), set(by_split)
    left = [row for row in negatives if row["id"] in named and unselected_split(row, splits)]
    left_ids = {row["id"] for row in left}
    record = [{"id": row["id"], "split": row["split"], "reason": NEGATIVE_SPLIT_NOT_SELECTED}
              for row in sorted(left, key=lambda value: value["id"])]
    return [row for row in negatives if row["id"] not in left_ids], record


def validate_profile(profile):
    """Validate all group choices before rows, files or render work are visited."""
    definition = _document("profile.schema.json")
    Draft202012Validator.check_schema(definition)
    try:
        Draft202012Validator(definition).validate(profile)
    except ValidationError as error:
        raise ValueError("profile_schema_validation") from error
    known = {value for value in _document("selection-policy.json")["backgrounds"] if value is not None}
    require(set(profile["backgrounds"]) <= known, "profile_background")
    exclusions = profile["exclude_voices"]
    for pair in exclusions:
        require(bool(pair["voice"].strip()), "profile_voice")
    if "sampler_groups" in profile:
        groups = profile["sampler_groups"]
        for group in groups:
            require(bool(group["name"].strip()), "sampler_name")
            for key in ("sources", "variants", "backgrounds"):
                require(set(group[key]) <= set(profile[key]), "sampler_unselected_group")
            weight = group["relative_weight"]
            require((type(weight) is int and weight > 0)
                    or (type(weight) is float and math.isfinite(weight) and weight > 0),
                    "sampler_weight")
        require(len({group["name"] for group in groups}) == len(groups), "sampler_duplicate_name")
    canonical(profile)
    return deepcopy(profile)


def _identity(value):
    # IDs use punctuation as separators. Tokens preserve 1 versus 10, unlike
    # substring matching, while recognizing case/underscore/path aliases.
    tokens = []
    token = []
    for character in value.casefold():
        if character.isalnum():
            token.append(character)
        elif token:
            tokens.append("".join(token))
            token = []
    if token:
        tokens.append("".join(token))
    return tuple(tokens)


def _identities(row):
    fields = [row["id"], row["base_id"], *row["lineage"]]
    if "aliases" in row:
        fields.extend(row["aliases"])
    return {_identity(value) for value in fields}


def _hashes(value):
    if type(value) is dict:
        for key, item in value.items():
            if key.endswith("sha256") and type(item) is str:
                yield item
            else:
                yield from _hashes(item)
    elif type(value) is list:
        for item in value:
            yield from _hashes(item)


def _revoked_ids(rows, policy):
    roots = {_identity(value) for entry in policy["revocations"] for value in entry["identities"]}
    revoked_hashes = {value for entry in policy["revocations"] for value in entry["hashes"]}
    # An identity appearing as an ancestor revokes that row and its aliases, but
    # must not revoke unrelated sibling rows sharing another ancestor.
    descendants = defaultdict(set)
    row_aliases = {}
    pending = deque()
    for row in rows:
        aliases = {_identity(row["id"]), _identity(row["base_id"])}
        if "aliases" in row:
            aliases.update(_identity(value) for value in row["aliases"])
        row_aliases[row["id"]] = aliases
        identities = _identities(row)
        for identity in identities:
            descendants[identity].add(row["id"])
        if any(identity[:len(root)] == root for root in roots for identity in identities) \
                or revoked_hashes.intersection(_hashes(row)):
            pending.append(row["id"])
    revoked = set()
    while pending:
        row_id = pending.popleft()
        if row_id in revoked:
            continue
        revoked.add(row_id)
        for alias in row_aliases[row_id]:
            pending.extend(descendants[alias] - revoked)
    return revoked


def _validate_planned_rows(rows, policy):
    require(type(rows) is list, "selection_rows")
    seen = set()
    properties = _document("profile.schema.json")["properties"]
    for row in rows:
        require(type(row) is dict, "selection_row")
        for key in ("id", "base_id", "provider", "role", "variant"):
            require(type(row.get(key)) is str and bool(row[key]), "selection_identity")
        require(row["id"] not in seen, "selection_duplicate_id")
        seen.add(row["id"])
        require(type(row.get("lineage")) is list
                and all(type(value) is str and bool(value) for value in row["lineage"]),
                "selection_lineage")
        if "aliases" in row:
            require(type(row["aliases"]) is list
                    and all(type(value) is str and bool(value) for value in row["aliases"]),
                    "selection_aliases")
        require(row["role"] in policy["roles"] and row["variant"] in policy["variants"]
                and "background" in row and row["background"] in policy["backgrounds"],
                "selection_row_kind")
        if row["role"] == "positive":
            require(row["provider"] in properties["sources"]["items"]["enum"]
                    and type(row.get("voice")) is str and bool(row["voice"]), "selection_provider_voice")
            require(row["variant"] in properties["variants"]["items"]["enum"], "selection_variant")
            require((row["variant"] == "clean" and row["background"] is None)
                    or (row["variant"] == "mixed" and row["background"] is not None),
                    "selection_background")
        else:
            require(row["variant"] == row["role"], "selection_variant")
        if "channel" in row:
            require(row["role"] != "background", "selection_channel_role")
            validate_channel_member(row)
        if "attributes" in row:
            validate_attributes_member(row)


def _resolve(rows, profile):
    profile = validate_profile(profile)
    policy = _document("selection-policy.json")
    _validate_planned_rows(rows, policy)
    revoked = _revoked_ids(rows, policy)
    splits = selected_splits(profile)
    excluded_pairs = {(pair["provider"], pair["voice"]) for pair in profile["exclude_voices"]}
    selected, excluded = [], []
    for row in sorted(rows, key=lambda value: value["id"]):
        reason = None
        if row["id"] in revoked:
            reason = "hard_content_revocation"
        elif row["role"] == "background":
            reason = "supporting_background"
        elif unselected_split(row, splits):
            reason = SPLIT_NOT_SELECTED
        elif row["role"] == "positive":
            if row["provider"] not in profile["sources"]:
                reason = "source_not_selected"
            elif (row["provider"], row["voice"]) in excluded_pairs:
                reason = "provider_voice_excluded"
            elif row["variant"] not in profile["variants"]:
                reason = "variant_not_selected"
            elif row["variant"] == "mixed" and row["background"] not in profile["backgrounds"]:
                reason = "background_not_selected"
        if reason is None:
            selected.append(row)
        else:
            excluded.append({"id": row["id"], "base_id": row["base_id"], "reason": reason})
    return selected, excluded, profile, policy


def select_rows(rows, profile):
    """Resolve the profile's splits and positive choices while retaining every negative of those splits."""
    return _resolve(rows, profile)[0]


def _sha256(value):
    # SHA-256's hexadecimal wire representation is a fixed protocol invariant.
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _validate_placement(row, audio):
    """The placement of a row with a foreground: the context on each side and every frame of the audio accounted for."""
    placement = row.get("placement")
    require(type(placement) is dict and set(placement) == {"context_frames", "leading_frames", "trailing_frames"}
            and all(type(value) is int and value >= 0 for value in placement.values())
            and placement["leading_frames"] >= placement["context_frames"]
            and placement["trailing_frames"] >= placement["context_frames"]
            and placement["leading_frames"] + row["foreground_source"]["canonical"]["frames"]
            + placement["trailing_frames"] == audio["frames"], "selection_placement")


def _validate_clean_context(row, audio):
    """A row of the clean context holds no background: no identity, no level, and the context on each side."""
    require(not any(key in row for key in ("background_id", "background_target_dbfs", "background_source")),
            "selection_clean_background")
    require(type(row.get("foreground_source")) is dict, "selection_placement")
    _validate_placement(row, audio)
    if row["variant"] == "mixed":
        samples = row["target_interval"]["samples"] if isinstance(row.get("target_interval"), dict) else None
        require(samples is not None and row["placement"]["leading_frames"] <= samples[0]
                and samples[1] + row["placement"]["trailing_frames"] <= audio["frames"], "selection_context_each_side")


def _validate_mixed_context(row, audio):
    """A mixed row names its background and level and keeps the context on each side."""
    require(type(row.get("background_id")) is str and bool(row["background_id"].strip()),
            "selection_background_identity")
    level = row.get("background_target_dbfs")
    require(type(level) in (int, float) and math.isfinite(level) and level <= 0,
            "selection_background_level")
    placement = row.get("placement")
    require(type(placement) is dict and set(placement) == {"context_frames", "leading_frames", "trailing_frames"}
            and all(type(value) is int and value >= 0 for value in placement.values()),
            "selection_placement")
    require(placement["leading_frames"] >= placement["context_frames"]
            and placement["trailing_frames"] >= placement["context_frames"],
            "selection_context_each_side")
    samples = row["target_interval"]["samples"] if isinstance(row.get("target_interval"), dict) else None
    require(samples is not None and placement["leading_frames"] <= samples[0]
            and samples[1] + placement["trailing_frames"] <= audio["frames"],
            "selection_context_each_side")


def _validate_negative_context(row, audio):
    """A negative over a background names it and its level; with a foreground it also states its placement."""
    require(type(row.get("background_id")) is str and bool(row["background_id"].strip()),
            "selection_background_identity")
    level = row.get("background_target_dbfs")
    require(type(level) in (int, float) and math.isfinite(level) and level <= 0, "selection_background_level")
    if "foreground_source" not in row:
        require("placement" not in row, "selection_placement")
        return
    _validate_placement(row, audio)


def _validate_prepared(row, policy, splits, *, pending_mix=False):
    require(row.get("split") in splits, "selection_split")
    require(row.get("status") == policy["status"] and row.get("train_admitted") is False,
            "selection_not_prepared")
    occasion = row.get("occasion")
    require(type(occasion) is dict
            and all(type(occasion.get(key)) is str and bool(occasion[key].strip())
                    for key in ("id", "authority"))
            and "recording_date" in occasion
            and (occasion["recording_date"] is None
                 or (type(occasion["recording_date"]) is str
                     and bool(occasion["recording_date"].strip()))), "selection_occasion")
    source = row.get("source")
    require(type(source) is dict and type(source.get("path")) is str
            and bool(source["path"]) and _sha256(source.get("sha256")), "selection_source_binding")
    audio = row.get("canonical")
    require(type(audio) is dict, "selection_canonical")
    for key, value in policy["canonical"].items():
        require(type(audio.get(key)) is int and audio[key] == value, "selection_canonical_format")
    require(type(audio.get("frames")) is int and audio["frames"] > 0,
            "selection_canonical_identity")
    # Only a not-yet-rendered mix has no PCM identity. Never invent a hash to
    # make planned metadata look like an already materialized audio object.
    require(_sha256(audio.get("pcm_sha256"))
            or (pending_mix and ("background_source" in row or row.get("background") == CLEAN_BACKGROUND)
                and "pcm_sha256" not in audio),
            "selection_canonical_identity")
    if FOREGROUND_TARGET in row:
        level = row[FOREGROUND_TARGET]
        require("foreground_source" in row and type(level) in (int, float) and math.isfinite(level) and level <= 0,
                "selection_foreground_level")
    if row.get("background") == CLEAN_BACKGROUND:
        _validate_clean_context(row, audio)
    elif row["variant"] == "mixed":
        _validate_mixed_context(row, audio)
    elif "background_source" in row:
        _validate_negative_context(row, audio)
    require("target_interval" in row, "selection_target_interval")
    interval = row["target_interval"]
    require(row["role"] != "positive" or interval is not None, "positive_target_interval_missing: " + row["id"])
    if row["role"] == "negative":
        require(interval is None, "selection_negative_target")
    else:
        require(type(interval) is dict and type(interval.get("authority")) is str
                and bool(interval["authority"]) and type(interval.get("verified")) is bool,
                "selection_interval_authority")
        samples = interval.get("samples")
        require(type(samples) is list and len(samples) == 2
                and all(type(value) is int for value in samples)
                and 0 <= samples[0] < samples[1] <= audio["frames"], "selection_interval_bounds")
        if "sample_rate_hz" in interval:
            require(type(interval["sample_rate_hz"]) is int
                    and interval["sample_rate_hz"] == audio["sample_rate_hz"],
                    "selection_interval_clock")
        if "uncertain_context_intervals" in interval:
            context = interval["uncertain_context_intervals"]
            require(type(context) is list and all(
                type(part) is list and len(part) == 2
                and all(type(value) is int for value in part)
                and 0 <= part[0] < part[1] <= audio["frames"] for part in context),
                "selection_context_bounds")


def _validate_manifest_contract(recipe, authority_bindings):
    require(type(recipe) is dict and bool(recipe), "selection_recipe")
    require(type(authority_bindings) in (dict, list) and bool(authority_bindings), "selection_authority")
    canonical(recipe)
    canonical(authority_bindings)


def validate_preparation_rows(rows, splits=None):
    """Validate planned final-row metadata before any audio/journal effects.

    `splits` are the splits a row may belong to; without them the one split of the selection policy. Mixed PCM hashes
    are the sole deferred final-manifest field, because those bytes do not exist until rendering. All other final
    metadata uses the same validator as completed manifests.
    """
    policy = _document("selection-policy.json")
    _validate_planned_rows(rows, policy)
    for row in rows:
        _validate_prepared(row, policy, splits or (policy["split"],), pending_mix=True)
    canonical(rows)


def validate_preparation_plan(rows, profile, recipe, authority_bindings):
    """Resolve and qualify every selected row and its manifest contract."""
    items, _, profile, _ = _resolve(rows, profile)
    _validate_manifest_contract(recipe, authority_bindings)
    validate_preparation_rows(items, selected_splits(profile))
    return items


def _sampler_contract(items, profile):
    groups = []
    if "sampler_groups" in profile:
        for group in profile["sampler_groups"]:
            members = [row["id"] for row in items
                       if row["role"] == "positive" and row["provider"] in group["sources"]
                       and row["variant"] in group["variants"]
                       and (row["variant"] == "clean" or row["background"] in group["backgrounds"])]
            groups.append({**deepcopy(group), "item_ids": members})
    return {"status": "declared_preparation_only" if groups else "unresolved_owner_weights",
            "groups": groups, "train_admitted": False}


def build_selection_manifest(rows, profile, recipe, authority_bindings, carried_excluded=()):
    """Bind selected canonical objects without admitting them to a trainer.

    `carried_excluded` are the exclusion records (`id`, `base_id`, `reason`) of rows that are not among `rows`, which a set
    composed of parts keeps from each part's manifest; without them the manifest lists the exclusions of `rows` only.
    """
    items, excluded, profile, policy = _resolve(rows, profile)
    excluded = sorted([*excluded, *carried_excluded], key=lambda record: record["id"])
    _validate_manifest_contract(recipe, authority_bindings)
    splits = selected_splits(profile)
    for row in items:
        _validate_prepared(row, policy, splits)
    items = deepcopy(items)
    by_source = defaultdict(int)
    counts = {"clean": 0, "mixed": 0, "negative": 0, "total": len(items)}
    for row in items:
        counts[row["variant"]] += 1
        by_source[row["provider"]] += 1
    counts["by_source"] = dict(sorted(by_source.items()))
    manifest = {"schema": INTAKE_DOCUMENT_SCHEMAS["manifest"][0], "items": items, "excluded": excluded,
                "counts": counts, "profile": profile, "profile_sha256": digest(profile),
                "recipe": deepcopy(recipe), "recipe_sha256": digest(recipe),
                "authority_bindings": deepcopy(authority_bindings),
                "authority_sha256": digest(authority_bindings),
                "selection_policy": policy, "selection_policy_sha256": digest(policy),
                "sampler": _sampler_contract(items, profile), "train_admitted": False,
                "status": policy["status"], "membership_sha256": digest(items)}
    manifest["manifest_sha256"] = digest(manifest)
    return manifest
