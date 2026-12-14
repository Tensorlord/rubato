"""Pure metadata qualification before any audio path is resolved or opened.

The caller supplies a verified, complete partition registry and latest authority
bindings. This produces preparation plans, never formal training admission.
"""

from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property, lru_cache
import json

from ..document_kinds import PREPARED_STATUS, TRAIN_SPLIT
from .intake import validate_target
from .boundary import validate_document
from .profile import digest, require
from .typed_metadata import (BACKGROUND_ONLY_KIND, CHANNEL_FAMILY_MEMBERS, CHANNEL_PLANNED_MEMBERS,
                             CHANNEL_VOICE_SIMULATION, CLEAN_BACKGROUND, CLEAN_GAIN_POLICY, FOREGROUND_TARGET, LEVELLED_GAIN_POLICY, MIX_DRAWN_LEVEL_KEYS,
                             NEGATIVE_RECORD_MEMBERS, PHRASE_ABSENCE_KINDS)
from ..metadata_views import freeze_document

# Members of a canonical audio format, configured as `frontend` in profiles.json. Only the sample
# rate is a free choice: `load_profile` refuses a channel count or width the PCM readers cannot decode.
CANONICAL_STREAM_FIELDS = ("sample_rate_hz", "channels")
CANONICAL_FORMAT_FIELDS = (*CANONICAL_STREAM_FIELDS, "sample_width_bytes")
# How far the measured foreground level plus the gain of a mix receipt may lie from the level the row states it drew:
# float rounding only.
DRAWN_LEVEL_TOLERANCE_DB = 1e-6


@lru_cache(maxsize=1 << 18)
def identity_tokens(value):
    """Finite ID grammar: punctuation separates case-insensitive alphanumeric tokens."""
    tokens, token = [], []
    for character in value.casefold():
        if character.isalnum():
            token.append(character)
        elif token:
            tokens.append("".join(token))
            token = []
    if token:
        tokens.append("".join(token))
    return tuple(tokens)


def channel_identity(channel_id):
    """The identity of a held-out channel (``channel:<id>``): only the registry entry of its declaration owns it, in a
    split outside training, so the ancestry check refuses a train row that reaches it."""
    return "channel:" + channel_id


def route_identity(route):
    """The identity of a held-out source route (``route:<route>``), owned like `channel_identity`."""
    return "route:" + route


def metadata_hashes(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.endswith("sha256") and type(item) is str:
                yield item
            else:
                yield from metadata_hashes(item)
    elif isinstance(value, list):
        for item in value:
            yield from metadata_hashes(item)


def row_identities(row):
    values = [row["id"], row["base_id"], *row["lineage"], *metadata_hashes(row)]
    if "aliases" in row:
        values.extend(row["aliases"])
    for key in ("foreground_source", "background_source"):
        if key in row:
            values.extend(row_identities(row[key]))
    require(all(type(value) is str and bool(value.strip()) for value in values), "row_identity")
    # Producer lineage may include session labels. They express split custody,
    # never directed content ancestry or an alias relationship.
    return set(values) - {occasion["id"] for occasion in row_occasions(row)}


def row_occasions(row):
    yield row["occasion"]
    for key in ("foreground_source", "background_source"):
        if key in row:
            yield from row_occasions(row[key])


def _registry(entries, policy):
    registry, occasions, custody = {}, {}, {}
    require(isinstance(entries, list) and len(entries) <= policy["max_manifest_items"], "registry_limit")
    for entry in entries:
        require(isinstance(entry["identities"], list) and bool(entry["identities"]), "registry_identity")
        for occasion in entry["occasions"]:
            key = identity_tokens(occasion["id"])
            assertions = occasions.setdefault(key, [])
            dates = {item["recording_date"] for item in assertions + [occasion]
                     if item["recording_date"] is not None}
            require(len(dates) <= 1, "occasion_authority_drift")
            if occasion not in assertions:
                assertions.append(occasion)
        for value in entry["identities"] + [item["id"] for item in entry["occasions"]]:
            require(type(value) is str and bool(value), "registry_identity")
            key = identity_tokens(value)
            require(key not in custody or custody[key] == entry["split"],
                    "registry_split_collision")
            custody[key] = entry["split"]
        for value in entry["identities"]:
            key = identity_tokens(value)
            registry.setdefault(key, []).append(entry)
    require(not set(registry).intersection(occasions), "registry_identity_occasion_overlap")
    # A split group (speaker, fold, voice, session, track) never spans two splits.
    group_splits = {}
    for entry in entries:
        if "split_group" in entry:
            key = identity_tokens(entry["split_group"])
            require(group_splits.setdefault(key, entry["split"]) == entry["split"],
                    "registry_split_group_crossing")
    originals = {(binding["id"], binding["sha256"])
                 for entry in entries for binding in entry.get("record_bindings", [])
                 if binding["kind"] == "original"}
    for entry in entries:
        for binding in entry.get("record_bindings", []):
            require(binding["id"] in entry["identities"], "registry_record_identity")
            if binding["kind"] == "original":
                require(not binding["originals"], "original_record_ancestry")
            else:
                require(bool(binding["originals"]) and all(
                    (original["id"], original["sha256"]) in originals
                    for original in binding["originals"]), "derived_original_binding")
    return registry, occasions, custody


def _ancestry(identities, registry, occasions):
    pending, visited = list(identities), set()
    while pending:
        identity = pending.pop()
        key = identity_tokens(identity)
        if key in occasions:
            continue
        if key in visited:
            continue
        require(key in registry, "ancestry_unregistered")
        visited.add(key)
        for entry in registry[key]:
            yield identity, entry
            pending.extend(entry["identities"])
            pending.extend(entry["ancestors"])
            # Authenticated original references are directed content edges. A
            # provider/voice cohort or shared occasion creates no sibling edge.
            pending.extend(original["id"]
                           for binding in entry.get("record_bindings", [])
                           if identity_tokens(binding["id"]) == key
                           for original in binding["originals"])


def _check_revocations(identities, profile):
    for revocation in profile.document["policy"]["revocations"]:
        roots = [identity_tokens(value) for value in revocation["identities"]]
        for value in identities:
            tokens = identity_tokens(value)
            require(value not in revocation["hashes"]
                    and not any(tokens[:len(root)] == root for root in roots), "content_revoked")


def validate_metadata(rows, selection, partitions, authority, expected_authority, profile):
    """Validate metadata and return detached mutable rows, as existing callers expect."""
    return _validate_metadata(rows, selection, partitions, authority, expected_authority,
                              profile, copy_rows=True)


def _validate_metadata(rows, selection, partitions, authority, expected_authority, profile, *, copy_rows,
                       splits=(TRAIN_SPLIT,)):
    """Validate ALL metadata with no audio/file-system effects, including reserved splits.

    `splits` are the splits whose rows are admitted: training alone unless the caller names more. A row is also of a
    split the selection takes (its `splits`, training without them). Its sources belong to its split, and it may reach
    material of its own split and of training, never of another held-out split.
    """
    for value, document_type in ((rows, "rows"), (selection, "selection"),
                                 (partitions, "entries"), (authority, "authority"),
                                 (expected_authority, "authority"), (profile.document, "bound_profile")):
        validate_document(value, document_type)
    require(authority == expected_authority, "authority_drift")
    require(profile.document["selected"]["train_preparation_enabled"] is True,
            "profile_preparation_disabled")
    policy = profile.document["policy"]
    require(isinstance(rows, list) and len(rows) <= policy["max_manifest_items"], "manifest_limit")
    require(set(selection["sources"]) <= set(policy["providers"]), "selection_sources")
    _validate_sampler_groups(selection)
    excluded_voices = {(pair["provider"], pair["voice"]) for pair in selection["exclude_voices"]}
    registry, occasions, custody = _registry(partitions, policy)
    selected = selection["splits"] if "splits" in selection else [TRAIN_SPLIT]
    seen = set()
    qualified = []
    for row in rows:
        require(row["id"] not in seen, "row_duplicate")
        seen.add(row["id"])
        _validate_source_rows(row, selection, profile, splits)
        require(row["split"] in selected, "row_split_not_selected")
        reachable = (TRAIN_SPLIT, row["split"])
        require(row["role"] in ("positive", "negative"), "row_role")
        canonical = row["canonical"]
        phase = profile.document["frontend"]
        require(all(type(canonical[field]) is int and canonical[field] == phase[field]
                    for field in CANONICAL_FORMAT_FIELDS), "canonical_format")
        require(type(canonical["frames"]) is int and 0 < canonical["frames"] <= policy["max_source_frames"],
                "canonical_frames")
        require(type(row["source"]["sha256"]) is str and len(row["source"]["sha256"]) == 64
                and type(canonical["pcm_sha256"]) is str and len(canonical["pcm_sha256"]) == 64,
                "canonical_identity")
        for occasion in row_occasions(row):
            key = identity_tokens(occasion["id"])
            require(key in occasions, "occasion_unregistered")
            require(occasion in occasions[key], "occasion_authority_drift")
            require(custody[key] == row["split"], "occasion_reserved_split")
        identities = row_identities(row)
        for identity in identities:
            key = identity_tokens(identity)
            if key in occasions:
                require(custody[key] in reachable, "occasion_reserved_split")
        ancestry = list(_ancestry(identities, registry, occasions))
        _check_revocations([value for value, _ in ancestry], profile)
        require(all(entry["split"] in reachable for _, entry in ancestry),
                "ancestry_reserved_split")
        require(all((entry["provider"], entry["voice"]) not in excluded_voices
                    for _, entry in ancestry if entry["role"] == "positive"), "ancestor_voice_excluded")
        require(all(entry["provider"] in selection["sources"]
                    for _, entry in ancestry if entry["role"] == "positive"), "ancestor_provider_not_selected")
        if row["role"] == "positive":
            require(row["provider"] in selection["sources"] and row["provider"] in policy["providers"],
                    "provider_not_selected")
            require((row["provider"], row["voice"]) not in excluded_voices, "voice_excluded")
            require(row["variant"] in selection["variants"], "variant_not_selected")
            require(row["variant"] != "mixed" or row["background"] in selection["backgrounds"],
                    "background_not_selected")
            validate_target(row, profile)
        else:
            require(row["variant"] == "negative" and row["target_interval"] is None,
                    "negative_target")
        _validate_registry_bindings(row, registry)
        if copy_rows:
            qualified.append(deepcopy(row))
    return qualified


def _validate_registry_bindings(row, registry):
    entries = registry.get(identity_tokens(row["id"]), [])
    require(bool(entries), "ancestry_unregistered")
    require(all(all(entry[field] == row[field] for field in ("provider", "voice", "role", "split"))
                and ("split_group" not in row or entry.get("split_group") == row["split_group"])
                and row["occasion"] in entry["occasions"] for entry in entries), "registry_source_binding")
    # The complete tuple is supplied by independent original authority or a
    # separately authenticated producer receipt. Registered individual hashes
    # cannot authorize a new association between otherwise valid originals.
    row_sha256 = digest(row)
    require(any(binding["id"] == row["id"] and binding["sha256"] == row_sha256
                for entry in entries for binding in entry.get("record_bindings", [])),
            "registry_record_binding")
    for key in ("foreground_source", "background_source"):
        if key in row:
            _validate_registry_bindings(row[key], registry)


def _validate_attributes(row, top_level):
    """The attributes of a rendered row agree with the row they describe; the sources nested in it carry none."""
    require(top_level, "attributes_on_source")
    attributes = row["attributes"]
    channel = row["channel"]["id"] if "channel" in row else None
    require(attributes["split"] == row["split"] and attributes["channel"] == channel, "attributes_row_drift")
    simulation = row.get("channel", {}).get(CHANNEL_VOICE_SIMULATION)
    require(attributes.get("voice_family") == (None if simulation is None else simulation["id"]), "attributes_row_drift")
    span = attributes["foreground_span"]
    require(span is None or span[0] < span[1] <= row["canonical"]["frames"], "attributes_span_bounds")


def _validate_source_rows(row, selection, profile, splits, supporting=False, selected_sample=True):
    """Semantic policy for every source node, including ancestry-only backgrounds."""
    policy, phase = profile.document["policy"], profile.document["frontend"]
    require(row["split"] in splits
            and row["status"] == PREPARED_STATUS
            and row["train_admitted"] is False, "row_train_preparation_only")
    require(0 < row["canonical"]["frames"] <= policy["max_source_frames"], "canonical_frames")
    is_background = row["role"] == "background"
    require(supporting or not is_background, "row_role")
    if is_background:
        # A background is the internal float representation: its sample width is
        # that representation's own, only rate and channels follow the profile.
        require(all(row["canonical"][field] == phase[field] for field in CANONICAL_STREAM_FIELDS),
                "canonical_format")
        require(row["variant"] == "background" and row["target_interval"] is None
                and row["background"] in selection["backgrounds"], "background_source")
    else:
        require(all(row["canonical"][field] == phase[field] for field in CANONICAL_FORMAT_FIELDS),
                "canonical_format")
    if row["role"] == "positive":
        require(row["provider"] in selection["sources"], "provider_not_selected")
        require(not selected_sample or row["variant"] in selection["variants"], "variant_not_selected")
        require(row["variant"] != "clean" or row["background"] is None, "clean_background")
    elif not is_background:
        require(row["variant"] == "negative" and row["target_interval"] is None, "negative_target")
        _validate_negative_record(row)
    if row["role"] != "negative":
        # A background of a public publisher states the licence it requires; the other members are a negative's.
        stated = ("license",) if is_background else ()
        for member in NEGATIVE_RECORD_MEMBERS:
            require(member in stated or member not in row, member + "_on_non_negative")
    if "channel" in row:
        # A channel row is a top-level row whose id ends in its channel; the sources nested in it carry no channel.
        require(selected_sample and not is_background, "channel_on_source")
        suffix = "__" + row["channel"]["id"]
        require(row["id"].endswith(suffix) and len(row["id"]) > len(suffix), "channel_row_id")
        # A row a chain transformed carries the receipt of the pass, one entry per transform of its chain; a row used as it is
        # was not passed through anything.
        # A row whose foreign voice a channel of recorded routes simulated is used as it is, but its voice was passed through the
        # family member the row names, and the receipt is that pass.
        transformed = row["channel"]["rule"] == "transform"
        simulation = row["channel"].get(CHANNEL_VOICE_SIMULATION)
        require(simulation is None or ("foreground_source" in row and "background_source" in row and not transformed),
                "voice_simulation_row")
        require(("channel_receipt" in row) == (transformed or simulation is not None), "channel_receipt_required")
        if "channel_receipt" in row:
            chain = row["channel"]["chain"] if transformed else simulation["chain"]
            require([entry["kind"] for entry in row["channel_receipt"]["transforms"]] == chain, "channel_receipt_chain")
    else:
        require("channel_receipt" not in row, "channel_receipt_without_channel")
    if "attributes" in row:
        _validate_attributes(row, selected_sample and not is_background)
    # A negative may also be rendered over a background (a clip, or the background alone); it has no target to map.
    clean_context = row.get("background") == CLEAN_BACKGROUND
    over_background = row["variant"] == "negative" and ("background_source" in row or clean_context)
    if row["variant"] == "mixed" or "target_mapping" in row:
        require(row["variant"] == "mixed" and "foreground_source" in row
                and "target_mapping" in row, "mixed_mapping_required")
        require(row["target_mapping"]["offset_frames"] + row["foreground_source"]["canonical"]["frames"]
                <= row["canonical"]["frames"], "mixed_foreground_bounds")
    if row["variant"] == "mixed":
        require(all(key in row for key in ("foreground_source", "target_mapping"))
                and ("background_source" in row) != clean_context, "mixed_sources_required")
    elif over_background:
        require(row["role"] == "negative" and "target_mapping" not in row and "mix" in row
                and row.get("negative_kind") is not None, "negative_over_background")
        require(("foreground_source" in row) == (row["negative_kind"] != BACKGROUND_ONLY_KIND), "negative_foreground")
        require(not clean_context or row["negative_kind"] != BACKGROUND_ONLY_KIND, "negative_foreground")
    else:
        require("foreground_source" not in row and "target_mapping" not in row and "mix" not in row,
                "unexpected_mix_metadata")
    if "prepared_object" in row:
        require(row["prepared_object"]["frames"] == row["canonical"]["frames"], "prepared_frames_drift")
    if "preparation_result" in row:
        expected = {key: value for key, value in row.items()
                    if key not in ("preparation_result", "prepared_object", "channel_receipt", "attributes")}
        if "channel" in row:
            # The channel step follows the preparation: the receipt describes the prepared source as it was planned, and the
            # row holds the signal the channel delivered and the members the step added.
            planned = CHANNEL_PLANNED_MEMBERS + CHANNEL_FAMILY_MEMBERS
            expected["channel"] = {key: value for key, value in row["channel"].items() if key in planned}
            if "channel_receipt" in row:
                expected["canonical"] = {**row["canonical"], "pcm_sha256": row["channel_receipt"]["input_sha256"]}
        require(row["preparation_result"] == expected, "preparation_receipt_drift")
    if "mix" in row:
        receipt = row["mix"]
        require((clean_context or receipt["background_preparation"] == row["background_source"])
                and ("foreground_source" in row) == ("foreground_preparation" in receipt), "mix_receipt_drift")
        if "foreground_source" in row:
            require(receipt["foreground_preparation"] == row["foreground_source"], "mix_receipt_drift")
            offset = row["target_mapping"]["offset_frames"] if row["variant"] == "mixed" else row["placement"]["leading_frames"]
            require(receipt["foreground_start_frame"] == offset
                    and receipt["foreground_end_frame"] == receipt["foreground_start_frame"]
                    + row["foreground_source"]["canonical"]["frames"], "mix_receipt_geometry")
        require(0 < receipt["common_scale"] <= 1 and receipt["common_attenuation_db"] <= 0, "mix_receipt_geometry")
        # A row whose foreground drew a level states what brought it there, and no other mix states it.
        drawn = all(key in receipt for key in MIX_DRAWN_LEVEL_KEYS)
        require(drawn == (FOREGROUND_TARGET in row), "mix_receipt_drift")
        require(not drawn or abs(receipt["foreground_native_dbfs"] + receipt["foreground_gain_db"]
                                 - row[FOREGROUND_TARGET]) <= DRAWN_LEVEL_TOLERANCE_DB, "mix_receipt_level")
    if "recipe" in row:
        recipe = row["recipe"]
        require((row["variant"] == "mixed" or over_background)
                and all(recipe[field] == phase[field] for field in CANONICAL_FORMAT_FIELDS), "recipe_binding")
        # The recipe either fixes the mix length (and carries no placement) or the row states its placement.
        require(("mix_frames" in recipe) != ("placement" in row or "foreground_source" not in row), "recipe_binding")
        if "mix_frames" in recipe:
            require(recipe["mix_frames"] == row["canonical"]["frames"]
                    and recipe["leading_frames"] == row["target_mapping"]["offset_frames"]
                    and recipe["leading_frames"] + row["foreground_source"]["canonical"]["frames"]
                    + recipe["minimum_trailing_frames"] <= recipe["mix_frames"], "recipe_binding")
    if "placement" in row:
        _validate_context_placement(row)
    for key in ("foreground_source", "background_source"):
        if key in row:
            child = row[key]
            require(row["variant"] == "mixed" or over_background, "nested_source_variant")
            require(child["role"] == (row["role"] if key == "foreground_source" else "background"),
                    "nested_source_role")
            if key == "background_source":
                require(child["background"] == row["background"]
                        and child["canonical"]["frames"] >= row["canonical"]["frames"],
                        "mixed_background_binding")
            elif row["variant"] == "mixed":
                validate_target(child, profile)
            _validate_source_rows(child, selection, profile, splits, supporting=key == "background_source",
                                  selected_sample=False)
            require(child["split"] == row["split"], "row_split_crossing")


def _validate_context_placement(row):
    """A phrase placed in the middle of a whole background recording states where, over what, at what level.

    The placement must account for every frame of the mix, start where the target mapping says and
    name the background the row carries. The level facts of the mix, when present, belong to this form.
    """
    clean_context = row.get("background") == CLEAN_BACKGROUND
    required = ("foreground_source", "mix") if clean_context else ("foreground_source", "background_source", "mix")
    if row["variant"] == "mixed":
        required += ("target_mapping",)
    require(row["variant"] in ("mixed", "negative") and all(key in row for key in required), "context_placement_required")
    placement = row["placement"]
    offset = row["target_mapping"]["offset_frames"] if row["variant"] == "mixed" else placement["leading_frames"]
    require(placement["leading_frames"] == offset
            and placement["leading_frames"] + row["foreground_source"]["canonical"]["frames"]
            + placement["trailing_frames"] == row["canonical"]["frames"], "context_placement_geometry")
    if clean_context:
        # No recording stands under the row: it names none and its mix receipt describes none.
        require(not any(key in row for key in ("background_id", "background_source")), "context_background_binding")
        require(row["mix"]["component_gain_policy"] == CLEAN_GAIN_POLICY, "context_gain_policy")
        return
    require(row["background_id"] == row["background_source"]["id"], "context_background_binding")
    require(row["mix"]["component_gain_policy"] == LEVELLED_GAIN_POLICY, "context_gain_policy")


def _validate_negative_record(row):
    """A negative of a stated kind states where it came from and how it is split.

    A negative written before the kinds existed has none of the members and stays valid.
    """
    if "negative_kind" not in row:
        require(not any(member in row for member in NEGATIVE_RECORD_MEMBERS), "negative_kind_required")
        return
    require("license" in row, "negative_license")
    require("split_group" in row, "negative_split_group")
    require(row["negative_kind"] not in PHRASE_ABSENCE_KINDS or "phrase_absence" in row,
            "negative_phrase_absence")


def _validate_sampler_groups(selection):
    names = set()
    for group in selection.get("sampler_groups", []):
        require(bool(group["name"].strip()) and group["name"] not in names, "sampler_name")
        names.add(group["name"])
        require(all(set(group[key]) <= set(selection[key]) for key in
                    ("sources", "variants", "backgrounds")), "sampler_unselected_group")


@dataclass(frozen=True)
class PreparationPlan:
    """An immutable metadata snapshot, explicitly not a training release."""

    manifest_json: str
    manifest_sha256: str
    profile_sha256: str
    registry_sha256: str
    authority_sha256: str
    registry_json: str
    authority_json: str

    @cached_property
    def manifest_view(self):
        """Cached immutable parsed manifest for internal admission and training reads."""
        return freeze_document(json.loads(self.manifest_json))

    @property
    def manifest(self):
        """Detached mutable copy for callers that need to edit manifest data."""
        return deepcopy(self.manifest_view)


def validate_manifest(manifest, expected_manifest_sha256, partitions, expected_authority, profile,
                      splits=(TRAIN_SPLIT,)):
    validate_document(manifest, "manifest")
    validate_document(expected_manifest_sha256, "hash")
    require(manifest["schema"] == "dataset-selection-manifest", "manifest_schema")
    require(manifest["train_admitted"] is False
            and manifest["status"] == PREPARED_STATUS, "manifest_admission")
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    require(digest(unsigned) == manifest["manifest_sha256"] == expected_manifest_sha256,
            "manifest_drift")
    for field, binding in (("items", "membership_sha256"), ("profile", "profile_sha256"),
                           ("recipe", "recipe_sha256"), ("authority_bindings", "authority_sha256"),
                           ("selection_policy", "selection_policy_sha256")):
        require(digest(manifest[field]) == manifest[binding], "manifest_component_drift")
    require(manifest["selection_policy"]["revocations"] == profile.document["policy"]["revocations"],
            "revocation_policy_drift")
    if "canonical" in manifest["selection_policy"]:
        require(manifest["selection_policy"]["canonical"]
                == {field: profile.document["frontend"][field] for field in CANONICAL_FORMAT_FIELDS},
                "canonical_policy_drift")
    _validate_metadata(manifest["items"], manifest["profile"], partitions,
                       manifest["authority_bindings"], expected_authority, profile,
                       copy_rows=False, splits=splits)
    if "counts" in manifest:
        rows = manifest["items"]
        actual = {variant: sum(row["variant"] == variant for row in rows)
                  for variant in ("clean", "mixed", "negative")}
        actual["total"] = len(rows)
        actual["by_source"] = {provider: sum(row["provider"] == provider for row in rows)
                               for provider in {row["provider"] for row in rows}}
        require(manifest["counts"] == actual, "manifest_counts_drift")
    if "sampler" in manifest:
        sampler = manifest["sampler"]
        configured = manifest["profile"].get("sampler_groups", [])
        require(len(sampler["groups"]) == len(configured), "manifest_sampler_drift")
        for declared, group in zip(sampler["groups"], configured):
            require({key: value for key, value in declared.items() if key != "item_ids"} == group,
                    "manifest_sampler_drift")
            require(declared["item_ids"] == [row["id"] for row in manifest["items"]
                    if row["role"] == "positive" and row["provider"] in group["sources"]
                    and row["variant"] in group["variants"]
                    and (row["variant"] == "clean" or row["background"] in group["backgrounds"])],
                    "manifest_sampler_membership")
    return PreparationPlan(json.dumps(manifest, sort_keys=True, allow_nan=False),
                           expected_manifest_sha256, profile.fingerprint,
                           digest(partitions), digest(expected_authority),
                           json.dumps(partitions, sort_keys=True, allow_nan=False),
                           json.dumps(expected_authority, sort_keys=True, allow_nan=False))


def validate_preparation_document(document, expected_manifest_sha256, partitions, expected_authority, profile,
                                  splits=(TRAIN_SPLIT,)):
    """Validate the entire renderer envelope before projecting its selection (`splits`: `_validate_metadata`)."""
    if isinstance(document, dict) and document.get("schema") == "dataset-preparation-manifest":
        validate_document(document, "envelope")
        selection = document["selection"]
        require("plan_sha256" in selection["recipe"], "envelope_recipe_required")
        require(selection["recipe"]["plan_sha256"] == document["plan_sha256"], "envelope_plan_drift")
        require(selection["authority_bindings"] == document["source_bindings"]["authority"],
                "envelope_authority_drift")
        return validate_manifest(selection, expected_manifest_sha256, partitions, expected_authority, profile,
                                 splits)
    return validate_manifest(document, expected_manifest_sha256, partitions, expected_authority, profile, splits)
