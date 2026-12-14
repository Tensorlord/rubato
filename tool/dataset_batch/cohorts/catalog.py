"""Bind accepted package entries to immutable whole-file and interval sources."""
from collections import Counter
import hashlib
import io
from pathlib import Path
import wave

from tool.dataset_batch.cohorts.generated_positives import generated_positives
from tool.dataset_batch.cohorts.impulse_responses import CATALOG_MEMBER, impulse_response_sources
from tool.dataset_batch.cohorts.negative_sets import additional_negatives
from tool.dataset_batch.cohorts.owner_live_sessions import owner_live_sessions
from tool.dataset_batch.cohorts.owner_recordings import approved_interval, owner_negative_recordings
from tool.dataset_batch.cohorts.public_backgrounds import public_backgrounds
from tool.dataset_batch.cohorts.re_recordings import capture_splits, join_catalog, original_index
from tool.dataset_batch.cohorts.relocation import relocate, relocation_map
from tool.dataset_batch.custody import (parse_json, read_bound,
                                             relative_file, require, safe_path)
from tool.dataset_batch.source_route import (declared_route, declared_route_status, policy_route,
                                             validate_route_classification, with_route)


def validate_classification_policy(policy):
    """Bind the corpus decisions before loading any dependent source records."""
    classification = policy.get("classification")
    require(isinstance(classification, dict) and set(classification) == {
        "reviewed_positive_provider", "foreground_by_provider", "background_by_source",
        "negative_by_condition", "route_by_provider", "route_by_source", "route_by_condition"},
        "cohort_classification_invalid")
    for field in ("foreground_by_provider", "background_by_source", "negative_by_condition"):
        mapping = classification[field]
        require(isinstance(mapping, dict) and bool(mapping) and all(
            isinstance(key, str) and bool(key) and isinstance(value, str) and bool(value)
            for key, value in mapping.items()), "cohort_classification_invalid")
    selection = parse_json((Path(__file__).parents[1] / "selection-policy.json").read_bytes())
    for field in ("background_by_source", "negative_by_condition"):
        require(set(classification[field].values()) <= {
            value for value in selection["backgrounds"] if value is not None}, "cohort_classification_invalid")
    validate_route_classification(classification, classification["foreground_by_provider"])
    reviewed_provider = classification["reviewed_positive_provider"]
    require(isinstance(reviewed_provider, str)
            and reviewed_provider in classification["foreground_by_provider"], "cohort_classification_invalid")
    counts = policy["expected"]["foreground_counts"]
    require(isinstance(counts, dict) and set(counts) == set(classification["foreground_by_provider"].values())
            and all(type(value) is int and value > 0 for value in counts.values()), "cohort_classification_invalid")
    return classification


def classify_cohort(value, dimension, policy):
    """Resolve an explicit policy entry; unknown corpus values have no fallback."""
    mapping = policy["classification"][dimension]
    require(isinstance(value, str) and value in mapping, "cohort_classification_unmapped")
    return mapping[value]


def _artifact(root, entry, index):
    item = entry["files"][index]
    return {"path": str(relative_file(root, item["path"])),
            "sha256": item["sha256"], "bytes": item["bytes"]}


def _wav_payload(binding, limit):
    with wave.open(io.BytesIO(read_bound(binding, limit)), "rb") as stream:
        require(stream.getsampwidth() == 2 and stream.getcomptype() == "NONE", "source_pcm16_required")
        rate, channels, frames = stream.getframerate(), stream.getnchannels(), stream.getnframes()
        payload = stream.readframes(frames)
    require(len(payload) == frames * channels * 2, "source_truncated")
    return payload, rate, channels, frames


def _original_interval(binding, interval, expected_rate, expected_channels, expected_frames):
    """Read exact original PCM coordinates without rewriting an anomalous header.

    The complete file hash is separately checked in the catalog source closure.
    wave uses channels times sample width; its success is no header-validity claim.
    """
    start, end = interval
    with wave.open(str(safe_path(binding["path"])), "rb") as stream:
        require((stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getnframes())
                == (expected_rate, expected_channels, 2, expected_frames), "native_source_geometry_changed")
        require(0 <= start < end <= expected_frames, "native_source_interval_invalid")
        stream.setpos(start)
        payload = stream.readframes(end - start)
    require(len(payload) == (end - start) * expected_channels * 2, "native_source_interval_truncated")
    return payload


def _base(identifier, provider, voice, role, occasion, lineage, policy):
    return {"schema": "dataset-source-v1", "id": identifier, "base_id": identifier,
            "provider": provider, "voice": voice, "role": role,
            "variant": "clean" if role == "positive" else role, "background": None,
            "split": policy["labels"]["split"], "occasion": occasion,
            "lineage": list(dict.fromkeys(lineage)), "aliases": [],
            "train_admitted": False, "status": policy["labels"]["status"]}


def _target(samples, authority, verified, policy, **extra):
    return {"schema": policy["target_interval_schema"], "samples": samples,
            "sample_rate_hz": policy["canonical"]["sample_rate_hz"],
            "authority": authority, "verified": verified, "train_admitted": False,
            "evaluation_eligible": False, **extra}


def load_catalog(config, policy):
    """Resolve all accepted members; caller canonicalizes one source at a time."""
    validate_classification_policy(policy)
    limit = policy["limits"]["max_json_bytes"]
    bindings = config["bindings"]
    docs = {key: parse_json(read_bound(binding, limit)) for key, binding in bindings.items()}
    moved = relocation_map(config)
    docs = {key: relocate(document, moved) for key, document in docs.items()}
    require(docs["policy"] == policy, "cohort_policy_changed")
    require(bindings["live_owner_state"]["sha256"] == bindings["owner_review"]["sha256"]
            and docs["live_owner_state"] == docs["owner_review"], "owner_authority_changed_replan")
    package = docs["package_manifest"]
    root = safe_path(bindings["package_manifest"]["path"]).parent
    entries = {(entry["kind"], entry["id"]): entry for entry in package["entries"]}
    require(len(entries) == len(package["entries"]), "duplicate_package_entry")
    decisions = {row["key"]: row for row in docs["owner_review"]["decisions"]}
    require(len(decisions) == len(docs["owner_review"]["decisions"]), "duplicate_owner_decision")
    imported = {row["key"]: row for row in docs["content_revocation_import"]["decisions"]}
    require(len(imported) == len(docs["content_revocation_import"]["decisions"]), "duplicate_content_decision")
    sources = list(package["inputs"])
    authorities = list(bindings.values())
    positives, excluded, backgrounds, negatives, recordings = [], [], [], [], []
    maximum = policy["limits"]["max_source_bytes"]
    for original in docs["positive_manifest"]["rows"]:
        identifier = original["base_id"]
        ancestry = original["original"]["ancestry"]
        row = _base(identifier, original["provider"], ancestry["voice_family"], "positive",
                    {"id": ancestry["session_id"], "recording_date": None,
                     "authority": "source_manifest_synthetic_session"},
                    [identifier, original["cohort_id"], original["original"]["sha256"],
                     original["original"]["pcm_sha256"]], policy)
        entry = entries[("positives", identifier)]
        row["source"] = _artifact(root, entry, 1)
        require(row["source"]["sha256"] == original["derivative"]["sha256"], "corrected_tts_source_disagrees")
        row["original"] = with_route(original["original"], policy_route(
            policy, "route_by_provider", original["provider"], identifier))
        row["gain"] = {"locked_gain_db": original["locked_gain_db"], "already_applied": True,
                       "additional_gain_db": original["additional_attenuation_db"]}
        require(row["gain"]["additional_gain_db"] == 0, "unexpected_second_gain")
        span_end = original["derivative"]["frames"]
        decision = decisions.get(identifier)
        if identifier in policy["hard_rejected_bases"] or (decision and decision["decision"] == "content_rejected"):
            require(imported["positive:" + identifier]["status"] == "rejected", "revocation_disagrees")
            excluded.append({**row, "status": "content_rejected", "renderable": False,
                             "content_authority": decision, "reason": "hard_source_and_descendants_revocation"})
            continue
        require(imported["positive:" + identifier]["status"] == "accepted", "content_not_accepted")
        if decision:
            historical = docs["owner_review"]["authority"][identifier]
            span = decision["draft_samples"]
            target = _target(span, decision["decision"], historical["phrase_boundaries_verified"], policy,
                             proposal_samples=historical["proposal_samples"],
                             interval_changed=historical["interval_changed"],
                             listened_entirely=decision["listened_entirely"],
                             full_phrase_confirmed=decision["full_phrase_confirmed"],
                             acceptance_origin=historical["acceptance_origin"])
        else:
            span = [0, span_end]
            target = _target(span, policy["short_tts_authority"], False, policy,
                             listened_entirely=False, full_phrase_confirmed=False)
        require(all(type(v) is int for v in span) and 0 <= span[0] < span[1] <= span_end, "target_span_outside_whole_clip")
        rate = original["original"]["rate"]
        target.update({"clock": "corrected_whole_clip_mono16k", "source_original_rate_hz": rate,
                       "source_original_frames": original["original"]["frames"],
                       "source_original_native_enclosure": [span[0] * rate // target["sample_rate_hz"],
                           min(original["original"]["frames"], (span[1] * rate + target["sample_rate_hz"] - 1) // target["sample_rate_hz"])],
                       "mapping": "zero_origin_resampled_clock_enclosure_not_verified_native_boundaries",
                       "resampler_context": "whole_original_with_ceiling_output_frame_and_configured_filter_boundary_extension",
                       "uncertain_context_intervals": [part for part in ([0, span[0]], [span[1], span_end]) if part[0] < part[1]],
                       "outside_target_is_negative": False})
        row["target_interval"] = target
        row["preparation"] = {"operation": "corrected_tts_reuse", "native_interval": [0, span_end],
                              "corrected_float": _artifact(root, entry, 2), "max_source_bytes": maximum}
        require(row["preparation"]["corrected_float"]["sha256"] == original["derivative"]["float"]["sha256"], "corrected_tts_float_disagrees")
        sources.extend([row["source"], row["preparation"]["corrected_float"]])
        positives.append(row)
    _redmi(docs, entries, root, positives, sources, authorities, policy)
    _backgrounds(docs, entries, root, backgrounds, recordings, sources, authorities, policy)
    _negatives(docs, negatives, sources, authorities, policy)
    foreground_counts = Counter(classify_cohort(row["provider"], "foreground_by_provider", policy)
                                for row in positives)
    require(dict(foreground_counts) == policy["expected"]["foreground_counts"]
            and len(backgrounds) == policy["expected"]["backgrounds"]
            and len(recordings) == policy["expected"]["recordings"]
            and len(negatives) == policy["expected"]["negatives"]
            and len(excluded) == policy["expected"]["excluded"], "incomplete_cohort_membership")
    recordings.extend(additional_recordings(config, sources, authorities, policy))
    recordings.extend(public_background_recordings(config, sources, authorities, policy))
    require(len({row["id"] for row in recordings}) == len(recordings), "duplicate_source_id")
    by_split = []
    imported, held_out_entries = additional_negatives(config, sources, authorities, policy, by_split)
    negatives.extend(imported)
    positives.extend(generated_positives(config, sources, authorities, policy))
    live_positives, live_negatives, live_sessions = owner_live_sessions(config, sources, authorities, policy)
    positives.extend(live_positives)
    require(len({row["id"] for row in positives}) == len(positives), "duplicate_source_id")
    owner_rows, owner_recordings = owner_negative_recordings(config, sources, policy)
    negatives.extend(owner_rows)
    negatives.extend(live_negatives)
    require(len({row["id"] for row in negatives}) == len(negatives), "duplicate_source_id")
    re_recorded = join_catalog(config, positives, negatives, held_out_entries, sources, authorities, policy)
    responses = impulse_response_sources(config, sources, policy)
    return {"schema": "source-catalog-v1", "positives": positives, "backgrounds": backgrounds,
            CATALOG_MEMBER: responses,
            "recordings": recordings, "negatives": negatives, "excluded": excluded, "policy": policy,
            "owner_negative_recordings": owner_recordings, "owner_live_sessions": live_sessions,
            "re_recordings": re_recorded,
            "held_out_registry_entries": held_out_entries, "negatives_by_split": by_split,
            "authority_bindings": authorities, "source_bindings": sources}


def re_recording_splits(config, policy):
    """`capture_splits` of the listed captures, for a stage that has the source configuration and no catalogue.

    The originals read are those of the negative sets, the generated sets and the live sessions: only a clip of one of
    them can be of a held-out split, every other source a capture may re-record is of the train split.
    """
    if not config.get("re_recordings"):
        return []
    negatives, held_out_entries = additional_negatives(config, [], [], policy)
    positives = generated_positives(config, [], [], policy)
    live_positives, live_negatives, _ = owner_live_sessions(config, [], [], policy)
    return capture_splits(config, original_index([*positives, *live_positives, *negatives, *live_negatives],
                                                 held_out_entries), policy)


def _redmi(docs, entries, root, positives, sources, authorities, policy):
    reference_index = {(row["details"]["source_sha256"], row["details"]["attempt_id"]): row
                       for (kind, _), row in entries.items() if kind == "references"}
    count = 0
    for source in docs["redmi_corpus"]["sources"]:
        require(source["source_session"] == policy["redmi_occasion"] and source["session_review_complete"], "redmi_review_authority")
        binding = source["original"]
        payload, rate, channels, frames = _wav_payload(binding, policy["limits"]["max_source_bytes"])
        require(hashlib.sha256(payload).hexdigest() == source["pcm_sha256"]
                and frames == source["sample_count"] and rate == source["sample_rate"]
                and rate == policy["canonical"]["sample_rate_hz"] and channels == 1, "redmi_original_pcm_changed")
        sources.append(binding)
        authorities.append(source["review"])
        for attempt in source["attempts"]:
            if attempt["status"] != "accepted":
                continue
            require(attempt["reviewed"], "redmi_attempt_not_reviewed")
            start, end = attempt["start_sample"], attempt["end_sample"]
            entry = reference_index[(binding["sha256"], attempt["attempt_id"])]
            require(entry["details"]["native_interval"] == [start, end], "redmi_reference_interval_changed")
            artifact = _artifact(root, entry, 0)
            reference_pcm, reference_rate, reference_channels, reference_frames = _wav_payload(artifact, policy["limits"]["max_source_bytes"])
            require(0 <= start < end <= frames and reference_rate == rate and reference_channels == channels
                    and reference_frames == end - start and reference_pcm == payload[start * 2:end * 2], "redmi_reference_not_exact_original")
            identifier = entry["id"]
            row = _base(identifier, policy["classification"]["reviewed_positive_provider"], policy["labels"]["redmi_voice"], "positive",
                        {"id": source["source_session"], "recording_date": policy["recording_date"],
                         "authority": "owner_confirmed_single_occasion_date_unknown"},
                        [identifier, binding["sha256"], source["pcm_sha256"], source["source_session"]], policy)
            row["source"] = {**artifact, "native_pcm_sha256": hashlib.sha256(reference_pcm).hexdigest()}
            row["original"] = {**binding, "native_interval": [start, end], "sample_rate_hz": rate,
                               "source_pcm_sha256": source["pcm_sha256"], "attempt_id": attempt["attempt_id"],
                               "route": policy_route(policy, "route_by_provider",
                                                     policy["classification"]["reviewed_positive_provider"], identifier)}
            row["target_interval"] = _target([0, end - start], "human_reviewed_native_interval", True, policy,
                        clock="exact_original_interval_mono16k", source_original_native_interval=[start, end],
                        source_original_rate_hz=rate, mapping="canonical_sample_j_equals_original_start_plus_j",
                        uncertain_context_intervals=[], outside_target_is_negative=False)
            row["gain"] = {"already_applied": False, "additional_gain_db": 0, "policy": "original_level_unchanged"}
            row["diagnostics"] = {"excluded_from_level_reference_only": entry["details"]["excluded_from_level_reference_only"],
                                  "retain_content": True}
            historical = policy["historical_level_reference_exclusion"]
            require(row["diagnostics"]["excluded_from_level_reference_only"] == (
                Path(binding["path"]).name == historical["source_filename"]
                and attempt["attempt_id"] == historical["attempt_id"]), "redmi_level_reference_exclusion_changed")
            row["preparation"] = {"operation": "canonical_reuse", "native_interval": [0, end - start],
                                  "max_source_bytes": policy["limits"]["max_source_bytes"]}
            positives.append(row)
            sources.append(artifact)
            count += 1
    require(count == len(reference_index), "redmi_reference_coverage")


def _recording(original, policy, background=None, split=None):
    """A whole background recording over its approved interval; the renderer cuts it into segments.

    The recording is the split group of its segments, so its id is the split group of every one.
    `background` and `split` are stated for a recording that the cohort policy does not list. The route is
    part of `original` (`route`): the policy gives it for a recording it lists, the entry for any other.
    """
    declared_route(original, original["source_id"])
    interval = list(original["approved_native_interval"])
    row = _base(original["source_id"], policy["labels"]["ambient_provider"], policy["labels"]["ambient_voice"],
                "background", {"id": original["source_session"], "recording_date": None,
                               "authority": "retained_source_occasion"},
                original["cohort_ancestors"], policy)
    row["background"] = background or classify_cohort(original["source_id"], "background_by_source", policy)
    row["split"] = split or row["split"]
    row["split_group"] = original["source_id"]
    row["source"] = {key: original[key] for key in ("path", "sha256", "bytes")}
    row["original"] = {**original, "native_interval": interval}
    row["target_interval"] = None
    row["preparation"] = {"operation": "native_level_mono_resample", "native_interval": interval,
                          "max_source_bytes": policy["limits"]["max_source_bytes"],
                          "conversion": {"sample_rate": policy["canonical"]["sample_rate_hz"],
                                         "resampling": policy["resampling"]},
                          "channel_policy": policy["channel_policy"], "gain_db": 0}
    return row


# Licence record of a clip of the owner's own recording (the intake requires one with every negative kind).
OWNER_LICENCE = {"id": "owner-recording", "attribution": "Recorded by the owner for private training"}
INTAKE_RECORD_SCHEMA = "owner-dev-negatives-byte-intake-v1"
BACKGROUND_USE_PROHIBITION = "background/mixes"
ADDITIONAL_RECORDING_FIELDS = {"source_id", "intake_record", "file_name", "source_session", "split",
                               "background", "reservation_lifted_by", "route", "route_status", "approved_interval"}
ADDITIONAL_RECORDING_OPTIONAL = {"reservation_lifted_by", "route_status", "approved_interval"}
# The members of an entry that are not a text.
ADDITIONAL_RECORDING_OBJECTS = ("intake_record", "approved_interval")
ADDITIONAL_RECORDING_SPLITS = ("train", "development", "final")


def _additional_entry(entry, backgrounds):
    if isinstance(entry, dict):
        # Declared first, so that a source without a route is refused by that name.
        declared_route(entry, entry.get("source_id"))
        declared_route_status(entry, entry.get("source_id"))
    required = ADDITIONAL_RECORDING_FIELDS - ADDITIONAL_RECORDING_OPTIONAL
    require(isinstance(entry, dict) and required <= set(entry) <= ADDITIONAL_RECORDING_FIELDS
            and isinstance(entry["intake_record"], dict)
            and all(isinstance(value, str) and bool(value.strip())
                    for key, value in entry.items() if key not in ADDITIONAL_RECORDING_OBJECTS),
            "additional_recording_invalid")
    require(entry["split"] in ADDITIONAL_RECORDING_SPLITS, "additional_recording_split: " + entry["source_id"])
    require(entry["background"] in backgrounds, "additional_recording_background: " + entry["source_id"])


def additional_recordings(config, sources, authorities, policy):
    """Whole recordings kept as custody intake records, added to the background recordings.

    The source configuration lists them as `additional_recordings`; each names the intake record
    (`owner-dev-negatives-byte-intake-v1`) and the file in it, and states the split and the
    background group the owner assigns, because the cohort policy lists neither. The record
    supplies the local file with its hashes and the owner's earlier statement of target absence;
    the file is read and checked against the record. The recording is its own split group. A
    record that reserves a file against background use is refused unless the entry names who
    lifted the reservation (`reservation_lifted_by`). The row keeps the statement as its suitability
    authority and in `original`, which every segment and every mixed row copies: the dataset's identity
    document reads it there to record that the recording left the development identity set.
    An entry may state `approved_interval` (`start_seconds`, `end_seconds`, `reason`): the segments are cut
    from that stretch alone, as from a recording that holds the phrase outside it.
    """
    entries = config.get("additional_recordings", [])
    require(isinstance(entries, list), "additional_recording_invalid")
    selection = parse_json((Path(__file__).parents[1] / "selection-policy.json").read_bytes())
    backgrounds = {value for value in selection["backgrounds"] if value is not None}
    rows = []
    for entry in entries:
        _additional_entry(entry, backgrounds)
        identifier = entry["source_id"]
        record = parse_json(read_bound(entry["intake_record"], policy["limits"]["max_json_bytes"]))
        require(record.get("schema") == INTAKE_RECORD_SCHEMA, "intake_record_schema: " + identifier)
        files = [item for item in record["files"] if item["remote_path"].rsplit("/", 1)[-1] == entry["file_name"]]
        require(len(files) == 1, "intake_record_file: " + identifier)
        item = files[0]
        binding = {"path": item["local_absolute_path"], "bytes": item["local_size_bytes"],
                   "sha256": item["local_sha256"]}
        payload, rate, channels, frames = _wav_payload(binding, policy["limits"]["max_source_bytes"])
        header = item["pcm_header"]
        require((rate, channels, len(payload)) == (header["sample_rate_hz"], header["channels"], header["data_bytes"])
                and frames > 0, "intake_record_disagrees_with_file: " + identifier)
        prohibited = BACKGROUND_USE_PROHIBITION in record.get("prohibited_uses", [])
        require(not prohibited or "reservation_lifted_by" in entry, "recording_reserved_against_background_use: " + identifier)
        provenance = record["owner_provenance"]
        native_pcm = hashlib.sha256(payload).hexdigest()
        interval = ([0, frames] if "approved_interval" not in entry else approved_interval(
            entry["approved_interval"], rate, frames, "additional_recording_approved_interval: " + identifier))
        row = _recording(
            {"source_id": identifier, **binding, "native_pcm_sha256": native_pcm, "sample_rate_hz": rate,
             "channels": channels, "sample_width_bytes": 2, "frames": frames,
             "approved_native_interval": interval, "authority_ids": [INTAKE_RECORD_SCHEMA],
             "source_session": entry["source_session"], "route": entry["route"],
             "cohort_ancestors": [entry["source_session"], binding["sha256"], native_pcm],
             "source_header_block_align": header["block_align"], "historical_listened_intervals": [],
             "target_absence_intervals": [{
                 "native_interval": [0, frames], "authority_id": INTAKE_RECORD_SCHEMA, "target_absent": True,
                 "scope": "owner_reported_target_absence_whole_source_no_agent_listening"}]
             if provenance["agent_listening"] is False and "target_absence" in provenance else [],
             **({"reservation_lifted_by": entry["reservation_lifted_by"]} if "reservation_lifted_by" in entry else {})},
            policy, background=entry["background"], split=entry["split"])
        if "reservation_lifted_by" in entry:
            row["suitability"] = {"authority": entry["reservation_lifted_by"], "accepted": True,
                                  "implies_target_absence": False}
        rows.append(row)
        sources.append(binding)
        authorities.append(entry["intake_record"])
    return rows


def public_background_recordings(config, sources, authorities, policy):
    """The recordings of the public background sets, each with its publisher as provider and its licence."""
    return [{**_recording(found.original, policy, background=found.background, split=found.split),
             "provider": found.provider, "license": found.licence}
            for found in public_backgrounds(config, sources, authorities, policy)]


def _backgrounds(docs, entries, root, backgrounds, recordings, sources, authorities, policy):
    originals = {row["source_id"]: with_route(
        row, policy_route(policy, "route_by_source", row["source_id"], row["source_id"]))
        for row in docs["background_manifest"]["sources"]}
    recordings.extend(_recording(original, policy) for original in originals.values())
    authorities.extend(row["binding"] for row in docs["background_manifest"]["authorities"])
    sources.extend({key: row[key] for key in ("path", "sha256", "bytes")} for row in originals.values())
    for background in docs["background_manifest"]["backgrounds"]:
        identifier = background["background_id"]
        require(docs["content_revocation_import"] and any(
            decision["key"] == "background:" + identifier and decision["status"] == "accepted"
            for decision in docs["content_revocation_import"]["decisions"]), "background_not_owner_accepted")
        original = originals[background["source_id"]]
        row = _base(identifier, policy["labels"]["ambient_provider"], policy["labels"]["ambient_voice"],
                    "background", {"id": background["source_session"], "recording_date": None,
                                   "authority": "retained_source_occasion"}, background["cohort_ancestors"], policy)
        row["background"] = classify_cohort(background["source_id"], "background_by_source", policy)
        row["split_group"] = background["source_id"]
        artifact = _artifact(root, entries[("backgrounds", identifier)], 0)
        row["source"] = {**artifact, "native_pcm_sha256": background["native_pcm_sha256"]}
        interval_pcm = _original_interval(original, background["native_interval"], original["sample_rate_hz"],
                                          original["channels"], original["frames"])
        artifact_pcm, rate, channels, frames = _wav_payload(artifact, policy["limits"]["max_source_bytes"])
        require(artifact_pcm == interval_pcm and rate == original["sample_rate_hz"]
                and channels == original["channels"]
                and frames == background["native_interval"][1] - background["native_interval"][0], "background_not_exact_original_interval")
        row["original"] = {**original, "native_interval": background["native_interval"]}
        row["target_interval"] = None
        row["target_absence"] = {"authority": "covering_prior_evidence" if background["target_absence_evidence"] else "unknown",
                                 "evidence": background["target_absence_evidence"], "new_listening_claimed": False}
        row["suitability"] = {"authority": "owner_accepted_all_backgrounds", "accepted": True,
                              "implies_target_absence": False}
        row["diagnostics"] = {"source_rail_samples": background["source_rail_samples"],
                              "source_endpoint_hits_are_clipping_claim": False,
                              "source_header_block_align": original["source_header_block_align"]}
        row["preparation"] = {"operation": "native_level_mono_resample", "native_interval": [0, background["format"]["frames"]],
                              "max_source_bytes": policy["limits"]["max_source_bytes"],
                              "conversion": {"sample_rate": policy["canonical"]["sample_rate_hz"], "resampling": policy["resampling"]},
                              "channel_policy": policy["channel_policy"], "gain_db": 0}
        backgrounds.append(row)
        sources.append(artifact)


def _negatives(docs, negatives, sources, authorities, policy):
    inventory = docs["negative_inventory"]
    require(inventory["complete"] and not inventory["exceptions"], "negative_inventory_incomplete")
    binding = inventory["corpus_binding"]
    corpus = parse_json(read_bound(binding, policy["limits"]["max_json_bytes"]))
    authorities.append(binding)
    root = safe_path(binding["path"]).parent
    source_map = {row["source_id"]: row for row in inventory["sources"]}
    file_map = {(row["source_id"], row["name"]): row for row in corpus["files"]}
    for original in source_map.values():
        sources.append(original["source_binding"])
        authorities.append(original["authority_binding"])
    for unit in inventory["units"]:
        original = source_map[unit["source_id"]]
        member = file_map[(unit["source_id"], unit["name"])]
        require(unit["actual_sha256"] == member["sha256"] and unit["native_source_interval"] == member["transform"]["source_interval"], "negative_identity_disagrees")
        native = original["native"]
        native_pcm = _original_interval(original["source_binding"], unit["native_source_interval"],
                                       native["source_rate"], native["source_channels"], native["source_frames"])
        require(hashlib.sha256(native_pcm).hexdigest() == member["transform"]["source_crop_pcm_sha256"], "negative_original_interval_pcm_changed")
        native_frames = unit["native_source_interval"][1] - unit["native_source_interval"][0]
        expected_frames = (native_frames * policy["canonical"]["sample_rate_hz"] + native["source_rate"] - 1) // native["source_rate"]
        require(unit["frames"] == member["transform"]["frames"] == expected_frames, "negative_duration_or_padding_changed")
        identifier = "negative-" + member["sha256"]
        row = _base(identifier, policy["labels"]["ambient_provider"], policy["labels"]["ambient_voice"], "negative",
                    {"id": original["source_session"], "recording_date": None,
                     "authority": original["occasion_status"]},
                    [unit["source_id"], *original["occasion_ancestors"], original["source_binding"]["sha256"]], policy)
        row["background"] = classify_cohort(original["condition"], "negative_by_condition", policy)
        # Loud ambience is its own negative category; its split group is the recording the clip was cut from.
        row["negative_kind"] = row["background"]
        row["license"] = dict(OWNER_LICENCE)
        row["split_group"] = unit["source_id"]
        row["source"] = {"path": str(relative_file(root, unit["name"])), "bytes": unit["bytes"],
                         "sha256": unit["actual_sha256"], "native_pcm_sha256": member["pcm_sha256"]}
        row["original"] = {**original["source_binding"], "native_interval": unit["native_source_interval"],
                           "native_header": original["native"], "transform": member["transform"],
                           "route": policy_route(policy, "route_by_condition", original["condition"], identifier)}
        row["target_interval"] = None
        row["target_absence"] = {"authority": original["target_absence"], "human_full_recording_review_claimed": False,
                                 "agent_listened": False, "speech_free_claimed": False}
        row["preparation"] = {"operation": "canonical_reuse", "native_interval": [0, unit["frames"]],
                              "max_source_bytes": policy["limits"]["max_source_bytes"]}
        row["diagnostics"] = {"original_header_anomaly": original["native"]["block_align_anomaly"],
                              "whole_valid_context_retained": True, "extra_padding_samples": 0}
        negatives.append(row)
        sources.append(row["source"])
