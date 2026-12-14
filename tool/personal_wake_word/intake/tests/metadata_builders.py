"""Valid synthetic metadata documents, built in code.

Every builder returns a fresh, valid document. A negative case applies one
change to it with `with_changes` and, where the case must stay observable at
a single guard, rebinds the registry with `bind`. Hashes of rows, manifests
and receipts are computed here from the documents themselves; the fictional
source tokens below are plain strings, never hashes of other test data.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from ..record_authority import bind_record_authority
from ..typed_metadata import CLEAN_BACKGROUND, CLEAN_GAIN_POLICY
from .audio_config import (CLEAN_FRAMES, CONTINUOUS_FRAMES, LEADING_FRAMES, MIXED_FRAMES,
                           NATIVE_RATE_HZ, ORIGINAL_FRAMES, PCM_MODULUS, PCM_OFFSET,
                           RATE_HZ, TARGET_LENGTH, TARGET_START)

PROVIDERS = json.loads((Path(__file__).resolve().parents[1] / "profiles.json").read_text(
    encoding="utf-8"))["policy"]["providers"]
BACKGROUND_KINDS = ["gym", "street6"]
WAV_HEADER_BYTES = 44
IDENTITY_FIELDS = ("provider", "voice", "role", "split", "split_group")
SOURCE_SOURCES = ("foreground_source", "background_source")

# Fictional tokens standing in for file digests that no test opens.
AUTHORITY = {"owner_review_sha256": "f" * 64, "revocation_sha256": "e" * 64}
SOURCE_TOKEN = "a" * 64
NEGATIVE_SOURCE_TOKEN = "b" * 64
SIBLING_SOURCE_TOKEN = "c" * 64
SIBLING_PCM_TOKEN = "d" * 64
BACKGROUND_FLOAT_TOKEN = "8" * 64
BACKGROUND_SOURCE_TOKEN = "9" * 64
MIXED_PREPARED_TOKEN = "7" * 64
NEGATIVE_PREPARED_TOKEN = "6" * 64
PLAN_TOKEN = "1" * 64

SYNTHETIC_OCCASION = {"id": "fixture-occasion", "authority": "source_manifest_synthetic_session",
                      "recording_date": None}
BATCH_OCCASION = {"id": "synthetic-batch-v1", "authority": "source_manifest_synthetic_session",
                  "recording_date": None}
NEGATIVE_OCCASION = {"id": "fixture-negative-occasion",
                     "authority": "source_manifest_synthetic_session", "recording_date": None}
BACKGROUND_OCCASION = {"id": "fixture-background-occasion",
                       "authority": "owner_confirmed_single_occasion_date_unknown",
                       "recording_date": None}


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def pcm_digest(frames):
    """SHA256 of the synthetic periodic PCM16 waveform of this length."""
    values = (np.arange(frames, dtype=np.int64) % PCM_MODULUS + PCM_OFFSET).astype("<i2")
    return hashlib.sha256(values.tobytes()).hexdigest()


def with_changes(document, *changes):
    """A deep copy with each (path, value) replaced."""
    changed = deepcopy(document)
    for path, value in changes:
        target = changed
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return changed


def revocation(profile):
    """The profile's one configured content revocation."""
    return profile.document["policy"]["revocations"][0]


# ---- rows -------------------------------------------------------------------

def target_interval(start=TARGET_START, length=TARGET_LENGTH, frames=CLEAN_FRAMES, offset=0, **changes):
    end = start + length
    interval = {
        "schema": "typed-target-interval", "samples": [offset + start, offset + end],
        "sample_rate_hz": RATE_HZ, "authority": "accepted_edited", "verified": False,
        "train_admitted": False, "evaluation_eligible": False, "listened_entirely": False,
        "full_phrase_confirmed": False, "clock": "corrected_whole_clip_mono16k",
        "source_original_rate_hz": NATIVE_RATE_HZ,
        "source_original_native_enclosure": [start * NATIVE_RATE_HZ // RATE_HZ,
                                             end * NATIVE_RATE_HZ // RATE_HZ],
        "mapping": "zero_origin_resampled_clock_enclosure_not_verified_native_boundaries",
        "uncertain_context_intervals": [[offset, offset + start], [offset + end, offset + frames]],
        "outside_target_is_negative": False}
    interval.update(changes)
    return interval


def clean_row(row_id="fixture-openai-clean", base_id="fixture-openai", provider="openai",
              voice="fixture-voice", occasion=SYNTHETIC_OCCASION, lineage=None,
              source_token=SOURCE_TOKEN, frames=CLEAN_FRAMES):
    return {
        "id": row_id, "base_id": base_id, "provider": provider, "voice": voice,
        "role": "positive", "variant": "clean", "background": None, "split": "train",
        "source": {"path": "synthetic-memory-only.wav", "sha256": source_token},
        "canonical": {"sample_rate_hz": RATE_HZ, "channels": 1, "sample_width_bytes": 2,
                      "frames": frames, "pcm_sha256": pcm_digest(frames)},
        "target_interval": target_interval(frames=frames), "occasion": deepcopy(occasion),
        "lineage": [base_id, occasion["id"]] if lineage is None else list(lineage),
        "aliases": [], "train_admitted": False, "status": "prepared_not_admitted",
        "original": {"frames": ORIGINAL_FRAMES}}


def producer_row():
    """The clean row as a producer delivers it: lineage names only the source."""
    return clean_row(occasion=BATCH_OCCASION, lineage=["fixture-openai"])


def provider_row(provider):
    """A valid clean row for each configured provider; the device-recording provider carries human authority."""
    row = clean_row(f"fixture-{provider}", f"fixture-{provider}", provider,
                    f"fixture-{provider}-voice", lineage=[])
    if provider == "redmi":
        interval = target_interval(
            authority="human_reviewed_native_interval", verified=True,
            source_original_rate_hz=RATE_HZ, mapping="canonical_sample_j_equals_original_start_plus_j",
            source_original_native_interval=[100000, 100000 + TARGET_LENGTH])
        for field in ("listened_entirely", "full_phrase_confirmed", "source_original_native_enclosure"):
            del interval[field]
        row["target_interval"] = interval
        row["occasion"] = {"id": "owner-confirmed-redmi-session-1",
                           "authority": "owner_confirmed_single_occasion_date_unknown",
                           "recording_date": None}
    return row


def sibling_row():
    """A second original of the same voice, with its own source and waveform tokens."""
    row = clean_row("fictional-same-voice-original-sibling", "fictional-same-voice-original-sibling",
                    source_token=SIBLING_SOURCE_TOKEN)
    row["canonical"]["pcm_sha256"] = SIBLING_PCM_TOKEN
    row["lineage"] = [row["id"]]
    return row


def authenticated_copy_row():
    """The clean row re-issued under a new id by a derived-record receipt."""
    return with_changes(clean_row(), (["id"], "fictional-authenticated-clean-copy"))


def foreground_row():
    return clean_row("fixture-openai-foreground")


def background_row():
    return {
        "id": "fixture-gym-background", "base_id": "fixture-gym-background", "provider": "licensed",
        "voice": "ambient", "role": "background", "variant": "background", "background": "gym",
        "split": "train", "source": {"path": "synthetic-background-only.wav",
                                     "sha256": BACKGROUND_SOURCE_TOKEN},
        "canonical": {"sample_rate_hz": RATE_HZ, "channels": 1, "sample_width_bytes": 8,
                      "frames": MIXED_FRAMES, "float_sha256": BACKGROUND_FLOAT_TOKEN,
                      "encoding": "FLOAT64_LE", "representation": "internal_float_not_training_pcm"},
        "target_interval": None, "occasion": deepcopy(BACKGROUND_OCCASION), "lineage": [],
        "aliases": [], "train_admitted": False, "status": "prepared_not_admitted"}


def negative_row():
    return {
        "id": "fixture-negative", "base_id": "fixture-negative", "provider": "licensed",
        "voice": "fixture-reader", "role": "negative", "variant": "negative", "background": None,
        "split": "train", "source": {"path": "synthetic-memory-only.wav",
                                     "sha256": NEGATIVE_SOURCE_TOKEN},
        "canonical": {"sample_rate_hz": RATE_HZ, "channels": 1, "sample_width_bytes": 2,
                      "frames": CONTINUOUS_FRAMES, "pcm_sha256": pcm_digest(CONTINUOUS_FRAMES)},
        "target_interval": None, "occasion": deepcopy(NEGATIVE_OCCASION),
        "lineage": [NEGATIVE_OCCASION["id"]], "aliases": [], "train_admitted": False,
        "status": "prepared_not_admitted"}


NEGATIVE_LICENSE = {"id": "CC-BY-4.0", "attribution": "Fixture Author, fixture corpus"}
NEGATIVE_PHRASE_ABSENCE = {"method": "owner_listening", "reference": "fixture-listening-session"}


def negative_record_row(kind, split_group="fixture-split-group"):
    """A negative that states its kind, licence, split group and phrase-absence record."""
    row = negative_row()
    row.update({"negative_kind": kind, "license": deepcopy(NEGATIVE_LICENSE),
                "split_group": split_group, "phrase_absence": deepcopy(NEGATIVE_PHRASE_ABSENCE)})
    return row


def continuous_positive_row(leading, target, trailing):
    """A positive whose rendered signal holds real context: leading samples, the target, trailing samples."""
    frames = leading + target + trailing
    row = clean_row(frames=frames)
    row["target_interval"] = target_interval(start=leading, length=target, frames=frames)
    row["original"] = {"frames": frames * NATIVE_RATE_HZ // RATE_HZ}
    return row


def shifted_interval(interval, offset):
    shifted = deepcopy(interval)
    shifted["samples"] = [value + offset for value in interval["samples"]]
    shifted["uncertain_context_intervals"] = [[start + offset, end + offset]
                                              for start, end in interval["uncertain_context_intervals"]]
    return shifted


def whole_clip_interval(frames, **changes):
    """A weak whole-clip target: no context is left outside it, the native enclosure spans the clip."""
    interval = target_interval(0, frames, frames, authority="weak_short_whole_clip_owner_train_only_policy")
    interval["source_original_native_enclosure"] = [0, frames * NATIVE_RATE_HZ // RATE_HZ]
    interval["uncertain_context_intervals"] = []
    interval.update(changes)
    return interval


def mixed_row(foreground=None, background=None, row_id=None, lineage=None):
    """A foreground placed after the leading silence over a background."""
    foreground = foreground_row() if foreground is None else foreground
    background = background_row() if background is None else background
    shifted = shifted_interval(foreground["target_interval"], LEADING_FRAMES)
    row = deepcopy(foreground)
    row.update({
        "id": row_id or "fixture-openai-clean", "variant": "mixed", "background": background["background"],
        "target_interval": shifted,
        "canonical": {"sample_rate_hz": RATE_HZ, "channels": 1, "sample_width_bytes": 2,
                      "frames": MIXED_FRAMES, "pcm_sha256": pcm_digest(MIXED_FRAMES)},
        "foreground_source": deepcopy(foreground),
        "target_mapping": {"foreground_target_interval": deepcopy(foreground["target_interval"]),
                           "offset_frames": LEADING_FRAMES, "sample_rate_hz": RATE_HZ},
        "background_source": deepcopy(background)})
    if lineage is not None:
        row["lineage"] = list(lineage)
    del row["original"]
    return row


def prepared_object(row, token):
    frames = row["canonical"]["frames"]
    return {"path": f"audio/{row['id']}.wav", "bytes": frames * 2 + WAV_HEADER_BYTES,
            "frames": frames, "sha256": token}


MIX_RECIPE = {"channels": 1, "headroom_peak": 0.99, "leading_frames": LEADING_FRAMES,
              "minimum_trailing_frames": 16000, "mix_frames": MIXED_FRAMES,
              "sample_rate_hz": RATE_HZ, "sample_width_bytes": 2}


def negative_receipt_row(row=None, prepared_token=NEGATIVE_PREPARED_TOKEN):
    """The producer's final negative row: encoding, prepared object and its receipt."""
    row = negative_row() if row is None else row
    row["canonical"]["encoding"] = "PCM_S16LE"
    row["prepared_object"] = prepared_object(row, prepared_token)
    row["preparation_result"] = {key: deepcopy(value) for key, value in row.items()
                                 if key not in ("prepared_object", "preparation_result")}
    return row


def mixed_receipt_row(foreground=None, background=None, row_id=None, lineage=None,
                      prepared_token=MIXED_PREPARED_TOKEN):
    """The producer's final mixed row with nested preparation receipts."""
    row = mixed_row(foreground, background, row_id, lineage)
    row["canonical"]["encoding"] = "PCM_S16LE"
    row["foreground_source"]["canonical"]["encoding"] = "PCM_S16LE"
    row["prepared_object"] = prepared_object(row, prepared_token)
    row["mix"] = {
        "common_scale": 1.0, "common_attenuation_db": 0.0, "sum_peak_before": 0.25,
        "foreground_start_frame": LEADING_FRAMES,
        "foreground_end_frame": LEADING_FRAMES + row["foreground_source"]["canonical"]["frames"],
        "component_gain_policy": "single_common_attenuation_only",
        "foreground_preparation": deepcopy(row["foreground_source"]),
        "background_preparation": deepcopy(row["background_source"])}
    row["recipe"] = deepcopy(MIX_RECIPE)
    return row


# The dataset renderer's second spelling: the phrase sits in the middle of a whole background recording,
# the recipe holds only the format and the headroom, and the row records the placement and the level.
CONTEXT_RECIPE = {"channels": 1, "headroom_peak": 0.5, "sample_rate_hz": RATE_HZ, "sample_width_bytes": 2}
BACKGROUND_TARGET_DBFS = -30.0
BACKGROUND_LEVELLED_GAIN_POLICY = "background_level_then_single_common_attenuation"


def context_mixed_receipt_row(foreground=None, background=None, row_id=None, lineage=None,
                              prepared_token=MIXED_PREPARED_TOKEN):
    """The renderer's final mixed row with context: background identity, grid level, placement, level facts."""
    row = mixed_receipt_row(foreground, background, row_id, lineage, prepared_token)
    phrase = row["foreground_source"]["canonical"]["frames"]
    trailing = MIXED_FRAMES - LEADING_FRAMES - phrase
    row.update({"background_id": row["background_source"]["id"], "background_target_dbfs": BACKGROUND_TARGET_DBFS,
                "placement": {"context_frames": min(LEADING_FRAMES, trailing) // 2, "leading_frames": LEADING_FRAMES,
                              "trailing_frames": trailing},
                "recipe": deepcopy(CONTEXT_RECIPE)})
    row["mix"].update({"component_gain_policy": BACKGROUND_LEVELLED_GAIN_POLICY,
                       "background_native_dbfs": -24.0, "background_gain_db": -6.0,
                       "background_level_dbfs": BACKGROUND_TARGET_DBFS, "context_zero_run": 0})
    return row


def clean_context_receipt_row(foreground=None, row_id=None, prepared_token=MIXED_PREPARED_TOKEN):
    """The renderer's final row of the clean context: the foreground between its two stretches of digital silence.

    It has no background recording, no level and no background component in its mix receipt.
    """
    row = context_mixed_receipt_row(foreground, None, row_id, None, prepared_token)
    for member in ("background_source", "background_id", "background_target_dbfs"):
        del row[member]
    row["background"] = CLEAN_BACKGROUND
    row["mix"] = {key: row["mix"][key] for key in ("common_scale", "common_attenuation_db", "sum_peak_before",
                                                   "foreground_start_frame", "foreground_end_frame",
                                                   "foreground_preparation")}
    row["mix"]["component_gain_policy"] = CLEAN_GAIN_POLICY
    return row


def nested_originals():
    """The two originals a mixed row is built from, as the original-record authority lists them."""
    foreground = mixed_receipt_row()["foreground_source"]
    return [foreground, background_row()]


# ---- registry ---------------------------------------------------------------

def row_values(row):
    """The row's own identities; nested sources are listed under their own entries."""
    values = [row["id"], row["base_id"], row["source"]["sha256"]]
    canonical = row["canonical"]
    values.append(canonical.get("pcm_sha256", canonical.get("float_sha256")))
    if "prepared_object" in row:
        values.append(row["prepared_object"]["sha256"])
    if "channel_receipt" in row:
        values.append(row["channel_receipt"]["input_sha256"])
    return values


def nested_rows(row):
    yield row
    for source in SOURCE_SOURCES:
        if source in row:
            yield from nested_rows(row[source])


def registry_from_rows(*rows, bound=True):
    """One entry per (provider, voice, role, split) holding the rows and their nested sources."""
    entries = {}
    for row in (nested for top in rows for nested in nested_rows(top)):
        key = tuple(row.get(field) for field in IDENTITY_FIELDS)
        entry = entries.setdefault(key, {"identities": [], "split": row["split"], "ancestors": [],
                                         "provider": row["provider"], "voice": row["voice"],
                                         "role": row["role"], "occasions": [],
                                         **({"split_group": row["split_group"]}
                                            if "split_group" in row else {})})
        entry["identities"].extend(value for value in row_values(row) if value not in entry["identities"])
        if row["occasion"] not in entry["occasions"]:
            entry["occasions"].append(deepcopy(row["occasion"]))
    result = list(entries.values())
    if bound:
        for row in rows:
            bind(result, row)
    return result


def entry_for(row, identities=None, ancestors=(), occasions=None, **changes):
    """One unbound registry entry for a row, with explicit identities when given."""
    entry = {"identities": list(row_values(row) if identities is None else identities),
             "split": row["split"], "ancestors": list(ancestors), "provider": row["provider"],
             "voice": row["voice"], "role": row["role"],
             "occasions": [deepcopy(row["occasion"])] if occasions is None else occasions}
    if "split_group" in row:
        entry["split_group"] = row["split_group"]
    entry.update(changes)
    return entry


def record_binding(row):
    derived = any(source in row for source in SOURCE_SOURCES)
    return {"id": row["id"], "kind": "derived" if derived else "original", "sha256": digest(row),
            "originals": [{"id": row[source]["id"], "sha256": digest(row[source])}
                          for source in SOURCE_SOURCES if source in row]}


def bind(entries, row):
    """Add the row's exact record binding (and its nested sources') to each matching entry."""
    binding = record_binding(row)
    for entry in entries:
        if row["id"] in entry["identities"] and all(entry.get(field) == row.get(field)
                                                    for field in IDENTITY_FIELDS):
            bindings = entry.setdefault("record_bindings", [])
            if binding not in bindings:
                bindings.append(binding)
    for source in SOURCE_SOURCES:
        if source in row:
            bind(entries, row[source])


# ---- manifests --------------------------------------------------------------

def selection_profile(**changes):
    document = {"schema": "dataset-profile", "sources": list(PROVIDERS), "exclude_voices": [],
                "variants": ["clean", "mixed"], "backgrounds": list(BACKGROUND_KINDS),
                "sampler_groups": []}
    document.update(changes)
    return document


def seal(document):
    """Recompute every hash a manifest-shaped document binds from its own content."""
    for field, binding in (("items", "membership_sha256"), ("profile", "profile_sha256"),
                           ("recipe", "recipe_sha256"), ("authority_bindings", "authority_sha256"),
                           ("selection_policy", "selection_policy_sha256")):
        if field in document:
            document[binding] = digest(document[field])
    document["manifest_sha256"] = digest({key: value for key, value in document.items()
                                          if key != "manifest_sha256"})
    return document


def prepared_manifest(profile, items=None, **changes):
    """The sealed selection manifest of the prepared rows (negative and mixed by default)."""
    document = {
        "schema": "dataset-selection-manifest",
        "items": [negative_row(), mixed_row()] if items is None else items,
        "profile": selection_profile(), "recipe": {"schema": "synthetic-fixture-recipe"},
        "authority_bindings": deepcopy(AUTHORITY),
        "selection_policy": {"revocations": deepcopy(profile.document["policy"]["revocations"])},
        "status": "prepared_not_admitted", "train_admitted": False}
    document.update(changes)
    return seal(document)


def prepared_registry(*rows):
    return registry_from_rows(*(rows or (negative_row(), mixed_row())))


def context_run_config():
    """The run configuration of the renderer's second spelling."""
    config = run_config()
    config.update({"schema": "dataset-runtime-v2", "recipe": deepcopy(CONTEXT_RECIPE),
                   "input_profile": {"path": "synthetic-profiles.json", "identity": "history_train"},
                   "background_levels_dbfs": [BACKGROUND_TARGET_DBFS, -50.0]})
    return config


def run_config():
    return {
        "schema": "dataset-runtime", "source_config": "synthetic-source-config.json",
        "selection_profile": "synthetic-selection.json", "output_root": "synthetic-output-only",
        "recipe": deepcopy(MIX_RECIPE),
        "expected_counts": {"clean": 0, "mixed": 1, "negative": 1, "total": 2},
        "limits": {"estimate_multiplier": 1.2, "hash_read_bytes": 4096, "inflight": 1,
                   "metadata_read_bytes": 1048576, "metadata_reserve_bytes": 1048576,
                   "minimum_free_bytes": 1048576, "source_cache_items": 1, "workers": 1},
        "live_authorities": [{"path": "synthetic-authority.json", "sha256": AUTHORITY["owner_review_sha256"]}]}


def authority_files():
    return [{"path": "synthetic-authority.json", "bytes": 100, "sha256": AUTHORITY["owner_review_sha256"]}]


def completed_envelope(profile, items=None, producer="dataset-runtime-v1", config=None):
    """The producer's whole delivery: sealed selection plus its source bindings."""
    items = [negative_receipt_row(), mixed_receipt_row()] if items is None else items
    config = run_config() if config is None else config
    selection = {
        "schema": "dataset-selection-manifest", "items": items, "profile": selection_profile(),
        "recipe": {"producer": producer, "config": config, "plan_sha256": PLAN_TOKEN,
                   "runtime": {"packages": {"jsonschema": "4.23.0", "numpy": "2.1.1",
                                            "scipy": "1.14.1", "soundfile": "0.13.1"},
                               "python": "3.12.4", "schema": "dataset-runtime-lock",
                               "source_directories": ["synthetic-source-only"]},
                   "source_closure": [{"path": "synthetic-producer.py", "bytes": 100,
                                       "sha256": NEGATIVE_SOURCE_TOKEN}]},
        "authority_bindings": authority_files(),
        "selection_policy": {"revocations": deepcopy(profile.document["policy"]["revocations"])},
        "status": "prepared_not_admitted", "train_admitted": False,
        "counts": {"clean": 0, "mixed": 1, "negative": 1, "total": 2,
                   "by_source": {"licensed": 1, "openai": 1}},
        "excluded": [], "sampler": {"status": "unresolved_owner_weights", "groups": [],
                                    "train_admitted": False}}
    seal(selection)
    return {
        "schema": "dataset-preparation-manifest", "selection": selection, "source_excluded": [],
        "source_bindings": {
            "authority": authority_files(),
            "sources": [{"path": "synthetic-source.wav", "bytes": MIXED_FRAMES * 2 + WAV_HEADER_BYTES,
                         "sha256": SOURCE_TOKEN}],
            "code": [{"path": "synthetic-producer.py", "bytes": 100, "sha256": NEGATIVE_SOURCE_TOKEN}],
            "source_config": {"path": "synthetic-source-config.json", "bytes": 100,
                              "sha256": SIBLING_SOURCE_TOKEN},
            "selection_profile": {"path": "synthetic-selection.json", "bytes": 100,
                                  "sha256": BACKGROUND_FLOAT_TOKEN}},
        "plan_sha256": PLAN_TOKEN, "status": "prepared_not_admitted", "train_admitted": False}


def envelope_registry(envelope):
    return registry_from_rows(*envelope["selection"]["items"])


# ---- record-authority and receipt documents ---------------------------------

def original_document(rows, historical_suffix=False):
    return {"schema": "original-record-authority" + ("-v1" if historical_suffix else ""),
            "rows": [deepcopy(row) for row in rows]}


def receipt_document(records, historical_suffix=False):
    return {"schema": "derived-record-receipts" + ("-v1" if historical_suffix else ""),
            "records": records}


def receipt_record(row, *originals):
    return {"row": deepcopy(row),
            "originals": [{"id": original["id"], "sha256": digest(original)} for original in originals]}


def authenticated_graph():
    """Originals, a derived clean copy and the registry that names all three."""
    original, sibling, copy = clean_row(), sibling_row(), authenticated_copy_row()
    return {
        "originals": [original, sibling], "records": [receipt_record(copy, original)],
        "entries": [entry_for(original), entry_for(sibling, [sibling["id"], SIBLING_SOURCE_TOKEN, SIBLING_PCM_TOKEN]),
                    entry_for(copy, [copy["id"]], ancestors=[original["base_id"]])],
        "selection": selection_profile()}


def nested_graph():
    """A mixed row whose foreground and float background originals are authority-listed."""
    mixed = mixed_receipt_row()
    foreground, background = nested_originals()
    return {
        "originals": [foreground, background],
        "records": [receipt_record(mixed, foreground, background)],
        "entries": registry_from_rows(negative_receipt_row(), mixed, bound=False),
        "selection": selection_profile()}


def registered(row, *extra_entries, ancestors=(), occasion=None):
    """The row's bound entry (optionally with ancestors or its own occasion) plus unbound entries."""
    entries = registry_from_rows(row)
    entries[0]["ancestors"] = list(ancestors)
    if occasion is not None:
        entries[0]["occasions"] = [deepcopy(occasion)]
    return entries + [deepcopy(entry) for entry in extra_entries]


def atomic_entries():
    """Registry entries that bind the two authority-listed originals directly."""
    original, sibling = clean_row(), sibling_row()
    entries = [entry_for(original), entry_for(sibling, [sibling["id"], SIBLING_SOURCE_TOKEN, SIBLING_PCM_TOKEN])]
    for entry, row in zip(entries, (original, sibling)):
        bind([entry], row)
    return entries


def authenticated(graph, selected, entries=None, historical_suffix=False, receipt_suffix=b""):
    """Bind a graph's registry through the record-authority boundary from independent raw bytes.

    receipt_suffix changes the receipt bytes after their hash was taken (raw-byte drift)."""
    originals = canonical_bytes(original_document(graph["originals"], historical_suffix))
    receipts = canonical_bytes(receipt_document(graph["records"], historical_suffix))
    return bind_record_authority(graph["entries"] if entries is None else entries,
                                 originals, hashlib.sha256(originals).hexdigest(),
                                 receipts + receipt_suffix, hashlib.sha256(receipts).hexdigest(), selected)
