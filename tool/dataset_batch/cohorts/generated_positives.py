"""The positive clips of generated speech sets join the catalog as positive sources.

A generated set among the listed sets (`negative_sets`, `additional_negatives`) writes its positive clips apart from
its negatives, as `positive_records` of `records.json`: an intake row without a target interval, the clip's licence and
the generator's facts. Every one of them, of every split, becomes a catalog positive of its row's split and voice; the
plan leaves out those of a split the selection does not take.

- **Audio.** A generated clip is digital silence, the utterance and digital silence (`leading_seconds`,
  `speech_samples` of the generator record). The source is the utterance alone, an interval of the written file, so the
  phrase ends where the source does; a record that does not state an utterance inside its clip is refused
  (`generated_positive_without_target_interval`). The file and the whole clip are checked against the record first.
- **Target interval.** The whole utterance, under the policy's authority for a short synthetic clip taken whole: weak,
  neither listened to nor verified. The utterance may hold silence the engine padded it with.
- **Identity.** The id is `<provider>-<clip id>`: two engines name their clips alike. The hashes of the file keep the
  source in the custody of the set's own registry entries.
"""
import hashlib
import io
from pathlib import Path
import wave

from tool.dataset_batch.custody import HELD_OUT_SPLITS, file_identity, read_bound, require, safe_path
from tool.dataset_batch.source_route import with_route

from .negative_sets import SCHEMA, TRAIN, listed_sets, set_document

RECORDS = "positive_records"
POSITIVE, VARIANT = "positive", "clean"
SPLITS = (TRAIN, *HELD_OUT_SPLITS)
# The generator facts that place the utterance in its clip.
LEADING, SPEECH = "leading_seconds", "speech_samples"
OPERATION = "native_interval"
TARGET_CLOCK = "generated_utterance_mono16k"
TARGET_MAPPING = "zero_origin_resampled_clock_enclosure_not_verified_native_boundaries"
INHERITED = ("provider", "voice", "role", "variant", "background", "split", "split_group", "occasion", "lineage",
             "aliases", "train_admitted", "status")


def _utterance(record, rate, frames):
    """`(first, end)` of the utterance in the clip of `frames` frames, as the generator record states it."""
    generator = record.get("generator", {})
    leading, speech = generator.get(LEADING), generator.get(SPEECH)
    require(type(leading) in (int, float) and leading >= 0 and type(speech) is int and speech > 0
            and round(leading * rate) + speech <= frames,
            "generated_positive_without_target_interval: " + record["row"]["id"])
    return round(leading * rate), round(leading * rate) + speech


def _samples(binding, row, policy):
    """The PCM bytes of the whole clip, checked to be the audio the record states."""
    canonical = policy["canonical"]
    with wave.open(io.BytesIO(read_bound(binding, policy["limits"]["max_source_bytes"])), "rb") as stream:
        require((stream.getframerate(), stream.getnchannels(), stream.getsampwidth())
                == (canonical["sample_rate_hz"], canonical["channels"], canonical["sample_width_bytes"]),
                "generated_positive_format: " + row["id"])
        payload = stream.readframes(stream.getnframes())
    require(hashlib.sha256(payload).hexdigest() == row["canonical"]["pcm_sha256"],
            "generated_positive_audio_changed: " + row["id"])
    return payload


def _row(record, directory, policy, route):
    """The catalog row of one positive record and the binding of its file."""
    row = record["row"]
    require(row["role"] == POSITIVE and row["variant"] == VARIANT and row["target_interval"] is None
            and row["split"] in SPLITS, "generated_positive_row: " + row["id"])
    path = safe_path(str(directory / row["source"]["path"]))
    require(path.is_file() and directory.resolve() in path.resolve().parents,
            "generated_positive_audio_path: " + row["id"])
    binding = file_identity(path, policy["limits"]["hash_read_bytes"])
    require(binding["sha256"] == row["source"]["sha256"], "generated_positive_audio_changed: " + row["id"])
    payload = _samples(binding, row, policy)
    rate = policy["canonical"]["sample_rate_hz"]
    width = policy["canonical"]["sample_width_bytes"] * policy["canonical"]["channels"]
    first, end = _utterance(record, rate, len(payload) // width)
    frames = end - first
    identifier = "%s-%s" % (row["provider"], row["id"])
    target = {"schema": policy["target_interval_schema"], "samples": [0, frames], "sample_rate_hz": rate,
              "authority": policy["short_tts_authority"], "verified": False, "listened_entirely": False,
              "full_phrase_confirmed": False, "train_admitted": False, "evaluation_eligible": False,
              "clock": TARGET_CLOCK, "source_original_rate_hz": rate, "source_original_native_enclosure": [0, frames],
              "mapping": TARGET_MAPPING, "uncertain_context_intervals": [], "outside_target_is_negative": False}
    catalog_row = {
        **{member: row[member] for member in INHERITED}, "schema": SCHEMA, "id": identifier, "base_id": identifier,
        "canonical": {**policy["canonical"], "frames": frames,
                      "pcm_sha256": hashlib.sha256(payload[first * width:end * width]).hexdigest()},
        "source": binding, "original": with_route({"rate": rate, "frames": frames}, route), "target_interval": target,
        "preparation": {"operation": OPERATION, "native_interval": [first, end],
                        "max_source_bytes": policy["limits"]["max_source_bytes"]}}
    return catalog_row, binding


def generated_positives(config, sources, authorities, policy):
    """The catalog positives of every listed set that has positive records.

    `sources` and `authorities` receive the audio and `records.json` bindings.
    """
    rows = []
    for entry in listed_sets(config):
        directory = Path(entry["directory"])
        binding, document = set_document(directory, policy)
        records = document.get(RECORDS, [])
        if records:
            authorities.append(binding)
        for record in records:
            row, audio = _row(record, directory, policy, entry["route"])
            rows.append(row)
            sources.append(audio)
    require(len({row["id"] for row in rows}) == len(rows), "duplicate_source_id")
    return rows
