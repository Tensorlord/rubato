"""Immutable private shared-negative corpus publication, without a fit or final use."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import wave

import numpy as np
import jsonschema
import scipy
import soundfile as sf

from acquire_public_negatives import TARGET
from annotation import require_private
from dataset import private_path, sha256, validate_registry_value
from prepared_runtime.document_schema import (
    EXTERNAL_NEGATIVES,
    OWNER_NEGATIVE_SELECTION,
    OWNER_TARGET_ABSENCE_CONFIRMATION,
    SHARED_NEGATIVE_CORPUS,
)
from shared_negatives import (
    NegativePreparationError,
    normalize_native_range,
    prepare_native_ranges,
    read_native_source,
    source_mass_accounting,
    validate_policy,
)


RECEIPT_SCHEMAS = {schema.name: schema for schema in (OWNER_TARGET_ABSENCE_CONFIRMATION, OWNER_NEGATIVE_SELECTION)}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def binding(path: Path) -> dict:
    return {
        "path": path.as_posix(),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validate_owner_negative_authority(source: dict, receipt: dict) -> None:
    """Bind current TRAIN designation separately from a target-absence claim."""
    if not RECEIPT_SCHEMAS[source["receipt_schema"]].matches(receipt):
        raise NegativePreparationError("owner_receipt_schema_mismatch")
    confirmed = receipt.get("target_phrase_absent_owner_confirmed") is True
    if (source["target_absence"] == "owner_confirmed_exact_source_bytes") != confirmed:
        raise NegativePreparationError("owner_target_absence_claim_unsupported")
    if not confirmed and (
        receipt.get("current_scope_authorized") is not True
        or receipt.get("selected_for") != "shared-training-negative"
    ):
        raise NegativePreparationError("owner_train_authority_missing")


def _owner_inputs(profile: dict, root: Path) -> tuple[list[dict], list[dict]]:
    intake_path = Path(profile["source_intake"])
    intake = load(intake_path)
    historical = root / profile["historical_gym_review"]
    old_review = load(historical)
    exclusions = old_review["excluded_from_current_training"]
    if not any(
        row["source_label"] == profile["historical_gym_label"]
        and not row["human_content_reviewed"]
        for row in exclusions
    ):
        raise NegativePreparationError("historical_exclusion_missing")
    authorities = [binding(intake_path), binding(historical)]
    inputs = []
    for source in profile["owner_sources"]:
        path = Path(source["path"])
        receipt_path = root / source["receipt"]
        receipt = load(receipt_path)
        source_binding = binding(path)
        if (
            not RECEIPT_SCHEMAS[source["receipt_schema"]].matches(receipt)
            or receipt["source_sha256"] != source_binding["sha256"]
            or Path(receipt["source_path"]).resolve() != path.resolve()
        ):
            raise NegativePreparationError("owner_receipt_binding_mismatch")
        validate_owner_negative_authority(source, receipt)
        group = next(
            (group for group in intake["groups"] if path.name in group["files"]), None
        )
        if group is None or group["source_occasion"] != source["source_session"]:
            raise NegativePreparationError("owner_occasion_binding_mismatch")
        if set(group["files"]) - {path.name} != set(
            source["related_sources_not_opened"]
        ):
            raise NegativePreparationError("owner_related_source_binding_mismatch")
        if (
            source["agent_listened"]
            or source["human_full_recording_review_claimed"]
            or source["speech_free_claimed"]
        ):
            raise NegativePreparationError("unsupported_owner_review_claim")
        authorities.append(binding(receipt_path))
        inputs.append(
            dict(
                source,
                source_kind="owner_recorded",
                split=profile["split"],
                owner_consent="explicit_owner_consent_local_only",
                source_binding=source_binding,
                authority_binding=binding(receipt_path),
                original_path=path.as_posix(),
            )
        )
    return inputs, authorities


def _external_inputs(profile: dict) -> tuple[list[dict], dict, list[dict]]:
    root = Path(profile["external_root"])
    manifest_path = root / profile["external_manifest"]
    manifest = load(manifest_path)
    if not EXTERNAL_NEGATIVES.matches(manifest):
        raise NegativePreparationError("external_manifest_schema")
    authorities = [binding(manifest_path)]
    authorities.extend(
        binding(private_path(root, name))
        for name in profile["external_provenance_files"]
    )
    inputs = []
    archive_ids = set()
    for row in manifest["files"]:
        if row["split"] != profile["split"]:
            continue
        speech = (
            row["source_id"] in profile["external_speech_source_ids"]
            and row["role"] == "speech_negative"
        )
        ambient = (
            row["source_id"] in profile["external_ambient_source_ids"]
            and row["role"] == "ambient_negative"
        )
        if not (speech or ambient):
            continue
        provenance = {}
        for singular, plural in (
            ("source", "sources"),
            ("license", "licenses"),
            ("attribution", "attributions"),
        ):
            value = manifest[plural][row[singular + "_id"]]
            validate_registry_value(singular, value)
            provenance[singular] = value
        path = private_path(root, row["name"])
        if sha256(path) != row["sha256"] or row["source_kind"] != "external_licensed":
            raise NegativePreparationError("external_source_binding_mismatch")
        source_id = row["source_id"]
        if source_id not in archive_ids:
            archive_name = Path(provenance["source"]["archive_url"]).name
            if archive_name == "content":
                archive_name = Path(provenance["source"]["archive_url"]).parent.name
            archive = private_path(root, "archives/" + archive_name)
            if sha256(archive) != provenance["source"]["archive_sha256"]:
                raise NegativePreparationError("external_archive_binding_mismatch")
            authorities.append(binding(archive))
            archive_ids.add(source_id)
        source_reference = {}
        if speech:
            if (
                row["transcript_screen_status"]
                != profile["external_speech_screen_status"]
            ):
                raise NegativePreparationError("speech_screening_missing")
            reader, chapter, _ = path.stem.split("-")
            if manifest["reader_split_assignment"].get(reader) != row["split"]:
                raise NegativePreparationError("external_reader_split_mismatch")
            transcript = private_path(
                root,
                "extracted/LibriSpeech/dev-clean/"
                + reader
                + "/"
                + chapter
                + "/"
                + reader
                + "-"
                + chapter
                + ".trans.txt",
            )
            sentences = dict(
                line.split(" ", 1) for line in transcript.read_text().splitlines()
            )
            sentence = sentences.get(path.stem)
            uncertain = (
                sentence is None
                or TARGET.search(" ".join(sentence.casefold().split())) is not None
            )
            original = transcript.parent / (path.stem + ".flac")
            source_reference = {
                "publisher_original": binding(original),
                "transcript": binding(transcript),
                "utterance_id": path.stem,
                "screening": manifest["screening"]["speech"],
                "target_or_uncertain": uncertain,
            }
        else:
            if row["transcript_screen_status"] != "source_description_only":
                raise NegativePreparationError("ambient_screening_scope_changed")
            source_reference = {
                "screening": manifest["screening"]["ambient"],
                "conversion": manifest["transformation"],
                "native_publisher_channel": binding(Path(profile["traffic_original"])),
            }
        inputs.append(
            dict(
                row,
                original_path=path.as_posix(),
                source_binding=binding(path),
                provenance=provenance,
                publisher_lineage=source_reference,
                sampling_stratum="licensed_speech" if speech else "ambient",
                occasion_ancestors=[row["source_session"]],
                known_content_exclusions=[],
            )
        )
    if not inputs or archive_ids != set(
        profile["external_speech_source_ids"] + profile["external_ambient_source_ids"]
    ):
        raise NegativePreparationError("requested_external_sources_missing")
    return inputs, manifest, authorities


def prepare_shared_negative_corpus(profile_path: Path) -> dict:
    """Publish one common manifest last; an interrupted directory is never admitted."""
    profile = load(profile_path)
    schema = load(
        Path(__file__).parent / "manifests/shared-negative-corpus.schema.json"
    )
    jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/profile", "$defs": schema["$defs"]}
    ).validate(profile)
    root = Path(profile["workspace"])
    if root.resolve() != Path.cwd().resolve() or profile["split"] != "train":
        raise NegativePreparationError("invalid_preparation_scope")
    policy_path = private_path(root, profile["policy_path"])
    policy = validate_policy(load(policy_path))
    owners, authority = _owner_inputs(profile, root)
    external, external_manifest, licenses = _external_inputs(profile)
    output_root = require_private(private_path(root, profile["output_root"]))
    audio_root = private_path(output_root, profile["layout"]["audio_directory"])
    manifest_path = private_path(output_root, profile["layout"]["manifest"])
    output_root.mkdir(parents=True, exist_ok=False)
    audio_root.mkdir()
    rows, sources = [], []
    pcm_identities = set()
    for index, source in enumerate(owners + external):
        path = Path(source["original_path"])
        native, native_evidence = read_native_source(path)
        source_record = dict(source, native=native_evidence)
        if source["source_kind"] == "external_licensed":
            lineage = source["publisher_lineage"]
            original = lineage.get(
                "publisher_original", lineage.get("native_publisher_channel")
            )
            with sf.SoundFile(original["path"]) as publisher:
                if (
                    publisher.samplerate != native_evidence["source_rate"]
                    or publisher.channels != native_evidence["source_channels"]
                ):
                    raise NegativePreparationError("publisher_native_format_mismatch")
                publisher_pcm = publisher.read(
                    frames=len(native), dtype="int16", always_2d=True
                )
                if not np.array_equal(publisher_pcm, native):
                    raise NegativePreparationError("publisher_native_pcm_mismatch")
                if source["role"] == "speech_negative" and publisher.frames != len(
                    native
                ):
                    raise NegativePreparationError("publisher_native_count_mismatch")
            source_record["publisher_pcm_verified"] = True
        content = source["known_content_exclusions"]
        if source.get("publisher_lineage", {}).get("target_or_uncertain"):
            content = [[0, len(native)]]
        ranges, rejected = prepare_native_ranges(
            native, native_evidence, policy, content
        )
        source_record["exclusions"] = rejected
        source_record["admitted_output_names"] = []
        for interval in ranges:
            try:
                pcm, transform = normalize_native_range(
                    native, interval, native_evidence, policy
                )
            except NegativePreparationError as error:
                rejected.append({"source_interval": interval, "reason": str(error)})
                continue
            if transform["pcm_sha256"] in pcm_identities:
                rejected.append(
                    {"source_interval": interval, "reason": "duplicate_normalized_pcm"}
                )
                continue
            pcm_identities.add(transform["pcm_sha256"])
            name = f"{index:04d}-{interval[0]}-{interval[1]}.wav"
            destination = audio_root / name
            with destination.open("xb") as handle, wave.open(handle, "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(pcm.dtype.itemsize)
                output.setframerate(policy.target_rate)
                output.writeframes(pcm.tobytes())
            entry = {
                key: source[key]
                for key in (
                    "source_id",
                    "source_kind",
                    "source_session",
                    "role",
                    "sampling_stratum",
                    "split",
                    "occasion_ancestors",
                )
            }
            entry.update(
                name=destination.relative_to(output_root).as_posix(),
                sha256=sha256(destination),
                pcm_sha256=transform["pcm_sha256"],
                eligible_hops=transform["eligible_hops"],
                source_index=index,
                transform=transform,
                frontend_reset=True,
                source_label_authority="owner_train_designation"
                if source["source_kind"] == "owner_recorded"
                else "licensed_transcript_or_description",
            )
            rows.append(entry)
            source_record["admitted_output_names"].append(entry["name"])
        if (
            not source_record["admitted_output_names"]
            and source["role"] != "speech_negative"
        ):
            raise NegativePreparationError("source_has_no_admitted_negative_ranges")
        if sha256(path) != source["source_binding"]["sha256"]:
            raise NegativePreparationError("source_changed_during_preparation")
        for value in source.get("publisher_lineage", {}).values():
            if (
                isinstance(value, dict)
                and {"path", "sha256", "bytes"} <= value.keys()
                and binding(Path(value["path"])) != value
            ):
                raise NegativePreparationError("publisher_changed_during_preparation")
        sources.append(source_record)
        del native
    accounting = source_mass_accounting(rows, policy)
    for row, mass in zip(rows, accounting["per_hop_mass"]):
        row["conditional_negative_hop_mass"] = mass
    runtime = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "soundfile": sf.__version__,
        "libsndfile": sf.__libsndfile_version__,
        "normalization_source": binding(
            Path(__file__).with_name("shared_negatives.py")
        ),
        "publication_source": binding(Path(__file__)),
    }
    manifest = {
        **SHARED_NEGATIVE_CORPUS.fields(),
        "split": profile["split"],
        "shared_by": profile["shared_by"],
        "format": external_manifest["format"],
        "profile": binding(profile_path),
        "policy": binding(policy_path),
        "policy_values": policy.values(),
        "runtime": runtime,
        "files": rows,
        "sources": sources,
        "authority_bindings": authority + licenses,
        "accounting": accounting,
        "transform_contract": profile["transform_contract"],
        "review_claims": profile["review_claims"],
        "integration_status": profile["integration_status"],
    }
    # Exact input and authority bytes must still match when the manifest becomes visible.
    for original in manifest["authority_bindings"]:
        if binding(Path(original["path"])) != original:
            raise NegativePreparationError("authority_changed_during_preparation")
    jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/corpus", "$defs": schema["$defs"]}
    ).validate(manifest)
    write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    arguments = parser.parse_args()
    result = prepare_shared_negative_corpus(arguments.profile.resolve())
    print(
        json.dumps(
            {
                "files": len(result["files"]),
                "sources": len(result["sources"]),
                "source_mass": result["accounting"]["source_mass"],
                "stratum_mass": result["accounting"]["stratum_mass"],
                "eligible_hops": result["accounting"]["eligible_hops"],
            }
        )
    )


if __name__ == "__main__":
    main()
