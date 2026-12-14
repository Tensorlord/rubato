"""Development-split material for the development gate: the selection, the extraction plan, the sets document.

The development gate (`development_gate.py`) scores a head on stored feature windows of development-only
negatives. Nothing else writes those windows or the sets document that names them. Three steps do:

    python -B -m tool.personal_wake_word.development_gate_material plan --selection SELECTION.json \\
        [--output MATERIAL.json]
    python -B -m tool.personal_wake_word.feature_extraction extract-development --backend BACKEND.json \\
        --material MATERIAL.json --qualification RESULT.json --store NEW_STORE_DIR
    python -B -m tool.personal_wake_word.development_gate_material sets --material MATERIAL.json \\
        --store STORE_DIR --store-root PATH_THE_TRAINER_READS --output SETS.json

`plan` needs no GPU and writes nothing without `--output`; it prints, per set, the clips, streams, frontend hops,
stored windows and scored minutes, and the split-group check. The selection document (kind
`development-gate-selection`, outside the repository) names the sets, their negative kinds, the wake limit and the
minimum exposure of each, and the record files that prove every selected split group is a development group.
"""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

from .development_gate import (NON_PHRASE, POSITIVE, SET_KIND_MEMBER, require_current_version, set_kind,
                               validate_sets_document)
from .document_kinds import (DEVELOPMENT_GATE_MATERIAL, DEVELOPMENT_GATE_SELECTION, DEVELOPMENT_GATE_SETS,
                             has_kind, write_kind)
from .intake.admission import identity_tokens
from .intake.frontend import negative_eligible_ends
from .intake.profile import IntakeError, load_profile, parse_metadata, require
from .positive_gate_clips import is_gate_positive, read_positive_clips
from .prepared_runtime.contract import ContractError
from .prepared_runtime.geometry import PROFILES_PATH
from .prepared_runtime.stream_evaluation_inputs import HeldOutClip, load_clip_pcm, read_held_out_clips
from .prepared_runtime.stream_scoring import SAMPLE_RATE, STEP_SAMPLES
from .split_group_report import SplitGroupReportRefused, build_report, registry_facts, split_report_facts
from .training_sample import SAMPLE_MAXIMUM_SELECTED_FILE_BYTES

# The only split the gate may read. It is a rule of the gate, not a setting: never `train`, never `final`.
DEVELOPMENT_SPLIT = "development"
# Internal bound on the documents this module reads; nobody sets it differently per run.
MAXIMUM_DOCUMENT_BYTES = 64 * 1024 * 1024
EXIT_SHORT_EXPOSURE = 1
EXIT_REFUSED = 2
SELECTION_MEMBERS = {"kind", "version", "profile_id", "maximum_stream_seconds", "registries", "split_reports",
                     "sets"}
SET_MEMBERS = {"name", "channel", SET_KIND_MEMBER, "directory", "negative_kinds", "maximum_wakes_per_minute",
               "minimum_exposure_minutes"}
# A positive set selects the rows of one channel and one context; a wake counts from the step that holds the
# first sample of the phrase to `detection_tail_steps` steps after the one that holds its last sample.
POSITIVE_SET_MEMBERS = {"name", "channel", SET_KIND_MEMBER, "directory", "context", "minimum_recall",
                        "detection_tail_steps"}
MATERIAL_MEMBERS = {"kind", "version", "profile", "sets"}
MATERIAL_SET_MEMBERS = {"name", "channel", SET_KIND_MEMBER, "maximum_wakes_per_minute", "minimum_exposure_minutes",
                        "streams"}
MATERIAL_POSITIVE_SET_MEMBERS = {"name", "channel", SET_KIND_MEMBER, "minimum_recall", "streams"}
STREAM_MEMBERS = {"id", "split_group", "samples", "windows", "array", "clips"}
# A positive stream is one clip: only the detection region is stored (`region`, inclusive step numbers).
POSITIVE_STREAM_MEMBERS = STREAM_MEMBERS | {"region", "foreground_span", "attributes"}
ATTRIBUTE_MEMBERS = {"context", "voice", "text_id", "text_family", "privacy"}
# A rendered positive has no listed text: the dataset states its text id and family as null (`positive_gate_clips`).
NULLABLE_ATTRIBUTE_MEMBERS = {"text_id", "text_family"}
# The owner's recordings are acceptance material, not development material: public and synthetic rows. A positive whose
# synthetic or public voice lies over the owner's background is admitted too (`positive_gate_clips.is_gate_positive`).
POSITIVE_PRIVACY = ("public", "synthetic")
CLIP_MEMBERS = {"id", "kind", "source", "path", "frames", "file_sha256", "pcm_sha256"}
STEP_SECONDS = STEP_SAMPLES / SAMPLE_RATE
# The `.npy` header of a float32 array of this rank is 128 bytes; used only for the size estimate.
NPY_HEADER_BYTES = 128


def _text(value):
    return type(value) is str and bool(value.strip())


def _number(value, *, positive):
    return (type(value) in (int, float) and math.isfinite(value) and (value > 0 if positive else value >= 0))


def _read_document(path):
    content = Path(path).read_bytes()
    require(len(content) <= MAXIMUM_DOCUMENT_BYTES, "development_gate_document_size")
    return parse_metadata(content, MAXIMUM_DOCUMENT_BYTES)


def _paths(value, reason):
    require(type(value) is list and all(_text(item) and Path(item).is_absolute() for item in value), reason)
    return value


def validate_selection(document):
    """Closed shape of the selection document; every value is the operator's, none is defaulted."""
    require_current_version(document, DEVELOPMENT_GATE_SELECTION, "development_gate_selection")
    require(has_kind(document, DEVELOPMENT_GATE_SELECTION) and set(document) == SELECTION_MEMBERS
            and _text(document["profile_id"]) and _number(document["maximum_stream_seconds"], positive=True),
            "development_gate_selection")
    registries = _paths(document["registries"], "development_gate_selection")
    reports = _paths(document["split_reports"], "development_gate_selection")
    require(bool(registries) or bool(reports), "development_gate_selection")
    sets = document["sets"]
    require(type(sets) is list and bool(sets), "development_gate_selection")
    names = set()
    for entry in sets:
        require(type(entry) is dict and _text(entry.get("name")) and entry["name"] not in names
                and "/" not in entry["name"] and _text(entry.get("channel")) and _text(entry.get("directory"))
                and Path(entry["directory"]).is_absolute(), "development_gate_selection")
        if set_kind(entry) == POSITIVE:
            require(set(entry) == POSITIVE_SET_MEMBERS and _text(entry["context"])
                    and _number(entry["minimum_recall"], positive=False) and entry["minimum_recall"] <= 1
                    and type(entry["detection_tail_steps"]) is int and entry["detection_tail_steps"] >= 0,
                    "development_gate_selection")
        else:
            require(set(entry) == SET_MEMBERS
                    and type(entry["negative_kinds"]) is list and bool(entry["negative_kinds"])
                    and all(_text(kind) for kind in entry["negative_kinds"])
                    and len(set(entry["negative_kinds"])) == len(entry["negative_kinds"])
                    and _number(entry["maximum_wakes_per_minute"], positive=False)
                    and _number(entry["minimum_exposure_minutes"], positive=True), "development_gate_selection")
        names.add(entry["name"])
    return document


def load_selection(path):
    return validate_selection(_read_document(path))


def stream_indices(samples, profile):
    """Step numbers of the stored windows of a stream of `samples` samples: the steps the phone scores.

    The same rule as a negative record of the TRAIN store (`negative_eligible_ends`): no window before the
    runtime's warmup, which is where the gate starts counting too.
    """
    ends = [hop * profile.hop for hop in range(1, samples // profile.hop + 1)]
    return [end // profile.hop - 1 for end in negative_eligible_ends(ends, profile)]


def stream_step_indices(stream, profile):
    """Step numbers of the stored windows of a planned stream: its region if it has one, else the runtime steps."""
    if "region" in stream:
        return list(range(stream["region"]["first_step"], stream["region"]["last_step"] + 1))
    return stream_indices(stream["samples"], profile)


def _group_splits(selection):
    """`{group tokens: splits}` of the registry and split report files, and the report that none crosses."""
    pairs = []
    try:
        for path in selection["registries"]:
            pairs.extend(registry_facts(path)[0])
        for path in selection["split_reports"]:
            pairs.extend(split_report_facts(path)[0])
        report = build_report(selection["registries"], selection["split_reports"])
    except SplitGroupReportRefused as refusal:
        raise IntakeError("development_gate_split_records: " + str(refusal)) from None
    require(not report["crossing"] and not report["split_reports_with_a_differing_claim"],
            "development_gate_split_group_crossing")
    splits = {}
    for split, group in pairs:
        splits.setdefault(identity_tokens(group), set()).add(split)
    return splits, report


def _set_clips(entry, group_splits):
    """The development clips of the set's kinds; each group is a development group in every record file."""
    try:
        clips = read_held_out_clips(entry["directory"], DEVELOPMENT_SPLIT)
    except ContractError as error:
        raise IntakeError(f"development_gate_clips: {entry['name']}: {error}") from None
    clips = [clip for clip in clips if clip.kind in entry["negative_kinds"]]
    require(bool(clips), "development_gate_set_empty: " + entry["name"])
    _check_clips(clips, group_splits)
    return clips


def _check_clips(clips, group_splits):
    """Every clip's group is a development group in every record file, and its audio is the recorded one."""
    for clip in clips:
        known = group_splits.get(identity_tokens(clip.split_group))
        require(known == {DEVELOPMENT_SPLIT}, "development_gate_group_split: " + clip.split_group)
        try:
            load_clip_pcm(clip)
        except ContractError as error:
            raise IntakeError(f"development_gate_clips: {clip.clip_id}: {error}") from None


def _positive_clips(entry, group_splits):
    """The development positive clips of the set's channel and context, with their attributes.

    Only rows `is_gate_positive` admits: public or synthetic rows, and a synthetic or public voice over the owner's
    background; the owner's own recordings are the acceptance material.
    """
    try:
        found = read_positive_clips(entry["directory"], DEVELOPMENT_SPLIT)
    except ContractError as error:
        raise IntakeError(f"development_gate_clips: {entry['name']}: {error}") from None
    require(all(is_gate_positive(item) for item in found), "development_gate_positive_privacy")
    found = [item for item in found if item.channel == entry["channel"] and item.context == entry["context"]]
    require(bool(found), "development_gate_set_empty: " + entry["name"])
    _check_clips([item.clip for item in found], group_splits)
    return found


def _chunks(clips, limit_samples):
    """Consecutive clips cut into `ceil(total / limit)` streams of about equal length (cut after a whole clip)."""
    total = sum(clip.frames for clip in clips)
    count = -(-total // limit_samples)
    chunks, current, running, next_cut = [], [], 0, 1
    for clip in clips:
        current.append(clip)
        running += clip.frames
        if next_cut < count and running * count >= next_cut * total:
            chunks.append(current)
            current, next_cut = [], next_cut + 1
    if current:
        chunks.append(current)
    return chunks


def _clip_entry(clip):
    return {"id": clip.clip_id, "kind": clip.kind, "source": clip.source, "path": clip.path.resolve().as_posix(),
            "frames": clip.frames, "file_sha256": clip.file_sha256, "pcm_sha256": clip.pcm_sha256}


def array_name(stream_id):
    """File name of a stream's array in the store; the id may hold characters a path must not."""
    return hashlib.sha256(stream_id.encode("utf-8")).hexdigest() + ".npy"


def _streams(entry, clips, profile, limit_samples):
    groups = {}
    for clip in sorted(clips, key=lambda item: item.clip_id):
        groups.setdefault(clip.split_group, []).append(clip)
    streams = []
    for group, members in sorted(groups.items()):
        for number, chunk in enumerate(_chunks(members, limit_samples)):
            samples = sum(clip.frames for clip in chunk)
            windows = len(stream_indices(samples, profile))
            identifier = f"{entry['name']}/{group}/{number:03d}"
            require(windows > 0, "development_gate_stream_short: " + identifier)
            require(NPY_HEADER_BYTES + windows * profile.document["selected"]["window_bytes"]
                    <= SAMPLE_MAXIMUM_SELECTED_FILE_BYTES, "development_gate_stream_bytes: " + identifier)
            streams.append({"id": identifier, "split_group": group, "samples": samples, "windows": windows,
                            "array": array_name(identifier), "clips": [_clip_entry(clip) for clip in chunk]})
    return streams


def detection_region(first_sample, last_sample, samples, profile, *, tail_steps):
    """Inclusive step numbers `(first, last)` in which a wake at the phone counts as a detection of the phrase.

    The first step is the one that holds the first sample of the phrase: a step that ended before it saw no
    phrase, so a wake there is not a detection. The last is `tail_steps` after the step that holds the last
    sample. The lead-in (the samples before the phrase) must be at least the warmup plus one step, and the
    phrase must end inside a complete hop, so that every step of the region exists.
    """
    first, last = first_sample // profile.hop, last_sample // profile.hop
    complete_steps = samples // profile.hop
    require(first >= profile.warmup_hops + 1, "development_gate_positive_lead_in")
    require(last < complete_steps, "development_gate_positive_span")
    return first, min(last + tail_steps, complete_steps - 1)


def _positive_streams(entry, positives, profile):
    """One stream per clip, self-contained; only the steps of the detection region are stored."""
    streams = []
    for item in sorted(positives, key=lambda value: value.clip.clip_id):
        clip = item.clip
        first, last = detection_region(item.first_sample, item.last_sample, clip.frames, profile,
                                       tail_steps=entry["detection_tail_steps"])
        identifier = f"{entry['name']}/{clip.clip_id}"
        windows = last - first + 1
        require(NPY_HEADER_BYTES + windows * profile.document["selected"]["window_bytes"]
                <= SAMPLE_MAXIMUM_SELECTED_FILE_BYTES, "development_gate_stream_bytes: " + identifier)
        streams.append({"id": identifier, "split_group": clip.split_group, "samples": clip.frames,
                        "windows": windows, "array": array_name(identifier), "clips": [_clip_entry(clip)],
                        "region": {"first_step": first, "last_step": last},
                        "foreground_span": [item.first_sample, item.last_sample],
                        "attributes": item.attributes})
    return streams


def scored_minutes(windows):
    return windows * STEP_SECONDS / 60


def plan_material(selection, profile):
    """The extraction plan and its report. The plan is `None` when a set holds less than its minimum exposure."""
    require(profile.identity == selection["profile_id"] and profile.hop == STEP_SAMPLES, "development_gate_profile")
    group_splits, split_report = _group_splits(selection)
    limit_samples = int(selection["maximum_stream_seconds"] * SAMPLE_RATE)
    require(limit_samples >= STEP_SAMPLES, "development_gate_selection")
    sets, summaries, seen = [], [], set()
    for entry in selection["sets"]:
        positive = set_kind(entry) == POSITIVE
        if positive:
            positives = _positive_clips(entry, group_splits)
            clips = [item.clip for item in positives]
        else:
            clips = _set_clips(entry, group_splits)
        require(not seen.intersection(clip.clip_id for clip in clips), "development_gate_clip_repeated")
        seen.update(clip.clip_id for clip in clips)
        streams = (_positive_streams(entry, positives, profile) if positive
                   else _streams(entry, clips, profile, limit_samples))
        windows = sum(stream["windows"] for stream in streams)
        minutes = scored_minutes(windows)
        summary = {
            "name": entry["name"], "clips": len(clips),
            "split_groups": len({clip.split_group for clip in clips}), "streams": len(streams),
            "audio_minutes": sum(clip.frames for clip in clips) / SAMPLE_RATE / 60,
            "frontend_hops": sum(stream["samples"] // profile.hop for stream in streams),
            "stored_windows": windows, "scored_minutes": minutes,
            "store_bytes": sum(NPY_HEADER_BYTES + stream["windows"] * profile.document["selected"]["window_bytes"]
                               for stream in streams)}
        if positive:
            sets.append({"name": entry["name"], "channel": entry["channel"], SET_KIND_MEMBER: POSITIVE,
                         "minimum_recall": entry["minimum_recall"], "streams": streams})
            # A positive set has no exposure to reach: its rows are its size, and each stores its region only.
            summaries.append({**summary, SET_KIND_MEMBER: POSITIVE, "channel": entry["channel"],
                              "context": entry["context"], "minimum_recall": entry["minimum_recall"],
                              "exposure_met": True})
        else:
            sets.append({"name": entry["name"], "channel": entry["channel"], SET_KIND_MEMBER: NON_PHRASE,
                         "maximum_wakes_per_minute": entry["maximum_wakes_per_minute"],
                         "minimum_exposure_minutes": entry["minimum_exposure_minutes"], "streams": streams})
            summaries.append({**summary, SET_KIND_MEMBER: NON_PHRASE, "negative_kinds": entry["negative_kinds"],
                              "minimum_exposure_minutes": entry["minimum_exposure_minutes"],
                              "maximum_wakes_per_minute": entry["maximum_wakes_per_minute"],
                              "exposure_met": minutes >= entry["minimum_exposure_minutes"]})
    report = {"split": DEVELOPMENT_SPLIT, "profile": profile.identity, "warmup_hops": profile.warmup_hops,
              "sets": summaries,
              "totals": {key: sum(item[key] for item in summaries)
                         for key in ("clips", "streams", "frontend_hops", "stored_windows", "scored_minutes",
                                     "store_bytes")},
              "short_sets": [item["name"] for item in summaries if not item["exposure_met"]],
              "split_group_report": {"split_groups": split_report["split_groups"],
                                     "split_groups_per_split": split_report["split_groups_per_split"],
                                     "crossing": split_report["crossing"], "inputs": len(split_report["inputs"])},
              "selected_split_groups": sorted({stream["split_group"] for item in sets for stream in item["streams"]})}
    material = None if report["short_sets"] else write_kind(
        {"profile": {"identity": profile.identity, "sha256": profile.fingerprint}, "sets": sets},
        DEVELOPMENT_GATE_MATERIAL)
    return material, report


def _validate_stream(stream, profile, *, positive):
    members = POSITIVE_STREAM_MEMBERS if positive else STREAM_MEMBERS
    require(type(stream) is dict and set(stream) == members and _text(stream["id"])
            and _text(stream["split_group"]) and stream["array"] == array_name(stream["id"])
            and type(stream["clips"]) is list and bool(stream["clips"])
            and all(type(clip) is dict and set(clip) == CLIP_MEMBERS and type(clip["frames"]) is int
                    for clip in stream["clips"])
            and stream["samples"] == sum(clip["frames"] for clip in stream["clips"]), "development_gate_material")
    if positive:
        region, span, attributes = stream["region"], stream["foreground_span"], stream["attributes"]
        require(len(stream["clips"]) == 1 and type(region) is dict
                and set(region) == {"first_step", "last_step"}
                and all(type(region[name]) is int for name in region)
                and type(span) is list and len(span) == 2 and all(type(sample) is int for sample in span)
                and type(attributes) is dict and set(attributes) == ATTRIBUTE_MEMBERS
                and all(_text(attributes[name]) or (name in NULLABLE_ATTRIBUTE_MEMBERS and attributes[name] is None)
                        for name in ATTRIBUTE_MEMBERS), "development_gate_material")
        # The region starts at the step of the phrase's first sample, after the lead-in, and ends inside the clip.
        require(0 <= span[0] <= span[1] and region["first_step"] == span[0] // profile.hop
                and region["first_step"] >= profile.warmup_hops + 1
                and span[1] // profile.hop <= region["last_step"] < stream["samples"] // profile.hop,
                "development_gate_material")
    require(stream["windows"] == len(stream_step_indices(stream, profile)) and stream["windows"] > 0,
            "development_gate_material")


def validate_material(document, profile):
    """Closed shape of the plan; its arithmetic must agree with the profile it names."""
    require_current_version(document, DEVELOPMENT_GATE_MATERIAL, "development_gate_material")
    require(has_kind(document, DEVELOPMENT_GATE_MATERIAL) and set(document) == MATERIAL_MEMBERS
            and document["profile"] == {"identity": profile.identity, "sha256": profile.fingerprint}
            and type(document["sets"]) is list and bool(document["sets"]), "development_gate_material")
    names, arrays = set(), set()
    for entry in document["sets"]:
        require(type(entry) is dict, "development_gate_material")
        positive = set_kind(entry) == POSITIVE
        if positive:
            require(set(entry) == MATERIAL_POSITIVE_SET_MEMBERS and _number(entry["minimum_recall"], positive=False)
                    and entry["minimum_recall"] <= 1, "development_gate_material")
        else:
            require(set(entry) == MATERIAL_SET_MEMBERS and _number(entry["maximum_wakes_per_minute"], positive=False)
                    and _number(entry["minimum_exposure_minutes"], positive=True), "development_gate_material")
        require(_text(entry["name"]) and _text(entry["channel"]) and entry["name"] not in names
                and type(entry["streams"]) is list and bool(entry["streams"]), "development_gate_material")
        names.add(entry["name"])
        for stream in entry["streams"]:
            _validate_stream(stream, profile, positive=positive)
            require(stream["array"] not in arrays, "development_gate_material")
            arrays.add(stream["array"])
    return document


def load_material(path, profile):
    return validate_material(_read_document(path), profile)


def stream_clips(stream):
    """The stream's clips as the records state them, for re-reading and re-verifying the audio."""
    return [HeldOutClip(clip["id"], clip["kind"], stream["split_group"], clip["source"], Path(clip["path"]),
                        clip["frames"], clip["file_sha256"], clip["pcm_sha256"]) for clip in stream["clips"]]


def stream_pcm(stream):
    """The stream's samples: its clips in order, each checked against its record."""
    parts = []
    for clip in stream_clips(stream):
        try:
            parts.append(load_clip_pcm(clip))
        except ContractError as error:
            raise IntakeError(f"development_gate_clips: {clip.clip_id}: {error}") from None
    pcm = np.concatenate(parts)
    require(len(pcm) == stream["samples"], "development_gate_material")
    return pcm


def _array_row(stream, store, profile):
    payload = (store / stream["array"]).read_bytes()
    require(len(payload) <= SAMPLE_MAXIMUM_SELECTED_FILE_BYTES, "development_gate_stream_bytes: " + stream["id"])
    windows = np.load(io.BytesIO(payload), allow_pickle=False)
    require(windows.dtype == np.dtype("float32")
            and windows.shape == (stream["windows"], profile.frames, profile.dimensions)
            and bool(np.isfinite(windows).all()), "development_gate_array_layout: " + stream["id"])
    row = {"id": stream["id"], "indices": stream_step_indices(stream, profile),
           "array": {"relative": stream["array"], "bytes": len(payload),
                     "sha256": hashlib.sha256(payload).hexdigest()}}
    if "region" in stream:
        row["region"] = dict(stream["region"])
    return row


def build_sets_document(material, store, store_root, profile):
    """The `development-gate-sets` document of the arrays in `store`, with the limits the plan carries."""
    store = Path(store)
    require(_text(store_root) and store.is_dir(), "development_gate_store")
    expected = {stream["array"] for entry in material["sets"] for stream in entry["streams"]}
    require({path.name for path in store.iterdir()} == expected, "development_gate_store_members")
    sets, short = [], []
    for entry in material["sets"]:
        rows = [_array_row(stream, store, profile) for stream in entry["streams"]]
        if set_kind(entry) == POSITIVE:
            sets.append({"name": entry["name"], "channel": entry["channel"], SET_KIND_MEMBER: POSITIVE,
                         "minimum_recall": entry["minimum_recall"], "rows": rows})
            continue
        sets.append({"name": entry["name"], "channel": entry["channel"], SET_KIND_MEMBER: NON_PHRASE,
                     "maximum_wakes_per_minute": entry["maximum_wakes_per_minute"], "rows": rows})
        if scored_minutes(sum(len(row["indices"]) for row in rows)) < entry["minimum_exposure_minutes"]:
            short.append(entry["name"])
    require(not short, "development_gate_exposure_short: " + ", ".join(short))
    document = write_kind({"store_root": store_root, "sets": sets}, DEVELOPMENT_GATE_SETS)
    return validate_sets_document(document, warmup_steps=profile.warmup_hops)


def _write_exclusive(path, document):
    try:
        target = Path(path).open("x", encoding="utf-8")
    except FileExistsError:
        raise IntakeError("development_gate_output_exists") from None
    with target:
        json.dump(document, target, sort_keys=True, allow_nan=False)


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="development_gate_material", description=__doc__.split("\n")[0])
    parser.add_argument("--profiles", type=Path, default=PROFILES_PATH,
                        help="intake profiles file (default: the repository's)")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="select development material and report; writes only with --output")
    plan.add_argument("--selection", type=Path, required=True)
    plan.add_argument("--output", type=Path, help="the extraction plan (must not exist)")
    sets = commands.add_parser("sets", help="write the sets document of an extracted store")
    sets.add_argument("--material", type=Path, required=True)
    sets.add_argument("--store", type=Path, required=True)
    sets.add_argument("--store-root", required=True, help="where the trainer reads the store (written into the document)")
    sets.add_argument("--output", type=Path, required=True, help="the sets document (must not exist)")
    return parser.parse_args(argv)


def main(argv=None):
    args = _arguments(argv)
    try:
        if args.command == "plan":
            selection = load_selection(args.selection)
            profile = load_profile(args.profiles, selection["profile_id"])
            material, report = plan_material(selection, profile)
            if args.output is not None and material is not None:
                _write_exclusive(args.output, material)
                report["material"] = str(args.output)
            print(json.dumps(report, indent=2, sort_keys=True))
            return EXIT_SHORT_EXPOSURE if material is None else 0
        selection_profile = _read_document(args.material)["profile"]["identity"]
        profile = load_profile(args.profiles, selection_profile)
        material = load_material(args.material, profile)
        document = build_sets_document(material, args.store, args.store_root, profile)
        _write_exclusive(args.output, document)
        print(json.dumps({"sets": [{"name": entry["name"], "rows": len(entry["rows"]),
                                    "minutes": scored_minutes(sum(len(row["indices"]) for row in entry["rows"])),
                                    **({"minimum_recall": entry["minimum_recall"]}
                                       if entry[SET_KIND_MEMBER] == POSITIVE
                                       else {"maximum_wakes_per_minute": entry["maximum_wakes_per_minute"]})}
                                   for entry in document["sets"]],
                          "warmup_steps": profile.warmup_hops, "output": str(args.output)}, indent=2, sort_keys=True))
        return 0
    except IntakeError as refusal:
        print("development gate material refused: " + str(refusal), file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
