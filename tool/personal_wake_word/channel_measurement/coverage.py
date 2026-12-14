"""Coverage check: does a channel family produce what a device produces?

Coverage ratio. Every clip of the measurement playlist is rendered through the family `renderings` times, each time with
the draw and the transform seed the renderer derives for a row (`channel_rows.channel_member`) and, when the runtime
configuration states `foreground_level`, at the level a row's mix would draw (`foreground_level.clip_at_drawn_level`),
since a family sees its rows' sound at that level. A device's passes take the clips as the playlist holds them, and the
report then states the setting. Renderings and device
passes go through the measurement's frontend (`measurement.render_clips`), and two of them differ by the paired cosine
distance of the measurement report (`measurement.cosine_distance`). A clip's ratio is the smallest distance between the
device's first pass and a rendering, divided by the distance between the device's two passes. The family's coverage
ratio on the device is the median over the clips, and the family covers the device when it is at most the threshold.

Devices. A real device's two passes are two captures of the playlist, cut by the measurement's aligner. A virtual device
is a fixed chain from configuration; its two passes are two renderings with different seeds, its result is marked
`virtual` and has no verdict.

A clip without a baseline (the two passes do not differ, as when a gate holds the whole clip at its floor in both) or
too short for one embedding has no ratio; the report lists it. A device none of whose clips has a ratio is refused.

Range check. When the run is configured, before a capture is read or a family rendered, the fitted chain of a real
device and the chain of a virtual device are checked against every family step by step. A step is inside when one
family step of its kind admits each of its parameters: a value inside the bounds of a range, one of a `choice`, or equal
to a fixed value. Otherwise the report names, for the family step of that kind that admits most of them, each parameter
outside (`<kind>.<parameter>`); a step of a kind the family does not have is named by its kind. The order of the steps
and the family steps a device lacks are not checked.

Configuration. The families are channel definitions of the runtime configuration, named by id, so the check sees the
definitions rows are rendered with. The coverage configuration states the rest, closed and without defaults:
`{"version": 1, "renderings": N, "threshold": T, "families": [id, ...], "devices": [device, ...]}`, where a device is
`{"id", "capture", "repeat_capture"}` with an optional `fitted_chain`, or `{"id", "virtual": {"chain", "seed"}}`.
Capture paths are absolute or relative to the coverage configuration's directory.

Renderings are train rows to the material custody: a family may name train material only.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from ...dataset_batch.channel_family import CHOICE, INTEGER_UNIFORM, is_finite_number, possible_transforms
from ...dataset_batch.channel_rows import Channel, channel_member, channels_of, validate_channel_configuration
from ...dataset_batch.channel_step import channel_materials
from ...dataset_batch.custody import digest
from ...dataset_batch.foreground_level import SETTING as FOREGROUND_LEVEL, clip_at_drawn_level, validate_foreground_level
from ...dataset_batch.microphone_channel import apply_chain, chain_digest, validate_chain
from ...dataset_batch.source_route import TRANSFORM
from ..document_kinds import TRAIN_SPLIT
from .alignment import align_capture, read_capture_wav
from .measurement import cosine_distance, cut_pass, playlist_originals, render_clips
from .playlist import SAMPLE_RATE_HZ, MeasurementRefusal, manifest_digest, require
from .validation import BASELINE_DEGENERATE, BASELINE_DISTANCE_MIN

CONFIGURATION_VERSION = 1
CONFIGURATION_MEMBERS = frozenset(("version", "renderings", "threshold", "families", "devices"))
REAL_DEVICE_MEMBERS = frozenset(("id", "capture", "repeat_capture"))
FITTED_CHAIN = "fitted_chain"
VIRTUAL_DEVICE_MEMBERS = frozenset(("id", "virtual"))
VIRTUAL_MEMBERS = frozenset(("chain", "seed"))
REPORT_VERSION = 1
REPORT_KIND = "channel-coverage-report"
REPORT_FILE_NAME = "channel_coverage_report.json"
# How many clips, worst first, a result names apart from its full list.
WORST_CLIP_COUNT = 5

# Refusals; a device whose repeat pass is a copy of the first is refused with the report's `BASELINE_DEGENERATE`.
CONFIGURATION_INVALID = "coverage_configuration_invalid"
FAMILY_UNKNOWN = "coverage_family_unknown"
REPEAT_PASS_MISSING = "repeat_pass_missing"
RENDERING_FAILED = "coverage_rendering_failed"
NO_CLIP_MEASURED = "coverage_no_clip_measured"
# Why a clip has no ratio, besides `BASELINE_DEGENERATE`.
CLIP_WITHOUT_EMBEDDINGS = "clip_without_embeddings"
# What the range check finds.
VALUE_OUTSIDE_RANGE = "value_outside_range"
STEP_NOT_IN_FAMILY = "step_not_in_family"


@dataclass(frozen=True)
class RealDevice:
    id: str
    capture: Path
    repeat_capture: Path
    fitted_chain: list | None


@dataclass(frozen=True)
class VirtualDevice:
    id: str
    chain: list
    seed: int


@dataclass(frozen=True)
class Family:
    """A configured channel and the digest of its definition (a family row's `family_digest`)."""

    channel: Channel
    definition_digest: str


@dataclass(frozen=True)
class CoverageConfiguration:
    """A checked coverage run; built by `configure_coverage`.

    `range_check` holds, for each family and each device with a fitted or virtual chain, what of that chain lies
    outside the family (`check_ranges`).
    """

    renderings: int
    threshold: float
    families: tuple
    devices: tuple
    range_check: tuple
    # `{"setting", "headroom_peak"}` of the runtime configuration's `foreground_level`; None without the setting.
    foreground: dict | None


# --- range check ------------------------------------------------------------------------------

def _admits(allowed, value):
    """True when a family parameter, a value or a distribution, can give `value`."""
    if type(allowed) is not dict:
        return value == allowed
    (kind, argument), = allowed.items()
    if kind == CHOICE:
        return value in argument
    low, high = argument
    if kind == INTEGER_UNIFORM:
        return type(value) is int and low <= value <= high
    return is_finite_number(value) and low <= value <= high


def check_ranges(fitted_chain, family_chain):
    """What of `fitted_chain` lies outside the family `family_chain`, step by step; empty when all of it is inside.

    Both chains are valid (`validate_chain`, `validate_family_chain`). Each entry names the fitted step (`step`, its
    position), `name` (`<kind>.<parameter>`, or the kind of a step the family does not have) and `problem`; a value
    outside also states `value` and what the family allows (`allowed`).
    """
    family_steps = list(possible_transforms(family_chain))
    outside = []
    for position, step in enumerate(fitted_chain):
        kind = step["kind"]
        candidates = [
            [{"step": position, "name": f"{kind}.{name}", "problem": VALUE_OUTSIDE_RANGE, "value": value,
              "allowed": candidate["parameters"][name]}
             for name, value in sorted(step["parameters"].items())
             if not _admits(candidate["parameters"][name], value)]
            for candidate in family_steps if candidate["kind"] == kind]
        if candidates:
            outside.extend(min(candidates, key=len))
        else:
            outside.append({"step": position, "name": kind, "problem": STEP_NOT_IN_FAMILY})
    return outside


# --- configuration ----------------------------------------------------------------------------

def _is_name(value):
    return type(value) is str and bool(value)


def _chain(device_id, chain):
    try:
        return validate_chain(chain, SAMPLE_RATE_HZ)
    except ValueError as error:
        raise MeasurementRefusal(CONFIGURATION_INVALID, f"{device_id}: {error}") from error


def _device(document, directory):
    require(type(document) is dict and _is_name(document.get("id")), CONFIGURATION_INVALID, "device id")
    name = document["id"]
    if "virtual" in document:
        virtual = document["virtual"]
        require(set(document) == VIRTUAL_DEVICE_MEMBERS and type(virtual) is dict and set(virtual) == VIRTUAL_MEMBERS,
                CONFIGURATION_INVALID, f"members of virtual device {name}")
        require(type(virtual["seed"]) is int and virtual["seed"] >= 0, CONFIGURATION_INVALID, f"{name}: seed")
        # `validate_chain` refuses a chain with sampled parts, which is a family and not a device.
        return VirtualDevice(name, _chain(name, virtual["chain"]), virtual["seed"])
    require("repeat_capture" in document, REPEAT_PASS_MISSING, f"device {name} has no repeat pass")
    require(REAL_DEVICE_MEMBERS <= set(document) <= REAL_DEVICE_MEMBERS | {FITTED_CHAIN},
            CONFIGURATION_INVALID, f"members of device {name}")
    require(_is_name(document["capture"]) and _is_name(document["repeat_capture"]), CONFIGURATION_INVALID,
            f"{name}: capture paths")
    fitted = _chain(name, document[FITTED_CHAIN]) if FITTED_CHAIN in document else None
    return RealDevice(name, Path(directory) / document["capture"], Path(directory) / document["repeat_capture"],
                      fitted)


def _families(runtime_document, family_ids):
    require(type(runtime_document) is dict, CONFIGURATION_INVALID, "runtime configuration")
    try:
        validate_channel_configuration(runtime_document)
        channels = {channel.id: channel for channel in channels_of(runtime_document)}
    except (KeyError, TypeError, ValueError) as error:
        raise MeasurementRefusal(CONFIGURATION_INVALID, f"runtime configuration: {error!r}") from error
    unknown = [name for name in family_ids if name not in channels]
    require(not unknown, FAMILY_UNKNOWN, ", ".join(unknown))
    require(runtime_document["recipe"]["sample_rate_hz"] == SAMPLE_RATE_HZ, CONFIGURATION_INVALID,
            f"the runtime configuration's sample rate is not the playlist's {SAMPLE_RATE_HZ} Hz")
    definitions = {definition["id"]: definition for definition in runtime_document["channels"]["definitions"]}
    return tuple(Family(channels[name], digest(definitions[name])) for name in family_ids)


def _foreground(runtime_document):
    if FOREGROUND_LEVEL not in runtime_document:
        return None
    try:
        setting = runtime_document[FOREGROUND_LEVEL]
        validate_foreground_level(setting)
        require(set(setting) == {"seed", "level_dbfs"} and type(setting["seed"]) is int, CONFIGURATION_INVALID,
                "foreground_level members")
        return {"setting": setting, "headroom_peak": runtime_document["recipe"]["headroom_peak"]}
    except (KeyError, TypeError, ValueError) as error:
        raise MeasurementRefusal(CONFIGURATION_INVALID, f"runtime configuration: {error!r}") from error


def configure_coverage(document, directory, runtime_document):
    """A `CoverageConfiguration` from the coverage document and the runtime configuration, or a named refusal.

    `directory` is the one relative capture paths start from. No capture is read here.
    """
    require(type(document) is dict and set(document) == CONFIGURATION_MEMBERS
            and document["version"] == CONFIGURATION_VERSION, CONFIGURATION_INVALID, "members or version")
    renderings, threshold = document["renderings"], document["threshold"]
    require(type(renderings) is int and renderings > 0, CONFIGURATION_INVALID, "renderings")
    require(is_finite_number(threshold) and threshold > 0, CONFIGURATION_INVALID, "threshold")
    family_ids, devices = document["families"], document["devices"]
    require(type(family_ids) is list and family_ids and all(_is_name(name) for name in family_ids)
            and len(set(family_ids)) == len(family_ids), CONFIGURATION_INVALID, "families")
    require(type(devices) is list and bool(devices), CONFIGURATION_INVALID, "devices")
    # The families first: reading them binds the codec library a device's chain may need.
    families = _families(runtime_document, family_ids)
    parsed = tuple(_device(device, directory) for device in devices)
    require(len({device.id for device in parsed}) == len(parsed), CONFIGURATION_INVALID, "device ids repeat")
    ranges = []
    for family in families:
        for device in parsed:
            virtual = isinstance(device, VirtualDevice)
            fitted = device.chain if virtual else device.fitted_chain
            if fitted is not None:
                ranges.append({"family": family.channel.id, "device": device.id, "virtual": virtual,
                               "outside": check_ranges(fitted, family.channel.chain)})
    return CoverageConfiguration(renderings, float(threshold), families, parsed, tuple(ranges),
                                 _foreground(runtime_document))


# --- renderings and passes --------------------------------------------------------------------

def _through_channel(channel, originals, label, material, foreground=None):
    """`{clip_id: int16}`: each original through `channel` as a row of its own, named by `label` and the clip id.

    With `foreground` (`CoverageConfiguration.foreground`) each clip comes to the channel at the level that row draws.
    """
    outputs = {}
    for clip_id, pcm in originals.items():
        row = f"{label}:{clip_id}"
        member = channel_member(channel, TRANSFORM, row)
        chain = member.get("concrete_chain", channel.chain)
        try:
            if foreground is not None:
                pcm = clip_at_drawn_level(pcm, foreground["setting"], row, SAMPLE_RATE_HZ, foreground["headroom_peak"])
            materials = channel_materials(channel.chain, material, TRAIN_SPLIT)
            outputs[clip_id] = apply_chain(chain, pcm, SAMPLE_RATE_HZ, member["seed"], materials)[0]
        except ValueError as error:  # missing or held-back material, or a signal that leaves 16 bits
            raise MeasurementRefusal(RENDERING_FAILED, f"{channel.id}: clip {clip_id}: {error}") from error
    return outputs


def _embeddings(frontend, clips):
    return {clip_id: rendition.embeddings for clip_id, rendition in render_clips(frontend, clips).items()}


def _device_passes(device, playlist, originals, frontend, material):
    """The embeddings of a device's two passes, each `{clip_id: embeddings}`."""
    if isinstance(device, VirtualDevice):
        channel = Channel(device.id, (), {}, device.chain, device.seed)
        return tuple(_embeddings(frontend, _through_channel(channel, originals, f"pass-{number}", material))
                     for number in (1, 2))
    passes = []
    for path in (device.capture, device.repeat_capture):
        try:
            segments = cut_pass(playlist.samples, align_capture(read_capture_wav(path), playlist.manifest)).clips()
        except MeasurementRefusal as refusal:
            raise MeasurementRefusal(refusal.reason, f"device {device.id}, {path.name} ({refusal})") from refusal
        passes.append(_embeddings(frontend, {segment.name: segment.captured for segment in segments}))
    return tuple(passes)


# --- the ratio --------------------------------------------------------------------------------

def repeat_baselines(real, repeat):
    """`({clip_id: distance between the two passes}, unmeasured)`; a device without any baseline is refused."""
    baselines, unmeasured = {}, []
    for clip_id in sorted(real):
        distance = cosine_distance(real[clip_id], repeat[clip_id])
        if distance is None:
            unmeasured.append({"clip_id": clip_id, "reason": CLIP_WITHOUT_EMBEDDINGS})
        elif distance <= BASELINE_DISTANCE_MIN:
            unmeasured.append({"clip_id": clip_id, "reason": BASELINE_DEGENERATE})
        else:
            baselines[clip_id] = distance
    if not baselines:
        require(all(entry["reason"] != BASELINE_DEGENERATE for entry in unmeasured), BASELINE_DEGENERATE,
                "the repeat pass does not differ from the first")
        raise MeasurementRefusal(NO_CLIP_MEASURED, "no clip is long enough for an embedding")
    return baselines, unmeasured


def device_coverage(real, repeat, renderings):
    """The ratios of one family on one device, from embeddings.

    `real` and `repeat` map clip id to the embeddings of the device's two passes; `renderings` is a list of such
    maps, one per rendering of the family. Returns `coverage_ratio` (the median over the clips of the nearest
    rendering's distance over the repeat distance), the two median distances, the clips from the worst covered to the
    best, `worst_clips` and `unmeasured_clips`.
    """
    baselines, unmeasured = repeat_baselines(real, repeat)
    clips = []
    for clip_id, baseline in baselines.items():
        nearest = min(cosine_distance(real[clip_id], rendering[clip_id]) for rendering in renderings)
        clips.append({"clip_id": clip_id, "ratio": nearest / baseline, "nearest_distance": nearest,
                      "repeat_distance": baseline})
    clips.sort(key=lambda entry: (-entry["ratio"], entry["clip_id"]))
    return {"coverage_ratio": float(np.median([entry["ratio"] for entry in clips])),
            "median_nearest_distance": float(np.median([entry["nearest_distance"] for entry in clips])),
            "median_repeat_distance": float(np.median([entry["repeat_distance"] for entry in clips])),
            "worst_clips": [entry["clip_id"] for entry in clips[:WORST_CLIP_COUNT]],
            "clips": clips, "unmeasured_clips": unmeasured}


def verdict(coverage_ratio, threshold, virtual):
    """Whether the family covers the device; None for a virtual device, which has no pass condition."""
    return None if virtual else coverage_ratio <= threshold


def measure_coverage(playlist, configuration, frontend, material=None):
    """Check every family of `configuration` against every device; returns the report as a JSON-ready dictionary.

    `playlist` is the measurement playlist the real devices recorded (`Playlist`), `frontend` the measurement's
    frontend, and `material` the callable that supplies recorded transform material (`channel_step.channel_materials`).
    Every device's passes are read before a family is rendered, and each family is rendered once for all devices.
    """
    original = playlist_originals(playlist.samples, playlist.manifest)
    originals = {entry.clip_id: original[entry.span.start:entry.span.end] for entry in playlist.manifest.clips}
    passes = {device.id: _device_passes(device, playlist, originals, frontend, material)
              for device in configuration.devices}
    # A device without a baseline is refused here, before the renderings are paid for.
    for device in configuration.devices:
        try:
            repeat_baselines(*passes[device.id])
        except MeasurementRefusal as refusal:
            raise MeasurementRefusal(refusal.reason, f"device {device.id} ({refusal})") from refusal

    results = []
    for family in configuration.families:
        channel = family.channel
        renderings = [_embeddings(frontend, _through_channel(channel, originals, f"rendering-{number}", material,
                                                              configuration.foreground))
                      for number in range(configuration.renderings)]
        for device in configuration.devices:
            virtual = isinstance(device, VirtualDevice)
            measured = device_coverage(*passes[device.id], renderings)
            covered = verdict(measured["coverage_ratio"], configuration.threshold, virtual)
            results.append({"family": channel.id, "device": device.id, "virtual": virtual, "covered": covered,
                            **measured})

    def described(device):
        if isinstance(device, VirtualDevice):
            return {"id": device.id, "virtual": True, "chain_digest": chain_digest(device.chain), "seed": device.seed}
        fitted = None if device.fitted_chain is None else chain_digest(device.fitted_chain)
        return {"id": device.id, "virtual": False, "fitted_chain_digest": fitted}

    stated = {} if configuration.foreground is None else {FOREGROUND_LEVEL: configuration.foreground["setting"]}
    return {**stated, "version": REPORT_VERSION, "kind": REPORT_KIND,
            "playlist_manifest_sha256": manifest_digest(playlist.manifest),
            "renderings": configuration.renderings, "threshold": configuration.threshold,
            "families": [{"id": family.channel.id, "definition_digest": family.definition_digest}
                         for family in configuration.families],
            "devices": [described(device) for device in configuration.devices],
            "coverage": results, "range_check": list(configuration.range_check)}


def write_report(directory, report):
    """Write the report as JSON (sorted keys, one trailing newline) and return its path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / REPORT_FILE_NAME
    path.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path
