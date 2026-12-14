"""The channel measurement report and fit: from a playlist, a capture and a repeat capture.

Steps: align both captures; read the channel facts; split the clip groups into fitting and held-out
groups; fit the channel on the fitting material; simulate the held-out clips through the fitted chain;
compare the simulation, and the unprocessed original, with the real capture on the held-out clips;
validate against the thresholds. The output is a report and a channel configuration fragment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ...dataset_batch.microphone_channel import apply_chain, chain_digest
from .alignment import align_capture
from .fit import fit_channel, split_groups
from .measurement import channel_facts, cut_pass, render_clips
from .playlist import SAMPLE_RATE_HZ, manifest_digest
from .validation import candidate_metrics, validate

REPORT_VERSION = 1
REPORT_KIND = "channel-measurement-report"
FRAGMENT_KIND = "channel-fragment"
REPORT_FILE_NAME = "channel_measurement_report.json"
FRAGMENT_FILE_NAME = "channel_fragment.json"
# A quarter of the clip groups (at least one, never all) are held out of the fit and used only to
# validate it: enough groups to compare on, while the fit keeps most of the material.
HELD_OUT_FRACTION = 0.25


def simulate_clips(chain, originals):
    """Pass each original (``{clip_id: int16}``) through the chain, seeded from the clip id."""
    result = {}
    for clip_id, pcm in originals.items():
        seed = int.from_bytes(hashlib.sha256(clip_id.encode("utf-8")).digest()[:4], "big")
        result[clip_id] = apply_chain(chain, pcm, SAMPLE_RATE_HZ, seed)[0]
    return result


def measure_and_fit(playlist, capture, repeat_capture, frontend, wake_scores=None):
    """Run the whole measurement. Returns ``(report, fragment)`` as JSON-ready dictionaries.

    ``playlist`` is the built ``Playlist`` (samples and manifest), ``capture`` and ``repeat_capture`` are
    int16 arrays of two passes of the same channel. ``wake_scores`` is None or a dict with the optional
    members ``real``, ``original`` and ``simulated``, each ``{clip_id: score}`` over the held-out clips.
    """
    manifest = playlist.manifest
    first = cut_pass(playlist.samples, align_capture(capture, manifest))
    repeat = cut_pass(playlist.samples, align_capture(repeat_capture, manifest))
    facts = channel_facts(first)
    fit_groups, held_out_groups = split_groups(first.group_ids(), HELD_OUT_FRACTION)
    fit = fit_channel(first, fit_groups)

    held_out = first.clips(set(held_out_groups))
    repeat_by_name = {segment.name: segment for segment in repeat.clips(set(held_out_groups))}
    originals = {segment.name: segment.original for segment in held_out}
    renditions = {
        "real": render_clips(frontend, {segment.name: segment.captured for segment in held_out}),
        "repeat": render_clips(frontend, {name: repeat_by_name[name].captured for name in originals}),
        "original": render_clips(frontend, originals),
        "simulated": render_clips(frontend, simulate_clips(fit.chain, originals)),
    }
    floor_value = facts["floor"]["value"]
    scores = wake_scores or {}
    real = renditions["real"]
    baseline = candidate_metrics(frontend, originals, real, renditions["repeat"], floor_value)
    metrics = {name: candidate_metrics(frontend, originals, real, renditions[name], floor_value,
                                       scores.get("real"), scores.get(name))
               for name in ("original", "simulated")}
    verdict = validate(metrics["simulated"], metrics["original"], baseline["cosine_distance"],
                       facts["floor"]["gated"])
    report = {"version": REPORT_VERSION, "kind": REPORT_KIND, "playlist_manifest_sha256": manifest_digest(manifest),
              "fit_groups": list(fit_groups), "held_out_groups": list(held_out_groups),
              "held_out_clips": sorted(originals),
              "facts": {"first_pass": facts, "repeat_pass": channel_facts(repeat)},
              "fit": {"chain": fit.chain, "diagnostics": fit.diagnostics},
              "metrics": {"repeat_pass": baseline, "original": metrics["original"],
                          "simulated": metrics["simulated"]},
              "validation": verdict}
    fragment = {"version": REPORT_VERSION, "kind": FRAGMENT_KIND, "chain": fit.chain,
                "chain_digest": chain_digest(fit.chain),
                "measurement": {"playlist_manifest_sha256": manifest_digest(manifest),
                                "fit_groups": list(fit_groups), "held_out_groups": list(held_out_groups),
                                "validation_passed": verdict["passed"], "validation_complete": verdict["complete"]}}
    return report, fragment


def write_outputs(directory, report, fragment):
    """Write the report and the fragment as JSON (sorted keys, one trailing newline)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, document in ((REPORT_FILE_NAME, report), (FRAGMENT_FILE_NAME, fragment)):
        path = directory / name
        path.write_text(json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        paths.append(path)
    return tuple(paths)
