"""Fit a channel from a measured pass: equalizer, level curve, gate and floor.

The fit reads the fitting segments of a pass (``PassData``) and returns a chain of the channel
transform registry (``tool/dataset_batch/microphone_channel.py``), ready to be written as a
configuration fragment. The order of the chain is the order of a microphone path: equalizer, level
curve, then the floor (a gate for a gated channel, an added noise floor otherwise).

What is estimated, and how:

- Floor value: the value that holds the capture's silences. If less than half of the silences hold
  one value the channel is not gated and the floor is an added noise at the silences' RMS.
- Equalizer: the transfer function (cross spectrum of the played and the captured material, frames
  at the floor left out) sampled on the mel bands of the equalizer by least squares. Bands the
  played material does not excite are not constrained; they follow a smooth extension and are listed.
- Level: the equalizer's shape comes from the cross spectrum; its absolute gain is calibrated on the
  top open step of the ladder, and the other steps' level change relative to it gives the level curve
  (left out when flat). The curve's smoothing times are not fitted: they are constants.
- Gate: threshold, detector window, attack and release by coordinate search on the frame gain
  trajectory, which does not depend on a sub-sample misalignment of the capture.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import lstsq

from ...dataset_batch.microphone_channel import MINIMUM_LEVEL_DBFS, apply_chain, minimum_phase_fir, validate_chain
from .measurement import (PassData, detect_floor_value, floor_frames, transfer_estimate, valid_bins)
from .playlist import MeasurementRefusal, SAMPLE_RATE_HZ, require
from .spectral import BIN_HZ, BINS, band_centres_hz, mel_of_hz, rms_dbfs_of

# --- equalizer design of the fit --------------------------------------------------------------
# The frontend's own mel resolution: one gain per mel band of the head's input, over the whole band.
EQUALIZER_BANDS = 32
EQUALIZER_LOW_HZ = 0.0
EQUALIZER_HIGH_HZ = SAMPLE_RATE_HZ / 2
# 32 ms of impulse response resolve the 31 Hz bins of the cross spectrum, finer than the lowest mel band.
EQUALIZER_TAPS = 512
# Smoothness weight of the least-squares fit relative to the data weight of one mel band. It only
# decides the value of bands without data, which follow the line through their neighbours.
EQUALIZER_SMOOTHNESS = 1e-3
# A band with less than this share of the mean band weight is reported as unconstrained.
EQUALIZER_CONSTRAINED_SHARE = 0.05

# --- level curve ------------------------------------------------------------------------------
# A curve whose largest deviation from the top step is below this is left out of the chain: the
# step levels carry a bias of 0.2 to 0.3 dB on a simulated channel that has no curve at all.
LEVEL_CURVE_NEGLIGIBLE_DB = 0.5
# The ladder's steps are stationary noise, so they cannot identify the dynamics of an automatic
# gain control. The block and the times are fixed (20 ms blocks, 10 ms attack, 100 ms release) and
# only shape the transitions between levels; a capture of varying speech is needed to fit them.
LEVEL_CURVE_BLOCK_MS = 20.0
LEVEL_CURVE_ATTACK_MS = 10.0
LEVEL_CURVE_RELEASE_MS = 100.0
# A ladder step whose output is not at least this far (in power) above the silence noise is dominated by it.
LEVEL_NOISE_MARGIN_DB = 3.0
# A ladder step with more than this share of floor frames sits below the gate and says nothing of the curve.
LEVEL_STEP_CLOSED_SHARE_MAX = 0.5

# --- gate -------------------------------------------------------------------------------------
# Frames of the gain trajectory: 1 ms, finer than the shortest attack the search tries.
GAIN_FRAME_SAMPLES = SAMPLE_RATE_HZ // 1000
# A frame takes part in the loss when the equalized original deviates from the floor by at least
# this RMS (in 16-bit steps): below it the quantization of the capture decides the ratio.
GAIN_MIN_DEVIATION_STEPS = 4.0
GAIN_CEILING = 1.5
THRESHOLD_GRID_DBFS = tuple(range(-100, -19, 2))
THRESHOLD_REFINE_STEP_DB = 0.25
THRESHOLD_REFINE_POINTS = 8
WINDOW_GRID_MS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
ATTACK_GRID_MS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
RELEASE_GRID_MS = (0.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0)
REFINE_FACTORS = (0.5, 0.7, 0.85, 1.15, 1.4, 2.0)
SEARCH_ROUNDS = 3
INITIAL_WINDOW_MS = 10.0
INITIAL_ATTACK_MS = 5.0
INITIAL_RELEASE_MS = 50.0
# The gate is applied with a fixed seed: the transform draws no random numbers.
FIT_SEED = 0
# A parameter is identified when moving it over its grid changes the loss by at least this factor.
GATE_IDENTIFIED_MIN_SPREAD = 1.05
# Mean squared gain error below which two losses are not told apart (about 0.1 % of gain).
GATE_LOSS_FLOOR = 1e-6

FIT_INSUFFICIENT = "fit_insufficient_material"
FIT_OVERFLOW = "fit_signal_overflow"
FIT_SPLIT_INVALID = "fit_split_invalid"


@dataclass(frozen=True)
class ChannelFit:
    chain: list
    diagnostics: dict


def split_groups(group_ids, held_out_fraction):
    """Fitting and held-out clip groups: the last ``ceil(fraction * n)`` of the sorted ids are held out.

    At least one group stays for the fit and at least one is held out; fewer than two groups cannot be split.
    """
    ordered = sorted(set(group_ids))
    require(len(ordered) >= 2, FIT_SPLIT_INVALID, "at least two clip groups are needed to hold one out")
    held_out = min(len(ordered) - 1, max(1, math.ceil(held_out_fraction * len(ordered))))
    return tuple(ordered[:len(ordered) - held_out]), tuple(ordered[len(ordered) - held_out:])


# --- equalizer --------------------------------------------------------------------------------

def _hat_basis(frequencies):
    """Interpolation matrix (bins, bands): linear in mel between band centres, constant beyond the outer ones."""
    centres_mel = mel_of_hz(band_centres_hz(EQUALIZER_BANDS, EQUALIZER_LOW_HZ, EQUALIZER_HIGH_HZ))
    position = mel_of_hz(frequencies)
    basis = np.zeros((len(frequencies), EQUALIZER_BANDS))
    for band in range(EQUALIZER_BANDS):
        unit = np.zeros(EQUALIZER_BANDS)
        unit[band] = 1.0
        basis[:, band] = np.interp(position, centres_mel, unit)
    return basis


def fit_equalizer(spectrum):
    """Per-band gains in dB from a cross spectrum; returns the gains and the indices of unconstrained bands."""
    valid = valid_bins(spectrum)
    require(valid.sum() >= EQUALIZER_BANDS, FIT_INSUFFICIENT, "too few bins carry enough power and coherence")
    frequencies = np.arange(BINS) * BIN_HZ
    gain_db = 20 * np.log10(np.maximum(np.abs(spectrum.transfer()), 1e-12))
    basis = _hat_basis(frequencies)
    # One mel of bandwidth weighs the same wherever it lies: a bin counts by the mel width it spans.
    weight = 1.0 / (700.0 + frequencies)
    weight = weight / weight[valid].sum() * EQUALIZER_BANDS
    rows = basis[valid] * np.sqrt(weight[valid])[:, None]
    target = gain_db[valid] * np.sqrt(weight[valid])
    second_difference = np.diff(np.eye(EQUALIZER_BANDS), n=2, axis=0) * EQUALIZER_SMOOTHNESS
    solution = lstsq(np.vstack([rows, second_difference]), np.concatenate([target, np.zeros(len(second_difference))]))[0]
    support = (basis[valid] * weight[valid][:, None]).sum(axis=0)
    unconstrained = np.flatnonzero(support < EQUALIZER_CONSTRAINED_SHARE * support.mean())
    return [float(value) for value in solution], [int(index) for index in unconstrained]


def equalizer_entry(gains_db):
    return {"kind": "equalizer", "parameters": {"gains_db": list(gains_db), "low_hz": EQUALIZER_LOW_HZ,
                                                 "high_hz": EQUALIZER_HIGH_HZ, "taps": EQUALIZER_TAPS}}


def equalizer_response_db(gains_db, frequencies):
    """Magnitude of the designed minimum-phase filter at the given frequencies, in dB."""
    taps = minimum_phase_fir(gains_db, EQUALIZER_LOW_HZ, EQUALIZER_HIGH_HZ, EQUALIZER_TAPS, SAMPLE_RATE_HZ)
    size = 1 << 14
    response = np.abs(np.fft.rfft(taps, size))
    return 20 * np.log10(np.maximum(np.interp(frequencies, np.arange(size // 2 + 1) * SAMPLE_RATE_HZ / size, response),
                                    1e-12))


# --- helpers ----------------------------------------------------------------------------------

def _run(chain, pcm):
    try:
        return apply_chain(chain, pcm, SAMPLE_RATE_HZ, FIT_SEED)[0]
    except ValueError as error:  # a sample outside 16 bits: the fitted gains and the capture disagree
        raise MeasurementRefusal(FIT_OVERFLOW, str(error)) from error


def _gain_frames(output, reference, floor_value):
    """Per 1 ms frame: sqrt(output energy / reference energy) about the floor, and whether the frame counts."""
    count = len(reference) // GAIN_FRAME_SAMPLES
    shape = (count, GAIN_FRAME_SAMPLES)
    deviation_in = reference[:count * GAIN_FRAME_SAMPLES].astype(np.float64).reshape(shape) - floor_value
    deviation_out = output[:count * GAIN_FRAME_SAMPLES].astype(np.float64).reshape(shape) - floor_value
    energy_in = np.mean(deviation_in ** 2, axis=1)
    counts = energy_in >= GAIN_MIN_DEVIATION_STEPS ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.sqrt(np.mean(deviation_out ** 2, axis=1) / np.where(counts, energy_in, 1.0))
    return np.minimum(gain, GAIN_CEILING), counts


# --- level curve ------------------------------------------------------------------------------

def fit_level_curve(pass_data, equalizer, floor_value, silence_noise_dbfs):
    """Level calibration and curve from the ladder: ``(offset_db, curve entry or None)``.

    ``equalizer`` is the shape from the cross spectrum. Each open ladder step gives the level change
    it saw beyond that shape. The top open step is the calibration point (the sweeps are louder than
    the ladder can go, so their level is out of reach of the curve): the equalizer is shifted by that
    step's change, ``offset_db``, and the curve holds the other steps' change relative to it, so it
    is flat at the top and nothing is assumed above it. The curve is None when it is flat to within
    ``LEVEL_CURVE_NEGLIGIBLE_DB`` or fewer than two steps are usable.
    """
    steps = []
    for segment in pass_data.of_kind("ladder"):
        if floor_value is not None and floor_frames(segment.captured, floor_value).mean() > LEVEL_STEP_CLOSED_SHARE_MAX:
            continue
        level_in = rms_dbfs_of(_run([equalizer], segment.original))
        level_out = rms_dbfs_of(segment.captured)
        if level_in is None or level_out is None:
            continue
        if floor_value is None and silence_noise_dbfs is not None:
            power = 10 ** (level_out / 10) - 10 ** (silence_noise_dbfs / 10)
            if power <= 10 ** (LEVEL_NOISE_MARGIN_DB / 10) * 10 ** (silence_noise_dbfs / 10):
                continue
            level_out = 10 * math.log10(power)
        steps.append((level_in, level_out))
    if not steps:
        return 0.0, None
    steps.sort()
    inputs = np.array([a for a, _ in steps])
    change = np.array([b - a for a, b in steps])
    offset = float(change[-1])
    relative = change - offset
    if len(steps) < 2 or np.max(np.abs(relative)) < LEVEL_CURVE_NEGLIGIBLE_DB:
        return offset, None
    unique = np.concatenate(([True], np.diff(inputs) > 0))
    points = [[float(min(0.0, max(MINIMUM_LEVEL_DBFS, a + offset))), float(min(0.0, max(MINIMUM_LEVEL_DBFS, a + d + offset)))]
              for a, d in zip(inputs[unique], relative[unique])]
    return offset, {"kind": "level_curve", "parameters": {"points_dbfs": points, "attack_ms": LEVEL_CURVE_ATTACK_MS,
                                                           "release_ms": LEVEL_CURVE_RELEASE_MS,
                                                           "block_ms": LEVEL_CURVE_BLOCK_MS}}


# --- gate -------------------------------------------------------------------------------------

class _GateProblem:
    """Equalized originals and observed captures of the fitting material, with the observed gain frames."""

    def __init__(self, pairs, floor_value):
        self.floor_value = floor_value
        self.inputs = [reference for reference, _ in pairs]
        self.observed = []
        for reference, captured in pairs:
            gain, counts = _gain_frames(captured, reference, floor_value)
            self.observed.append((gain, counts))
        self.frames = sum(int(counts.sum()) for _, counts in self.observed)

    def entry(self, threshold, window, attack, release):
        return {"kind": "gate_floor", "parameters": {
            "threshold_dbfs": float(threshold), "floor_value": self.floor_value, "attack_ms": float(attack),
            "release_ms": float(release), "detector_window_ms": float(window)}}

    def loss(self, threshold, window, attack, release):
        chain = [self.entry(threshold, window, attack, release)]
        total = 0.0
        for reference, (observed, counts) in zip(self.inputs, self.observed):
            simulated, _ = _gain_frames(_run(chain, reference), reference, self.floor_value)
            total += float(np.sum((observed[counts] - simulated[counts]) ** 2))
        return total / max(1, self.frames)


def fit_gate(pairs, floor_value):
    """Search threshold, window, attack and release; returns the gate chain entry, the loss and the diagnostics.

    The closing of a gate is set by the detector window and the release together (the gate starts to
    close one window after the last sample above the threshold and is closed one release later), so
    after the one-parameter searches those two are also searched jointly. A parameter whose loss
    does not change over its grid is not identified by the material (no frame lies between the 16-bit
    steps and the threshold, or no transition is observed): it keeps its initial value and is listed.
    """
    problem = _GateProblem(pairs, floor_value)
    require(problem.frames > 0, FIT_INSUFFICIENT, "no frame of the fitting material deviates from the floor")
    state = {"threshold": float(THRESHOLD_GRID_DBFS[len(THRESHOLD_GRID_DBFS) // 2]), "window": INITIAL_WINDOW_MS,
             "attack": INITIAL_ATTACK_MS, "release": INITIAL_RELEASE_MS}
    best = problem.loss(**state)

    def consider(**changes):
        nonlocal best
        loss = problem.loss(**{**state, **changes})
        if loss < best - 1e-12:
            best = loss
            state.update({name: float(value) for name, value in changes.items()})

    for _ in range(SEARCH_ROUNDS):
        before = best
        for value in THRESHOLD_GRID_DBFS:
            consider(threshold=value)
        for value in state["threshold"] + THRESHOLD_REFINE_STEP_DB * np.arange(
                -THRESHOLD_REFINE_POINTS, THRESHOLD_REFINE_POINTS + 1):
            consider(threshold=value)
        for name, grid in (("window", WINDOW_GRID_MS), ("attack", ATTACK_GRID_MS), ("release", RELEASE_GRID_MS)):
            for value in grid:
                consider(**{name: value})
            if state[name] > 0:
                for factor in REFINE_FACTORS:
                    consider(**{name: state[name] * factor})
        window, release = state["window"], state["release"]
        for window_factor in REFINE_FACTORS:
            for release_factor in REFINE_FACTORS:
                if release > 0:
                    consider(window=window * window_factor, release=release * release_factor)
        if before - best < 1e-9:
            break
    spread = {}
    for name, grid in (("attack", ATTACK_GRID_MS), ("release", RELEASE_GRID_MS), ("window", WINDOW_GRID_MS)):
        losses = [problem.loss(**{**state, name: value}) for value in grid]
        spread[name] = max(losses) / max(min(losses), GATE_LOSS_FLOOR)
    unidentified = sorted(name for name, ratio in spread.items() if ratio < GATE_IDENTIFIED_MIN_SPREAD)
    return problem.entry(**state), best, {"gate_unidentified_parameters": unidentified,
                                          "gate_loss_spread": {name: float(v) for name, v in spread.items()}}


# --- the fit ----------------------------------------------------------------------------------

def fit_channel(pass_data, group_ids):
    """Fit the channel from a pass, using the sweeps, silences, ladder and the clips of ``group_ids``.

    Returns a ``ChannelFit``: a chain of the transform registry and the diagnostics of the fit.
    """
    require(isinstance(pass_data, PassData), "pass_required")
    floor_value = detect_floor_value(pass_data)
    spectrum = transfer_estimate(pass_data, group_ids=set(group_ids))
    shape_db, unconstrained = fit_equalizer(spectrum)
    silences = np.concatenate([segment.captured for segment in pass_data.of_kind("silence")])
    silence_noise = rms_dbfs_of(silences)
    offset_db, curve = fit_level_curve(pass_data, equalizer_entry(shape_db), floor_value, silence_noise)
    equalizer = equalizer_entry([gain + offset_db for gain in shape_db])
    chain = [equalizer]
    if curve is not None:
        chain.append(curve)
    diagnostics = {"floor_value": floor_value, "equalizer_unconstrained_bands": unconstrained,
                   "equalizer_frames": spectrum.frames, "level_offset_db": offset_db,
                   "level_curve": curve is not None}
    if floor_value is None:
        require(silence_noise is not None, FIT_INSUFFICIENT, "the capture's silences are digital silence")
        chain.append({"kind": "noise_floor", "parameters": {"level_dbfs": float(silence_noise), "material_id": None}})
        diagnostics["floor"] = "noise_floor"
    else:
        pre_gate = chain[:]
        pairs = []
        for segment in pass_data.segments:
            if segment.kind == "ladder" or (segment.kind == "clip" and segment.group_id in set(group_ids)):
                pairs.append((_run(pre_gate, segment.original), segment.captured))
        gate, loss, gate_diagnostics = fit_gate(pairs, floor_value)
        chain.append(gate)
        diagnostics.update(floor="gate_floor", gate_loss=loss, **gate_diagnostics)
    validate_chain(chain, SAMPLE_RATE_HZ)
    return ChannelFit(chain, diagnostics)
