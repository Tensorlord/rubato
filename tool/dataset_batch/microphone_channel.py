"""Microphone channel: an ordered chain of deterministic transforms from a closed registry.

A channel chain is configuration: a non-empty list of `{"kind": ..., "parameters": {...}}` entries.
Every parameter of a kind is required and the key set is closed; the code supplies no default for
any of them. The chain turns one rendered mono PCM16 mix into the PCM16 a microphone channel would
deliver, and returns a receipt that names the chain, its parameter digest, the seed and the input and
output hashes.

Signals inside the chain are float64 at full scale 1.0 (a sample of 32768 is 1.0). Nothing is
quantized between transforms except where a transform's own codec needs PCM16. The chain output is
quantized once, and a sample that does not fit PCM16 is refused instead of clipped. Only a chain that
states a `peak_limiter` changes a signal to make it fit, and only where the chain places it.

Registry (the closed set of transform kinds). The base kinds: `identity`,
`gate_floor`, `equalizer`, `level_curve`, `msbc_round_trip`, `noise_floor`.

Narrowband and loss kinds: `band_pass`, `cvsd_round_trip`, `packet_loss`.

Channel randomization adds `spectral_suppression`, `soft_clip` and `impulse_response`.

`lc3_round_trip` codes through the library `lc3_codec` binds; a chain that
names it is refused while none is bound.

Parameterized kinds: `parametric_equalizer` and `speech_level_curve` shape the
response and the level from single numbers, so a channel family can sample each one; `equalizer` and `level_curve` take
lists.

`peak_limiter` holds a signal under a stated ceiling: the guard a chain places
before a step that quantizes. A signal that never exceeds the ceiling passes as it is, so adding the limiter to a chain
changes only the rows it acts on.

`constant_floor` adds the constant a microphone path rests on to the whole
signal; a headset chain places it last, after everything that could turn that floor back into exact zeros.

Neither of the two draws anything, and neither takes a place in the numbering the transforms' seeds derive from.
"""
from fractions import Fraction
import hashlib
import math

import av
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, rfft
from scipy.ndimage import maximum_filter1d, percentile_filter, uniform_filter
from scipy.signal import ShortTimeFFT, butter, fftconvolve, lfilter, sosfilt
from scipy.signal.windows import hann

from . import cvsd_codec, lc3_codec, packet_loss_concealment
from .android_resampler import UPSAMPLERS, downsample_16k_to_8k, upsample_8k_to_16k
from .custody import canonical, digest, require
from .mixing import quantize_pcm16
from .render_timing import RowTiming

PCM16_SCALE = 32768.0

# Numeric bounds a parameter must lie in. They bound input, they are not tuning values.
MINIMUM_LEVEL_DBFS = -120.0
MAXIMUM_EQUALIZER_GAIN_DB = 60.0
MAXIMUM_TIME_MS = 10_000.0
MAXIMUM_EQUALIZER_TAPS = 4096
MINIMUM_EQUALIZER_TAPS = 2
MAXIMUM_EQUALIZER_BANDS = 256
# The cepstral design samples the response on a grid this many times longer than the filter.
CEPSTRUM_OVERSAMPLING = 16
# Parametric equalizer, as the parameter ranges define it: a second-order high-pass, one bump (Gaussian on the octave
# axis, the width its standard deviation) and a tilt that is straight in log frequency between its two ends. The bump
# and the tilt are one minimum-phase filter of this many taps.
EQUALIZER_HIGH_PASS_ORDER = 2
BUMP_CENTRE_HZ = 2500.0
BUMP_WIDTH_OCTAVES = 0.5
TILT_LOW_HZ = 300.0
TILT_HIGH_HZ = 3000.0
BUMP_AND_TILT_TAPS = 1024
# Speech level curve: the block of its gain control.
LEVEL_CURVE_BLOCK_MS = 20.0
MAXIMUM_GAIN_CAP_DB = 60.0
# mSBC: 16 kHz mono, 120 samples per frame; the codec filter bank delays the output by this many samples
# (an impulse in comes out 73 samples later; the transform removes it so the output stays aligned).
# The codecs of a headset's link: a chain that can apply one models a headset (`channel_rows`).
HEADSET_CODEC_KINDS = frozenset(("msbc_round_trip", "cvsd_round_trip", "lc3_round_trip"))
MSBC_SAMPLE_RATE_HZ = 16000
MSBC_FRAME_SAMPLES = 120
MSBC_DELAY_SAMPLES = 73
MAXIMUM_BAND_PASS_ORDER = 16
# CVSD: the link carries 8 kHz PCM; the resamplers on both sides of it are built for a 16 kHz chain.
CVSD_CHAIN_SAMPLE_RATE_HZ = 16000
# Packet loss.
PACKET_LOSS_CONCEALMENTS = ("zero", "repeat", "plc")
MAXIMUM_LOSS_FRAME_SAMPLES = 16000
MAXIMUM_MEAN_BURST_FRAMES = 1000.0
# Spectral suppression. The shortest noise window is not shorter than the longest frame.
MINIMUM_SUPPRESSION_FRAME_MS = 2.0
MAXIMUM_SUPPRESSION_FRAME_MS = 100.0
MINIMUM_NOISE_WINDOW_MS = MAXIMUM_SUPPRESSION_FRAME_MS
MAXIMUM_SUPPRESSION_DB = 60.0
MAXIMUM_GAIN_SMOOTHING = 0.99
# Its estimator: the power of a time-frequency cell is the mean over this many bins and frames around it; the
# noise is this percentile of that power over the noise window. A cell at most the first SNR above the noise
# is suppressed in full, one at least the second SNR above it is kept, with a straight line in dB between.
LOCAL_POWER_BINS = 3
LOCAL_POWER_FRAMES = 3
NOISE_PERCENTILE = 10
FULL_SUPPRESSION_SNR_DB = 6.0
NO_SUPPRESSION_SNR_DB = 12.0
MAXIMUM_DRIVE_DB = 60.0
# Peak limiter. The highest ceiling is the largest positive PCM16 sample, so a signal at the ceiling always quantizes.
# A gain that moves faster than the largest slope follows single samples, which is clipping under another name.
PEAK_LIMITER_KIND = "peak_limiter"
CONSTANT_FLOOR_KIND = "constant_floor"
# The kinds that draw nothing and take no position in the transform seeds, so a chain keeps the other transforms' draws
# when one is added.
UNPOSITIONED_KINDS = frozenset((PEAK_LIMITER_KIND, CONSTANT_FLOOR_KIND))
MAXIMUM_CEILING_DBFS = 20 * math.log10((PCM16_SCALE - 1) / PCM16_SCALE)
MAXIMUM_LIMITER_DB_PER_MS = 20.0


# --- parameter validation ---------------------------------------------------------------------

def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _bounded(kind, name, value, low, high, *, integer=False, low_open=False):
    ok = type(value) is int if integer else _is_number(value)
    ok = ok and (value > low if low_open else value >= low) and value <= high
    require(ok, f"channel_parameter_invalid: {kind}.{name}")
    return value


def _level_dbfs(kind, name, value):
    return _bounded(kind, name, value, MINIMUM_LEVEL_DBFS, 0.0)


def _time_ms(kind, name, value):
    return _bounded(kind, name, value, 0.0, MAXIMUM_TIME_MS)


def _positive_time_ms(kind, name, value):
    return _bounded(kind, name, value, 0.0, MAXIMUM_TIME_MS, low_open=True)


def _parameters_gate_floor(parameters, rate):
    kind = "gate_floor"
    _level_dbfs(kind, "threshold_dbfs", parameters["threshold_dbfs"])
    _bounded(kind, "floor_value", parameters["floor_value"], -32768, 32767, integer=True)
    _time_ms(kind, "attack_ms", parameters["attack_ms"])
    _time_ms(kind, "release_ms", parameters["release_ms"])
    _positive_time_ms(kind, "detector_window_ms", parameters["detector_window_ms"])


def _parameters_equalizer(parameters, rate):
    kind = "equalizer"
    gains = parameters["gains_db"]
    require(type(gains) is list and 1 <= len(gains) <= MAXIMUM_EQUALIZER_BANDS,
            "channel_parameter_invalid: equalizer.gains_db")
    for gain in gains:
        _bounded(kind, "gains_db", gain, -MAXIMUM_EQUALIZER_GAIN_DB, MAXIMUM_EQUALIZER_GAIN_DB)
    _bounded(kind, "taps", parameters["taps"], MINIMUM_EQUALIZER_TAPS, MAXIMUM_EQUALIZER_TAPS, integer=True)
    _bounded(kind, "low_hz", parameters["low_hz"], 0.0, rate / 2)
    _bounded(kind, "high_hz", parameters["high_hz"], 0.0, rate / 2)
    require(parameters["low_hz"] < parameters["high_hz"], "channel_parameter_invalid: equalizer.high_hz")


def _parameters_level_curve(parameters, rate):
    kind = "level_curve"
    points = parameters["points_dbfs"]
    require(type(points) is list and len(points) >= 2
            and all(type(point) is list and len(point) == 2 for point in points),
            "channel_parameter_invalid: level_curve.points_dbfs")
    for level_in, level_out in points:
        _level_dbfs(kind, "points_dbfs", level_in)
        _level_dbfs(kind, "points_dbfs", level_out)
    require(all(a[0] < b[0] for a, b in zip(points, points[1:])),
            "channel_parameter_invalid: level_curve.points_dbfs")
    _time_ms(kind, "attack_ms", parameters["attack_ms"])
    _time_ms(kind, "release_ms", parameters["release_ms"])
    _positive_time_ms(kind, "block_ms", parameters["block_ms"])


def _parameters_parametric_equalizer(parameters, rate):
    kind = "parametric_equalizer"
    corner = _bounded(kind, "hp_corner_hz", parameters["hp_corner_hz"], 0.0, rate / 2, low_open=True)
    require(corner < rate / 2, f"channel_parameter_invalid: {kind}.hp_corner_hz")
    for name in ("bump_db", "tilt_db"):
        _bounded(kind, name, parameters[name], -MAXIMUM_EQUALIZER_GAIN_DB, MAXIMUM_EQUALIZER_GAIN_DB)


def _parameters_speech_level_curve(parameters, rate):
    kind = "speech_level_curve"
    _bounded(kind, "slope", parameters["slope"], 0.0, 1.0)
    _level_dbfs(kind, "pivot_dbfs", parameters["pivot_dbfs"])
    _bounded(kind, "gain_cap_db", parameters["gain_cap_db"], 0.0, MAXIMUM_GAIN_CAP_DB)
    _time_ms(kind, "attack_ms", parameters["attack_ms"])
    _time_ms(kind, "release_ms", parameters["release_ms"])
    _level_dbfs(kind, "speech_level_dbfs", parameters["speech_level_dbfs"])


def _parameters_noise_floor(parameters, rate):
    kind = "noise_floor"
    _level_dbfs(kind, "level_dbfs", parameters["level_dbfs"])
    material_id = parameters["material_id"]
    require(material_id is None or (type(material_id) is str and material_id),
            "channel_parameter_invalid: noise_floor.material_id")


def _parameters_msbc(parameters, rate):
    require(rate == MSBC_SAMPLE_RATE_HZ, "channel_sample_rate_unsupported: msbc_round_trip")


def _parameters_band_pass(parameters, rate):
    kind = "band_pass"
    _bounded(kind, "low_hz", parameters["low_hz"], 0.0, rate / 2, low_open=True)
    _bounded(kind, "high_hz", parameters["high_hz"], 0.0, rate / 2, low_open=True)
    require(parameters["low_hz"] < parameters["high_hz"] < rate / 2, "channel_parameter_invalid: band_pass.high_hz")
    _bounded(kind, "order", parameters["order"], 1, MAXIMUM_BAND_PASS_ORDER, integer=True)


def _parameters_cvsd(parameters, rate):
    require(rate == CVSD_CHAIN_SAMPLE_RATE_HZ, "channel_sample_rate_unsupported: cvsd_round_trip")
    resampler = parameters["resampler"]
    require(type(resampler) is str and resampler in UPSAMPLERS,
            "channel_parameter_invalid: cvsd_round_trip.resampler")


def _parameters_packet_loss(parameters, rate):
    kind = "packet_loss"
    frame_samples = _bounded(kind, "frame_samples", parameters["frame_samples"], 1, MAXIMUM_LOSS_FRAME_SAMPLES,
                             integer=True)
    loss_rate = _bounded(kind, "loss_rate", parameters["loss_rate"], 0.0, 1.0)
    burst = _bounded(kind, "mean_burst_frames", parameters["mean_burst_frames"], 1.0, MAXIMUM_MEAN_BURST_FRAMES)
    # Above this rate the loss model would need a good-to-bad probability over 1. The limit is rounded once, from its
    # exact value, so it never falls as the burst grows and a family's lower bound decides for its whole range
    # (`burst + 1` in floats rounds, and then the quotient can fall from one float to the next).
    highest_rate = float(Fraction(burst) / (Fraction(burst) + 1))
    require(loss_rate <= highest_rate, "channel_parameter_invalid: packet_loss.loss_rate")
    concealment = parameters["concealment"]
    require(type(concealment) is str and concealment in PACKET_LOSS_CONCEALMENTS,
            "channel_parameter_invalid: packet_loss.concealment")
    # The CRAS concealment is built for mSBC frames.
    require(concealment != "plc" or frame_samples == packet_loss_concealment.MSBC_FS,
            "channel_parameter_invalid: packet_loss.frame_samples")


def _parameters_lc3(parameters, rate):
    kind = "lc3_round_trip"
    require(rate == lc3_codec.SAMPLE_RATE_HZ, f"channel_sample_rate_unsupported: {kind}")
    frame_ms, bitrate_bps = parameters["frame_ms"], parameters["bitrate_bps"]
    require(_is_number(frame_ms) and frame_ms in lc3_codec.FRAME_DURATIONS_MS,
            f"channel_parameter_invalid: {kind}.frame_ms")
    require(type(bitrate_bps) is int and lc3_codec.frame_bytes(frame_ms, bitrate_bps) is not None,
            f"channel_parameter_invalid: {kind}.bitrate_bps")
    # The codec must be there when a chain is configured, not first when a row is rendered.
    lc3_codec.library()


def _parameters_identity(parameters, rate):
    return None


def _parameters_spectral_suppression(parameters, rate):
    kind = "spectral_suppression"
    _bounded(kind, "frame_ms", parameters["frame_ms"], MINIMUM_SUPPRESSION_FRAME_MS, MAXIMUM_SUPPRESSION_FRAME_MS)
    _bounded(kind, "noise_window_ms", parameters["noise_window_ms"], MINIMUM_NOISE_WINDOW_MS, MAXIMUM_TIME_MS)
    _bounded(kind, "suppression_db", parameters["suppression_db"], 0.0, MAXIMUM_SUPPRESSION_DB)
    _bounded(kind, "gain_floor_db", parameters["gain_floor_db"], -MAXIMUM_SUPPRESSION_DB, 0.0)
    _bounded(kind, "smoothing", parameters["smoothing"], 0.0, MAXIMUM_GAIN_SMOOTHING)


def _parameters_soft_clip(parameters, rate):
    _bounded("soft_clip", "drive_db", parameters["drive_db"], 0.0, MAXIMUM_DRIVE_DB)


def _parameters_impulse_response(parameters, rate):
    kind = "impulse_response"
    identifiers = parameters["material_ids"]
    require(type(identifiers) is list and bool(identifiers)
            and all(type(identifier) is str and identifier for identifier in identifiers),
            "channel_parameter_invalid: impulse_response.material_ids")
    _bounded(kind, "wet_share", parameters["wet_share"], 0.0, 1.0)


def _parameters_peak_limiter(parameters, rate):
    _bounded(PEAK_LIMITER_KIND, "ceiling_dbfs", parameters["ceiling_dbfs"], MINIMUM_LEVEL_DBFS, MAXIMUM_CEILING_DBFS)
    for name in ("attack_db_per_ms", "release_db_per_ms"):
        _bounded(PEAK_LIMITER_KIND, name, parameters[name], 0.0, MAXIMUM_LIMITER_DB_PER_MS, low_open=True)


def _parameters_constant_floor(parameters, rate):
    _bounded(CONSTANT_FLOOR_KIND, "floor_value", parameters["floor_value"], -32768, 32767, integer=True)


# --- transforms -------------------------------------------------------------------------------
# Each transform takes (signal, rate, parameters, rng, materials) and returns (signal, facts).

def _identity(signal, rate, parameters, rng, materials):
    return signal, {}


def _samples(milliseconds, rate):
    return int(round(milliseconds * rate / 1000))


def _gate_floor(signal, rate, parameters, rng, materials):
    """Hold the signal at a fixed floor value while it is below a threshold.

    The detector is the causal peak of |x| over `detector_window_ms` (the window ends at the sample).
    The target gain is 1 while that peak is above the threshold and 0 otherwise. The gain starts at the
    first sample's target and then moves linearly toward the target: from 0 to 1 in `attack_ms` and from
    1 to 0 in `release_ms`, which is `(k + 1) / samples` after k samples. A sample is
    `floor + gain * (x - floor)`, so a closed gate outputs exactly the floor value.
    """
    floor = parameters["floor_value"] / PCM16_SCALE
    window = max(1, _samples(parameters["detector_window_ms"], rate))
    envelope = maximum_filter1d(np.abs(signal), size=window, origin=(window - 1) // 2,
                                mode="constant", cval=0.0)
    target = envelope > 10 ** (parameters["threshold_dbfs"] / 20)
    gain = np.empty(len(signal))
    changes = np.flatnonzero(target[1:] != target[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(signal)]))
    previous = float(target[0]) if len(signal) else 0.0
    for start, end in zip(starts, ends):
        opening = bool(target[start])
        ramp = _samples(parameters["attack_ms" if opening else "release_ms"], rate)
        if ramp == 0:
            segment = np.full(end - start, 1.0 if opening else 0.0)
        else:
            steps = np.arange(1, end - start + 1) / ramp
            segment = np.clip(previous + steps if opening else previous - steps, 0.0, 1.0)
        gain[start:end] = segment
        previous = segment[-1]
    closed = int(np.count_nonzero(gain == 0.0))
    # `floor + gain * (signal - floor)`, in one array: a row's signal is long enough for each further one to cost time.
    output = signal - floor
    output *= gain
    output += floor
    return output, {"closed_samples": closed}


def _mel(hertz):
    return 2595.0 * np.log10(1.0 + np.asarray(hertz, dtype=np.float64) / 700.0)


def minimum_phase_fir(gains_db, low_hz, high_hz, taps, rate):
    """Minimum-phase FIR whose magnitude follows per-mel-band gains.

    The bands are the triangular mel filterbank (HTK mel scale) of `len(gains_db)` bands between `low_hz`
    and `high_hz`; band centres are the interior points of `len(gains_db) + 2` edges equally spaced in
    mel. The magnitude in dB is piecewise linear in mel between the centres and constant beyond the
    outer ones. The phase comes from the real cepstrum folded onto positive quefrencies, the homomorphic
    design of a minimum-phase response, then the first `taps` samples are kept.
    """
    bands = len(gains_db)
    edges = np.linspace(_mel(low_hz), _mel(high_hz), bands + 2)
    return _minimum_phase_response(lambda hertz: np.interp(_mel(hertz), edges[1:-1], gains_db), taps, rate)


def _minimum_phase_response(gain_db, taps, rate):
    """The first `taps` samples of the minimum-phase response whose gain in dB is `gain_db(hertz)`."""
    size = 1 << int(math.ceil(math.log2(CEPSTRUM_OVERSAMPLING * taps)))
    hertz = np.arange(size // 2 + 1) * rate / size
    log_magnitude = gain_db(hertz) * math.log(10) / 20
    cepstrum = np.fft.irfft(log_magnitude, size)
    folded = np.zeros(size)
    folded[0] = cepstrum[0]
    folded[1:size // 2] = 2 * cepstrum[1:size // 2]
    folded[size // 2] = cepstrum[size // 2]
    response = np.exp(np.fft.fft(folded))
    return np.fft.ifft(response).real[:taps]


def _equalizer(signal, rate, parameters, rng, materials):
    taps = minimum_phase_fir(parameters["gains_db"], parameters["low_hz"], parameters["high_hz"],
                             parameters["taps"], rate)
    return fftconvolve(signal, taps)[:len(signal)], {}


def _bump_and_tilt_db(hertz, bump_db, tilt_db):
    # Below 1 Hz both are as at 1 Hz (no bump, no tilt), which keeps 0 Hz out of the logarithm.
    hertz = np.maximum(hertz, 1.0)
    bump = bump_db * np.exp(-0.5 * (np.log2(hertz / BUMP_CENTRE_HZ) / BUMP_WIDTH_OCTAVES) ** 2)
    share = np.clip(np.log2(hertz / TILT_LOW_HZ) / math.log2(TILT_HIGH_HZ / TILT_LOW_HZ), 0.0, 1.0)
    return bump + tilt_db * share


def _parametric_equalizer(signal, rate, parameters, rng, materials):
    """A high-pass corner, one broad bump or dip and a tilt.

    The high-pass is a causal second-order Butterworth, 3 dB down at `hp_corner_hz`. The bump is `bump_db` at 2.5 kHz,
    Gaussian on the octave axis with a standard deviation of 0.5 octave. The tilt is 0 dB up to 300 Hz and `tilt_db`
    from 3 kHz, straight in log frequency between them. Bump and tilt are applied together as a minimum-phase FIR,
    which is a unit impulse when both are 0.
    """
    high_pass = butter(EQUALIZER_HIGH_PASS_ORDER, parameters["hp_corner_hz"], btype="highpass", fs=rate, output="sos")
    taps = _minimum_phase_response(
        lambda hertz: _bump_and_tilt_db(hertz, parameters["bump_db"], parameters["tilt_db"]), BUMP_AND_TILT_TAPS, rate)
    return fftconvolve(sosfilt(high_pass, signal), taps)[:len(signal)], {}


def _frame_levels_db(signal, starts, counts):
    """The RMS level in dBFS of each frame of `counts` samples from `starts`; a frame of zeros is at minus infinity.

    The frames are adjacent: each ends where the next one starts, and the last one at the end of `signal`.
    """
    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.add.reduceat(signal * signal, starts) / counts)


def _gain_control(signal, rate, wanted_gain_db, attack_ms, release_ms, block_ms):
    """Apply to each block of `block_ms` the gain `wanted_gain_db` gives its level, smoothed over time.

    The level of a block is its RMS in dBFS. The block gain is smoothed with one-pole steps per block,
    `exp(-block_ms / time_ms)`, using `attack_ms` when the gain falls and `release_ms` when it rises (0 ms jumps at
    once). The smoothing starts at the first block's gain. Block gains are joined in dB by straight lines between block
    centres.
    """
    block = max(1, _samples(block_ms, rate))
    starts = np.arange(0, len(signal), block)
    counts = np.minimum(block, len(signal) - starts)
    target = wanted_gain_db(_frame_levels_db(signal, starts, counts))
    falling, rising = (0.0 if time_ms == 0 else math.exp(-block_ms / time_ms) for time_ms in (attack_ms, release_ms))
    smoothed = np.empty(len(target))
    current = target[0]
    for index, wanted in enumerate(target):
        keep = falling if wanted < current else rising
        current = keep * current + (1 - keep) * wanted
        smoothed[index] = current
    centres = starts + (counts - 1) / 2
    # `signal * 10 ** (gain_db / 20)`, in one array: a row's signal is long enough for each further one to cost time.
    output = np.interp(np.arange(len(signal), dtype=np.float64), centres, smoothed)
    output /= 20
    np.power(10.0, output, out=output)
    output *= signal
    return output


def _level_curve(signal, rate, parameters, rng, materials):
    """Automatic gain control from a static input-to-output level curve.

    The curve maps the level of each block to an output level through straight lines between `points_dbfs`; beyond
    the end points the gain of the end point is held. Blocks of `block_ms`, their levels and the smoothing of their
    gains are those of `_gain_control`.
    """
    points = np.asarray(parameters["points_dbfs"], dtype=np.float64)

    def wanted_gain_db(level):
        held = np.clip(level, points[0, 0], points[-1, 0])
        return np.interp(held, points[:, 0], points[:, 1]) - held

    return _gain_control(signal, rate, wanted_gain_db, parameters["attack_ms"], parameters["release_ms"],
                         parameters["block_ms"]), {}


def _speech_level_curve(signal, rate, parameters, rng, materials):
    """Automatic gain control with a gain cap, then one gain from the parameters that places its output.

    The curve takes `slope` dB out per dB in through the point where `pivot_dbfs` stays as it is, and gains at most
    `gain_cap_db`: a block at level L dBFS wants min(`gain_cap_db`, (1 - `slope`) (`pivot_dbfs` - L)) dB, below 0 above
    the pivot. The blocks are 20 ms long and smoothed by `_gain_control`.

    The whole signal then gets `speech_level_dbfs` - `pivot_dbfs` dB: a signal at the pivot level, the speech level the
    curve is stated around, leaves at `speech_level_dbfs`. That gain comes from the parameters alone, so signals of
    every class, level and content get it alike; how loud a row's foreground is, its mix decides (`foreground_level`).
    """
    def wanted_gain_db(level):
        # A block of zeros counts as the lowest level a parameter can state, so a slope of 1 wants no gain for it
        # rather than 0 times infinity.
        below_pivot = parameters["pivot_dbfs"] - np.maximum(level, MINIMUM_LEVEL_DBFS)
        return np.minimum(parameters["gain_cap_db"], (1 - parameters["slope"]) * below_pivot)

    shaped = _gain_control(signal, rate, wanted_gain_db, parameters["attack_ms"], parameters["release_ms"],
                           LEVEL_CURVE_BLOCK_MS)
    shaped *= 10 ** ((parameters["speech_level_dbfs"] - parameters["pivot_dbfs"]) / 20)
    return shaped, {}


def _msbc_round_trip(signal, rate, parameters, rng, materials):
    """Encode and decode with mSBC (PyAV's SBC codec in mSBC mode), removing the codec delay."""
    pcm = quantize_pcm16(signal)
    frames = -(-(len(pcm) + MSBC_DELAY_SAMPLES) // MSBC_FRAME_SAMPLES)
    padded = np.zeros(frames * MSBC_FRAME_SAMPLES, dtype=np.int16)
    padded[:len(pcm)] = pcm
    encoder = av.codec.CodecContext.create("sbc", "w")
    encoder.sample_rate, encoder.layout, encoder.format = rate, "mono", "s16"
    encoder.options = {"msbc": "1"}
    encoder.open()
    decoder = av.codec.CodecContext.create("sbc", "r")
    decoder.sample_rate, decoder.layout, decoder.format = rate, "mono", "s16"
    decoder.options = {"msbc": "1"}
    # The whole signal goes in as one frame, which PyAV cuts into the codec's frames, and the coded frames go to the
    # decoder as one packet, which it takes frame by frame: a call per codec frame would take most of the time.
    signal_frame = av.AudioFrame.from_ndarray(padded[None], format="s16", layout="mono")
    signal_frame.sample_rate = rate
    signal_frame.pts = 0
    packets = encoder.encode(signal_frame) + encoder.encode(None)
    coded = av.Packet(b"".join(bytes(packet) for packet in packets))
    # A mono s16 frame is one plane of its samples; the plane may be longer than them.
    out = np.concatenate([np.frombuffer(frame.planes[0], dtype=np.int16, count=frame.samples)
                          for frame in decoder.decode(coded)])
    require(len(out) == len(padded), "msbc_decoded_length")
    return out[MSBC_DELAY_SAMPLES:MSBC_DELAY_SAMPLES + len(pcm)] / PCM16_SCALE, {}


def _band_pass(signal, rate, parameters, rng, materials):
    """Telephone-band filter: a causal Butterworth high-pass at `low_hz`, then a low-pass at `high_hz`."""
    for corner, kind in ((parameters["low_hz"], "highpass"), (parameters["high_hz"], "lowpass")):
        signal = sosfilt(butter(parameters["order"], corner, btype=kind, fs=rate, output="sos"), signal)
    return signal, {}


def _cvsd_round_trip(signal, rate, parameters, rng, materials):
    """Down to 8 kHz, over a Bluetooth CVSD link, and back to 16 kHz through the named Android resampler.

    The way down always uses the framework's default resampler. The output is aligned with the input. The link carries
    8 kHz PCM16: a sample outside it is refused (`pcm_headroom_required`), because the codec's accumulator would clip it.
    """
    narrow = downsample_16k_to_8k(signal)
    # Only the range check is wanted: the codec takes the signal unrounded.
    quantize_pcm16(narrow)
    decoded = cvsd_codec.round_trip(narrow * PCM16_SCALE) / PCM16_SCALE
    return upsample_8k_to_16k(decoded, parameters["resampler"])[:len(signal)], {}


def _lost_frames(frames, loss_rate, mean_burst_frames, rng):
    """Which of `frames` frames a two-state (Gilbert) model loses, from one uniform draw per frame.

    A frame in the bad state is lost. The bad state is left with probability r = 1 / `mean_burst_frames` and
    entered from the good one with probability p = `loss_rate` r / (1 - `loss_rate`), so the long-run share of lost
    frames is p / (p + r) = `loss_rate`. The first frame is lost when its draw is below `loss_rate`; a later one
    when its draw is at least r after a lost frame, or below p after a kept one.
    """
    recover = 1 / mean_burst_frames
    enter = loss_rate * recover / (1 - loss_rate)
    draws = rng.random(frames)
    lost = np.empty(frames, dtype=bool)
    lost[0] = draws[0] < loss_rate
    for index in range(1, frames):
        lost[index] = draws[index] >= recover if lost[index - 1] else draws[index] < enter
    return lost


def _packet_loss(signal, rate, parameters, rng, materials):
    """Drop frames of `frame_samples`, counted from the first sample, and conceal them.

    `zero` writes zeros; `repeat` repeats the last frame that arrived (zeros before the first one); `plc` is the
    CRAS mSBC concealment, which works on PCM16 and also fades the frame after a loss back in.
    """
    size = parameters["frame_samples"]
    lost = _lost_frames(-(-len(signal) // size), parameters["loss_rate"], parameters["mean_burst_frames"], rng)
    if parameters["concealment"] == "plc":
        return packet_loss_concealment.conceal(quantize_pcm16(signal), lost) / PCM16_SCALE, {}
    output = signal.copy()
    arrived = np.zeros(size)
    for index, missing in enumerate(lost):
        frame = slice(index * size, (index + 1) * size)
        if not missing:
            arrived = signal[frame]
        elif parameters["concealment"] == "repeat":
            output[frame] = arrived[:len(output[frame])]
        else:
            output[frame] = 0.0
    return output, {}


def _lc3_round_trip(signal, rate, parameters, rng, materials):
    """Encode and decode with LC3 (`lc3_codec`), removing the codec delay."""
    decoded = lc3_codec.round_trip(quantize_pcm16(signal), parameters["frame_ms"], parameters["bitrate_bps"])
    return decoded / PCM16_SCALE, {}


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _recorded_material(materials, material_id):
    """The samples of the material `material_id` the caller supplied, and the receipt facts that name them."""
    require(materials is not None and material_id in materials, "channel_material_missing: " + material_id)
    material = np.asarray(materials[material_id], dtype=np.float64)
    require(material.ndim == 1 and len(material) and np.isfinite(material).all() and _rms(material) > 0,
            "channel_material_invalid: " + material_id)
    return material, {"material_id": material_id, "material_sha256": hashlib.sha256(material.tobytes()).hexdigest()}


def _noise_floor(signal, rate, parameters, rng, materials):
    """Add noise whose RMS is `level_dbfs`: generated Gaussian noise, or recorded material.

    Generated noise is scaled to exactly the level. Recorded material (`material_id`, supplied by the
    caller, who owns its split custody) is read from a seeded offset, wrapping around its end, and scaled by
    the RMS of the whole material, so the level is that of the material and not of the excerpt.
    """
    level = 10 ** (parameters["level_dbfs"] / 20)
    material_id = parameters["material_id"]
    if material_id is None:
        noise = rng.standard_normal(len(signal))
        return signal + noise / _rms(noise) * level, {}
    material, facts = _recorded_material(materials, material_id)
    offset = int(rng.integers(len(material)))
    excerpt = np.take(material, offset + np.arange(len(signal)), mode="wrap")
    return signal + excerpt / _rms(material) * level, facts


# `ShortTimeFFT.stft` and `istft` transform one frame per Python call, which took much of a row's time. The two
# functions below hand all frames to one FFT call and keep SciPy's frame positions, windows, phase shift and order of
# addition, so their values are SciPy's to the last bit.

def _analysis_frames(transform, signal):
    """`transform.stft(signal)`: bins by frames, the signal taken as zero outside its ends."""
    length, hop, middle = transform.m_num, transform.hop, transform.m_num_mid
    first_slice, end_slice = transform.p_range(len(signal))
    first = first_slice * hop - middle
    end = first + (end_slice - first_slice) * hop + length
    padded = np.pad(signal[max(first, 0):min(end, len(signal))], (-min(first, 0), max(end - len(signal), 0)))
    frames = sliding_window_view(padded, length)[:(end_slice - first_slice) * hop:hop] * transform.win
    return np.ascontiguousarray(rfft(np.roll(frames, -middle, axis=1), n=length, axis=1).T)


def _synthesis(transform, spectrum, samples):
    """`transform.istft(spectrum, k1=samples)`: the first `samples` samples of the overlap-added frames."""
    length, hop, middle = transform.m_num, transform.hop, transform.m_num_mid
    end_slice = min(transform.p_max(samples), spectrum.shape[1] + transform.p_min)
    padded_length = transform.nearest_k_p(samples, left=False) - transform.nearest_k_p(0) + length - middle
    frames = irfft(spectrum[:, :end_slice - transform.p_min].T, n=length, axis=1)
    frames = np.roll(frames, middle, axis=1) * transform.dual_win
    output = np.zeros(padded_length)
    for index, values in enumerate(frames):
        start = (transform.p_min + index) * hop - middle
        stop = min(start + length, padded_length)
        before = max(-start, 0)
        output[start + before:stop] += values[before:stop - start]
    return output[:samples]


def _percentile_over_time(power, percentile, window):
    """`percentile_filter` of `power` (bins by frames) along its frames, over `window` of them, ends mirrored."""
    if window > power.shape[1]:
        return percentile_filter(power, percentile, size=(1, window), mode="reflect")
    # One 1-D call per bin gives the same values many times faster: SciPy has a fast filter for one dimension only.
    # Its values differ from the call above for a window over twice the frames, so it takes windows within them.
    return np.stack([percentile_filter(row, percentile, size=window, mode="reflect") for row in power])


def _spectral_suppression(signal, rate, parameters, rng, materials):
    """Single-channel noise suppression in the STFT domain.

    Frames are `frame_ms` long under a periodic Hann window, half a frame apart. The noise estimate of a
    frequency bin is a low percentile of the locally averaged power over `noise_window_ms` centred on the
    frame, so a steady sound that fills nearly the whole window is taken for noise and a shorter one is not.
    A cell near the noise wants a gain of `-suppression_db`, a cell far above it a gain of 0 dB. The gain is
    smoothed over frames, `smoothing * previous + (1 - smoothing) * wanted`, from the first frame's wanted
    gain, and is never below `gain_floor_db`. The cells that pass the estimate by chance are the residual
    and musical noise.

    The signal is mirrored by one frame at both ends, so the estimate at an end of a row sees signal there
    and not silence. Nothing is random and nothing is kept between calls.
    """
    frame = max(2, _samples(parameters["frame_ms"], rate))
    hop = frame // 2
    transform = ShortTimeFFT(hann(frame, sym=False), hop, rate)
    extended = np.pad(signal, frame, mode="symmetric")
    spectrum = _analysis_frames(transform, extended)
    power = uniform_filter(np.abs(spectrum) ** 2, size=(LOCAL_POWER_BINS, LOCAL_POWER_FRAMES), mode="reflect")
    window = max(1, int(round(parameters["noise_window_ms"] * rate / (1000 * hop))))
    noise = _percentile_over_time(power, NOISE_PERCENTILE, window)
    # The smallest positive number stands for no power (the running mean can leave a tiny negative there).
    tiny = np.finfo(np.float64).tiny
    snr_db = 10 * (np.log10(np.maximum(power, tiny)) - np.log10(np.maximum(noise, tiny)))
    share = np.clip((NO_SUPPRESSION_SNR_DB - snr_db) / (NO_SUPPRESSION_SNR_DB - FULL_SUPPRESSION_SNR_DB), 0.0, 1.0)
    wanted = 10 ** (-parameters["suppression_db"] * share / 20)
    keep = parameters["smoothing"]
    gain, _ = lfilter([1 - keep], [1.0, -keep], wanted, axis=1, zi=keep * wanted[:, :1])
    gain = np.maximum(gain, 10 ** (parameters["gain_floor_db"] / 20))
    return _synthesis(transform, spectrum * gain, len(extended))[frame:frame + len(signal)], {}


def _soft_clip(signal, rate, parameters, rng, materials):
    """`tanh` saturation of an overdriven input.

    The input is amplified by `drive_db` and passed through `tanh`; the whole result is then scaled to the
    RMS of the input, so the drive sets the shape of the signal and not its level (the level is the level
    curve's). Because `tanh` compresses, the peak never exceeds the input peak. Silence stays silence.
    """
    if not np.any(signal):
        return signal, {}
    saturated = np.tanh(10 ** (parameters["drive_db"] / 20) * signal)
    return saturated * (_rms(signal) / _rms(saturated)), {}


def _impulse_response(signal, rate, parameters, rng, materials):
    """Convolve with one response of `material_ids`, chosen by the transform's seed.

    The response is scaled to unit energy (its squares sum to 1), so the level it was measured at does not set the
    level of the output. The output keeps the length of the signal and starts at the response's first sample. It is
    `(1 - wet_share) * signal + wet_share * convolved`.
    """
    identifiers = parameters["material_ids"]
    response, facts = _recorded_material(materials, identifiers[int(rng.integers(len(identifiers)))])
    unit = response / np.sqrt(np.sum(np.square(response)))
    wet = parameters["wet_share"]
    return (1 - wet) * signal + wet * fftconvolve(signal, unit)[:len(signal)], facts


def _falling_peaks(values, step):
    """At each index n, the largest `values[m] - (n - m) * step` over m <= n: each value, falling by `step` per sample."""
    fall = np.arange(len(values), dtype=np.float64)
    fall *= step
    peaks = values + fall
    np.maximum.accumulate(peaks, out=peaks)
    peaks -= fall
    return peaks


def _peak_limiter(signal, rate, parameters, rng, materials):
    """Turn the signal down around its peaks over `ceiling_dbfs`, and nowhere else.

    A sample over the ceiling needs the gain reduction in dB that brings it to the ceiling. The reduction applied is the
    smallest that gives every sample what it needs while it grows by at most `attack_db_per_ms` ahead of a peak (the
    whole signal is known, so the gain starts to fall before the peak) and shrinks by at most `release_db_per_ms` after
    it. No sample leaves above the ceiling and none is made louder. A sample out of reach of every peak keeps its exact
    value, and a signal that never exceeds the ceiling is returned as it is. Nothing is random.

    Facts: `limited_samples`, how many samples were turned down, and `largest_reduction_db`.
    """
    ceiling = 10 ** (parameters["ceiling_dbfs"] / 20)
    magnitude = np.abs(signal)
    over = magnitude > ceiling
    if not over.any():
        return signal, {"limited_samples": 0, "largest_reduction_db": 0.0}
    needed = np.zeros(len(signal))
    needed[over] = 20 * np.log10(magnitude[over] / ceiling)
    attack, release = (parameters[name] * 1000 / rate for name in ("attack_db_per_ms", "release_db_per_ms"))
    around = np.maximum(_falling_peaks(needed, release), _falling_peaks(needed[::-1], attack)[::-1])
    reduction = np.maximum(needed, around)
    reduced = np.flatnonzero(reduction)
    output = signal.copy()
    output[reduced] *= 10 ** (-reduction[reduced] / 20)
    return output, {"limited_samples": len(reduced), "largest_reduction_db": float(reduction.max())}


def _constant_floor(signal, rate, parameters, rng, materials):
    """Add `floor_value` (in PCM16 steps) to every sample, so exact silence comes out as that constant.

    A sample the floor puts outside PCM16 is refused where the chain quantizes, as any other. Nothing is random.
    """
    return signal + parameters["floor_value"] / PCM16_SCALE, {}


REGISTRY = {
    "identity": (frozenset(), _parameters_identity, _identity),
    "gate_floor": (frozenset(("threshold_dbfs", "floor_value", "attack_ms", "release_ms", "detector_window_ms")),
                   _parameters_gate_floor, _gate_floor),
    "equalizer": (frozenset(("gains_db", "low_hz", "high_hz", "taps")), _parameters_equalizer, _equalizer),
    "level_curve": (frozenset(("points_dbfs", "attack_ms", "release_ms", "block_ms")),
                    _parameters_level_curve, _level_curve),
    "parametric_equalizer": (frozenset(("hp_corner_hz", "bump_db", "tilt_db")),
                             _parameters_parametric_equalizer, _parametric_equalizer),
    "speech_level_curve": (frozenset(("slope", "pivot_dbfs", "gain_cap_db", "attack_ms", "release_ms",
                                      "speech_level_dbfs")),
                           _parameters_speech_level_curve, _speech_level_curve),
    "msbc_round_trip": (frozenset(), _parameters_msbc, _msbc_round_trip),
    "band_pass": (frozenset(("low_hz", "high_hz", "order")), _parameters_band_pass, _band_pass),
    "cvsd_round_trip": (frozenset(("resampler",)), _parameters_cvsd, _cvsd_round_trip),
    "packet_loss": (frozenset(("frame_samples", "loss_rate", "mean_burst_frames", "concealment")),
                    _parameters_packet_loss, _packet_loss),
    "lc3_round_trip": (frozenset(("frame_ms", "bitrate_bps")), _parameters_lc3, _lc3_round_trip),
    "noise_floor": (frozenset(("level_dbfs", "material_id")), _parameters_noise_floor, _noise_floor),
    "spectral_suppression": (frozenset(("frame_ms", "noise_window_ms", "suppression_db", "gain_floor_db",
                                        "smoothing")), _parameters_spectral_suppression, _spectral_suppression),
    "soft_clip": (frozenset(("drive_db",)), _parameters_soft_clip, _soft_clip),
    "impulse_response": (frozenset(("material_ids", "wet_share")), _parameters_impulse_response, _impulse_response),
    PEAK_LIMITER_KIND: (frozenset(("ceiling_dbfs", "attack_db_per_ms", "release_db_per_ms")),
                        _parameters_peak_limiter, _peak_limiter),
    CONSTANT_FLOOR_KIND: (frozenset(("floor_value",)), _parameters_constant_floor, _constant_floor),
}


# --- chains -----------------------------------------------------------------------------------

def validate_chain(chain, sample_rate_hz):
    """Refuse a chain that is empty, names an unknown kind, or has a missing, extra or out-of-range parameter."""
    require(type(sample_rate_hz) is int and sample_rate_hz > 0, "channel_sample_rate_invalid")
    require(type(chain) is list and chain, "channel_chain_empty")
    for entry in chain:
        require(type(entry) is dict and set(entry) == {"kind", "parameters"}, "channel_entry_not_closed")
        kind, parameters = entry["kind"], entry["parameters"]
        require(type(kind) is str and kind in REGISTRY, f"channel_kind_unknown: {kind}")
        names, check, _ = REGISTRY[kind]
        require(type(parameters) is dict and set(parameters) == names, f"channel_parameters_not_closed: {kind}")
        check(parameters, sample_rate_hz)
    return chain


def chain_digest(chain):
    """Digest of the chain configuration: kinds and parameters, in order."""
    return digest(chain)


def _transform_seed(seed, index, kind):
    return int.from_bytes(hashlib.sha256(canonical([seed, index, kind])).digest()[:8], "big")


def apply_chain(chain, pcm16, sample_rate_hz, seed, materials=None, timing=None):
    """Pass one mono PCM16 signal through the chain; return the PCM16 output and the receipt.

    The same chain, input, seed and materials give the same bytes. Each transform draws from its own
    generator seeded from `seed`, its position and its kind; the position counts the transforms ahead of it
    that take one (all but `UNPOSITIONED_KINDS`). A chain of identity transforms returns the input bytes
    unchanged. `materials` maps a material id to its float samples; the caller owns which material a row may
    use. `timing` (`render_timing.RowTiming`) collects the time of each transform, which no receipt holds.
    """
    validate_chain(chain, sample_rate_hz)
    require(type(seed) is int and seed >= 0, "channel_seed_invalid")
    pcm16 = np.asarray(pcm16)
    require(pcm16.dtype == np.dtype("<i2") and pcm16.ndim == 1 and len(pcm16), "channel_input_pcm16_required")
    signal = pcm16.astype(np.float64) / PCM16_SCALE
    transforms = []
    position = 0
    timing = timing or RowTiming()
    for entry in chain:
        derived = _transform_seed(seed, position, entry["kind"])
        with timing.span() as spent:
            signal, facts = REGISTRY[entry["kind"]][2](
                signal, sample_rate_hz, entry["parameters"], np.random.default_rng(derived), materials)
        timing.transforms.append((entry["kind"], spent.seconds, facts))
        transforms.append({"kind": entry["kind"], "seed": derived, **facts})
        position += entry["kind"] not in UNPOSITIONED_KINDS
    if all(entry["kind"] == "identity" for entry in chain):
        output = pcm16.copy()
    else:
        output = quantize_pcm16(signal)
    receipt = {"transforms": transforms, "parameter_digest": chain_digest(chain), "seed": seed,
               "input_sha256": hashlib.sha256(pcm16.tobytes()).hexdigest(),
               "output_sha256": hashlib.sha256(output.tobytes()).hexdigest()}
    return output, receipt
