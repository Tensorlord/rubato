"""What a channel row delivers: facts about its exact zeros and its floor, and the zero-run rules that read them.

The signal a channel delivers is the signal the classifier is trained on, so the facts are measured on the delivered PCM
at render, for every channel row: a `transform` row, a row used `as_is` and an identity channel alike. A fact that only
the transform reports (`channel.zero_runs_added`) cannot enforce a rule, because a transform that adds nothing still
delivers the long silences it was given.

Facts (`delivered_facts`, the row's `channel.delivered`):

- `longest_zero_run`: the longest stretch of exact zero samples, of any length;
- `runs_over_limit`: how many zero runs are longer than `MAXIMUM_CONTEXT_ZERO_RUN` samples;
- `most_runs_in_second`: the most of those runs that start inside one second (a window of one sample rate of samples,
  anchored at a run start);
- `run_length_histogram`: those runs by length, in the fixed bins `HISTOGRAM_BIN_EDGES`; the last edge is the length of
  the frontend's mel window (400 samples), above which a frame can collapse;
- `constant_frame_share`: the share of 20 ms frames whose samples are one repeated value;
- `modal_value`: the sample value that occurs most often (the lowest on a tie).

The last two describe the floor state. A gated headset floor can be a constant -1 with almost no zero sample, so the
zero-run facts alone are nearly blind on it (observed in real recordings); the constant frames and the modal value are
the cue a model could learn instead.

Rules. A zero-run envelope is a channel's configuration, `{"longest_run_samples", "runs_per_second"}`: the signal a
channel delivers holds no run longer than the first and, in any second, no more runs over the limit than the second. A
channel without an envelope is held to the standing rule: no run longer than `MAXIMUM_CONTEXT_ZERO_RUN`. A source of a route
that is native to a channel with an envelope may hold runs up to that envelope's longest run (`source_zero_run_limit`); the
source of any other route keeps the standing rule. Two kinds of row are exempt from the envelope: a `digital_silence`
negative (it stands for Android handing the stream zeros, the same on every route, and skips the chain), and, by the named
rule below, nothing else.

The clean context. A clean row has no background before the channel step and its channel adds its own floor. A clean row
whose delivered signal still holds a zero run over the limit in one of its two silent stretches was given no floor, and
is refused by name (`clean_context_without_floor`) while `CLEAN_ROW_WITHOUT_FLOOR_REFUSED` is true, as it is today. With it
false the clean row's silent stretches are no longer measured and only its foreground is held to the envelope.
"""
import numpy as np

from tool.personal_wake_word.intake.typed_metadata import CLEAN_BACKGROUND

from .custody import require
from .mixing import zero_run_spans
from .render import MAXIMUM_CONTEXT_ZERO_RUN

# Lengths, in samples, at which the run-length histogram changes bin: 9 to 16, 17 to 32, 33 to 64, 65 to 128, 129 to 399
# and 400 or more. 400 samples (25 ms) is one mel window of the frontend: from about 519 samples a frame collapses by
# about 54 dB (measured on the frontend).
HISTOGRAM_BIN_EDGES = (MAXIMUM_CONTEXT_ZERO_RUN + 1, 17, 33, 65, 129, 400)
# A frame of the constant-frame share is 20 ms long.
CONSTANT_FRAME_SECONDS = 0.02
PCM16_OFFSET = 1 << 15
DIGITAL_SILENCE_KIND = "digital_silence"
# A clean row whose channel adds no floor is refused (true today). False reverses it.
CLEAN_ROW_WITHOUT_FLOOR_REFUSED = True

DELIVERED_MEMBERS = ("longest_zero_run", "runs_over_limit", "most_runs_in_second", "run_length_histogram",
                     "constant_frame_share", "modal_value")


def delivered_facts(pcm, sample_rate_hz):
    """The `channel.delivered` member of a signal (see the module doc); `pcm` is an int16 array."""
    pcm = np.asarray(pcm)
    spans = zero_run_spans(pcm)
    lengths = spans[:, 1] - spans[:, 0]
    over = lengths > MAXIMUM_CONTEXT_ZERO_RUN
    starts, runs = spans[over, 0], lengths[over]
    # Runs that start within one second after run i, the run itself included.
    in_window = np.searchsorted(starts, starts + sample_rate_hz, side="left") - np.arange(len(starts))
    bins = np.searchsorted(HISTOGRAM_BIN_EDGES, runs, side="right") - 1
    frame = round(CONSTANT_FRAME_SECONDS * sample_rate_hz)
    frames = pcm[:len(pcm) // frame * frame].reshape(-1, frame)
    constant = np.all(frames == frames[:, :1], axis=1) if len(frames) else np.zeros(0, dtype=bool)
    counts = np.bincount(pcm.astype(np.int64) + PCM16_OFFSET, minlength=1 << 16)
    return {"longest_zero_run": int(lengths.max()) if len(lengths) else 0,
            "runs_over_limit": int(over.sum()),
            "most_runs_in_second": int(in_window.max()) if len(in_window) else 0,
            "run_length_histogram": np.bincount(bins, minlength=len(HISTOGRAM_BIN_EDGES)).tolist(),
            "constant_frame_share": float(constant.mean()) if len(constant) else 0.0,
            "modal_value": int(np.argmax(counts)) - PCM16_OFFSET}


def validate_delivered(delivered):
    """Refuse a `channel.delivered` member that is not the closed one `delivered_facts` gives."""
    require(type(delivered) is dict and set(delivered) == set(DELIVERED_MEMBERS), "channel_delivered_invalid")
    histogram = delivered["run_length_histogram"]
    share = delivered["constant_frame_share"]
    require(all(type(delivered[key]) is int and delivered[key] >= 0
                for key in ("longest_zero_run", "runs_over_limit", "most_runs_in_second"))
            and type(histogram) is list and len(histogram) == len(HISTOGRAM_BIN_EDGES)
            and all(type(count) is int and count >= 0 for count in histogram)
            and sum(histogram) == delivered["runs_over_limit"]
            and delivered["most_runs_in_second"] <= delivered["runs_over_limit"]
            and (delivered["longest_zero_run"] > MAXIMUM_CONTEXT_ZERO_RUN) == (delivered["runs_over_limit"] > 0),
            "channel_delivered_invalid")
    require(type(share) in (int, float) and 0 <= share <= 1 and type(delivered["modal_value"]) is int
            and -PCM16_OFFSET <= delivered["modal_value"] < PCM16_OFFSET, "channel_delivered_invalid")
    return delivered


def validate_envelope(identifier, envelope):
    """Refuse an envelope that is not two integers, or whose longest run does not exceed the standing limit."""
    require(type(envelope) is dict and set(envelope) == {"longest_run_samples", "runs_per_second"}
            and all(type(value) is int for value in envelope.values())
            and envelope["longest_run_samples"] > MAXIMUM_CONTEXT_ZERO_RUN and envelope["runs_per_second"] >= 1,
            "channel_envelope_invalid: " + identifier)
    return envelope


def longest_run_limit(envelope):
    """The longest zero run a channel delivers: its envelope's, or the standing limit without one."""
    return MAXIMUM_CONTEXT_ZERO_RUN if envelope is None else envelope["longest_run_samples"]


def source_zero_run_limit(config, route):
    """The longest zero run a source of `route` may hold: the widest envelope of a channel the route is native to.

    A route native to no channel with an envelope, and a source with no route, keep the standing limit.
    """
    limits = [channel["zero_run_envelope"]["longest_run_samples"]
              for channel in config.get("channels", {}).get("definitions", ())
              if route in channel["native_routes"] and "zero_run_envelope" in channel]
    return max(limits, default=MAXIMUM_CONTEXT_ZERO_RUN)


def _source_route(source):
    original = None if source is None else source.get("original")
    return original.get("route") if isinstance(original, dict) else None


def mix_zero_run_limit(config, foreground, background, whole_signal):
    """The longest zero run a mix of `foreground` over `background` (source rows) may hold before the channel step.

    The two contexts of a positive hold only the background, so its route decides. A negative is held as a whole, and
    its clip may carry runs of its own route as well, so the wider of the two limits applies.
    """
    limits = [source_zero_run_limit(config, _source_route(background))]
    if whole_signal:
        limits.append(source_zero_run_limit(config, _source_route(foreground)))
    return max(limits)


def is_exempt(row):
    """True for a row the envelope and the symmetry statistics leave out: a `digital_silence` negative."""
    return row.get("negative_kind") == DIGITAL_SILENCE_KIND


def clean_floor_refusal(row, pcm, envelope):
    """`clean_context_without_floor: ...` when a clean row's silent stretch still holds a run over the limit, else None.

    The stretches are the two the row's placement states, before and after the foreground; the limit is the channel's.
    """
    if row.get("background") != CLEAN_BACKGROUND or not CLEAN_ROW_WITHOUT_FLOOR_REFUSED:
        return None
    placement = row["placement"]
    limit = longest_run_limit(envelope)
    for name, stretch in (("leading", pcm[:placement["leading_frames"]]),
                          ("trailing", pcm[len(pcm) - placement["trailing_frames"]:])):
        spans = zero_run_spans(stretch)
        longest = int((spans[:, 1] - spans[:, 0]).max()) if len(spans) else 0
        if longest > limit:
            return "clean_context_without_floor: %s: %s stretch holds a zero run of %d samples, limit %d" % (
                row["id"], name, longest, limit)
    return None


def envelope_refusal(row, pcm, facts, envelope):
    """The refusal for a row whose delivered signal leaves its channel's envelope, or None.

    `pcm` is the delivered signal and `facts` its `delivered_facts`. An exempt row is never refused. A clean row is
    measured first by its named rule; with that rule reversed (`CLEAN_ROW_WITHOUT_FLOOR_REFUSED` false) only its foreground
    is held to the envelope.
    """
    if is_exempt(row):
        return None
    refusal = clean_floor_refusal(row, pcm, envelope)
    if refusal is not None:
        return refusal
    limit = longest_run_limit(envelope)
    if row.get("background") == CLEAN_BACKGROUND and not CLEAN_ROW_WITHOUT_FLOOR_REFUSED:
        placement = row["placement"]
        spans = zero_run_spans(pcm[placement["leading_frames"]:len(pcm) - placement["trailing_frames"]])
        longest = int((spans[:, 1] - spans[:, 0]).max()) if len(spans) else 0
    else:
        longest = facts["longest_zero_run"]
    if longest > limit:
        return "zero_run_envelope_longest: %s: a zero run of %d samples, limit %d" % (row["id"], longest, limit)
    if envelope is not None and facts["most_runs_in_second"] > envelope["runs_per_second"]:
        return "zero_run_envelope_density: %s: %d zero runs in one second, limit %d" % (
            row["id"], facts["most_runs_in_second"], envelope["runs_per_second"])
    return None


def digital_silence_envelope_refusal(row_id, pcm, config):
    """`digital_silence_inside_envelope: ...` for a clip with a zero run the headset floor could also hold, else None.

    A run longer than the standing limit and no longer than the widest configured envelope looks like the gated floor's
    runs, yet is a negative-only cue; the generator's run lengths must lie beyond it (configuration `zero_run_milliseconds`).
    Only a run's length is judged, and runs beyond the envelope pass. A clip of pure zeros is one run as long as the clip,
    so it passes only while the widest envelope is shorter than the clip, and is refused like any other run otherwise.
    """
    widest = max((channel["zero_run_envelope"]["longest_run_samples"]
                  for channel in config.get("channels", {}).get("definitions", ()) if "zero_run_envelope" in channel),
                 default=MAXIMUM_CONTEXT_ZERO_RUN)
    spans = zero_run_spans(pcm)
    lengths = spans[:, 1] - spans[:, 0]
    inside = lengths[(lengths > MAXIMUM_CONTEXT_ZERO_RUN) & (lengths <= widest)]
    if len(inside):
        return "digital_silence_inside_envelope: %s: a zero run of %d samples, envelope %d" % (
            row_id, int(inside.max()), widest)
    return None


def check_digital_silence(negatives, prepare, config):
    """Refuse the first `digital_silence` clip among `negatives` with a run inside the envelope (`digital_silence_envelope_refusal`)."""
    for row in negatives:
        if is_exempt(row):
            refusal = digital_silence_envelope_refusal(row["id"], prepare(row).pcm16, config)
            require(refusal is None, refusal)
