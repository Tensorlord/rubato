"""Independent frontend and window values for the geometry tests.

The second frontend differs from the packaged one in every dimension; its window
fields follow the documented relations (history is source frames plus extra hops
times the hop; uncertain history adds one steady input; bytes are float32).
"""

from copy import deepcopy

FLOAT32_BYTES = 4
CACHE_HOPS = 5
SOURCE_WINDOW = "source_window"
PROFILES_SCHEMA = "intake-profiles"

OTHER_FRONTEND = {
    "channels": 1,
    "sample_width_bytes": 2,
    "sample_rate_hz": 16000,
    "hop_samples": 640,
    "initial_input_samples": 640,
    "steady_input_samples": 800,
    "mel_rows": 12,
    "mel_columns": 40,
    "initial_rows": 3,
    "steady_rows": 4,
    "embedding_dimensions": 64,
    "source_frames": 10,
    "conservative_extra_hops": 3,
    "mel_divisor": 8.0,
    "mel_offset": 1.5,
    "initial_mel_value": 0.5,
}


def window_for(frontend):
    frames, dimensions = frontend["source_frames"], frontend["embedding_dimensions"]
    positive = (frames + frontend["conservative_extra_hops"]) * frontend["hop_samples"]
    return {
        "dtype": "float32",
        "feature_type": "embedding_history",
        "input_shape": [1, frames, dimensions],
        "output_shape": [1, 1],
        "positive_history_samples": positive,
        "uncertain_history_samples": positive + frontend["steady_input_samples"],
        "window_bytes": frames * dimensions * FLOAT32_BYTES,
    }


def profiles_document(frontend=None, window=None):
    frontend = deepcopy(OTHER_FRONTEND if frontend is None else frontend)
    return {"schema": PROFILES_SCHEMA, "frontend": frontend,
            "profiles": {SOURCE_WINDOW: window_for(frontend) if window is None else window}}


def changed(change):
    """The valid other-frontend document with exactly one edit applied by ``change``."""
    document = profiles_document()
    change(document)
    return document


def _frontend(key, value):
    def change(document):
        document["frontend"][key] = value
    return change


def _window(key, value):
    def change(document):
        document["profiles"][SOURCE_WINDOW][key] = value
    return change


def _drop_frontend(key):
    def change(document):
        del document["frontend"][key]
    return change


def _drop_window(key):
    def change(document):
        del document["profiles"][SOURCE_WINDOW][key]
    return change


def _hop_not_divisible(document):
    frontend = document["frontend"]
    frontend["hop_samples"] += 1
    frontend["initial_input_samples"] = frontend["hop_samples"]
    frontend["steady_input_samples"] += 1
    document["profiles"][SOURCE_WINDOW] = window_for(frontend)


def _steady_input(value):
    def change(document):
        frontend = document["frontend"]
        frontend["steady_input_samples"] = value
        document["profiles"][SOURCE_WINDOW] = window_for(frontend)
    return change


def _unknown_window(document):
    document["profiles"]["other"] = document["profiles"].pop(SOURCE_WINDOW)


VALID_WINDOW = window_for(OTHER_FRONTEND)

# The PCM readers decode 16-bit mono only: these two members are not configurable.
CHANNELS_REFUSAL = "configured audio format member channels must be 1: the PCM readers decode 16-bit mono only"
WIDTH_REFUSAL = "configured audio format member sample_width_bytes must be 2: the PCM readers decode 16-bit mono only"
# A sample rate neither the packaged profile nor the other frontend uses, and what a manifest declares
# for it (the rest of the format is fixed by the readers).
NON_DEFAULT_SAMPLE_RATE_HZ = 12000
NON_DEFAULT_AUDIO_FORMAT = {"encoding": "pcm_s16le", "sample_rate": NON_DEFAULT_SAMPLE_RATE_HZ, "channels": 1,
                            "sample_width_bytes": 2}

# One change each from the valid document; every one must be refused at the boundary.
REFUSED_CHANGES = {
    "missing frontend field": _drop_frontend("mel_rows"),
    "missing window field": _drop_window("window_bytes"),
    "text where an integer belongs": _frontend("embedding_dimensions", "64"),
    "boolean where an integer belongs": _frontend("source_frames", True),
    "zero count": _frontend("mel_columns", 0),
    "negative count": _frontend("hop_samples", -640),
    "fractional count": _frontend("mel_rows", 12.5),
    "non-finite divisor": _frontend("mel_divisor", float("inf")),
    "zero divisor": _frontend("mel_divisor", 0.0),
    "initial input longer than the hop": _frontend("initial_input_samples", 641),
    "steady input shorter than the hop": _steady_input(OTHER_FRONTEND["hop_samples"] - 2),
    "odd input tail": _steady_input(OTHER_FRONTEND["steady_input_samples"] + 1),
    "hop not divisible by steady rows": _hop_not_divisible,
    "embedding dimensions differ from the window": _frontend("embedding_dimensions", 65),
    "source frames differ from the window": _frontend("source_frames", 11),
    "window shape with two entries": _window("input_shape", [10, 64]),
    "window batch other than one": _window("input_shape", [2, 10, 64]),
    "window dtype other than float32": _window("dtype", "float64"),
    "positive history off by one sample": _window("positive_history_samples", VALID_WINDOW["positive_history_samples"] + 1),
    "uncertain history off by one sample": _window("uncertain_history_samples", VALID_WINDOW["uncertain_history_samples"] + 1),
    "window bytes off by one": _window("window_bytes", VALID_WINDOW["window_bytes"] + 1),
    "unknown window profile": _unknown_window,
    "two channels": _frontend("channels", 2),
    "four-byte samples": _frontend("sample_width_bytes", 4),
    "missing channel count": _drop_frontend("channels"),
    "sample width as text": _frontend("sample_width_bytes", "2"),
    "wrong document schema": lambda document: document.update(schema="intake-profiles-other"),
}

# Each refusal names the boundary it is intended to exercise.
REFUSAL_REASONS = {
    "missing frontend field": "configured geometry field mel_rows must be a positive integer",
    "missing window field": "configured geometry field window_bytes must be a positive integer",
    "text where an integer belongs": "configured geometry field embedding_dimensions must be a positive integer",
    "boolean where an integer belongs": "configured geometry field source_frames must be a positive integer",
    "zero count": "configured geometry field mel_columns must be a positive integer",
    "negative count": "configured geometry field hop_samples must be a positive integer",
    "fractional count": "configured geometry field mel_rows must be a positive integer",
    "non-finite divisor": "configured geometry field mel_divisor must be a finite number",
    "zero divisor": "configured mel divisor must be positive",
    "initial input longer than the hop": "configured input sample counts are inconsistent",
    "steady input shorter than the hop": "configured input sample counts are inconsistent",
    "odd input tail": "configured mel row spacing does not divide the hop",
    "hop not divisible by steady rows": "configured mel row spacing does not divide the hop",
    "embedding dimensions differ from the window": "configured window shape disagrees with the embedding dimensions",
    "source frames differ from the window": "configured source window disagrees with the source frame count",
    "window shape with two entries": "configured window input shape must be three positive integers",
    "window batch other than one": "configured window shape disagrees with the embedding dimensions",
    "window dtype other than float32": "configured window dtype is not float32",
    "positive history off by one sample": "configured window history or byte size disagrees with the frontend",
    "uncertain history off by one sample": "configured window history or byte size disagrees with the frontend",
    "window bytes off by one": "configured window history or byte size disagrees with the frontend",
    "unknown window profile": "configured window profile is unknown",
    "two channels": CHANNELS_REFUSAL,
    "four-byte samples": WIDTH_REFUSAL,
    "missing channel count": CHANNELS_REFUSAL,
    "sample width as text": WIDTH_REFUSAL,
    "wrong document schema": "configured profiles document has the wrong schema",
}
