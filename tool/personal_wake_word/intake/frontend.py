"""Adapt actual emitted legacy windows into a separately bound history."""

from dataclasses import dataclass
import importlib

import numpy as np

from .profile import digest, require, validate_models


@dataclass(frozen=True)
class FeatureReceipt:
    ends: tuple
    windows: np.ndarray
    complete_hops: int
    tail_samples: int
    reset: bool
    backend_kind: str
    profile_sha256: str


class HistoryStream:
    """Each consume starts a new source stream and a fresh ordered history.

    The frontend owns hop emission; no endpoints are manufactured from length.
    An injected backend is qualification-only and cannot imply frozen inference.
    """

    def __init__(self, profile, extractor, backend_kind):
        require(backend_kind in profile.document["policy"]["backend_kinds"], "backend_kind")
        self.profile = profile
        self.extractor = extractor
        self.backend_kind = backend_kind

    def consume(self, chunks):
        profile = self.profile
        source_frames = 0

        def counted():
            nonlocal source_frames
            for chunk in chunks:
                value = np.asarray(chunk)
                require(value.ndim == 1 and np.isfinite(value).all(), "pcm_array")
                source_frames += len(value)
                yield value

        history = np.zeros((profile.frames, profile.dimensions), np.float32)
        windows, ends = [], []
        phase = profile.document["frontend"]
        legacy_shape = (phase["source_frames"], profile.dimensions)
        for end, legacy in self.extractor.stream(counted()):
            require(type(end) is int and end == (len(ends) + 1) * profile.hop,
                    "emitted_phase")
            value = np.asarray(legacy)
            require(value.shape == legacy_shape and value.dtype == np.float32
                    and np.isfinite(value).all(), "emitted_tensor")
            history = np.concatenate((history[1:], value[-1:]))
            ends.append(end)
            windows.append(history.copy())
        require(len(ends) == source_frames // profile.hop, "emitted_count")
        values = (np.stack(windows) if windows else
                  np.empty((0, profile.frames, profile.dimensions), np.float32))
        return FeatureReceipt(tuple(ends), values, len(ends), source_frames % profile.hop,
                              True, self.backend_kind, profile.fingerprint)


# Semantics of the immutable CPU constructor, as observed after construction.
FROZEN_CPU_INTERPRETER = {"interpreter_threads": 1,
                          "op_resolver_type": "BUILTIN_WITHOUT_DEFAULT_DELEGATES"}


def frozen_stream(profile, models):
    """Explicit runtime boundary; absence of TensorFlow/resource is a blocker."""
    require(profile.document["policy"]["frozen_backend_kind"] == "frozen_tflite_cpu",
            "frozen_cpu_profile_required")
    validate_models(profile, models)
    trainer = importlib.import_module("tool.personal_wake_word.prepared_runtime.train")
    extractor = trainer.FrozenFeatureExtractor(models["mel"], models["embedding"], profile=profile)
    stream = HistoryStream(profile, extractor, "frozen_tflite_cpu")
    # Bind the immutable CPU constructor's semantics, never a caller's label.
    stream.runtime_identity = {"tensorflow_version": trainer.tf.__version__, **FROZEN_CPU_INTERPRETER}
    return stream


def positive_eligible_ends(ends, interval, profile):
    """The hop ends at which a window of a positive counts as positive; every consumer of that rule calls this.

    `interval` is the target `(start, end)` in samples of the prepared signal; `end` is the phrase end. For a target
    that is the whole clip, that is the end of the clip, whatever the clip trails after the spoken words. A window
    ending at `t` counts when the phrase has ended (`end <= t`), its history still reaches back to the target start
    and, under a profile with a positive-window cap, `t` lies at most that many samples after the phrase end.
    """
    start, end = interval
    require(type(start) is int and type(end) is int and 0 <= start < end, "target_bounds")
    cap = profile.positive_window_cap
    return tuple(t for t in ends
                 if end <= t and max(0, t - profile.positive_history) <= start
                 and (cap is None or t - end <= cap))


def eligible_ends(receipt, interval, profile):
    """The positive window ends among those a stream of this profile emitted."""
    eligible = positive_eligible_ends(receipt.ends, interval, profile)
    require(receipt.profile_sha256 == profile.fingerprint, "receipt_profile")
    return eligible


def negative_eligible_ends(ends, profile):
    """The hop ends of a negative the runtime can score: step index `end // hop - 1` is at least the warmup.

    The phone never scores a step before `profile.warmup_hops`, so a window whose history still holds
    zero rows or mel-seeded rows cannot occur there. Positives never have such windows either (their
    eligible ends lie after the phrase), so negatives are held to the states the runtime reaches.
    A negative shorter than `warmup_hops + 1` hops has no eligible end.
    """
    return tuple(end for end in ends if end // profile.hop > profile.warmup_hops)


def history_is_clear(end, uncertain_intervals, profile):
    start = max(0, end - profile.uncertain_history)
    return not any(left < end and right > start for left, right in uncertain_intervals)


def validate_head(profile, inputs, outputs):
    """Concrete tensor count, shape, signature and dtype must all agree."""
    require(len(inputs) == len(outputs) == 1, "head_tensor_count")
    for details, shape in ((inputs[0], profile.document["selected"]["input_shape"]),
                           (outputs[0], profile.document["selected"]["output_shape"])):
        require(list(details["shape"]) == shape
                and list(details["shape_signature"]) == shape, "head_tensor_shape")
        require(np.dtype(details["dtype"]) == np.dtype(profile.document["selected"]["dtype"]),
                "head_tensor_dtype")


def cache_key(profile, row, source_pcm_sha256, derived_pcm_sha256, backend_identity):
    """Bind qualification data without repository source or profile-label digests."""
    from ..feature_identity import extraction_profile

    return digest({"extraction_profile": extraction_profile(profile), "row": row,
                   "source_pcm_sha256": source_pcm_sha256,
                   "derived_pcm_sha256": derived_pcm_sha256,
                   "backend_identity": backend_identity})
