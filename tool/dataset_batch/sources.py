"""Read immutable source cohorts without publishing dataset outputs."""
from dataclasses import dataclass
import hashlib
import io
import math
from pathlib import Path
import wave

import numpy as np
from scipy.signal import resample_poly

from tool.dataset_batch.cohorts import impulse_responses
from tool.dataset_batch.custody import holds_bound, open_bound, parse_json, require, safe_path
from tool.dataset_batch.mixing import quantize_pcm16
from tool.dataset_batch.source_route import require_source_routes


def mono_resampled(samples, source_rate, conversion):
    """Average channels in float64, then resample to the canonical rate."""
    mono = np.mean(samples, axis=1, dtype=np.float64)
    target_rate = conversion["sample_rate"]
    if source_rate != target_rate:
        divisor = math.gcd(source_rate, target_rate)
        settings = conversion["resampling"]
        mono = resample_poly(mono, target_rate // divisor, source_rate // divisor,
                             window=(settings["window"], settings["beta"]),
                             padtype=settings["padtype"], cval=settings["cval"])
    if not np.isfinite(mono).all():
        raise ValueError("nonfinite_resampling")
    return mono


@dataclass(frozen=True)
class PreparedAudio:
    samples: np.ndarray
    pcm16: np.ndarray | None
    metadata: dict


def discover_sources(config):
    """Return complete cohorts with PCM or explicit internal-float identities.

    Only one audio item is prepared at a time. The catalog contains descriptors,
    never retained audio arrays. Inputs are reauthenticated before returning.
    """
    from .cohorts.catalog import load_catalog

    policy = parse_json((Path(__file__).parent / "cohorts" / "policy.json").read_bytes())
    if isinstance(config, (str, Path)):
        path = safe_path(str(config))
        require(path.stat().st_size <= policy["limits"]["max_json_bytes"], "source_config_bound")
        config = parse_json(path.read_bytes())
    require(config["schema"] == "cohort-source-config-v1", "source_config_schema")
    catalog = load_catalog(config, policy)
    require_source_routes(catalog)
    for group in ("authority_bindings", "source_bindings"):
        unique = {}
        for binding in catalog[group]:
            path = str(safe_path(binding["path"]))
            basic = {"path": path, "bytes": binding["bytes"], "sha256": binding["sha256"]}
            require(path not in unique or unique[path] == basic, "conflicting_source_binding")
            unique[path] = basic
        catalog[group] = sorted(unique.values(), key=lambda item: item["path"])
    verify_catalog_bindings(catalog)
    for group in ("positives", "backgrounds", "negatives", impulse_responses.CATALOG_MEMBER):
        require(len({row["id"] for row in catalog[group]}) == len(catalog[group]), "duplicate_source_id")
        catalog[group] = [prepare_source(row).metadata for row in catalog[group]]
    verify_catalog_bindings(catalog)
    return catalog


def verify_catalog_bindings(catalog):
    """Recheck the exact audio and authority closure, including live owner state.

    A file is hashed on its first check in a process; later checks find it in the state it was hashed in
    (`custody.holds_bound`).
    """
    capacity = catalog["policy"]["limits"]["hash_read_bytes"]
    for binding in [*catalog["authority_bindings"], *catalog["source_bindings"]]:
        exact = binding == {"path": str(safe_path(binding["path"])), "bytes": binding["bytes"], "sha256": binding["sha256"]}
        require(exact and holds_bound(binding, capacity), "catalog_source_or_authority_changed_replan")


def _aligned_response(row, content, policy):
    """The samples of an impulse response at the canonical rate, from its direct path on.

    The samples before the direct path are the delay of the measurement: left in, the convolution would delay the
    signal by it. The level stays as measured; the transform normalizes the response it uses.
    """
    preparation = row["preparation"]
    require(row["role"] == impulse_responses.ROLE and preparation["conversion"] == {
        "sample_rate": policy["canonical"]["sample_rate_hz"], "resampling": policy["resampling"]},
        "impulse_response_conversion_changed")
    native = impulse_responses.decode_response(content, preparation["encoding"], preparation["sample_rate_hz"])
    converted = mono_resampled(native[:, None], preparation["sample_rate_hz"], preparation["conversion"])
    return np.asarray(converted[impulse_responses.direct_path_index(converted):], dtype="<f8").copy()


def _internal_float(samples, policy):
    """The canonical identity of audio kept as internal float."""
    return {**policy["internal_background"], "frames": len(samples),
            "float_sha256": hashlib.sha256(samples.tobytes()).hexdigest()}


def _prepared(row, samples, pcm, actual):
    """The `PreparedAudio` of `row`, whose canonical identity, when it states one, must be the one just derived."""
    if "canonical" in row:
        require(row["canonical"] == actual, "canonical_audio_changed")
    # The attributes of a rendered row describe the row, not the preparation of its source: the same source prepares to
    # the same metadata whether it stands alone or is nested in a mix.
    metadata = {**{key: value for key, value in row.items() if key != "attributes"}, "canonical": actual}
    samples.setflags(write=False)
    if pcm is not None:
        pcm.setflags(write=False)
    return PreparedAudio(samples, pcm, metadata)


def prepare_source(row):
    """Return source audio without writes; backgrounds and impulse responses are internal float stems.

    Resampling can overshoot the signed PCM range. Preserve those native-level
    samples until the renderer applies common attenuation to both components.
    """
    policy = parse_json((Path(__file__).parent / "cohorts" / "policy.json").read_bytes())
    identities = [row["id"], row["base_id"], *row["lineage"], *row["aliases"]]
    require(not {value.casefold() for value in identities}.intersection(
        value.casefold() for value in policy["hard_rejected_bases"]), "revoked_source")
    with open_bound(row["source"], row["preparation"]["max_source_bytes"]) as source:
        if row["preparation"]["operation"] == impulse_responses.OPERATION:
            samples = _aligned_response(row, source.read(), policy)
            return _prepared(row, samples, None, _internal_float(samples, policy))
        # A checked file is read from disk only as far as the row needs: a segment reads its interval of the recording.
        with wave.open(source, "rb") as stream:
            require(stream.getsampwidth() == 2 and stream.getcomptype() == "NONE", "source_pcm16_required")
            start, end = row["preparation"]["native_interval"]
            if not 0 <= start < end <= stream.getnframes():
                raise ValueError("invalid_native_interval")
            # A background segment is an interval of a longer recording; every other operation reads its whole source.
            if row["preparation"]["operation"] not in ("native_interval", "native_level_mono_resample"):
                require(start == 0 and end == stream.getnframes(), "whole_source_required")
            stream.setpos(start)
            payload = stream.readframes(end - start)
            channels, rate = stream.getnchannels(), stream.getframerate()
    require(len(payload) == (end - start) * channels * 2, "truncated_source_interval")
    if "native_pcm_sha256" in row["source"]:
        require(hashlib.sha256(payload).hexdigest() == row["source"]["native_pcm_sha256"], "native_pcm_changed")
    native = np.frombuffer(payload, dtype="<i2").reshape(-1, channels)
    operation = row["preparation"]["operation"]
    if operation == "native_level_mono_resample":
        require(row["role"] == "background"
                and row["preparation"]["channel_policy"] == policy["channel_policy"]
                and row["preparation"]["gain_db"] == 0
                and row["preparation"]["conversion"] == {
                    "sample_rate": policy["canonical"]["sample_rate_hz"],
                    "resampling": policy["resampling"]}, "background_conversion_changed")
        samples = mono_resampled(native.astype(np.float64) / (1 << 15), rate,
                                      row["preparation"]["conversion"])
        samples = np.asarray(samples, dtype="<f8")
        pcm = None
        actual = _internal_float(samples, policy)
    else:
        require(operation in ("native_interval", "canonical_reuse", "corrected_tts_reuse")
                and channels == 1 and rate == policy["canonical"]["sample_rate_hz"], "canonical_source_format")
        pcm = native[:, 0].copy()
        samples = pcm.astype(np.float64) / (1 << 15)
        if operation == "corrected_tts_reuse":
            binding = row["preparation"]["corrected_float"]
            with open_bound(binding, row["preparation"]["max_source_bytes"]) as stored:
                samples = np.load(io.BytesIO(stored.read()), allow_pickle=False)
            require(samples.dtype == np.dtype("<f8") and samples.shape == pcm.shape
                    and np.isfinite(samples).all(), "corrected_float_format")
            require(np.array_equal(quantize_pcm16(samples), pcm), "corrected_float_pcm_disagreement")
        actual = {**policy["canonical"], "frames": len(pcm),
                  "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()}
    return _prepared(row, samples, pcm, actual)
