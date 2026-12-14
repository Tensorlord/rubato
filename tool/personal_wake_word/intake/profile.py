"""Validated geometry and immutable model identities."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from ..prepared_runtime.contract import ContractError
from ..prepared_runtime.geometry import GeometryError, require_supported_audio_format
from ..prepared_runtime.prepared_contract import parse_document_bytes
from .boundary import validate_document
from .typed_metadata import ISOLATED


class IntakeError(ValueError):
    """A preparation or qualification contract is invalid."""


def require(condition, reason):
    if not condition:
        raise IntakeError(reason)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def parse_metadata(content, maximum_bytes):
    """Reuse the historical bounded duplicate/nonfinite-rejecting JSON boundary."""
    try:
        return parse_document_bytes(content, maximum_bytes)
    except ContractError as error:
        raise IntakeError("metadata_json") from error


def parse_authority_metadata(content, maximum_bytes):
    """Read a typed authority map or binding array with the unchanged strict parser.

    A fixed JSON envelope lets the historical object-only parser enforce all
    duplicate/nonfinite/overflow checks on arrays too. Its own byte allowance
    accounts only for that protocol envelope; the external bound is unchanged.
    Reject extra envelope members so input cannot escape through interpolation.
    """
    require(type(maximum_bytes) is int and maximum_bytes > 0
            and len(content) <= maximum_bytes, "metadata_json")
    prefix, suffix = b'{"authority":', b'}'
    wrapper = parse_metadata(prefix + content + suffix, maximum_bytes + len(prefix) + len(suffix))
    require(set(wrapper) == {"authority"}, "metadata_json")
    authority = wrapper["authority"]
    validate_document(authority, "authority")
    return authority


@dataclass(frozen=True)
class Profile:
    """JSON-bound profile. Legacy and longer heads are always explicit."""

    identity: str
    frames: int
    dimensions: int
    hop: int
    positive_history: int
    uncertain_history: int
    padding: int
    document_json: str
    # `isolated` or `continuous` (typed_metadata.REPRESENTATIONS); a profile written before
    # the member existed is isolated. `padding` is the zero pad each side of an isolated
    # target and the least real context each side of a continuous one.
    representation: str

    @property
    def document(self):
        return json.loads(self.document_json)

    @property
    def warmup_hops(self):
        """Steps the phone skips: its classifier input holds only real features from step `frames + 8`.

        This is `positive_history // hop` (the profile's `conservative_extra_hops` after the input windows);
        the native loop scores no step before it.
        """
        return self.positive_history // self.hop

    @property
    def positive_window_cap(self):
        """The most samples after the phrase end at which a positive window ends; None for a profile without a cap.

        The rule is applied by `frontend.positive_eligible_ends`.
        """
        return self.document["selected"].get("positive_window_cap_samples")

    @property
    def fingerprint(self):
        return digest(self.document)


def load_profile(path, identity):
    content = Path(path).read_bytes()
    # This packaged configuration bootstraps its own configured metadata bound.
    # Strict parsing precedes all field mapping, even at that trusted boundary.
    document = parse_metadata(content, len(content))
    validate_document(document, "profiles")
    require(document["schema"] == "intake-profiles", "profile_schema")
    require(type(document["policy"]["extraction_version"]) is int
            and document["policy"]["extraction_version"] > 0, "profile_extraction_version")
    policy = document["policy"]
    # A budget belongs to a registered kind that is neither the frozen CPU kind nor the synthetic
    # one: a CPU kind never gains a declared origin through the budget table.
    require(all(kind in policy["backend_kinds"]
                and kind not in (policy["frozen_backend_kind"], policy["synthetic_backend_kind"])
                for kind in policy["numerical_budgets"]), "profile_numerical_budget")
    require(identity in document["profiles"], "profile_unknown")
    require(len(content) <= document["policy"]["max_metadata_bytes"], "profile_byte_limit")
    selected = document["profiles"][identity]
    phase = document["frontend"]
    try:
        require_supported_audio_format(phase)
    except GeometryError as error:
        # The configured format is read here first; a width or channel count the PCM readers
        # cannot decode must not reach admission, where it would surface as `source_pcm_drift`.
        raise IntakeError("profile_audio_format") from error
    require(type(selected["feature_type"]) is str and bool(selected["feature_type"].strip()),
            "profile_feature_type")
    for value in (*selected["input_shape"], *selected["output_shape"],
                  selected["positive_history_samples"], selected["uncertain_history_samples"],
                  selected["zero_samples_each_side"], phase["hop_samples"], phase["source_frames"]):
        require(type(value) is int and value > 0, "profile_integer")
    batch, frames, dimensions = selected["input_shape"]
    require(batch == 1 and selected["output_shape"] == [1, 1], "profile_tensor")
    require(selected["dtype"] == "float32", "profile_dtype")
    require(dimensions == phase["embedding_dimensions"], "profile_dimensions")
    hop = phase["hop_samples"]
    # The positive history preserves the selected conservative label policy; it is not a
    # claim about the exact STFT or neural receptive field.
    history = (frames + phase["conservative_extra_hops"]) * hop
    uncertainty = history + phase["steady_input_samples"]
    padding = ((uncertainty + hop - 1) // hop) * hop
    require(selected["positive_history_samples"] == history, "profile_history")
    require(selected["uncertain_history_samples"] == uncertainty, "profile_uncertainty")
    require(selected["zero_samples_each_side"] == padding, "profile_padding")
    require(selected["window_bytes"] == frames * dimensions * 4, "profile_bytes")
    require(phase["initial_input_samples"] == hop and phase["sample_rate_hz"] > 0,
            "profile_phase")
    # A cap of at least one hop keeps the first hop end after the phrase: it never takes a positive's last window.
    cap = selected.get("positive_window_cap_samples")
    require(cap is None or cap >= hop, "profile_positive_window_cap")
    bound = {"schema": document["schema"], "identity": identity,
             "selected": selected, "frontend": phase, "models": document["models"],
             "policy": document["policy"]}
    # Profiles issued while source pins existed still list them. Nothing checks
    # those lists; they stay in the fingerprint so issued indexes keep binding.
    for recorded in ("sources", "intake_sources"):
        if recorded in document:
            bound[recorded] = document[recorded]
    return Profile(identity, frames, dimensions, hop, history, uncertainty, padding,
                   json.dumps(bound, sort_keys=True, allow_nan=False),
                   selected.get("representation", ISOLATED))


def frozen_backend_identity(profile):
    """Identity under which a profile's frozen CPU frontend qualifies records."""
    document = profile.document
    return {"kind": document["policy"]["frozen_backend_kind"], "models": document["models"]}


def validate_models(profile, models):
    require(set(models) == set(profile.document["models"]), "model_set")
    for role, expected in profile.document["models"].items():
        require(file_digest(models[role]) == expected["sha256"], "model_drift")
