"""Configured frontend and window geometry and frozen backbone pins, validated once at this boundary.

The intake profiles document is the only owner of the backbone model pins
(``models.<role>.sha256``); the trainers take them from ``backbone_pins``.

Every consumer (preparation, labeling, evaluation, training caches, the
streaming extractor and the tensor contract) takes its mel, embedding and window
sizes from a ``FrontendGeometry``. The values come from the intake profiles
document; nothing here names a particular vector shape.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import re
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
PROFILES_PATH = PACKAGE / "intake" / "profiles.json"
SOURCE_WINDOW_PROFILE = "source_window"
PROFILES_SCHEMA = "intake-profiles"
FLOAT32 = "float32"
FLOAT32_BYTES = 4
# Every audio reader of the package decodes 16-bit little-endian mono PCM (`<i2`), so the
# configured `frontend` may not name another channel count or sample width; only the
# sample rate is configuration. See `require_supported_audio_format`.
PCM_ENCODING = "pcm_s16le"
PCM_CHANNELS = 1
PCM_SAMPLE_WIDTH_BYTES = 2
_SUPPORTED_AUDIO_MEMBERS = {"channels": PCM_CHANNELS, "sample_width_bytes": PCM_SAMPLE_WIDTH_BYTES}
_FRONTEND_INTEGERS = (
    "sample_rate_hz", "hop_samples", "initial_input_samples", "steady_input_samples", "mel_rows",
    "mel_columns", "initial_rows", "steady_rows", "embedding_dimensions", "source_frames",
    "conservative_extra_hops",
)
_FRONTEND_NUMBERS = ("mel_divisor", "mel_offset", "initial_mel_value")
_WINDOW_INTEGERS = ("positive_history_samples", "uncertain_history_samples", "window_bytes")
BACKBONE_ROLES = ("mel", "embedding")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class GeometryError(ValueError):
    """The configured frontend or window geometry is missing, mistyped or inconsistent."""


class BackbonePinError(ValueError):
    """The configured backbone model pins are missing or malformed."""


def _require(condition, reason):
    if not condition:
        raise GeometryError(reason)


def _integer(document, key):
    value = document.get(key) if isinstance(document, dict) else None
    _require(type(value) is int and value > 0, f"configured geometry field {key} must be a positive integer")
    return value


def require_supported_audio_format(frontend):
    """Refuse a configured channel count or sample width the PCM readers cannot decode.

    Without this a configured width of 4 or 2 channels would pass every metadata check and fail
    much later, at the first PCM digest, with a misleading drift reason."""
    for member, supported in _SUPPORTED_AUDIO_MEMBERS.items():
        value = frontend.get(member) if isinstance(frontend, dict) else None
        _require(type(value) is int and value == supported,
                 f"configured audio format member {member} must be {supported}: the PCM readers decode 16-bit mono only")


def _number(document, key):
    value = document.get(key) if isinstance(document, dict) else None
    _require(type(value) in (int, float) and math.isfinite(value),
             f"configured geometry field {key} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class FrontendGeometry:
    sample_rate_hz: int
    hop_samples: int
    initial_input_samples: int
    steady_input_samples: int
    mel_rows: int
    mel_columns: int
    initial_rows: int
    steady_rows: int
    embedding_dimensions: int
    source_frames: int
    conservative_extra_hops: int
    mel_divisor: float
    mel_offset: float
    initial_mel_value: float
    input_shape: tuple
    positive_history_samples: int
    uncertain_history_samples: int
    window_bytes: int

    @classmethod
    def from_documents(cls, frontend, window, *, source_window=False):
        """Validate a frontend block and the window profile selected with it."""
        _require(isinstance(frontend, dict) and isinstance(window, dict), "configured geometry is not an object")
        require_supported_audio_format(frontend)
        values = {key: _integer(frontend, key) for key in _FRONTEND_INTEGERS}
        values.update({key: _number(frontend, key) for key in _FRONTEND_NUMBERS})
        _require(values["mel_divisor"] > 0, "configured mel divisor must be positive")
        _require(values["initial_input_samples"] <= values["hop_samples"] <= values["steady_input_samples"],
                 "configured input sample counts are inconsistent")
        _require(values["hop_samples"] % values["steady_rows"] == 0
                 and (values["steady_input_samples"] - values["hop_samples"]) % 2 == 0,
                 "configured mel row spacing does not divide the hop")
        shape = window.get("input_shape")
        _require(type(shape) is list and len(shape) == 3
                 and all(type(value) is int and value > 0 for value in shape),
                 "configured window input shape must be three positive integers")
        _require(shape[0] == 1 and shape[2] == values["embedding_dimensions"],
                 "configured window shape disagrees with the embedding dimensions")
        _require(not source_window or shape[1] == values["source_frames"],
                 "configured source window disagrees with the source frame count")
        _require(window.get("dtype") == FLOAT32, "configured window dtype is not float32")
        history = {key: _integer(window, key) for key in _WINDOW_INTEGERS}
        hop = values["hop_samples"]
        positive = (shape[1] + values["conservative_extra_hops"]) * hop
        _require(history["positive_history_samples"] == positive
                 and history["uncertain_history_samples"] == positive + values["steady_input_samples"]
                 and history["window_bytes"] == shape[1] * shape[2] * FLOAT32_BYTES,
                 "configured window history or byte size disagrees with the frontend")
        return cls(input_shape=tuple(shape), **values, **history)

    @property
    def audio_format(self):
        """The PCM format declared by manifests and corpus policies: the configured rate, the decodable rest."""
        return {"encoding": PCM_ENCODING, "sample_rate": self.sample_rate_hz,
                "channels": PCM_CHANNELS, "sample_width_bytes": PCM_SAMPLE_WIDTH_BYTES}

    @property
    def window_frames(self):
        return self.input_shape[1]

    @property
    def zero_padding_samples(self):
        """Zeros on each side of an isolated unit: the uncertain history rounded up to whole hops."""
        return -(-self.uncertain_history_samples // self.hop_samples) * self.hop_samples

    @property
    def mel_hop_samples(self):
        """Samples between consecutive mel rows."""
        return self.hop_samples // self.steady_rows

    @property
    def mel_edge_samples(self):
        """Samples by which a steady mel input extends past the newest hop on each side."""
        return (self.steady_input_samples - self.hop_samples) // 2

    @property
    def mel_input_shape(self):
        return (1, self.mel_rows, self.mel_columns, 1)

    @property
    def mel_output_signature(self):
        return (-1, 1, -1, self.mel_columns)

    @property
    def embedding_output_shape(self):
        return (1, 1, 1, self.embedding_dimensions)

    @property
    def source_window_shape(self):
        return (self.source_frames, self.embedding_dimensions)

    @property
    def source_window_bytes(self):
        return self.source_frames * self.embedding_dimensions * FLOAT32_BYTES

    def whole_clip_window_end_samples(self, index):
        """Nominal end time of whole-clip window ``index`` on the mel row time grid."""
        rows = self.mel_rows + (self.source_frames - 1) * self.steady_rows + index * self.steady_rows
        return rows * self.mel_hop_samples + self.mel_edge_samples


def geometry_from_profiles(document, profile=SOURCE_WINDOW_PROFILE):
    """Geometry for one named profile of an intake profiles document."""
    _require(isinstance(document, dict) and document.get("schema") == PROFILES_SCHEMA,
             "configured profiles document has the wrong schema")
    profiles = document.get("profiles")
    _require(isinstance(profiles, dict) and profile in profiles, "configured window profile is unknown")
    return FrontendGeometry.from_documents(document.get("frontend"), profiles[profile],
                                           source_window=profile == SOURCE_WINDOW_PROFILE)


def _packaged_profiles_document(error):
    """The packaged profiles document with strict JSON semantics; every defect is an ``error``.

    A repeated member (last-wins in plain ``json.loads``), a non-finite constant, nesting beyond the
    parser, an integer beyond its digit limit or unreadable text each become one named refusal."""
    def members(pairs):
        document = {}
        for key, value in pairs:
            if key in document:
                raise error(f"configured profiles document repeats the member {key}")
            document[key] = value
        return document

    def constant(name):
        raise error(f"configured profiles document holds the non-finite constant {name}")

    try:
        return json.loads(PROFILES_PATH.read_text(encoding="utf-8"), object_pairs_hook=members,
                          parse_constant=constant)
    except error:
        raise
    except (OSError, ValueError, RecursionError) as cause:
        raise error("configured profiles document is not readable JSON") from cause


@lru_cache(maxsize=None)
def _repository_geometry():
    return geometry_from_profiles(_packaged_profiles_document(GeometryError))


def frontend_geometry(profile=None):
    """Geometry of an intake ``Profile``, or of the packaged source window when none is given."""
    if profile is None:
        return _repository_geometry()
    document = profile.document
    return FrontendGeometry.from_documents(document.get("frontend"), document.get("selected"))


def source_geometry(profile=None):
    """Return configured source-frame count and embedding dimensions."""
    geometry = frontend_geometry(profile)
    return geometry.source_frames, geometry.embedding_dimensions


def backbone_pins_from_models(models):
    """The pinned SHA-256 of each backbone role in a profile ``models`` member."""
    if not (isinstance(models, dict) and set(models) == set(BACKBONE_ROLES)):
        raise BackbonePinError("configured backbone models must name exactly the mel and embedding roles")
    pins = {}
    for role in BACKBONE_ROLES:
        identity = models[role]
        digest = identity.get("sha256") if isinstance(identity, dict) else None
        if not (isinstance(digest, str) and _SHA256_HEX.fullmatch(digest)):
            raise BackbonePinError(f"configured {role} backbone pin must be a lowercase SHA-256 hex digest")
        pins[role] = digest
    return pins


@lru_cache(maxsize=None)
def _repository_backbone_pins():
    document = _packaged_profiles_document(BackbonePinError)
    return tuple(backbone_pins_from_models(document.get("models") if isinstance(document, dict) else None).items())


def backbone_pins(profile=None):
    """Backbone pins of an intake ``Profile``, or of the packaged profiles document when none is given."""
    if profile is None:
        return dict(_repository_backbone_pins())
    return backbone_pins_from_models(profile.document.get("models"))
