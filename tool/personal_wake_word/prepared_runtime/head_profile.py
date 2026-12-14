"""Classifier identities and TRAIN tensor admission, independent of the frontend.

The caller owns qualified feature provenance. This boundary binds its opaque
cache key to the head profile, without changing reusable frozen feature caches.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from . import head_architecture
from .contract import ContractError
from .export_contract import FORBIDDEN_OPERATOR_PREFIX, FORBIDDEN_OPERATORS, INTERPRETER_THREADS


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _require_digest(value):
    if (not isinstance(value, str) or len(value) != hashlib.sha256().digest_size * 2
            or any(character not in "0123456789abcdef" for character in value)):
        raise ContractError("classifier_profile_digest")


# What a classifier variant sets, and the only members a profile file holds, are the common members plus
# those of its architecture (`head_architecture`): a different variant is a different profile file.

# The members every variant shares. Nobody sets them differently, so they are code, not file
# members. They join the variant members in the profile document, so the fingerprint covers
# them: the serialized bytes equal those of the file that used to hold them.
SHARED_PROFILE_MEMBERS = {
    "schema": "classifier-profile",
    "dtype": "float32",
    "training_split": "train",
    "label_dtype": "int64",
    "labels": (0, 1),
    "cache_schema": "spc-classifier-cache",
    "checkpoint_schema": "spc-classifier-checkpoint",
    "artifact_purpose": "technical_fixture_only",
    "interpreter_threads": INTERPRETER_THREADS,
    "forbidden_operators": FORBIDDEN_OPERATORS,
    "forbidden_operator_prefix": FORBIDDEN_OPERATOR_PREFIX,
    "checkpoint_maximum_bytes": 16 * 1024 * 1024,
}


def _is_variant_document(document):
    """Validate the variant's closed typed shape; variant values remain data."""
    if not isinstance(document, dict) or not isinstance(document.get("architecture"), str):
        return False
    if set(document) != head_architecture.profile_members(document["architecture"]):
        return False
    if not isinstance(document["profile_id"], str) or not document["profile_id"].strip():
        return False
    for key in ("input_shape", "output_shape"):
        shape = document[key]
        if not isinstance(shape, list) or not shape or any(type(value) is not int or value < 1 for value in shape):
            return False
    for key in ("layer_norm_epsilon", "maximum_absolute_score_error"):
        value = document[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            return False
    if not head_architecture.architecture_members_valid(document):
        return False
    initializers = document["kernel_initializers"]
    if (not isinstance(initializers, list)
            or len(initializers) != head_architecture.kernel_initializer_count(document)):
        return False
    for initializer in initializers:
        if (not isinstance(initializer, dict) or set(initializer) != {"class_name", "config"}
                or not isinstance(initializer["class_name"], str)
                or not isinstance(initializer["config"], dict)
                or set(initializer["config"]) != {"seed"}
                or type(initializer["config"]["seed"]) is not int):
            return False
    return True


@dataclass(frozen=True)
class HeadProfile:
    """Immutable serialized configuration; callers receive defensive copies."""

    serialized: str

    @classmethod
    def from_document(cls, document):
        """Build the profile from a variant document (the members of the profile file)."""
        if not _is_variant_document(document):
            raise ContractError("classifier_profile")
        return cls(json.dumps({**document, **SHARED_PROFILE_MEMBERS}, sort_keys=True,
                              separators=(",", ":"), allow_nan=False))

    @classmethod
    def load(cls, path):
        return cls.from_document(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    @property
    def document(self):
        return json.loads(self.serialized)

    @property
    def classifier_profile_sha256(self):
        return hashlib.sha256(self.serialized.encode()).hexdigest()

    @property
    def input_shape(self):
        return tuple(self.document["input_shape"])

    @property
    def output_shape(self):
        return tuple(self.document["output_shape"])

    @property
    def architecture(self):
        return self.document["architecture"]

    @property
    def weight_shapes(self):
        return head_architecture.weight_shapes(self.document)

    def identity(self, feature_cache_key):
        _require_digest(feature_cache_key)
        return {"schema": self.document["cache_schema"],
                "classifier_profile_sha256": self.classifier_profile_sha256,
                "feature_cache_key": feature_cache_key,
                "input_shape": list(self.input_shape), "output_shape": list(self.output_shape),
                "dtype": self.document["dtype"]}


def validate_consumer(profile, *, input_shape, input_signature, output_shape, output_signature, dtype):
    """Reject a consumer whose shapes or dtype differ from the profile, or are dynamic, before opening a model."""
    if (tuple(input_shape) != profile.input_shape or tuple(input_signature) != profile.input_shape
            or tuple(output_shape) != profile.output_shape or tuple(output_signature) != profile.output_shape
            or dtype != profile.document["dtype"]):
        raise ContractError("classifier_consumer_signature")


@dataclass(frozen=True)
class TrainBatch:
    features: np.ndarray
    labels: np.ndarray
    weights: np.ndarray | None
    groups: tuple | None
    identity: dict


def admit_train_batch(profile, features, labels, *, split, feature_cache_key, weights=None, groups=None):
    """Bind already-qualified TRAIN features; never choose sampling weights."""
    config = profile.document
    if (not isinstance(features, np.ndarray) or not isinstance(labels, np.ndarray)
            or features.ndim != len(profile.input_shape) or features.ndim == 0
            or (weights is not None and not isinstance(weights, np.ndarray))):
        raise ContractError("classifier_train_batch")
    count = len(features)
    if (split != config["training_split"] or not count
            or features.shape != (count, *profile.input_shape[1:])
            or features.dtype != np.dtype(config["dtype"]) or not np.isfinite(features).all()
            or labels.shape != (count,) or labels.dtype != np.dtype(config["label_dtype"])
            or not np.isin(labels, config["labels"]).all()):
        raise ContractError("classifier_train_batch")
    if weights is not None and (weights.shape != (count,) or weights.dtype != np.dtype(config["dtype"])
                                or not np.isfinite(weights).all()
                                or np.any(weights < 0) or not np.any(weights > 0)):
        raise ContractError("classifier_train_batch_weights")
    if groups is not None and (len(groups) != count or any(not isinstance(g, str) or not g for g in groups)):
        raise ContractError("classifier_train_batch_groups")
    return TrainBatch(features, labels, weights, tuple(groups) if groups is not None else None,
                      profile.identity(feature_cache_key))


def validate_checkpoint(profile, metadata, arrays, feature_cache_key):
    """Validate identity and complete arrays before any model mutation."""
    expected = profile.identity(feature_cache_key)
    if (metadata.get("schema") != profile.document["checkpoint_schema"]
            or metadata.get("identity") != expected
            or metadata.get("purpose") != profile.document["artifact_purpose"]
            or tuple(a.shape for a in arrays) != profile.weight_shapes
            or any(a.dtype != np.dtype(profile.document["dtype"]) or not np.isfinite(a).all() for a in arrays)):
        raise ContractError("classifier_checkpoint")


def save_checkpoint(profile, path, arrays, feature_cache_key):
    """Exclusively write fixture weights; no optimizer state or pickle payload."""
    metadata = {"schema": profile.document["checkpoint_schema"],
                "identity": profile.identity(feature_cache_key),
                "purpose": profile.document["artifact_purpose"]}
    validate_checkpoint(profile, metadata, arrays, feature_cache_key)
    with Path(path).open("xb") as stream:
        np.savez(stream, metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                 **{f"weight_{index}": value for index, value in enumerate(arrays)})
    return metadata


def read_checkpoint(profile, path):
    """Read the checkpoint members into (metadata, arrays) without judging identity or shapes."""
    try:
        # Keep one owned input handle across metadata preflight and lazy reads.
        # Declared ZIP sizes do not bound NPY allocation or authenticate content.
        with Path(path).open("rb") as stream:
            with zipfile.ZipFile(stream) as archive:
                if sum(member.file_size for member in archive.infolist()) > profile.document["checkpoint_maximum_bytes"]:
                    raise ContractError("classifier_checkpoint_size")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                expected = {"metadata", *(f"weight_{index}" for index in range(len(profile.weight_shapes)))}
                if set(archive.files) != expected:
                    raise ContractError("classifier_checkpoint_members")
                metadata = json.loads(str(archive["metadata"]))
                arrays = [np.array(archive[f"weight_{index}"], copy=True) for index in range(len(profile.weight_shapes))]
    except ContractError:
        raise
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, EOFError) as error:
        raise ContractError("classifier_checkpoint_invalid") from error
    return metadata, arrays


def load_checkpoint(profile, path, feature_cache_key):
    """Admit the entire checkpoint before callers may call model.set_weights."""
    metadata, arrays = read_checkpoint(profile, path)
    validate_checkpoint(profile, metadata, arrays, feature_cache_key)
    return arrays
