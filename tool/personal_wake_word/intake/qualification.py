"""Bounded metadata planning and array-based source/frontend qualification."""

from copy import deepcopy
from dataclasses import dataclass, fields
import json
from pathlib import Path
import sys
import threading

import numpy as np

from .frontend import HistoryStream, cache_key, eligible_ends, history_is_clear, negative_eligible_ends
from .intake import derive_prepared_positive, pcm_digest, positive_geometry, validate_prepared_positive
from .typed_metadata import CONTINUOUS
from .profile import Profile, digest, frozen_backend_identity, require, validate_models


@dataclass(frozen=True)
class _BoundProfile(Profile):
    """Private defensive parsed view, scoped to one immutable admitted context."""

    _document: dict
    _fingerprint: str

    @property
    def document(self):
        return deepcopy(self._document)

    @property
    def fingerprint(self):
        return self._fingerprint


class FrozenQualificationContext:
    """Serial job boundary for an immutable admitted preparation plan."""

    def __init__(self, plan, profile, models):
        from .admission import validate_manifest
        from .frontend import frozen_stream

        require(plan.profile_sha256 == profile.fingerprint, "plan_profile_drift")
        verified = validate_manifest(plan.manifest_view, plan.manifest_sha256,
                                     json.loads(plan.registry_json), json.loads(plan.authority_json), profile)
        require(verified == plan, "plan_binding_drift")
        require(profile.document["selected"]["train_preparation_enabled"] is True,
                "profile_preparation_disabled")
        self._plan = verified
        self._profile = _BoundProfile(**{field.name: getattr(profile, field.name) for field in fields(Profile)},
                                      _document=profile.document, _fingerprint=profile.fingerprint)
        self._rows = {row["id"]: row for row in verified.manifest_view["items"]}
        self._models = {role: Path(path) for role, path in models.items()}
        # This internally verified factory is the only constructor. Callers
        # cannot inject an extractor or runtime identity as a frozen context.
        self._base = frozen_stream(self._profile, self._models)
        require(self._base.backend_kind == self._profile.document["policy"]["frozen_backend_kind"]
                and self._base.profile.fingerprint == self._profile.fingerprint,
                "frozen_context_backend")
        self._backend_identity = frozen_backend_identity(self._profile)
        self._lock = threading.Lock()
        self._closed = False

    def qualify(self, row_id, samples):
        require(not self._closed, "frozen_context_closed")
        require(self._lock.acquire(blocking=False), "frozen_context_busy")
        try:
            require(not self._closed, "frozen_context_closed")
            row = _validate_request_row(self._rows.get(row_id), samples, self._profile)

            def stream_factory():
                stream = HistoryStream(self._profile, self._base.extractor,
                                       self._backend_identity["kind"])
                stream.runtime_identity = deepcopy(self._base.runtime_identity)
                return stream

            result = _qualify(self._plan, row, samples, self._profile,
                              stream_factory, self._backend_identity)
            # Reauthenticate custody before each result can be published, as
            # well as at job close. Serial reuse never memoizes file trust.
            self._validate_custody()
            return result
        finally:
            self._lock.release()

    def _validate_custody(self):
        validate_models(self._profile, self._models)

    def close(self):
        if self._closed:
            return
        require(self._lock.acquire(blocking=False), "frozen_context_busy")
        try:
            self._closed = True
            self._validate_custody()
        finally:
            self._base = None
            self._lock.release()

    def __enter__(self):
        require(not self._closed, "frozen_context_closed")
        return self

    def __exit__(self, exception_type, exception, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if exception is None:
                raise
            exception.add_note("frozen_context_close_failed:" + type(cleanup).__name__)


def qualify_frozen_array(plan, row_id, samples, profile, models):
    """Qualify custody-validated arrays with an internally verified frozen backend.

    The caller owns protection/custody before supplying TRAIN PCM. This operation
    opens only explicitly supplied model files. It cannot load
    corpus paths or accept an injected extractor/identity as frozen inference.
    Runtime import failures propagate as execution blockers, never receipts.
    """
    from .admission import validate_manifest
    from .frontend import frozen_stream

    require(plan.profile_sha256 == profile.fingerprint, "plan_profile_drift")
    verified = validate_manifest(plan.manifest_view, plan.manifest_sha256,
                                 json.loads(plan.registry_json), json.loads(plan.authority_json), profile)
    require(verified == plan, "plan_binding_drift")
    row = _request_row(plan, row_id, samples, profile)
    backend_identity = frozen_backend_identity(profile)
    return _qualify(plan, row, samples, profile,
                    lambda: frozen_stream(profile, models), backend_identity)


def representative_groups(plan):
    """Stable representative IDs, never audio opens or invented sampler weights."""
    groups = {}
    for row in sorted(plan.manifest_view["items"], key=lambda item: item["id"]):
        group = (row["role"], row["provider"], row["voice"], row["variant"], row["background"])
        if group not in groups:
            groups[group] = row["id"]
    return [{"group": list(group), "id": identity} for group, identity in groups.items()]


@dataclass(frozen=True)
class ArrayQualification:
    metadata: dict
    original_features: np.ndarray
    prepared_features: np.ndarray
    isolated: object


def qualify_array(plan, row_id, samples, profile, extractor_factory, backend_identity):
    """Qualify supplied arrays after metadata/protection custody at the caller.

    This API does not open paths, fit, sample or promote models. Injected
    backends remain explicitly synthetic in every receipt and cache key.
    """
    require(plan.profile_sha256 == profile.fingerprint, "plan_profile_drift")
    require(backend_identity["kind"] == profile.document["policy"]["synthetic_backend_kind"],
            "injected_backend_must_be_synthetic")
    row = _request_row(plan, row_id, samples, profile)
    return _qualify(plan, row, samples, profile,
                    lambda: HistoryStream(profile, extractor_factory(), backend_identity["kind"]),
                    backend_identity)


def _request_row(plan, row_id, samples, profile):
    row = next((item for item in plan.manifest_view["items"] if item["id"] == row_id), None)
    return _validate_request_row(row, samples, profile)


def _validate_request_row(row, samples, profile):
    require(row is not None, "plan_row_missing")
    require(pcm_digest(samples) == row["canonical"]["pcm_sha256"]
            and len(samples) == row["canonical"]["frames"], "source_pcm_drift")
    prepared_frames = len(samples)
    if row["role"] == "positive":
        prepared_frames = positive_geometry(row, profile)[0]
    feature_bytes = ((len(samples) // profile.hop + prepared_frames // profile.hop)
                     * profile.document["selected"]["window_bytes"])
    require(feature_bytes <= profile.document["policy"]["max_feature_payload_bytes"],
            "feature_payload_budget")
    return row


def _qualify(plan, row, samples, profile, stream_factory, backend_identity):
    original_stream = stream_factory()
    original = original_stream.consume([samples])
    if row["role"] == "positive":
        isolated = validate_prepared_positive(derive_prepared_positive(row, samples, profile), row, profile)
        if profile.representation == CONTINUOUS:
            # The frontend reads the source signal itself: the features already extracted are the prepared ones.
            prepared = original
        else:
            prepared_stream = stream_factory()
            if backend_identity["kind"] == profile.document["policy"]["frozen_backend_kind"]:
                require(prepared_stream.runtime_identity == original_stream.runtime_identity,
                        "frontend_runtime_drift")
            prepared = prepared_stream.consume([isolated.samples])
        eligible = eligible_ends(prepared, isolated.metadata["target_samples"], profile)
        derived_sha256 = isolated.metadata["derived_pcm_sha256"]
        provenance = isolated.metadata
    else:
        require(row["role"] == "negative" and row["target_interval"] is None, "negative_target")
        isolated = None
        prepared = original
        # Every complete native hop is processed; the hops the runtime never scores (its warmup,
        # whose windows hold zero or mel-seeded rows) are not eligible. No cap, crop or padded
        # final hop is introduced by this route.
        eligible = negative_eligible_ends(
            tuple(end for end in original.ends if history_is_clear(end, [], profile)), profile)
        derived_sha256 = row["canonical"]["pcm_sha256"]
        provenance = {"representation": "complete_continuous_negative", "reset_required": True}
    runtime_identity = {"python_version": sys.version, "numpy_version": np.__version__}
    if backend_identity["kind"] == profile.document["policy"]["frozen_backend_kind"]:
        runtime_identity.update(original_stream.runtime_identity)
    intake_bindings = {"manifest_sha256": plan.manifest_sha256,
                       "registry_sha256": plan.registry_sha256,
                       "authority_sha256": plan.authority_sha256,
                       "runtime_identity": runtime_identity}
    cache_context = {"source_row": row, "intake_bindings": intake_bindings}
    metadata = {"row_id": row["id"], "backend_identity": backend_identity,
                "intake_bindings": intake_bindings,
                "profile_sha256": profile.fingerprint, "provenance": provenance,
                "original_pcm_sha256": row["canonical"]["pcm_sha256"],
                "prepared_pcm_sha256": derived_sha256,
                "original_feature_sha256": digest(original.windows.tolist()),
                "prepared_feature_sha256": digest(prepared.windows.tolist()),
                "original_complete_hops": original.complete_hops,
                "prepared_complete_hops": prepared.complete_hops,
                "original_tail_samples": original.tail_samples,
                "prepared_tail_samples": prepared.tail_samples,
                "eligible_ends": list(eligible), "train_admitted": False,
                "geometry_eligible": bool(eligible),
                "evaluation_eligible": False,
                "cache_key": cache_key(profile, cache_context, row["canonical"]["pcm_sha256"],
                                       derived_sha256, backend_identity)}
    return ArrayQualification(metadata, original.windows, prepared.windows, isolated)


def qualify_declared_backend_array(plan, row_id, samples, profile, stream_factory, backend_identity):
    """Qualify one record through a frontend of a declarable, non-frozen backend kind.

    The caller owns the frontend (for example a GPU embedding) and its custody; this
    operation opens no path. The kind must have a numerical budget in the profile, so the
    frozen CPU kind and the synthetic kind cannot take this door and a feature store of
    another origin is never labelled as the frozen CPU one.
    """
    require(plan.profile_sha256 == profile.fingerprint, "plan_profile_drift")
    require(backend_identity["kind"] in profile.document["policy"]["numerical_budgets"],
            "declared_backend_required")
    return _qualify(plan, _request_row(plan, row_id, samples, profile), samples, profile,
                    stream_factory, backend_identity)
