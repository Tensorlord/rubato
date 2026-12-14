"""Record provenance identity for immutable extracted feature objects."""

import json

from .intake.admission import identity_tokens, row_identities, row_occasions
from .intake.profile import digest, require


# The packed layout of the feature store (eligible windows, float32). It is part of
# every cache key; a different layout is a different store, so no run sets it.
STORAGE_PROJECTION = "eligible_packed_float32"
# The per-hop layout (one float32 vector per native hop; windows are assembled by the reader), see `hop_layout`.
HOP_STORAGE_PROJECTION = "per_hop_float32"


def extraction_implementation():
    """Return the storage layout that enters every cache key, independent of source layout."""
    return {"storage_projection": STORAGE_PROJECTION}


def hop_extraction_implementation():
    """Return the per-hop storage layout that enters the cache key of a per-hop store."""
    return {"storage_projection": HOP_STORAGE_PROJECTION}


def record_authority(preparation, row):
    """Extract authenticated directed dependencies, never sibling membership."""
    return RecordAuthorityIndex(preparation).for_row(row)


class RecordAuthorityIndex:
    """One job-owned registry index; row closure cost follows its dependencies."""

    def __init__(self, preparation):
        self.entries = json.loads(preparation.registry_json)
        self.index = {}
        self.values = []
        self.bindings = []
        for index, entry in enumerate(self.entries):
            values, bindings = {}, {}
            for identity in entry["identities"]:
                token = identity_tokens(identity)
                self.index.setdefault(token, set()).add(index)
                values.setdefault(token, []).append(identity)
            for binding in entry.get("record_bindings", []):
                bindings.setdefault(identity_tokens(binding["id"]), []).append(binding)
            self.values.append(values)
            self.bindings.append(bindings)

    def for_row(self, row):
        return _record_authority(self, row)


def _record_authority(registry, row):
    wanted = {identity_tokens(value) for value in row_identities(row)}
    occasions = list(row_occasions(row))

    def directed_ids(value):
        yield value["id"]
        yield value["base_id"]
        yield from value["lineage"]
        yield from value.get("aliases", [])
        for field in ("foreground_source", "background_source"):
            if field in value:
                yield from directed_ids(value[field])

    required = {identity_tokens(value) for value in directed_ids(row)}
    required.difference_update(identity_tokens(value["id"]) for value in occasions)
    result = {}
    changed = True
    while changed:
        changed = False
        candidates = set().union(*(registry.index.get(token, set()) for token in required))
        for index in candidates:
            entry = registry.entries[index]
            matching = sorted({value for token in wanted for value in registry.values[index].get(token, [])})
            bindings = sorted((binding for token in required
                               for binding in registry.bindings[index].get(token, [])), key=digest)
            extra = list(entry["ancestors"])
            extra.extend(original["id"] for binding in bindings for original in binding["originals"])
            for value in extra:
                token = identity_tokens(value)
                if token not in required:
                    required.add(token)
                    wanted.add(token)
                    changed = True
            result[index] = {"identities": sorted(matching), "split": entry["split"],
                             "provider": entry["provider"], "voice": entry["voice"],
                             "role": entry["role"], "ancestors": entry["ancestors"],
                             "occasions": [value for value in entry["occasions"] if value in occasions],
                             "record_bindings": bindings}
    require(result, "start_record_authority_missing")
    return sorted(result.values(), key=digest)


def extraction_profile(profile):
    """Project semantic extraction settings without profile labels."""
    document = profile.document
    return {"selected": document["selected"], "frontend": document["frontend"],
            "models": document["models"],
            "backend_contract": {"kind": document["policy"]["frozen_backend_kind"]},
            "extraction_version": document["policy"]["extraction_version"]}


def feature_object_identity(row, row_plan, profile, runtime_identity, *,
                            prepared_pcm_sha256, record_authority, implementation):
    """Digest data provenance and configured extraction semantics, never code bytes."""
    require(row["split"] == "train" and row["train_admitted"] is False,
            "start_feature_authority")
    require(row_plan["id"] == row["id"] and row_plan["row_sha256"] == digest(row),
            "start_feature_row_binding")
    projection = {key: row_plan[key] for key in (
        "prepared_frames", "prepared_complete_hops", "prepared_tail_samples", "eligible_ends", "indices", "label")}
    profile_content = extraction_profile(profile)
    value = {"source_row_sha256": digest(row),
             "record_authority_sha256": digest(record_authority),
             "prepared_pcm_sha256": prepared_pcm_sha256,
             "extraction_profile": profile_content,
             "model_identities": profile_content["models"],
             "runtime_identity": runtime_identity,
             "projection_sha256": digest(projection),
             "storage_projection": implementation["storage_projection"]}
    return {"cache_key": digest(value), "feature_identity": value,
            "backend_identity": {"kind": profile.document["policy"]["frozen_backend_kind"],
                                 "models": profile.document["models"]},
            "intake_bindings": {"runtime_identity": runtime_identity},
            "prepared_pcm_sha256": prepared_pcm_sha256,
            "original_pcm_sha256": row["canonical"]["pcm_sha256"],
            "profile_sha256": digest(profile_content), "row_id": row["id"]}
