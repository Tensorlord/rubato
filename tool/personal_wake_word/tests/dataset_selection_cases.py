"""Builders for dataset-selection profiles and the synthetic group scenario."""

from copy import deepcopy

from .dataset_selection_test_config import (ADMITTED_IDS, NEGATIVE_ID, POSITIVE_ID, REVOKED_BASE_ID,
                                            ROLE_OF, SELECTION_FORMAT_VERSION)


def selection_profile(**overrides):
    """A valid dataset-selection profile that admits every source; overrides change fields."""
    profile = {"schema": "dataset-selection", "version": SELECTION_FORMAT_VERSION,
               "sources": ["redmi", "azure", "openai", "elevenlabs", "piper"],
               "exclude_sources": [], "exclude_voices": [], "variants": ["clean", "mixed"],
               "backgrounds": ["gym", "street6"], "include_negatives": True}
    profile.update(deepcopy(overrides))
    return profile


def accounting(ids):
    """Selection accounting implied by a list of selected ids and their roles."""
    positives = sum(ROLE_OF[row_id] == "positive" for row_id in ids)
    return {"selected_records": len(ids), "positive_records": positives,
            "negative_records": len(ids) - positives}


# Profile overrides on the two-record technical scenario and the ids each must select.
PLAN_CASES = {
    "negative_only": ({"sources": []}, [NEGATIVE_ID]),
    "gym": ({"backgrounds": ["gym"]}, [NEGATIVE_ID, POSITIVE_ID]),
    "street_without_clean": ({"backgrounds": ["street6"]}, [NEGATIVE_ID]),
}
CONFLICTING_MEMBERSHIP = [POSITIVE_ID, NEGATIVE_ID]
EMPTY_PERSONAL_CLASS_OVERRIDES = {"sources": []}


def revoked_registry_entry():
    """A registry entry whose identity is revoked by owner content policy."""
    return {"identities": [REVOKED_BASE_ID], "ancestors": [],
            "occasions": [{"id": "revoked-session", "authority": "source_manifest_synthetic_session",
                           "recording_date": None}],
            "split": "train", "provider": "openai", "voice": "ash", "role": "positive",
            "record_bindings": []}


def _row(row_id, base_id, session, provider, voice, role, variant, lineage=(), background=None):
    return {"id": row_id, "base_id": base_id, "lineage": list(lineage), "occasion": {"id": session},
            "provider": provider, "voice": voice, "role": role, "variant": variant,
            "background": background}


def _entry(identities, session, provider, voice, role, ancestors=(), record_bindings=None):
    entry = {"identities": list(identities), "ancestors": list(ancestors),
             "occasions": [{"id": session}], "provider": provider, "voice": voice, "role": role}
    if record_bindings is not None:
        entry["record_bindings"] = record_bindings
    return entry


GROUP_ROWS = [
    _row("negative", "negative", "negative-session", "licensed", "reader", "negative", "negative"),
    _row("real-clean", "real", "shared-session", "redmi", "owner", "positive", "clean"),
    _row("openai-clean", "openai-root", "shared-session", "openai", "shared-name", "positive", "clean"),
    _row("openai-gym", "gym-mix", "shared-session", "openai", "shared-name", "positive", "mixed",
         lineage=["openai-root"], background="gym"),
    _row("openai-street", "street-mix", "shared-session", "openai", "shared-name", "positive", "mixed",
         lineage=["openai-root"], background="street6"),
    _row("azure-clean", "azure-root", "shared-session", "azure", "shared-name", "positive", "clean"),
    _row("eleven-clean", "eleven-root", "eleven-session", "elevenlabs", "reader", "positive", "clean"),
    _row("piper-clean", "piper-root", "piper-session", "piper", "reader", "positive", "clean"),
]

GROUP_REGISTRY = [
    _entry(["negative"], "negative-session", "licensed", "reader", "negative"),
    _entry(["real-clean", "real"], "shared-session", "redmi", "owner", "positive"),
    _entry(["openai-clean", "openai-root", "source-alias"], "shared-session", "openai", "shared-name",
           "positive"),
    _entry(["openai-gym", "gym-mix"], "shared-session", "openai", "shared-name", "positive",
           ancestors=["openai-root"]),
    _entry(["openai-street", "street-mix"], "shared-session", "openai", "shared-name", "positive",
           record_bindings=[{"id": "openai-street", "originals": [{"id": "openai-root"}]}]),
    _entry(["azure-clean", "azure-root"], "shared-session", "azure", "shared-name", "positive"),
    _entry(["eleven-clean", "eleven-root"], "eleven-session", "elevenlabs", "reader", "positive"),
    _entry(["piper-clean", "piper-root"], "piper-session", "piper", "reader", "positive"),
]

# Negatives of several kinds (and one issued before kinds existed) for per-category selection.
KIND_ROWS = [
    {**_row(f"{kind}-negative", f"{kind}-negative", f"{kind}-session", "licensed", "reader", "negative",
            "negative"), "negative_kind": kind}
    for kind in ("keyboard", "mouse", "music")
] + [_row("legacy-negative", "legacy-negative", "legacy-session", "licensed", "reader", "negative", "negative"),
     _row("real-clean", "real", "shared-session", "redmi", "owner", "positive", "clean")]
KIND_REGISTRY = [
    _entry([row["id"], row["base_id"]], row["occasion"]["id"], row["provider"], row["voice"], row["role"])
    for row in KIND_ROWS]
KIND_CASES = {
    "no_kind_list_keeps_every_negative": ({}, ["keyboard-negative", "mouse-negative", "music-negative",
                                               "legacy-negative", "real-clean"]),
    "listed_kinds_only": ({"negative_kinds": ["keyboard", "music"]},
                          ["keyboard-negative", "music-negative", "real-clean"]),
    "single_kind": ({"negative_kinds": ["mouse"]}, ["mouse-negative", "real-clean"]),
    "negatives_off_wins": ({"negative_kinds": ["mouse"], "include_negatives": False}, ["real-clean"]),
}

_ALL_GROUP_IDS = [row["id"] for row in GROUP_ROWS]
_WITHOUT_OPENAI = ["negative", "real-clean", "azure-clean", "eleven-clean", "piper-clean"]

# name -> (profile overrides, expected selected ids in manifest order). "all" is also run
# against the repository-owned profile (see dataset_selection_test_config).
GROUP_CASES = {
    "all": ({}, _ALL_GROUP_IDS),
    "provider": ({"sources": ["redmi", "azure", "elevenlabs", "piper"]}, _WITHOUT_OPENAI),
    "voice_pair": ({"exclude_voices": [{"provider": "openai", "voice": "shared-name"}]}, _WITHOUT_OPENAI),
    "source_alias_descendants": ({"exclude_sources": ["source-alias"]}, _WITHOUT_OPENAI),
    "clean": ({"variants": ["clean"]},
              ["negative", "real-clean", "openai-clean", "azure-clean", "eleven-clean", "piper-clean"]),
    "mixed": ({"variants": ["mixed"]}, ["negative", "openai-gym", "openai-street"]),
    "gym": ({"backgrounds": ["gym"]},
            ["negative", "real-clean", "openai-clean", "openai-gym", "azure-clean", "eleven-clean",
             "piper-clean"]),
    "street": ({"backgrounds": ["street6"]},
               ["negative", "real-clean", "openai-clean", "openai-street", "azure-clean", "eleven-clean",
                "piper-clean"]),
    "combined": ({"sources": ["openai", "azure"], "variants": ["mixed"], "backgrounds": ["street6"]},
                 ["negative", "openai-street"]),
}
