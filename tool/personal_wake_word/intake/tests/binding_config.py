"""Independent inputs for strict JSON and emitted-window boundary tests."""

from .audio_config import HOP_SAMPLES, PCM_MODULUS, PCM_OFFSET, SOURCE_WINDOW_SHAPE
from .frontend_config import HISTORY_VECTORS

JSON_CONFIG = {"maximum_bytes": 1024, "authority_maximum_bytes": 4096}

EMISSION_CONFIG = {
    "profile": "history_train",
    "backend_kind": "synthetic_scripted",
    "hop": HOP_SAMPLES,
    "shape": SOURCE_WINDOW_SHAPE,
    "history_frames": HISTORY_VECTORS,
    "generator": {"kind": "periodic_pcm16", "modulus": PCM_MODULUS, "offset": PCM_OFFSET},
}


def authority_cases():
    """Provide independent valid authority payloads and invalid JSON cases."""
    import json

    digest = "f" * 64
    mapping = {"owner_review_sha256": digest}
    binding = [{"path": "synthetic-authority.json", "bytes": 100, "sha256": digest}]
    valid = [("map", json.dumps(mapping), mapping), ("array", json.dumps(binding), binding)]
    invalid = [
        ("duplicate_map_member", '{"owner_review_sha256":1,"owner_review_sha256":2}', None, "metadata_json"),
        ("nonfinite_nested_array", '[{"bytes":Infinity}]', None, "metadata_json"),
        ("overflow_nested_array", '[{"bytes":1e10000}]', None, "metadata_json"),
        ("wrapper_escape_member", '[],"unused":1', None, "metadata_json"),
        ("wrapper_escape_duplicate", '[],"authority":{}', None, "metadata_json"),
        ("scalar_root", 'true', None, "metadata_schema:authority"),
        ("empty_array", '[]', None, "metadata_schema:authority"),
        ("wrong_hash_array", json.dumps([{**binding[0], "sha256": True}]), None, "metadata_schema:authority"),
        ("external_byte_limit_not_expanded_by_envelope", valid[1][1], len(valid[1][1].encode()) - 1, "metadata_json"),
    ]
    return valid, invalid
