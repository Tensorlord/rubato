"""Independent changes for isolated-audio replay guards."""

from .audio_config import LEADING_FRAMES

ISOLATION_CONTROLS = {
    "metadata_changes": [
        {"name": "false_padding_claim", "path": ["zero_samples_each_side"], "value": 33280,
         "reason": "isolation_metadata_drift"},
        {"name": "missing_reset", "path": ["reset_required"], "value": False,
         "reason": "isolation_metadata_drift"},
        {"name": "profile_drift", "path": ["profile_sha256"], "value": "0" * 64,
         "reason": "isolation_metadata_drift"},
        {"name": "authority_drift", "path": ["target_authority", "verified"], "value": True,
         "reason": "isolation_metadata_drift"},
    ],
    "pcm_change": {"index": 0, "value": 1, "reason": "isolation_pcm_drift"},
    "source_change": {"index": 30000, "value": 12345, "reason": "source_pcm_drift"},
    "placement_change": {"path": ["target_mapping", "offset_frames"], "value": LEADING_FRAMES + 1,
                         "reason": "target_placement_mapping"},
}
