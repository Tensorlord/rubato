"""A valid shared-negative policy and the expectations about its kind, version and effective values.

The values follow the policy's contract (16 kHz Kaiser resampling, 1280-sample hops, two strata that
share the mass). They are written here, not read from the shipped policy file or from the module
constants, so the tests can tell a change of the file or of a constant from a change of the contract.
"""

POLICY_KIND = "shared-negative-policy"
POLICY_FORMAT_VERSION = 2
EARLIER_FORMAT_VERSION = 1

KIND_REASON = "negative_policy_schema"
VERSION_REASON = "negative_policy_version"
SCHEMA_REASON = "invalid_negative_policy"
MASS_REASON = "invalid_negative_mass"
RANGE_REASON = "invalid_range_bounds"
NONFINITE_REASON = "nonfinite_policy"

# The members the owner tunes between preparations (the only members of the file besides kind and version).
TUNED_MEMBERS = {
    "maximum_range_seconds": 30,
    "clip_guard_seconds": 0.25,
    "stratum_mass": {"ambient": 0.5, "licensed_speech": 0.5},
}

# Members of the policy file before version 2: kind and version aside, these are now code or frontend geometry.
MOVED_MEMBERS = {
    "target_rate": 16000, "window": "kaiser", "kaiser_beta": 8.6, "padtype": "constant",
    "pad_value": 0.0, "hop_samples": 1280, "minimum_frames": 33280,
    "max_source_bytes": 1 << 28, "max_source_frames": 1 << 26,
    "allowed_rates": [16000, 48000], "allowed_channels": [1, 2],
    "allow_scalar_stereo_block_align": True,
}
# The file as written before the kind and the version were members (the earliest form).
EARLIER_FORM_MEMBERS = {**MOVED_MEMBERS, **TUNED_MEMBERS}

# What a preparation records as the values in effect for the shipped tuned members: the members of
# the version 1 file (the scalar stereo block-align switch is no longer a value), version 2.
EFFECTIVE_VALUES = {
    "schema": POLICY_KIND, "version": POLICY_FORMAT_VERSION,
    "target_rate": 16000, "window": "kaiser", "kaiser_beta": 8.6, "padtype": "constant", "pad_value": 0.0,
    "hop_samples": 1280, "minimum_frames": 33280, "maximum_range_seconds": 30, "clip_guard_seconds": 0.25,
    "max_source_bytes": 1 << 28, "max_source_frames": 1 << 26, "allowed_rates": [16000, 48000],
    "allowed_channels": [1, 2], "stratum_mass": {"ambient": 0.5, "licensed_speech": 0.5},
}

# Frontend geometry as the intake profiles document states it (16 kHz audio, 1280-sample hops).
GEOMETRY_RATE = 16000
GEOMETRY_HOP = 1280


def policy(**overrides):
    """A valid policy; overrides change members."""
    return {"schema": POLICY_KIND, "version": POLICY_FORMAT_VERSION, **TUNED_MEMBERS, **overrides}
