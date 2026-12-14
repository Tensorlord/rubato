"""Canonical audio formats other than the packaged one, by meaning."""

# Members of the configured canonical format whose value is configuration: the sample rate.
# Each entry changes one member to a value the packaged profile does not use.
ALTERNATIVE_FORMAT_MEMBERS = {"sample_rate_hz": 12000}

# Members the PCM readers fix (16-bit mono), with a value no reader can decode. A profile that
# configures one of these is refused when it is loaded.
UNSUPPORTED_FORMAT_MEMBERS = {"channels": 2, "sample_width_bytes": 4}

# Values no format member may hold, whatever the configuration.
MALFORMED_FORMAT_VALUES = (0, -1, True, "16000", 16000.5, None)
