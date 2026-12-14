"""Synthetic staging settings shared by the staging tests."""

CHUNK_BYTES = 8
MAXIMUM_FILE_BYTES = 1024
MAXIMUM_TOTAL_BYTES = 2048
EXPECTED_UID = 1000


def staging_case():
    """Build the bounded transfer scenario and its independent refusal cases."""
    policy = {
        "guest_assets_root": "/owned-stage/train-assets", "expected_uid": EXPECTED_UID,
        "directory_mode": 0o700, "file_mode": 0o644, "chunk_bytes": CHUNK_BYTES,
        "maximum_file_bytes": MAXIMUM_FILE_BYTES, "maximum_total_bytes": MAXIMUM_TOTAL_BYTES,
        "transfer_wall_seconds": 30, "minimum_host_free_bytes": 1,
        "minimum_guest_free_bytes": MAXIMUM_FILE_BYTES, "host_disk_root": "@temporary",
        "metadata_staging_bytes": MAXIMUM_FILE_BYTES, "planned_cache_bytes": MAXIMUM_TOTAL_BYTES,
        "guest_disk_argv": ["/usr/bin/df", "-B1", "--output=avail", "/"],
        "maximum_roster_bytes": 1048576, "maximum_roster_line_bytes": 65536,
    }
    return {
        "payload_utf8": "sanitized-bounded-streaming-and-readback-payload",
        "file": {"id": "fixture-negative", "name": "fixture.wav"},
        "policy": policy,
        "remote_parent": {"st_uid": EXPECTED_UID, "st_mode": 0o40700},
        "disk_stdout": "Avail\n1048576\n",
        "initial_report": {},
        "expected": {"maximum_write_bytes": CHUNK_BYTES, "maximum_read_bytes": CHUNK_BYTES,
                     "native_commands": 1},
        "cases": {
            "disk_refusal": {"stdout": f"Avail\n{MAXIMUM_FILE_BYTES}\n", "reason": "start_staging_guest_disk"},
            "source_hash": {"sha256": "0" * 64, "reason": "start_staging_source_drift"},
            "foreign_owner": {"st_uid": EXPECTED_UID + 1, "reason": "start_staging_guest_owner"},
        },
        "plan_schema": "asset-staging",
    }
