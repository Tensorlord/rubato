"""Metadata-only command; neither subcommand resolves corpus audio paths."""

import argparse
import hashlib
import json
from pathlib import Path

from .admission import validate_preparation_document
from .boundary import validate_document
from .profile import load_profile, parse_authority_metadata, parse_metadata, require
from .qualification import representative_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("metadata-all", "representative-plan"))
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--expected-partitions-sha256", required=True)
    parser.add_argument("--authority", type=Path, required=True)
    args = parser.parse_args()
    profile = load_profile(args.profiles, args.profile)
    limit = profile.document["policy"]["max_metadata_bytes"]

    def read(path, parse, expected_sha256=None):
        with path.open("rb") as source:
            payload = source.read(limit + 1)
        document = parse(payload, limit)
        if expected_sha256 is not None:
            require(hashlib.sha256(payload).hexdigest() == expected_sha256, "partition_authority_drift")
        return document

    manifest = read(args.manifest, parse_metadata)
    partitions = read(args.partitions, parse_metadata, args.expected_partitions_sha256)
    validate_document(partitions, "registry")
    plan = validate_preparation_document(manifest, args.expected_manifest_sha256,
                                         partitions["entries"],
                                         read(args.authority, parse_authority_metadata), profile)
    report = {"manifest_sha256": plan.manifest_sha256, "profile_sha256": plan.profile_sha256,
              "items_validated": len(plan.manifest_view["items"]), "train_admitted": False,
              "audio_opened": False, "actual_frontend_execution": "pending_qualified_runtime_and_handoff"}
    if args.action == "representative-plan":
        report["representatives"] = representative_groups(plan)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
