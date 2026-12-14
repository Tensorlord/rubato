"""Command line: qualify a GPU embedding frontend, then extract a feature store with it.

    python -B -m tool.personal_wake_word.feature_extraction qualify --backend BACKEND.json \\
        --profile-id ID --audio-root DIR --count N --output RESULT.json --input-description TEXT
    python -B -m tool.personal_wake_word.feature_extraction extract --backend BACKEND.json \\
        --config START.json --qualification RESULT.json [--extends BASE-HANDOFF.json [--base-store DIR]]

Run both with the interpreter and package directory the backend file names: the package
directory is put on `sys.path` before NumPy is imported, so the runtime's own NumPy is used.
With `--extends` the start configuration of an extension selects the new records only; they are extracted into the
store beside the base's pairs (`store_extension`).
Progress records are JSON lines on stderr; the result is JSON on stdout. A refusal prints
`feature extraction refused: <reason>` to stderr and exits 2.
"""

import argparse
import json
from pathlib import Path
import sys

REFUSED_EXIT_CODE = 2


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="feature_extraction", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("qualify", "extract", "extract-development"):
        command = commands.add_parser(name)
        command.add_argument("--backend", required=True, help="per-machine GPU backend configuration (JSON)")
    qualify = commands.choices["qualify"]
    qualify.add_argument("--profiles", help="intake profiles file (default: the repository's)")
    qualify.add_argument("--profile-id", required=True)
    qualify.add_argument("--audio-root", required=True)
    qualify.add_argument("--count", type=int, required=True)
    qualify.add_argument("--output", required=True, help="result file (must not exist)")
    qualify.add_argument("--input-description", required=True, help="text recorded as the input of the sample")
    extract = commands.choices["extract"]
    extract.add_argument("--config", required=True, help="feature-preparation start configuration")
    extract.add_argument("--qualification", required=True, help="qualification result inside the budget")
    extract.add_argument("--extends", help="extraction handoff of the store this one extends: the start configuration "
                                           "selects the new records only, and the store holds the base's pairs too")
    extract.add_argument("--base-store", help="directory of the base's pairs, when it is not where its handoff says")
    development = commands.choices["extract-development"]
    development.add_argument("--profiles", help="intake profiles file (default: the repository's)")
    development.add_argument("--material", required=True, help="development gate extraction plan")
    development.add_argument("--qualification", required=True, help="qualification result inside the budget")
    development.add_argument("--store", required=True, help="new directory for the arrays")
    return parser.parse_args(argv)


def _put_runtime_on_path(backend_path):
    """Make the backend's package directory win before any NumPy import."""
    runtime = json.loads(Path(backend_path).read_bytes()).get("runtime")
    root = runtime.get("package_root") if isinstance(runtime, dict) else None
    if isinstance(root, str) and root:
        sys.path.insert(0, root)


def _progress(record):
    print(json.dumps({"kind": "extraction-progress", **record}, sort_keys=True), file=sys.stderr, flush=True)


def _qualify(args):
    from ..intake.profile import load_profile, require
    from ..prepared_runtime.geometry import PROFILES_PATH
    from .gpu_embedding import load_backend, native_frontends
    from .qualification import (compare_sessions, qualification_result, read_pcm16, sample_paths,
                                write_result)

    profile = load_profile(args.profiles or PROFILES_PATH, args.profile_id)
    backend = load_backend(args.backend, profile.document["policy"]["max_metadata_bytes"])
    root = Path(args.audio_root)
    paths = sample_paths(root, args.count)
    output = Path(args.output)
    require(not output.exists(), "qualification_output_exists")
    with native_frontends(profile, backend) as (gpu, cpu):
        def records():
            for path in paths:
                yield path.relative_to(root).as_posix(), read_pcm16(path, profile)
        rows = compare_sessions(records(), gpu, cpu)
        result = qualification_result(profile, gpu, rows, input_description=args.input_description)
    write_result(output, result)
    summary = {key: result[key] for key in ("backend_kind", "records", "paired_hops",
                                            "max_abs_embedding_difference", "mean_abs_embedding_difference",
                                            "budget", "within_budget", "timing")}
    summary["result"] = str(output)
    print(json.dumps(summary, sort_keys=True))
    # The result is written either way; a result above the budget is a refusal for the extraction.
    require(result["within_budget"], "gpu_qualification_over_budget")


def _extract(args):
    from ..intake.profile import require
    from ..training_config import load_start_plan, verify_run_inputs
    from ..training_data import validate_runtime_paths
    from .gpu_embedding import load_backend, native_frontends
    from .store_extension import BaseStore
    from .store_producer import extract_store

    plan = load_start_plan(args.config)
    config = plan.config
    require(config["purpose"] == "feature_preparation" and config["fit_authorized"] is False
            and config["storage"]["mode"] == "row_cache", "start_cache_preparation_authority")
    require(args.extends is not None or args.base_store is None, "extension_base_store_without_base")
    base = None if args.extends is None else BaseStore.open(args.extends, args.base_store)
    backend = load_backend(args.backend, plan.profile.document["policy"]["max_metadata_bytes"])
    assets = validate_runtime_paths(plan)
    verify_run_inputs(plan)
    with native_frontends(plan.profile, backend, reference=False) as (gpu, _):
        summary = extract_store(plan, assets, gpu, args.qualification, store=Path(config["paths"]["cache"]),
                                documents=Path(config["paths"]["output"]), observer=_progress, base=base)
    print(json.dumps(summary, sort_keys=True))


def _extract_development(args):
    from ..development_gate_material import load_material
    from ..intake.profile import load_profile
    from ..prepared_runtime.geometry import PROFILES_PATH
    from .development_store import extract_development_store
    from .gpu_embedding import load_backend, native_frontends

    profiles = args.profiles or PROFILES_PATH
    identity = json.loads(Path(args.material).read_bytes())["profile"]["identity"]
    profile = load_profile(profiles, identity)
    material = load_material(args.material, profile)
    backend = load_backend(args.backend, profile.document["policy"]["max_metadata_bytes"])
    qualification = json.loads(Path(args.qualification).read_bytes())
    with native_frontends(profile, backend, reference=False) as (gpu, _):
        summary = extract_development_store(material, profile, gpu, qualification, store=args.store,
                                            observer=_progress)
    print(json.dumps(summary, sort_keys=True))


def main(argv=None):
    args = _arguments(argv)
    _put_runtime_on_path(args.backend)
    from ..intake.profile import IntakeError

    try:
        {"qualify": _qualify, "extract": _extract,
         "extract-development": _extract_development}[args.command](args)
    except IntakeError as refusal:
        print("feature extraction refused: " + str(refusal), file=sys.stderr)
        return REFUSED_EXIT_CODE
    return 0


if __name__ == "__main__":
    sys.exit(main())
