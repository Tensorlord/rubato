"""``compare``: stored model versions measured on one stored evaluation set by the wake stream scorer.

The model packages and the evaluation set are pulled below the configured artifacts directory. The evaluation set's
``evaluation.json`` says which clips form which test set and at which offsets they are scored; compare adds the
heads, one per model in the order given and named by content id, each with its package's runtime manifest and an
asset root that holds the three model files of that manifest. The stream scorer runs on this manifest with its
step-embedding cache below the same directory: every verdict, wake and refusal is its own. Its report is stored
as a comparison and printed per set.
"""

import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
from pathlib import Path, PurePosixPath
import secrets
import shutil

from tool.personal_wake_word.prepared_runtime import stream_scoring
from tool.personal_wake_word.prepared_runtime.contract import ContractError
from tool.personal_wake_word.prepared_runtime.stream_evaluation_inputs import EVALUATION_FILE

from . import catalogue, comparisons, registry, transfer
from .file_list import require_relative_path
from .identity import kind_of
from .refusal import Refusal, require
from .stages.model_package import RUNTIME_MANIFEST_FILE
from .version_references import parse_reference, require_referenced_version

# Below the artifacts directory: the pulled versions by content id, the step embeddings and one directory per run.
VERSIONS_DIRECTORY = "versions"
CACHE_DIRECTORY = "step-embeddings"
RUNS_DIRECTORY = "comparisons"
HEADS_DIRECTORY = "heads"
REPORT_DIRECTORY = "report"
_RUN_TIME = "%Y%m%dT%H%M%SZ"
_RUN_TOKEN_BYTES = 4
_HEAD_MEMBERS = ("head", "heads")
_NAMED_STRAY_FILES = 3


@dataclass(frozen=True)
class ComparisonRequest:
    """Each reference as ``(text, parsed reference)``: the models in head order and the evaluation set."""

    models: tuple
    eval_set: tuple


def _reference_of(text, kind, refusal):
    reference = parse_reference(text)
    found = kind_of(reference.content_id) if reference.line is None else reference.line.kind
    require(found == kind, refusal, f"{text} names a {found}")
    return text, reference


def comparison_request(models, eval_set) -> ComparisonRequest:
    """Check the form of what ``compare`` was asked for; nothing is looked up."""
    return ComparisonRequest(tuple(_reference_of(text, "model", "compare_not_a_model") for text in models),
                             _reference_of(eval_set, "eval-set", "compare_not_an_eval_set"))


def _work_directory(directory: Path) -> Path:
    """The artifacts directory, which holds recordings and models: private by the scorer's rule for its outputs."""
    try:
        stream_scoring.require_report_destination(directory, "artifacts_directory_not_private")
    except ContractError as refusal:
        raise Refusal(str(refusal), f"{directory} must be an absolute path outside every repository, or ignored "
                                    "and untracked in one") from None
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@contextlib.contextmanager
def _scorer(manifest: Path):
    """Turn what the stream scorer raises into a refusal that carries the scorer's own reason."""
    try:
        yield
    except ContractError as refusal:
        hint = ("; put the LiteRT package directory on PYTHONPATH"
                if str(refusal) == "stream_scoring_litert_missing" else "")
        raise Refusal(str(refusal), f"the stream scorer refused {manifest}{hint}") from None
    except (ValueError, RuntimeError) as error:
        # LiteRT reports a model it cannot load or run with these.
        raise Refusal("scoring_failed", f"{manifest}: {type(error).__name__}: {error}") from None


def _head(pulled: Path, asset_root: Path) -> dict:
    """The scorer's view of a pulled model package: its runtime manifest and an asset root with the three files
    that manifest names, laid out by their paths in the app."""
    runtime_manifest = pulled / RUNTIME_MANIFEST_FILE
    with _scorer(runtime_manifest):
        runtime = stream_scoring.RuntimeManifest.parse(json.loads(runtime_manifest.read_text(encoding="utf-8-sig")))
    for asset in (runtime.mel_asset, runtime.embedding_asset, runtime.classifier_asset):
        target = asset_root / require_relative_path(asset, "model_asset_unsafe")
        target.parent.mkdir(parents=True, exist_ok=True)
        # A package holds each asset under its file name.
        shutil.copyfile(pulled / PurePosixPath(asset).name, target)
    return {"runtime_manifest": str(runtime_manifest), "asset_root": str(asset_root)}


def _in_directory(entry, directory: Path):
    """A set entry of the evaluation set with its paths below the pulled directory; whatever is not of that
    shape stays as it is, for the scorer to refuse."""
    if not isinstance(entry, dict) or not isinstance(entry.get("paths"), list):
        return entry
    return {**entry, "paths": [str(directory / path) if isinstance(path, str) and path else path
                               for path in entry["paths"]]}


def _write_evaluation(target: Path, pulled: Path, heads: list):
    """The evaluation manifest of the run: the evaluation set's sets and offsets, with the heads of the models.

    ``heads`` are ``(name, head)`` pairs. Head members of the evaluation set's own manifest are not read.
    """
    # A JSON object: a push refuses an evaluation manifest that is not one.
    definition = json.loads((pulled / EVALUATION_FILE).read_text(encoding="utf-8"))
    document = {name: value for name, value in definition.items() if name not in _HEAD_MEMBERS}
    if isinstance(document.get("sets"), list):
        document["sets"] = [_in_directory(entry, pulled) for entry in document["sets"]]
    (first_name, first), *further = heads
    document.update(first)
    # The scorer takes ``head`` and ``heads`` together or not at all.
    if further:
        document["head"] = first_name
        document["heads"] = [{"name": name, **head} for name, head in further]
    target.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _require_files_of_the_version(manifest: Path, pulled: Path, version):
    """Refuse a set that reads a file the evaluation set does not hold: a comparison names its exact material."""
    with _scorer(manifest):
        evaluation = stream_scoring.load_evaluation(manifest)
    held = {(pulled / item["path"]).resolve() for item in version["files"]}
    outside = sorted({str(file) for test_set in evaluation.sets for file in test_set.files
                      if file.resolve() not in held})
    named = ", ".join(outside[:_NAMED_STRAY_FILES])
    require(not outside, "eval_set_path_outside_version",
            f"{version['content_id']} does not hold {len(outside)} of the files its sets name, such as {named}")


def _score(manifest: Path, output: Path, cache: Path) -> dict:
    """Run the stream scorer's command and read the report it wrote; a failed set is a result, not a refusal."""
    # The scorer's console lines are replaced by the table of ``compare``.
    with _scorer(manifest), contextlib.redirect_stdout(io.StringIO()):
        stream_scoring.main(["--evaluation", str(manifest), "--output-dir", str(output), "--cache-dir", str(cache)])
    return json.loads((output / stream_scoring.REPORT_FILE).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------- the printed comparison

def _cell(entry, highest_logit) -> str:
    if entry["kind"] == stream_scoring.SET_KIND_POSITIVE:
        measure = (f"detection {entry['lowest_detection_rate']:.3f} "
                   f"(needs {entry['minimum_detection_rate']:.3f})")
    else:
        measure = f"{entry['wakes_after_warmup']} wakes"
    logit = "" if highest_logit is None else f", max logit {highest_logit:.2f}"
    return f"{_verdict(entry['passed'])} {measure}{logit}"


def _verdict(passed) -> str:
    return "PASS" if passed else "FAIL"


def _highest_logit(row, head) -> float | None:
    """The highest logit after warmup of one head over the offsets of a set, from the report's ``comparison``."""
    values = [offset["heads"][head]["maximum_logit"] for offset in row["offsets"]]
    return max((value for value in values if value is not None), default=None)


def _table(report, names) -> list:
    """One row per set and one column per head: the verdict and measure the scorer states for it."""
    per_head = comparisons.head_sets(report)
    rows = [["set", "channel", "kind", *names]]
    for position, row in enumerate(report["comparison"]):
        rows.append([row["name"], row["channel"], row["kind"],
                     *(_cell(sets[position], _highest_logit(row, head)) for head, sets in enumerate(per_head))])
    rows.append(["all sets", "", "", *(_verdict(all(entry["passed"] for entry in sets)) for sets in per_head)])
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]


def _embedding_reuse(report) -> str:
    """How many (file, offset) step embeddings came from the cache; the heads of a run share them."""
    pointers = [offset["embedding"] for entry in report["sets"] for file in entry["files"]
                for offset in file["offsets"]]
    return f"{sum(pointer['reused'] for pointer in pointers)} of {len(pointers)} file offsets from the cache"


def _described(registered, version, given) -> str:
    """A version by its content id, with its release and aliases and the reference it was given as."""
    released = registry.release_of(registered, version)
    parts = [version["content_id"]]
    if released["release"] is not None:
        parts.append(f"release {released['release']}")
    parts.extend(released["aliases"])
    if given != version["content_id"]:
        parts.append(f"given as {given}")
    return ", ".join(parts)


# ---------------------------------------------------------------------------- the command

async def compare(client, configuration, request: ComparisonRequest, *, disk_usage, created_on) -> str:
    """Pull, score and store the comparison; returns the text that reports it."""
    root = _work_directory(configuration.artifacts_directory)
    registered = registry.read_checkout_registry(configuration.registry_directory)
    models = [await require_referenced_version(client, configuration, reference)
              for _, reference in request.models]
    identifiers = [model["content_id"] for model in models]
    require(len(set(identifiers)) == len(identifiers), "compare_model_repeated",
            f"the references name {', '.join(identifiers)}")
    given_eval_set, eval_reference = request.eval_set
    evaluation_set = await require_referenced_version(client, configuration, eval_reference)
    require(any(item["path"] == EVALUATION_FILE for item in evaluation_set["files"]), "eval_set_without_evaluation",
            f"{evaluation_set['content_id']} holds no {EVALUATION_FILE} that says what its test sets are")
    # Described before the work, so that a registry that disagrees with the store refuses at once.
    described = [f"evaluation set: {_described(registered, evaluation_set, given_eval_set)}",
                 *(f"model: {_described(registered, model, given)}"
                   for model, (given, _) in zip(models, request.models))]

    async def pulled(version) -> Path:
        destination = root / VERSIONS_DIRECTORY / version["content_id"]
        await transfer.pull(client, configuration, version, destination, disk_usage=disk_usage, stage_root=root)
        return destination

    packages = [await pulled(model) for model in models]
    clips = await pulled(evaluation_set)
    started = datetime.now(timezone.utc)
    run = root / RUNS_DIRECTORY / f"{started.strftime(_RUN_TIME)}-{secrets.token_hex(_RUN_TOKEN_BYTES)}"
    run.mkdir(parents=True)
    heads = [(identifier, _head(package, run / HEADS_DIRECTORY / identifier))
             for identifier, package in zip(identifiers, packages)]
    manifest = run / EVALUATION_FILE
    _write_evaluation(manifest, clips, heads)
    _require_files_of_the_version(manifest, clips, evaluation_set)
    report = _score(manifest, run / REPORT_DIRECTORY, root / CACHE_DIRECTORY)
    document = comparisons.build_comparison(evaluation_set, models, report, created_on=created_on,
                                            created_at=catalogue.timestamp(datetime.now(timezone.utc)))
    key = await comparisons.publish(client, configuration, document)
    return "\n".join([
        *described, "",
        *_table(report, identifiers), "",
        f"step embeddings: {_embedding_reuse(report)}",
        f"stored: {key} in bucket {configuration.data_bucket}",
        f"local report: {run / REPORT_DIRECTORY}"])
