"""Write the documents that connect an issued dataset to a TRAIN run.

Four commands:

- `issue-config` writes the `dataset_issue` configuration of a round from the documents the
  earlier steps wrote (the extraction's `feature-origin.json`, the issued index, the store
  transfer result). The origin members are copied from the extraction's declaration.
- `run-config` writes the run configuration the issued TRAIN route reads, from the result of
  `dataset_issue --apply`, the sampler settings (the tracked, owner-accepted file, or `--sampler FILE`),
  the head profile and its analytic fixture (the packaged dense pair, or `--classifier-profile FILE
  --analytic-fixture FILE` of the checkout, which choose another head architecture), the machine facts of the
  training VM and what `observe` printed there. The lease it states is the operation id of
  the dataset's store transfer receipt or, with `--pull-receipt FILE`, of the artifact store pull that wrote the
  transfer root (see `pulled_dataset`). Before it writes anything it checks the same
  configuration, spelled with host paths, with the route's own metadata admission. `--resume RUN --resume-epoch N`
  makes the configuration of a new run that continues RUN after its epoch N (see `training_resume`). A sampler with a
  phrase-end band (`phrase_end_band_shares`) needs `--phrase-spans FILE`, which the configuration binds by sha256 at the
  VM path `INPUTS` names (see `phrase_end_band`). Of a run that
  lists `seeds`, RUN is one of its `<run>-seed-<n>` runs and the resume draws with that seed n (no second settings file).
- `seed-configs` writes one such run configuration per seed the named run lists, `<run>-seed-<n>` each, into one
  directory. The configurations are identical apart from the seed and the run name (so the private parent and the
  output directory). The guest runs them one after another with `training_run_sequence`. A seed run does not resume.
- `observe` runs on the training VM and prints the custody (boot, user, MAC) and the reader
  runtime that the run configuration states and the plan check compares with the live values.

Every run name gets its own private parent, so a trial and a full run never share an output
directory or a fit reservation; a resumed run is named `<parent>-resume-<epoch>` after its parent (so resumes of different seeds
do not share a name) and never writes into its parent's. The plan check that needs the VM (custody, reader) is not run
here.
"""

import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
import json
from pathlib import Path, PurePath, PurePosixPath
import sys
from types import SimpleNamespace

from . import training_sample as transferred
from .dataset_issue import validate_config as validate_issue_config
from .dataset_selection import validate_dataset_selection
from .development_gate import validate_policy as validate_gate_policy
from .development_gate import validate_sets_document
from .document_kinds import (DATASET_ISSUE_CONFIG, DEVELOPMENT_GATE, FEATURE_ORIGIN,
                             ISSUED_TRAINING_CONFIG, TRAINING_RUN_INPUTS, schema_value)
from .intake.profile import IntakeError, digest, file_digest, load_profile, parse_metadata, require
from .head_qualification import fixture_values
from .issued_training import (admit_issued_training_metadata, load_issued_training_metadata,
                              selected_cohort_ids)
from .phrase_end_band import (CONFIG_MEMBER as PHRASE_SPANS_MEMBER, MANIFEST_BINDING_REASON, SHARES_MEMBER,
                              validate_phrase_spans)
from .prepared_runtime.contract import ContractError
from .prepared_runtime.head_profile import HeadProfile
from .pulled_dataset import pull_custody_fault, pull_receipt_path
from .reader_environment import reader_observation
from .sampler_settings import load_sampler_settings, run_members, run_seeds
from .training_checkpoint import epoch_checkpoint_name
from .training_data import no_alias_path
from .training_dispatch import validate_dispatch_policy
from .training_observation import validate_policy as validate_draw_scores
from .training_optimizer_state import optimizer_state_name
from .training_prefetch import validate_prefetch_policy

PACKAGE = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE.parents[1]
REASON = "run_configuration_input"
MAXIMUM_INPUT_BYTES = transferred.SAMPLE_MAXIMUM_METADATA_BYTES

# Repository files a run configuration binds, relative to the repository root. The head profile and its
# analytic fixture are the packaged dense pair unless the command names another pair of the checkout.
PROFILES_FILE = (PACKAGE / "intake" / "profiles.json").relative_to(REPOSITORY_ROOT).as_posix()
CLASSIFIER_FILE = (PACKAGE / "prepared_runtime" / "manifests" / "classifier.json"
                   ).relative_to(REPOSITORY_ROOT).as_posix()
ANALYTIC_FIXTURE_FILE = (PACKAGE / "tests" / "fixtures" / "head-analytic.json"
                         ).relative_to(REPOSITORY_ROOT).as_posix()
HEAD_REASON = "run_configuration_head"

# Names inside a run's private parent: the trainer's output, its cache placeholder, the fit-once reservation.
OUTPUT_DIRECTORY = "train-output"
SEED_RUN_INFIX = "-seed-"
CACHE_PLACEHOLDER = "cache-placeholder"
FIT_RESERVATION_FILE = "fit-once.json"
RESUME_RUN_TEMPLATE = "{parent}-resume-{epoch:02d}"
# The one-draw-batch qualification of the plan check: first epoch, at most the route's draw ceiling.
QUALIFICATION = {"epoch": 0, "draw_limit": transferred.SAMPLE_MAXIMUM_SAMPLE_DRAWS}
STORAGE = {"mode": "row_cache", "projection": transferred.SAMPLE_PROJECTION,
           "row_overhead_bytes": transferred.SAMPLE_MAXIMUM_HEADER_BYTES,
           "free_reserve_bytes": transferred.SAMPLE_FREE_RESERVE_BYTES}
TRANSFER_DOCUMENTS = ("receipt", "lock", "locators", "inventory", "readback")
# The refusal of a pull receipt for each answer of `pull_custody_fault`; the lease and the root have the names a
# store transfer receipt is refused with.
PULL_RECEIPT_REFUSALS = {"receipt": "run_configuration_pull_receipt",
                         "incomplete": "run_configuration_pull_incomplete", "lease": "run_configuration_lease",
                         "root": "run_configuration_custody_root", "data": "run_configuration_pull_data"}
RUNTIME_MEMBERS = {"soft_device_placement", "expected_gpu_count", "compute_capability", "memory_growth",
                   "synchronous_execution", "required_tensor_float_32_execution", "tensorflow_version",
                   "effective_keras_version", "qualification_repeats"}
ORIGIN_MEMBERS = ("receipt_spellings", "profile_projection", "handoff", "evidence")
GATE_INPUT_MEMBERS = {"threshold", "warmup_steps", "cooldown_samples", "sets_path"}
PHRASE_SPANS_REASON = "run_configuration_phrase_spans"
VM_MEMBERS = {"source_root", "dataset_root", "transfer_root", "private_root"}


# ---------------------------------------------------------------- reading inputs

def _read_json(path, limit=MAXIMUM_INPUT_BYTES):
    resolved = no_alias_path(path, existing=True)
    require(resolved.is_file() and resolved.stat().st_size <= limit, REASON)
    return parse_metadata(resolved.read_bytes(), limit)


def _closed(value, members, optional=()):
    require(type(value) is dict and set(members) <= set(value) and set(value) <= set(members) | set(optional),
            REASON)
    return value


def _text(value):
    require(type(value) is str and bool(value.strip()), REASON)
    return value


def _posix_root(value):
    path = PurePosixPath(_text(value))
    require(path.is_absolute() and ".." not in path.parts, REASON)
    return path


def read_inputs(path):
    """The operator's machine facts for a round (kind `training-run-inputs`), closed and typed."""
    document = _closed(_read_json(path), {"schema", "version", "vm", "runtime", "draw_scores"},
                       {"training_dispatch", "training_prefetch", "development_gate", PHRASE_SPANS_MEMBER})
    require(document["schema"] == schema_value(TRAINING_RUN_INPUTS)
            and document["version"] == TRAINING_RUN_INPUTS.version, REASON)
    for root in _closed(document["vm"], VM_MEMBERS).values():
        _posix_root(root)
    runtime = _closed(document["runtime"], RUNTIME_MEMBERS)
    require(all(type(runtime[key]) is bool for key in
                ("soft_device_placement", "memory_growth", "synchronous_execution",
                 "required_tensor_float_32_execution"))
            and all(type(runtime[key]) is int and runtime[key] >= minimum for key, minimum in
                    (("expected_gpu_count", 1), ("qualification_repeats", 2)))
            and type(runtime["compute_capability"]) is list and len(runtime["compute_capability"]) == 2
            and all(type(part) is int and part >= 0 for part in runtime["compute_capability"]), REASON)
    _text(runtime["tensorflow_version"])
    _text(runtime["effective_keras_version"])
    if "training_dispatch" in document:
        validate_dispatch_policy(document["training_dispatch"])
    if "training_prefetch" in document:
        validate_prefetch_policy(document["training_prefetch"])
    validate_draw_scores(document["draw_scores"])
    if "development_gate" in document:
        _closed(document["development_gate"], GATE_INPUT_MEMBERS)
        _posix_root(document["development_gate"]["sets_path"])
        require(document["development_gate"]["threshold"] == document["draw_scores"]["threshold"],
                "draw_scores_gate_threshold")
    if PHRASE_SPANS_MEMBER in document:
        _closed(document[PHRASE_SPANS_MEMBER], {"path"})
        _posix_root(document[PHRASE_SPANS_MEMBER]["path"])
    return document


def read_observation(path):
    """What `observe` printed on the VM: custody and reader, closed."""
    document = _closed(_read_json(path), {"custody", "reader"})
    custody = _closed(document["custody"], {"boot_id", "uid", "mac", "lease_operation_id", "root"})
    require(type(custody["uid"]) is int, REASON)
    for key in ("boot_id", "mac", "lease_operation_id", "root"):
        _text(custody[key])
    _closed(document["reader"], {"python_version", "numpy_version", "platform"})
    return document


# ---------------------------------------------------------------- the dataset issue configuration

def build_issue_configuration(*, origin, index, background_metadata, registry, producer_manifest,
                              transfer_result, cache_directory, intake_profiles, profile):
    """The `dataset_issue` configuration of a round; every argument is a path (the profile an id)."""
    declaration = _read_json(origin)
    require(type(declaration) is dict and declaration.get("schema") == schema_value(FEATURE_ORIGIN)
            and all(type(declaration.get(member)) is dict for member in ORIGIN_MEMBERS), REASON)
    recorded = _read_json(index)
    require(type(recorded) is dict and type(recorded.get("schema")) is str, REASON)
    stated = _read_json(transfer_result)
    require(type(stated) is dict and type(stated.get("dataset_issue")) is dict
            and type(stated["dataset_issue"].get("transfer")) is dict, REASON)

    def located(path):
        return str(no_alias_path(path, existing=True))

    document = {
        "schema": schema_value(DATASET_ISSUE_CONFIG), "version": DATASET_ISSUE_CONFIG.version,
        "intake": {"profiles": located(intake_profiles), "profile": profile},
        "index": {"path": located(index), "recorded_schema": recorded["schema"]},
        "registry": located(registry), "background_metadata": located(background_metadata),
        "producer_manifest": located(producer_manifest),
        "transfer": stated["dataset_issue"]["transfer"],
        "store": {"cache_directory": str(no_alias_path(cache_directory, existing=True))},
        "origin": {member: declaration[member] for member in ORIGIN_MEMBERS}}
    return validate_issue_config(document)


# ---------------------------------------------------------------- the run configuration

@dataclass(frozen=True)
class Placement:
    """Where the files of a run configuration sit: the VM that trains, or the host that checks."""
    source_root: PurePath
    dataset_root: PurePath
    transfer_root: PurePath
    private_root: PurePath
    gate_sets_path: PurePath | None = None
    phrase_spans_path: PurePath | None = None


def vm_placement(inputs):
    vm = {name: PurePosixPath(inputs["vm"][name]) for name in VM_MEMBERS}
    gate = inputs.get("development_gate")
    spans = inputs.get(PHRASE_SPANS_MEMBER)
    return Placement(**vm, gate_sets_path=PurePosixPath(gate["sets_path"]) if gate else None,
                     phrase_spans_path=PurePosixPath(spans["path"]) if spans else None)


def _issue_members(issue_result):
    """The members of `dataset_issue --apply`'s run_configuration, after an applied run only."""
    require(type(issue_result) is dict and issue_result.get("mode") == "applied"
            and type(issue_result.get("dataset_sha256")) is str
            and type(issue_result.get("run_configuration")) is dict, "run_configuration_issue_result")
    members = issue_result["run_configuration"]
    _closed(members, {"dataset", "cohort", "registry", "background_metadata", "index_intake", "transfer",
                      "feature_origin", "training_identity"})
    require(members["dataset"]["sha256"] == issue_result["dataset_sha256"], "run_configuration_issue_result")
    return members


def _name(binding):
    """File name inside the dataset directory of a path the issue stated."""
    return Path(binding["path"]).name


@dataclass(frozen=True)
class RoundFacts:
    """What a run configuration states independently of where its files sit."""
    members: dict
    index: dict
    identity: dict
    intake: dict
    classifier_sha256: str
    classifier_profile: PurePosixPath
    analytic_fixture: PurePosixPath
    selection: PurePosixPath
    sampler_and_schedule: dict
    observation: dict
    runtime: dict
    run: str
    fit_authorized: bool
    optional: dict
    draw_scores: dict
    resume: dict | None = None
    pulled: bool = False
    phrase_spans_sha256: str | None = None


def _admit_gate_sets(path, warmup_steps):
    """The sets document the run binds is a well-formed one for this wake rule, read where the trainer will read it.

    Its arrays are not opened here (they are on the training machine); the trainer authenticates each one.
    """
    document = _read_json(path)
    validate_sets_document(document, warmup_steps=warmup_steps)
    _posix_root(document["store_root"])


def _phrase_spans_sha256(settings, phrase_spans, inputs, members):
    """The sha256 of the phrase spans document the run binds, or None for a sampler without a phrase-end band.

    The document comes with the band and only with it, with its path on the VM in `INPUTS`, and must be of the
    dataset's producer manifest (`phrase_end_band spans` wrote it from that manifest and the issued index).
    """
    banded = SHARES_MEMBER in settings["sampler"]
    require(banded == (phrase_spans is not None) == (PHRASE_SPANS_MEMBER in inputs), PHRASE_SPANS_REASON)
    if not banded:
        return None
    path = no_alias_path(phrase_spans, existing=True)
    document = validate_phrase_spans(_read_json(path))
    require(document["producer_manifest_sha256"] == members["training_identity"]["producer_manifest_sha256"],
            MANIFEST_BINDING_REASON)
    return file_digest(path)


def _require_pull_custody(pull_receipt, custody, inputs, members, index):
    """The host copy of the VM's pull receipt gives custody of this dataset below the VM's transfer root."""
    path = no_alias_path(pull_receipt, existing=True)
    require(path.stat().st_size <= MAXIMUM_INPUT_BYTES, REASON)
    fault = pull_custody_fault(path.read_bytes(), operation_id=custody["lease_operation_id"],
                               root=PurePosixPath(inputs["vm"]["transfer_root"]),
                               dataset_sha256=members["dataset"]["sha256"], rows=index["rows"])
    require(fault is None, PULL_RECEIPT_REFUSALS.get(fault))


def _checkout_file(path, host_source_root):
    """A file of the checkout the VM runs, as a path relative to its root (the VM has the same tree)."""
    file = no_alias_path(path, existing=True)
    root = Path(host_source_root).resolve()
    require(file.is_relative_to(root), REASON)
    return PurePosixPath(file.relative_to(root).as_posix())


def _head_files(head, host_source_root):
    """The head profile and the analytic fixture the run binds, relative to the checkout, checked as a pair.

    `head` is None (the packaged dense pair) or `{"profile": path, "analytic_fixture": path}` inside the checkout.
    The trainer's start qualification expands the fixture's weights for the profile's architecture and shapes, so
    a named fixture written for another profile is refused here, before anything is written.
    """
    root = Path(host_source_root)
    if head is None:
        return (HeadProfile.load(root / CLASSIFIER_FILE), PurePosixPath(CLASSIFIER_FILE),
                PurePosixPath(ANALYTIC_FIXTURE_FILE))
    require(type(head) is dict and set(head) == {"profile", "analytic_fixture"}, HEAD_REASON)
    profile = _checkout_file(head["profile"], host_source_root)
    fixture = _checkout_file(head["analytic_fixture"], host_source_root)
    try:
        loaded = HeadProfile.load(root / profile)
        document = _read_json(root / fixture)
        require(isinstance(document, dict) and document.get("purpose") == loaded.document["artifact_purpose"],
                HEAD_REASON)
        fixture_values(loaded, document)
    except (ContractError, IntakeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise IntakeError(HEAD_REASON) from error
    return loaded, profile, fixture


def collect_facts(*, issue_result, inputs, observation, settings, run, selection, fit_authorized,
                  gate_epochs=None, gate_sets=None, resume=None, pull_receipt=None, head=None, phrase_spans=None,
                  host_source_root=REPOSITORY_ROOT):
    """Read the dataset the issue wrote and state everything the run configuration derives from it.

    `head` names another head profile and its analytic fixture (see `_head_files`); None binds the packaged pair.
    `resume` is `{"run": parent run name, "epoch": epochs the parent finished}`; only a fit-authorized run resumes.
    `pull_receipt` is the host copy of the receipt of the artifact store pull that wrote the VM's transfer root;
    without it the custody is the store transfer's, whose receipt the dataset holds. `phrase_spans` is the host copy
    of the phrase spans document a sampler with a phrase-end band needs (see `_phrase_spans_sha256`).
    """
    require(resume is None or (fit_authorized and type(resume) is dict and set(resume) == {"run", "epoch"}
                               and type(resume["run"]) is str and bool(resume["run"].strip())
                               and type(resume["epoch"]) is int), "run_configuration_resume")
    members = _issue_members(issue_result)
    settings = settings if resume is None else _resume_settings(settings, run, resume["run"])
    dataset = Path(members["dataset"]["root"])
    host = lambda binding: dataset / _name(binding)
    profile_id = members["index_intake"]["profile"]
    profile = load_profile(Path(host_source_root) / PROFILES_FILE, profile_id)
    index = _read_json(host(members["cohort"]))
    entries = _read_json(host(members["registry"]))["entries"]
    backgrounds = _read_json(host(members["background_metadata"]))
    selection_file = _checkout_file(selection, host_source_root)
    selection_bytes = (Path(host_source_root).resolve() / selection_file).read_bytes()
    selected = validate_dataset_selection(parse_metadata(selection_bytes, MAXIMUM_INPUT_BYTES))
    cohort_ids = selected_cohort_ids(index, entries, backgrounds, profile, selected)
    identity = {**members["training_identity"], "cohort_sha256": digest(cohort_ids)}
    custody = observation["custody"]
    if pull_receipt is None:
        receipt = _read_json(host(members["transfer"]["receipt"]))
        require(custody["lease_operation_id"] == receipt.get("operation_id"), "run_configuration_lease")
    require(PurePosixPath(custody["root"]) == PurePosixPath(inputs["vm"]["transfer_root"]),
            "run_configuration_custody_root")
    if pull_receipt is not None:
        _require_pull_custody(pull_receipt, custody, inputs, members, index)
    optional = {key: inputs[key] for key in ("training_dispatch", "training_prefetch") if key in inputs}
    require((gate_epochs is None) == (gate_sets is None), "run_configuration_gate")
    if gate_sets is not None:
        require("development_gate" in inputs, "run_configuration_gate")
        _admit_gate_sets(gate_sets, inputs["development_gate"]["warmup_steps"])
        optional["development_gate"] = {
            "schema": schema_value(DEVELOPMENT_GATE), "epochs": list(gate_epochs),
            **{key: inputs["development_gate"][key] for key in ("threshold", "warmup_steps", "cooldown_samples")},
            "sets": {"sha256": file_digest(no_alias_path(gate_sets, existing=True))}}
    classifier, classifier_profile, analytic_fixture = _head_files(head, host_source_root)
    phrase_spans_sha256 = _phrase_spans_sha256(settings, phrase_spans, inputs, members)
    return RoundFacts(
        members=members, index=index, identity=identity,
        intake={"profile": profile_id, "profile_sha256": profile.fingerprint},
        classifier_sha256=classifier.classifier_profile_sha256,
        classifier_profile=classifier_profile, analytic_fixture=analytic_fixture,
        selection=selection_file,
        sampler_and_schedule=run_members(settings, run), observation=observation,
        runtime=inputs["runtime"], run=run, fit_authorized=fit_authorized, optional=optional,
        draw_scores=inputs["draw_scores"], resume=resume, pulled=pull_receipt is not None,
        phrase_spans_sha256=phrase_spans_sha256)


def render(facts, placement, *, gate_sets_path=None, phrase_spans_path=None):
    """The run configuration with its files at `placement`."""
    members = facts.members
    source = placement.source_root
    dataset = placement.dataset_root

    def located(key):
        return {"path": str(dataset / _name(members[key]))}

    def repository(relative):
        return {"path": str(source / relative)}

    cohort = located("cohort")
    name = facts.run
    if facts.resume is not None:
        name = RESUME_RUN_TEMPLATE.format(parent=facts.resume["run"], epoch=facts.resume["epoch"])
    parent = placement.private_root / name
    custody = {**facts.observation["custody"], "root": str(placement.transfer_root)}
    config = {
        "schema": schema_value(ISSUED_TRAINING_CONFIG), "purpose": "personal_training",
        "fit_authorized": facts.fit_authorized, "source": {"root": str(source)},
        "intake": {"profiles": repository(PROFILES_FILE), **facts.intake},
        "index_intake": {"profiles": {"path": str(dataset / _name(members["index_intake"]["profiles"]))},
                         "profile": members["index_intake"]["profile"],
                         "profile_sha256": members["index_intake"]["profile_sha256"]},
        "classifier": {"profile": repository(facts.classifier_profile), "profile_sha256": facts.classifier_sha256},
        "dataset_selection": repository(facts.selection),
        "dataset": {"root": str(dataset), "sha256": members["dataset"]["sha256"]},
        "cohort": cohort, "registry": located("registry"), "background_metadata": located("background_metadata"),
        "feature_origin": located("feature_origin"),
        "transfer": {"root": str(placement.transfer_root), "custody": custody,
                     **{role: {"path": str(dataset / _name(members["transfer"][role]))}
                        for role in TRANSFER_DOCUMENTS}},
        "origin": facts.index["origin"],
        "runtime": {**facts.runtime, "analytic_fixture": repository(facts.analytic_fixture)},
        "limits": dict(transferred.SAMPLE_LIMITS), "reader": facts.observation["reader"],
        **facts.sampler_and_schedule,
        "paths": {"private_parent": str(parent), "output": str(parent / OUTPUT_DIRECTORY),
                  "cache": str(parent / CACHE_PLACEHOLDER), "fit_reservation": str(parent / FIT_RESERVATION_FILE)},
        "storage": {**STORAGE, "view": dict(cohort)}, "qualification": dict(QUALIFICATION),
        "training_identity": facts.identity, "draw_scores": dict(facts.draw_scores)}
    if facts.pulled:
        config["transfer"]["pull_receipt"] = {"path": str(pull_receipt_path(placement.transfer_root))}
    if facts.phrase_spans_sha256 is not None:
        config[PHRASE_SPANS_MEMBER] = {"path": str(phrase_spans_path or placement.phrase_spans_path),
                                       "sha256": facts.phrase_spans_sha256}
    for key, value in facts.optional.items():
        config[key] = json.loads(json.dumps(value))
    if facts.resume is not None:
        earlier = placement.private_root / facts.resume["run"] / OUTPUT_DIRECTORY
        config["resume"] = {
            "run": facts.resume["run"], "epoch": facts.resume["epoch"],
            "checkpoint": {"path": str(earlier / epoch_checkpoint_name(facts.resume["epoch"]))},
            "optimizer_state": {"path": str(earlier / optimizer_state_name(facts.resume["epoch"]))}}
    if "development_gate" in config:
        config["development_gate"]["sets"]["path"] = str(gate_sets_path or placement.gate_sets_path)
        validate_gate_policy(config["development_gate"], run_epochs=config["schedule"]["epochs"])
    return config


def check_on_host(config):
    """The route's metadata admission of the configuration spelled with host paths; no store, no model."""
    plan = admit_issued_training_metadata(load_issued_training_metadata(config))
    report = plan.report
    band = {key: report[key] for key in ("phrase_end_band_probabilities",) if key in report}
    return {"admitted_records": report["admitted_records"], "selected_records": report["selected_records"],
            "batches_per_epoch": report["batches_per_epoch"], "class_probabilities": report["class_probabilities"],
            "negative_category_probabilities": report.get("negative_category_probabilities"), **band}


def _checked(facts, host, vm, *, gate_sets, phrase_spans=None):
    """The VM spelling of a configuration, with the route's metadata admission of its host spelling."""
    return render(facts, vm), check_on_host(render(facts, host, gate_sets_path=gate_sets,
                                                   phrase_spans_path=phrase_spans))


def _write_new(output, config):
    output = Path(output)
    require(output.is_absolute() and output.parent.is_dir(), REASON)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=1)
        stream.write("\n")


def _summary(output, facts, config, admission):
    return {"output": str(output), "run": Path(config["paths"]["private_parent"]).name, "fit_authorized": facts.fit_authorized,
            "epochs": config["schedule"]["epochs"], "private_parent": config["paths"]["private_parent"],
            "host_admission": admission, **({} if facts.resume is None else {"resume": config["resume"]})}


def write_run_configuration(output, *, host, **arguments):
    """Check a configuration on the host, then write the VM spelling into a new file."""
    facts = collect_facts(**arguments, host_source_root=host.source_root)
    config, admission = _checked(facts, host, vm_placement(arguments["inputs"]), gate_sets=arguments.get("gate_sets"),
                                 phrase_spans=arguments.get("phrase_spans"))
    _write_new(output, config)
    return _summary(output, facts, config, admission)


def seed_run_name(run, seed):
    """The run name of one seed of a sequence."""
    return f"{run}{SEED_RUN_INFIX}{seed}"


def _seed_settings(settings, run, name, seed):
    """Settings whose only run is `name`: the named run's epochs, drawing with `seed`."""
    derived = deepcopy(settings)
    derived["sampler"]["seed"] = seed
    derived["runs"] = {name: {"epochs": settings["runs"][run]["epochs"]}}
    return derived


def _resume_settings(settings, run, parent):
    """The settings the parent run was configured with, so a resume draws with the parent's seed.

    A run that lists `seeds` is a sequence: its parents are the `<run>-seed-<n>` runs `seed-configs` wrote, and the
    resume takes seed n through the same derivation (`_seed_settings`). Any other parent of such a run has no seed
    in the settings and is refused. A run without `seeds` draws with the settings' own seed, as before.
    The trainer still refuses a checkpoint whose seed is not the one drawn here.
    """
    run_seeds(settings, run)  # validates the settings and the run name
    if "seeds" not in settings["runs"][run]:
        return settings
    by_name = {seed_run_name(run, seed): seed for seed in settings["runs"][run]["seeds"]}
    require(parent in by_name, "run_configuration_resume_parent")
    return _seed_settings(settings, run, run, by_name[parent])


def write_seed_configurations(output_directory, *, host, **arguments):
    """One run configuration per seed of `run`, each in a new file `<run>-seed-<n>.json` of `output_directory`.

    Everything is read and checked on the host before the first file is written, and no file is replaced.
    The configurations differ in the seed and in the run name, which names the private parent and so the output
    directory, the cache placeholder and the fit reservation: no two seeds share a directory.
    """
    directory = Path(output_directory)
    require(directory.is_absolute() and directory.is_dir(), REASON)
    settings, run = arguments["settings"], arguments["run"]
    seeds = run_seeds(settings, run)
    names = {seed: seed_run_name(run, seed) for seed in seeds}
    files = {seed: directory / f"{name}.json" for seed, name in names.items()}
    require(not any(path.exists() for path in files.values()), REASON)
    facts = collect_facts(**arguments, host_source_root=host.source_root)
    vm = vm_placement(arguments["inputs"])
    prepared = {}
    for seed, name in names.items():
        seeded = replace(facts, run=name,
                         sampler_and_schedule=run_members(_seed_settings(settings, run, name, seed), name))
        prepared[seed] = (seeded, *_checked(seeded, host, vm, gate_sets=arguments.get("gate_sets"),
                                            phrase_spans=arguments.get("phrase_spans")))
    for seed, (seeded, config, admission) in prepared.items():
        _write_new(files[seed], config)
    return {"run": run, "seeds": seeds,
            "configurations": [{"seed": seed, **_summary(files[seed], seeded, config, admission)}
                               for seed, (seeded, config, admission) in prepared.items()]}


# ---------------------------------------------------------------- the observation on the VM

def observe(*, transfer_root, mac, lease_operation_id):
    """Custody and reader as the plan check will observe them; Linux only (the route's own function)."""
    expected = {"mac": mac, "lease_operation_id": lease_operation_id}
    plan = SimpleNamespace(config_json=json.dumps({
        "transfer": {"root": transfer_root, "custody": expected},
        "limits": {"metadata_bytes": transferred.SAMPLE_MAXIMUM_METADATA_BYTES}}))
    return {"custody": transferred.observe_custody(plan), "reader": reader_observation()}


# ---------------------------------------------------------------- command line

def _add_run_arguments(run):
    run.add_argument("--issue-result", type=Path, required=True, help="stdout of dataset_issue --apply")
    run.add_argument("--inputs", type=Path, required=True, help="machine facts (kind training-run-inputs)")
    run.add_argument("--observation", type=Path, required=True, help="stdout of observe, run on the VM")
    run.add_argument("--run", required=True, help="run name in the sampler settings")
    run.add_argument("--sampler", type=Path, help="sampler settings file (an experiment keeps its own, outside the "
                     "repository); default: the tracked, owner-accepted manifests/training-sampler.json")
    run.add_argument("--selection", type=Path, required=True, help="dataset selection file inside the checkout")
    run.add_argument("--host-transfer-root", type=Path, required=True,
                     help="existing host directory outside the dataset (metadata check only)")
    run.add_argument("--pull-receipt", type=Path, help="host copy of <transfer root>/pull-receipt.json, written by "
                     "the artifact store pull on the VM; the lease is then that pull's operation id")
    run.add_argument("--fit-authorized", action="store_true", help="state fit_authorized true (default false)")
    run.add_argument("--gate-epochs", type=int, nargs="+", help="epochs after which the development gate runs")
    run.add_argument("--gate-sets", type=Path, help="development gate sets document (host copy)")
    run.add_argument("--classifier-profile", type=Path, help="head profile file inside the checkout (with "
                     "--analytic-fixture); default: the packaged prepared_runtime/manifests/classifier.json")
    run.add_argument("--analytic-fixture", type=Path, help="the start qualification's analytic fixture of that "
                     "profile, inside the checkout; default: the packaged tests/fixtures/head-analytic.json")
    run.add_argument("--phrase-spans", type=Path, help="host copy of the phrase spans document (phrase_end_band "
                     "spans); required exactly when the sampler settings state phrase_end_band_shares")


def _command_line():
    parser = argparse.ArgumentParser(prog="issued-run-configuration", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    issue = commands.add_parser("issue-config", help="write the dataset_issue configuration")
    for name in ("origin", "index", "background-metadata", "registry", "producer-manifest", "transfer-result",
                 "cache-directory", "intake-profiles", "output"):
        issue.add_argument("--" + name, type=Path, required=True)
    issue.add_argument("--profile", required=True)
    run = commands.add_parser("run-config", help="write the run configuration")
    _add_run_arguments(run)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--resume", metavar="PARENT_RUN", help="continue this earlier run (needs --resume-epoch and "
                     "--fit-authorized); the new run is named <PARENT_RUN>-resume-<epoch>")
    run.add_argument("--resume-epoch", type=int, help="epochs PARENT_RUN finished; its checkpoint of that epoch is used")
    seeds = commands.add_parser("seed-configs", help="write one run configuration per seed of the run")
    _add_run_arguments(seeds)
    seeds.add_argument("--output-directory", type=Path, required=True,
                       help="existing directory for <run>-seed-<n>.json; each seed's private parent is "
                            "<private root>/<run>-seed-<n>")
    watch = commands.add_parser("observe", help="print custody and reader (on the training VM)")
    watch.add_argument("--transfer-root", required=True)
    watch.add_argument("--mac", required=True)
    watch.add_argument("--lease-operation-id", required=True)
    return parser


def _sampler_settings(path):
    """The tracked settings, or the file named on the command line (read here; the VM never sees it)."""
    return load_sampler_settings() if path is None else load_sampler_settings(no_alias_path(path, existing=True))


def main(argv=None):
    arguments = _command_line().parse_args(argv)
    try:
        if arguments.command == "observe":
            result = observe(transfer_root=arguments.transfer_root, mac=arguments.mac,
                             lease_operation_id=arguments.lease_operation_id)
        elif arguments.command == "issue-config":
            document = build_issue_configuration(
                origin=arguments.origin, index=arguments.index, background_metadata=arguments.background_metadata,
                registry=arguments.registry, producer_manifest=arguments.producer_manifest,
                transfer_result=arguments.transfer_result, cache_directory=arguments.cache_directory,
                intake_profiles=arguments.intake_profiles, profile=arguments.profile)
            with arguments.output.open("x", encoding="utf-8") as stream:
                json.dump(document, stream, indent=1)
                stream.write("\n")
            result = {"output": str(arguments.output)}
        else:
            seeded = arguments.command == "seed-configs"
            resume = None
            if not seeded:
                require((arguments.resume is None) == (arguments.resume_epoch is None), "run_configuration_resume")
                if arguments.resume is not None:
                    resume = {"run": arguments.resume, "epoch": arguments.resume_epoch}
            require((arguments.classifier_profile is None) == (arguments.analytic_fixture is None), HEAD_REASON)
            head = None if arguments.classifier_profile is None else {
                "profile": arguments.classifier_profile, "analytic_fixture": arguments.analytic_fixture}
            inputs = read_inputs(arguments.inputs)
            issue_result = _read_json(arguments.issue_result)
            destination = arguments.output_directory if seeded else arguments.output
            host = Placement(source_root=REPOSITORY_ROOT,
                             dataset_root=Path(_issue_members(issue_result)["dataset"]["root"]),
                             transfer_root=no_alias_path(arguments.host_transfer_root, existing=True),
                             private_root=destination if seeded else Path(destination).parent)
            write = write_seed_configurations if seeded else write_run_configuration
            result = write(
                destination, host=host, issue_result=issue_result, inputs=inputs,
                observation=read_observation(arguments.observation), settings=_sampler_settings(arguments.sampler),
                run=arguments.run, selection=arguments.selection, fit_authorized=arguments.fit_authorized,
                gate_epochs=arguments.gate_epochs, gate_sets=arguments.gate_sets,
                resume=resume, pull_receipt=arguments.pull_receipt, head=head, phrase_spans=arguments.phrase_spans)
    except (IntakeError, OSError) as error:
        notes = "".join(f" [{note}]" for note in getattr(error, "__notes__", ()))
        print(f"run configuration refused: {error}{notes}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
