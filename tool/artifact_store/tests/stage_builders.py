"""Stage directories as the pipeline writes them: a rendered set, an extraction, an issued dataset, a model package.

The members and file layouts are copied from what the renderer, the store producer, the dataset issue, the
head export and the training run write; no stage code produces them here. Each builder makes one valid
directory, and a test changes one thing in it. ``Chain`` joins them: two source sets, the set rendered from
them, its feature store, the dataset issued from that store and the model trained on it.
"""

import hashlib
import json
from pathlib import Path
import shutil

from tool.personal_wake_word.intake.profile import load_profile

from store_support import public_set, sha256, write_json, write_wav

INTAKE_PROFILES = Path(__file__).resolve().parents[2] / "personal_wake_word" / "intake" / "profiles.json"
INTAKE_PROFILE = "history_train"
MEL_PIN = "96fa0adccb6e8cf95cb14465409a1a2898ee4a96a85bb9ed3c7eb0e68bf163e8"
EMBEDDING_PIN = "c0aea21eb84a4ce90a08c870da41b7a7173b45269e6a3207c71d67c40f3a59d8"
PROJECTION = "per_hop_float32"
# The row members of the row digest that the issued index records; ``split`` is the registry's.
INDEX_ROW_MEMBERS = ("id", "label", "prepared_pcm_sha256", "eligible_ends", "indices", "group")


def canonical(value) -> str:
    """The sha256 of the canonical JSON the pipeline hashes: sorted keys, no spaces, UTF-8."""
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def name_digest(text) -> str:
    return sha256(str(text).encode("utf-8"))


def read_json(path) -> dict:
    return json.loads(Path(path).read_bytes())


def change_json(path, change):
    """Apply ``change`` to a JSON document in place."""
    document = read_json(path)
    change(document)
    write_json(Path(path), document)


def binding(file, **changes) -> dict:
    """The record of a file: its path, size and sha256."""
    content = Path(file).read_bytes()
    return {"path": str(file), "bytes": len(content), "sha256": sha256(content), **changes}


# ---------------------------------------------------------------------------- source sets

def wav_directory(directory: Path, seeds, **audio) -> Path:
    """A plain directory of recordings: WAV files and no records."""
    for seed in seeds:
        write_wav(directory / f"{seed}.wav", str(seed), **audio)
    return directory


def wav_files(directory: Path) -> list:
    return sorted(directory.rglob("*.wav"))


# ---------------------------------------------------------------------------- the rendered set

VARIANTS = ("clean", "mixed", "negative")


def rendered_set(root: Path, sources, *, rows=4, selection="selection", prefix="row", base=None) -> Path:
    """A ``dataset_batch`` output rendered from the files ``sources``; with the rendered set ``base``, its part
    of an extension: the rows it adds, the record of the extension and the ledger the completion record binds."""
    items, journals = [], []
    root.mkdir(parents=True, exist_ok=True)
    for number in range(rows):
        identifier = f"{prefix}-{number}"
        variant = VARIANTS[number % len(VARIANTS)]
        name = name_digest(identifier)
        audio = root / "audio" / variant / f"{name}.wav"
        write_wav(audio, f"{selection}:{identifier}")
        prepared = binding(audio, frames=64)
        items.append({"id": identifier, "variant": variant, "prepared_object": prepared})
        journal = root / "journal" / f"{name}.json"
        journal.parent.mkdir(parents=True, exist_ok=True)
        write_json(journal, {"id": identifier, "sha256": prepared["sha256"]})
        journals.append(binding(journal, path=f"journal/{name}.json"))
    journals.sort(key=lambda item: item["path"])
    plan = name_digest(f"plan:{selection}")
    counts = {variant: sum(item["variant"] == variant for item in items) for variant in VARIANTS}
    counts["total"] = rows
    write_json(root / "plan.json", {"identity": plan, "counts": counts})
    envelope = {
        "schema": "dataset-preparation-manifest",
        "selection": {"manifest_sha256": name_digest(selection), "items": items},
        "source_excluded": [],
        "source_bindings": {"sources": [binding(path) for path in sources], "authority": [], "code": [],
                            "source_config": {}, "selection_profile": {}, "input_profile": {}},
        "plan_sha256": plan, "status": "prepared_not_admitted", "train_admitted": False}
    if base is not None:
        envelope["extension"] = {"base": part_binding(base), "rules_sha256": name_digest("rules"),
                                 "delta": {"clips": rows, "rows": rows}, "reused": {"clips": 3, "rows": 4}}
    write_json(root / "manifest.json", envelope)
    completion = {"identity": plan, "counts": counts, "manifest": binding(root / "manifest.json"),
                  "journal_sha256": canonical(journals)}
    if base is not None:
        header = {"schema": "dataset-row-ledger", "version": 1, "rows": rows}
        lines = [header, *({"id": item["id"]} for item in items)]
        (root / LEDGER_FILE).write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        completion["ledger"] = {key: binding(root / LEDGER_FILE)[key] for key in ("sha256", "bytes")}
    write_json(root / "completion.json", completion)
    return root


LEDGER_FILE = "ledger.jsonl"


def part_binding(base: Path) -> dict:
    """What a part records of the rendered set it extends: its plan identity and the digests of its documents."""
    def content(name):
        return {key: binding(base / name)[key] for key in ("sha256", "bytes")}

    completion = read_json(base / "completion.json")
    return {"root": str(base), "identity": completion["identity"], "rows": completion["counts"]["total"],
            "completion": content("completion.json"), "manifest": content("manifest.json"),
            "ledger": {"path": str(base / LEDGER_FILE), "sha256": name_digest("ledger"), "bytes": 1}}


# ---------------------------------------------------------------------------- the feature store

def intake_profile():
    return load_profile(INTAKE_PROFILES, INTAKE_PROFILE)


def row_group(identifier) -> dict:
    occasion = {"authority": "declared", "id": f"occasion-{identifier}", "recording_date": None}
    return {"row_id": identifier, "base_id": f"clip-{identifier}", "view": "clean", "occasion": occasion,
            "lineage": [f"clip-{identifier}"],
            "sources": {"foreground_source": {"base_id": f"clip-{identifier}", "occasion": occasion, "view": "clean"}}}


def index_row(store: Path, identifier, selection, number) -> dict:
    """One record of an extraction: its pair of files in ``store``, named by a key that follows from the row."""
    key = name_digest(f"{selection}:{identifier}")
    row = {"id": identifier, "row_sha256": name_digest(f"source-{identifier}"), "label": number % 2,
           "indices": [1, 2], "eligible_ends": [2560, 3840], "group": row_group(identifier), "cache_key": key,
           "prepared_pcm_sha256": name_digest(f"pcm-{identifier}")}
    for role, suffix in (("array", "npy"), ("receipt", "json")):
        path = store / f"{key}.{suffix}"
        path.write_bytes(f"{role} of {identifier} of {selection}".encode())
        row[role] = {"relative": f"store/{path.name}", "source_path": str(path),
                     "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes())}
    return row


def extraction(root: Path, rendered: Path, *, rows=3, version=2) -> Path:
    """The directory of one extraction: the pair of files per record and the two documents beside them."""
    selection = read_json(rendered / "manifest.json")["selection"]["manifest_sha256"]
    profile = intake_profile()
    store = root / "store"
    store.mkdir(parents=True)
    models = {"embedding": {"sha256": EMBEDDING_PIN}, "mel": {"sha256": MEL_PIN}}
    index_rows = [index_row(store, f"row-{number}", selection, number) for number in range(rows)]
    implementation = {"storage_projection": PROJECTION if version == 2 else "eligible_packed_float32"}
    pinned = {"kind": "original_cpu_mel_litert_gpu_embedding", "models": models}
    origin = {"backend": {"kind": pinned["kind"], "precision": "float32"}, "manifest_sha256": selection,
              "registry_sha256": name_digest("registry"), "authority_sha256": name_digest("authority"),
              "receipt_identity": {"extraction_profile_sha256": name_digest("projection"),
                                   "full_profile_sha256": profile.fingerprint,
                                   "runtime_identity": {"python": "3.12"}, "implementation": implementation,
                                   "qualification_backend_identity": pinned, "qualification_intake_bindings": {}}}
    layout = {"layout": {"projection": PROJECTION, "dtype": "float32", "hop_dimensions": 96,
                         "window_hops": 25}} if version == 2 else {}
    documents = root / "extraction-documents"
    documents.mkdir()
    write_json(documents / "extraction-handoff.json", {
        "kind": "extraction-handoff", "version": version, "origin": origin,
        "store": {"directory": str(store), "pair_files": 2 * rows, **layout},
        "extraction": {"records": rows}, "rows": index_rows})
    write_json(documents / "feature-origin.json", {
        "schema": "feature-origin", "version": 1, "backend_kind": pinned["kind"], "models": models,
        "runtime_identity": {"python": "3.12"},
        "receipt_spellings": {"receipt_schema": "feature-row-cache", "identity_schema": "feature-object-identity"},
        "profile_projection": {"identity": INTAKE_PROFILE},
        "handoff": {"path": str(documents / "extraction-handoff.json"),
                    "sha256": sha256((documents / "extraction-handoff.json").read_bytes())},
        "evidence": {"max_abs_embedding_difference": 0.00001, "paired_hops": 1, "input": "qualification",
                     "source": {"path": "/private/qualification.json", "sha256": name_digest("qualification")}}})
    return root


def extended_extraction(root: Path, base: Path, part: Path, *, rows=2, prefix="delta", change=None) -> Path:
    """The extraction of the union of a base extraction and a part: the base's pair files and records untouched, the
    pairs of the part's rows added. ``change(handoff, declaration)`` may alter the two documents before they are written."""
    shutil.copytree(base, root)
    documents = root / "extraction-documents"
    handoff, declaration = (read_json(documents / name) for name in ("extraction-handoff.json", "feature-origin.json"))
    selection = read_json(part / "manifest.json")["selection"]["manifest_sha256"]
    handoff["rows"] += [index_row(root / "store", f"{prefix}-{number}", selection, number) for number in range(rows)]
    handoff["store"]["pair_files"] = 2 * len(handoff["rows"])
    handoff["extraction"]["records"] = len(handoff["rows"])
    # The union is extracted from composed documents, whose selection is neither the base's nor the part's.
    handoff["origin"]["manifest_sha256"] = name_digest(f"composed:{handoff['origin']['manifest_sha256']}:{selection}")
    if change is not None:
        change(handoff, declaration)
    write_json(documents / "extraction-handoff.json", handoff)
    declaration["handoff"]["sha256"] = sha256((documents / "extraction-handoff.json").read_bytes())
    write_json(documents / "feature-origin.json", declaration)
    return root


# ---------------------------------------------------------------------------- the issued dataset

def directory_digest(root: Path) -> str:
    """``dataset.sha256``: the sha256 over the lines ``<relative path> NUL <file sha256> LF`` in path order."""
    lines = sorted((path.relative_to(root).as_posix(), sha256(path.read_bytes()))
                   for path in root.rglob("*") if path.is_file())
    return sha256(b"".join(name.encode("utf-8") + b"\0" + digest.encode("ascii") + b"\n"
                           for name, digest in lines))


def issued_dataset(root: Path, extracted: Path) -> Path:
    """The dataset directory issued from the extraction at ``extracted``."""
    handoff = read_json(extracted / "extraction-documents" / "extraction-handoff.json")
    root.mkdir(parents=True)
    rows = [dict(row) for row in handoff["rows"]]
    write_json(root / "index.json", {"schema": "transferred-sampling-index", "origin": handoff["origin"],
                                     "rows": rows})
    write_json(root / "registry.json", {"schema": "train-partition-registry", "entries": [
        {"identities": [row["id"], row["group"]["base_id"]], "split": "train", "provider": "piper",
         "voice": "voice", "role": "positive" if row["label"] else "negative", "ancestors": [], "occasions": []}
        for row in rows]})
    (root / "index-intake-profiles.json").write_bytes(INTAKE_PROFILES.read_bytes())
    (root / "feature-origin.json").write_bytes(
        (extracted / "extraction-documents" / "feature-origin.json").read_bytes())
    for name in ("background-metadata.json", "transfer-receipt.json", "transfer-lock.json",
                 "transfer-locators.json", "transfer-inventory.json", "transfer-readback.json",
                 "training_record_identities.json"):
        write_json(root / name, {"document": name})
    return root


# ---------------------------------------------------------------------------- the model package

CHECKPOINT = "personal-unaccepted-weights.npz"
RUN_RECORD = "training-run-record.json"
RUNTIME_MANIFEST = "personal_wake_word_runtime.json"
GATE_RESULT = "development-gate-epoch-2.json"
GATE_SCORES = "development-gate-scores-epoch-2.json"


def model_package(root: Path, dataset_sha256: str, *, runtime=None, checkpoint=b"checkpoint of epoch two",
                  classifier=b"classifier", windows=41, mel=b"mel frontend", embedding=b"embedding frontend",
                  record=True) -> tuple:
    """A head export directory and the output directory of the run it was exported from."""
    export, run = root / "export", root / "run"
    export.mkdir(parents=True)
    run.mkdir()
    (export / "classifier.tflite").write_bytes(classifier)
    (export / "melspectrogram.tflite").write_bytes(mel)
    (export / "embedding_model.tflite").write_bytes(embedding)
    write_json(export / "classifier-export.json", {
        "kind": "spc-head-export", "version": 1, "profile_id": "personal-head",
        "classifier_profile_sha256": name_digest("head profile"), "checkpoint_kind": "personal-unaccepted",
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_members": {"dataset_sha256": dataset_sha256, "optimizer_updates": 20},
        "model_file": "classifier.tflite", "model_sha256": sha256(classifier),
        "input_shape": [1, windows, 96], "output_shape": [1, 1]})
    write_json(export / RUNTIME_MANIFEST, {
        "schema": "personal-wake-word-runtime", "version": 2, "modelVersion": "head",
        "melAsset": "assets/models/personal/melspectrogram.tflite",
        "embeddingAsset": "assets/models/personal/embedding_model.tflite",
        "classifierAsset": "assets/models/personal/classifier.tflite",
        "threshold": 0.6, "warmupSteps": 5, "cooldownSamples": 32000, **(runtime or {})})
    earlier = b"checkpoint of epoch one"
    (run / "personal-unaccepted-weights-epoch-01.npz").write_bytes(earlier)
    (run / "personal-unaccepted-weights-epoch-02.npz").write_bytes(checkpoint)
    (run / CHECKPOINT).write_bytes(checkpoint)
    write_json(run / GATE_RESULT, {"schema": "development-gate-result", "version": 3})
    write_json(run / GATE_SCORES, {"schema": "development-gate-scores", "version": 1})
    if record:
        write_json(run / RUN_RECORD, {
            "kind": "training-run-record", "version": 2, "dataset_sha256": dataset_sha256,
            "epochs": [
                {"epoch": 1, "checkpoint": {"file": "personal-unaccepted-weights-epoch-01.npz",
                                            "sha256": sha256(earlier)}, "gate": None},
                {"epoch": 2, "checkpoint": {"file": "personal-unaccepted-weights-epoch-02.npz",
                                            "sha256": sha256(checkpoint)},
                 "gate": {"result_file": GATE_RESULT, "result_sha256": sha256((run / GATE_RESULT).read_bytes()),
                          "scores_file": GATE_SCORES, "scores_sha256": sha256((run / GATE_SCORES).read_bytes())}}],
            "final_checkpoint": {"file": CHECKPOINT, "sha256": sha256(checkpoint)}})
    # What neither directory contributes to the package.
    (export / "NOTE.txt").write_text("a note", encoding="utf-8")
    write_json(run / "start-result.json", {"purpose": "personal_training"})
    return export, run


# ---------------------------------------------------------------------------- the chain

class Chain:
    """The stage directories of one chain below ``root``, each made from the one before it."""

    def __init__(self, root: Path):
        self.fleurs = public_set(root / "fleurs", ["fleurs-a", "fleurs-b"])
        self.recordings = wav_directory(root / "owner", ["owner-a", "owner-b"])
        self.rendered = rendered_set(root / "render", wav_files(self.fleurs) + wav_files(self.recordings))
        self.extraction = extraction(root / "extraction", self.rendered)
        self.dataset = issued_dataset(root / "dataset", self.extraction)
        self.dataset_sha256 = directory_digest(self.dataset)
        self.export, self.run = model_package(root / "model", self.dataset_sha256)

    def push_source_sets(self, workspace) -> list:
        return [workspace.pushed(self.fleurs, name="fleurs"),
                workspace.pushed(self.recordings, name="owner-recordings")]

    def push_rendered(self, workspace, *options):
        return workspace.run("push", "--kind", "rendered-set", self.rendered, *options)

    def push_store(self, workspace, *options):
        return workspace.run("push", "--kind", "feature-store", self.extraction, *options)

    def push_dataset(self, workspace, *options, digest=None):
        return workspace.run("push", "--kind", "dataset", self.dataset,
                             "--dataset-sha256", digest or self.dataset_sha256, *options)

    def push_model(self, workspace, *options, export=None, run=None):
        return workspace.run("push", "--kind", "model", export or self.export, "--run-dir", run or self.run,
                             *options)


class Extension:
    """What extends a ``Chain`` by two rows: a source set of new recordings, the part rendered from them, the extraction
    of the union with the chain's and the dataset issued from that."""

    def __init__(self, root: Path, chain: Chain, *, rows=2, change=None):
        self.recordings = wav_directory(root / "added", ["added-a", "added-b"])
        self.part = rendered_set(root / "part", wav_files(self.recordings), rows=rows, selection="part", prefix="delta",
                                 base=chain.rendered)
        self.extraction = extended_extraction(root / "extraction", chain.extraction, self.part, rows=rows,
                                              change=change)
        self.dataset = issued_dataset(root / "dataset", self.extraction)
        self.dataset_sha256 = directory_digest(self.dataset)

    def push_recordings(self, workspace) -> dict:
        return workspace.pushed(self.recordings, name="added-recordings")

    def push_part(self, workspace, *options):
        return workspace.run("push", "--kind", "rendered-set", self.part, *options)

    def push_store(self, workspace, base, *parts, extraction=None, extra=(), **seams):
        named = [argument for part in parts for argument in ("--rendered-part", part["content_id"])]
        return workspace.run("push", "--kind", "feature-store", extraction or self.extraction, "--extends",
                             base["content_id"], *named, *extra, **seams)

    def push_dataset(self, workspace, base, *options, **seams):
        return workspace.run("push", "--kind", "dataset", self.dataset, "--dataset-sha256", self.dataset_sha256,
                             "--extends", base["content_id"], *options, **seams)


def done(result) -> dict:
    assert result.code == 0, result.err
    return result.report


def refused(result, name) -> str:
    assert result.code == 1 and f"refused: {name}:" in result.err, (result.code, result.err, result.out)
    return result.err
