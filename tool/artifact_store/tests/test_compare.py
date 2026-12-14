"""``compare``: stored model packages measured on a stored evaluation set, and the metric summary promote takes.

The stream scorer runs as it is; only its two LiteRT model readers are replaced where the suite has no LiteRT.
A fake classifier file states one logit, which every window gets, so the results follow from the phone rules: a
head above the threshold, with a cooldown longer than the file, wakes once per file and offset, and one below it
never does. The last test runs LiteRT on the head export fixtures, when the LiteRT package directory is on
``PYTHONPATH``.
"""

import importlib.util
import json
import math
from pathlib import Path
import re

import numpy as np
import pytest

from tool.personal_wake_word.prepared_runtime import stream_scoring

from stage_builders import done, model_package, refused
from store_support import DATA_BUCKET, digest, manifest_of, sha256, write_json, write_wav

STEP = 1280
# Twelve whole steps: past the warmup of five at both offsets.
FRAMES = 12 * STEP
DATASET_SHA256 = digest("4")
RUNTIME = {"threshold": 0.5, "warmupSteps": 5, "cooldownSamples": 1_000_000}
QUIET, LOUD = b"logit -5", b"logit 5"
REPOSITORY = Path(__file__).resolve().parents[3]
CLASSIFIER_FIXTURES = REPOSITORY / "android" / "app" / "src" / "test" / "resources" / "classifier-fixtures"


# ---------------------------------------------------------------------------- the fake LiteRT readers

class FakeClassifier:
    """A classifier file that holds ``logit <value>``: every window gets that logit."""

    window_count = 4

    def __init__(self, path):
        self.logit = float(Path(path).read_bytes().split()[1])

    def classify(self, window):
        return self.logit, 1.0 / (1.0 + math.exp(-self.logit))


class FakeBackend:
    """The three models of the first head; ``embedded`` counts the frontend's work across runs."""

    embedded = 0
    window_count = FakeClassifier.window_count

    def __init__(self, mel_path, embedding_path, classifier_path):
        self.model_sha256 = {role: sha256(Path(path).read_bytes()) for role, path in
                             (("mel", mel_path), ("embedding", embedding_path), ("classifier", classifier_path))}
        self.classify = FakeClassifier(classifier_path).classify

    @property
    def frontend_identity(self):
        return stream_scoring.FrontendIdentity(self.model_sha256["mel"], self.model_sha256["embedding"], "fake")

    def mel(self, samples):
        return np.zeros((5, stream_scoring.MEL_FEATURES), np.float32)

    def embedding(self, rows):
        FakeBackend.embedded += 1
        return np.zeros(stream_scoring.EMBEDDING_FEATURES, np.float32)


@pytest.fixture
def fake_litert(monkeypatch):
    monkeypatch.setattr(stream_scoring, "LiteRtBackend", FakeBackend)
    monkeypatch.setattr(stream_scoring, "LiteRtClassifier", FakeClassifier)
    monkeypatch.setattr(FakeBackend, "embedded", 0)


# ---------------------------------------------------------------------------- evaluation sets and models

def definition(**changes) -> dict:
    """The ``evaluation.json`` of ``evaluation_directory``: its sets and offsets, without any head."""
    sets = [{"name": "typing", "kind": "non-phrase", "context": "quiet room", "channel": "phone_headset",
             "paths": ["typing"]},
            {"name": "phrases", "kind": "positive", "context": "quiet room", "channel": "phone_microphone",
             "paths": ["phrases/first.wav", "phrases/second.wav"], "minimum_detection_rate": 0.5}]
    return {"schema": "wake-stream-evaluation", "version": 2, "offsets": [0, 640], "sets": sets, **changes}


def noise_definition() -> dict:
    noise = {"name": "noise", "kind": "non-phrase", "context": "street", "channel": "phone_headset",
             "paths": ["noise"]}
    return definition(offsets=[0], sets=[noise])


def evaluation_directory(directory: Path, document, folders=("typing", "phrases")) -> Path:
    """Two short recordings in each folder and the evaluation manifest."""
    for folder in folders:
        for name in ("first", "second"):
            write_wav(directory / folder / f"{name}.wav", f"{folder} {name}", frames=FRAMES)
    write_json(directory / "evaluation.json", document)
    return directory


def pushed_eval_set(workspace, directory: Path, document, **options) -> dict:
    return workspace.pushed(evaluation_directory(directory, document, **options), kind="eval-set", name=None)


def pushed_model(workspace, root: Path, classifier=QUIET, **changes) -> dict:
    """A model package of its own training: another checkpoint for every classifier."""
    changes = {"checkpoint": b"checkpoint " + classifier, "runtime": RUNTIME, **changes}
    export, run = model_package(root, DATASET_SHA256, classifier=classifier, **changes)
    return done(workspace.run("push", "--kind", "model", export, "--run-dir", run,
                              "--not-archived", DATASET_SHA256))


def compare(workspace, models, eval_set, **options):
    return workspace.run("compare", *[model["content_id"] for model in models], "--eval", eval_set["content_id"],
                         **options)


def compared(workspace, models, eval_set, **options) -> str:
    result = compare(workspace, models, eval_set, **options)
    assert result.code == 0, result.err
    return result.out


def table(output: str) -> list:
    """The rows of the printed per-set table: the cells of its aligned columns, from the header to the last row."""
    block = output.split("\n\n")[1]
    return [re.split(r" {2,}", line) for line in block.splitlines()]


def stored_comparisons(workspace) -> list:
    """The stored comparison documents, oldest first."""
    client = workspace.server.s3()
    return [json.loads(client.get_object(Bucket=DATA_BUCKET, Key=key)["Body"].read())
            for key in workspace.server.keys(DATA_BUCKET, "comparisons/")]


def link(version) -> dict:
    return {"content_id": version["content_id"], "digest": version["digest"]}


def offsets_of(report) -> list:
    return [offset for entry in report["sets"] for file in entry["files"] for offset in file["offsets"]]


# What the two heads give on ``definition``: two files per set, scored at two offsets.
QUIET_CELLS = ("PASS 0 wakes, max logit -5.00", "FAIL detection 0.000 (needs 0.500), max logit -5.00")
LOUD_CELLS = ("FAIL 4 wakes, max logit 5.00", "PASS detection 1.000 (needs 0.500), max logit 5.00")


def expected_table(*heads) -> list:
    """The table of ``(content id, cells)`` heads on ``definition``; every head fails one of its two sets."""
    return [["set", "channel", "kind", *(identifier for identifier, _ in heads)],
            ["typing", "phone_headset", "non-phrase", *(cells[0] for _, cells in heads)],
            ["phrases", "phone_microphone", "positive", *(cells[1] for _, cells in heads)],
            ["all sets", *("FAIL" for _ in heads)]]


# ---------------------------------------------------------------------------- the comparison

def test_two_models_are_compared_and_the_report_is_stored_linked_to_their_content_ids(workspace, fake_litert,
                                                                                      tmp_path):
    # The artifacts directory outside every repository, as the checked-in configuration has it.
    outside = workspace.write_config("outside.json", artifacts_directory=str(tmp_path / "artifacts"))
    quiet = pushed_model(workspace, tmp_path / "quiet", QUIET)
    loud = pushed_model(workspace, tmp_path / "loud", LOUD)
    held_out = pushed_eval_set(workspace, tmp_path / "held-out", definition())
    workspace.promoted(quiet, "1.0.0", "baseline", config=outside)
    workspace.promoted(held_out, "1.0.0", config=outside)

    result = workspace.run("compare", "model@baseline", loud["content_id"], "--eval", "eval-set@1.0.0",
                           config=outside)

    assert result.code == 0, result.err
    assert table(result.out) == expected_table((quiet["content_id"], QUIET_CELLS), (loud["content_id"], LOUD_CELLS))
    document, = stored_comparisons(workspace)
    assert (document["schema"], document["version"]) == ("artifact-comparison", 1)
    assert document["eval_set"] == link(held_out)
    assert document["models"] == [link(quiet), link(loud)]
    report = document["report"]
    assert [report["head"], *(head["name"] for head in report["additional_heads"])] == [
        quiet["content_id"], loud["content_id"]]
    assert [entry["name"] for entry in report["sets"]] == ["typing", "phrases"]
    key, = workspace.server.keys(DATA_BUCKET, "comparisons/")
    assert f"stored: {key} in bucket {DATA_BUCKET}" in result.out
    # A comparison is no version and lists no object: garbage collection leaves it where it is.
    done(workspace.run("gc", "--apply", config=outside))
    assert stored_comparisons(workspace) == [document]


def test_a_second_run_takes_every_step_embedding_from_the_cache(workspace, fake_litert, tmp_path):
    models = [pushed_model(workspace, tmp_path / "quiet", QUIET)]
    held_out = pushed_eval_set(workspace, tmp_path / "held-out", definition())

    first = compared(workspace, models, held_out)
    built = FakeBackend.embedded
    second = compared(workspace, models, held_out)

    assert built > 0 and FakeBackend.embedded == built
    assert "step embeddings: 0 of 8 file offsets from the cache" in first
    assert "step embeddings: 8 of 8 file offsets from the cache" in second
    reports = [document["report"] for document in stored_comparisons(workspace)]
    assert [{offset["embedding"]["reused"] for offset in offsets_of(report)} for report in reports] == [
        {False}, {True}]
    assert table(second) == table(first) == expected_table((models[0]["content_id"], QUIET_CELLS))


def test_the_heads_come_from_the_packages_whatever_the_evaluation_set_names(workspace, fake_litert, tmp_path):
    """The evaluation-input builder writes the head of its own run into its manifest."""
    loud = pushed_model(workspace, tmp_path / "loud", LOUD)
    written = definition(runtime_manifest="asset-root/runtime.json", asset_root="asset-root", head="built",
                         heads=[{"name": "other", "runtime_manifest": "other.json", "asset_root": "other"}])
    held_out = pushed_eval_set(workspace, tmp_path / "held-out", written)

    output = compared(workspace, [loud], held_out)

    assert table(output) == expected_table((loud["content_id"], LOUD_CELLS))


def test_models_with_different_frontends_end_with_the_scorers_refusal(workspace, fake_litert, tmp_path):
    quiet = pushed_model(workspace, tmp_path / "quiet", QUIET)
    other = pushed_model(workspace, tmp_path / "other", LOUD, mel=b"another mel frontend")
    held_out = pushed_eval_set(workspace, tmp_path / "held-out", definition())

    refused(compare(workspace, [quiet, other], held_out), "stream_scoring_heads_frontend")

    assert stored_comparisons(workspace) == []


# ---------------------------------------------------------------------------- refusals

@pytest.mark.parametrize("refusal, models, eval_set", [
    ("compare_not_a_model", ["ds-0123abcd"], "eval-0123abcd"),
    ("compare_not_a_model", ["model-0123abcd", "dataset@1.0.0"], "eval-0123abcd"),
    ("compare_not_an_eval_set", ["model-0123abcd"], "src-0123abcd"),
    ("compare_not_an_eval_set", ["model-0123abcd"], "model@on-phone"),
])
def test_a_reference_of_another_kind_is_refused(workspace, refusal, models, eval_set):
    refused(workspace.run("compare", *models, "--eval", eval_set), refusal)


def test_one_model_named_twice_is_refused(workspace, tmp_path):
    quiet = pushed_model(workspace, tmp_path / "quiet", QUIET)
    held_out = pushed_eval_set(workspace, tmp_path / "held-out", definition())
    workspace.promoted(quiet, "1.0.0")

    result = workspace.run("compare", quiet["content_id"], "model@1.0.0", "--eval", held_out["content_id"])

    refused(result, "compare_model_repeated")


def test_an_evaluation_set_without_its_manifest_is_refused_before_anything_is_pulled(workspace, tmp_path):
    quiet = pushed_model(workspace, tmp_path / "quiet", QUIET)
    # A push refuses such a set, so the version is published as an earlier push could leave it.
    bare = manifest_of("eval-set")
    workspace.publish(bare)

    refused(compare(workspace, [quiet], bare), "eval_set_without_evaluation")

    assert not (workspace.artifacts / "versions").exists()


def with_first_set(**changes) -> dict:
    document = definition()
    document["sets"][0].update(changes)
    return document


def test_a_set_that_reads_a_file_outside_the_version_is_refused(workspace, fake_litert, tmp_path):
    quiet = pushed_model(workspace, tmp_path / "quiet", QUIET)
    write_wav(tmp_path / "room.wav", "a room recording elsewhere", frames=FRAMES)
    held_out = pushed_eval_set(workspace, tmp_path / "held-out",
                               with_first_set(paths=["typing", str(tmp_path / "room.wav")]))

    refused(compare(workspace, [quiet], held_out), "eval_set_path_outside_version")

    assert stored_comparisons(workspace) == []


def test_a_file_added_to_the_pulled_evaluation_set_is_not_scored(workspace, fake_litert, tmp_path):
    quiet = pushed_model(workspace, tmp_path / "quiet", QUIET)
    held_out = pushed_eval_set(workspace, tmp_path / "held-out", definition())
    compared(workspace, [quiet], held_out)
    pulled = workspace.artifacts / "versions" / held_out["content_id"]
    write_wav(pulled / "typing" / "added.wav", "added later", frames=FRAMES)

    refused(compare(workspace, [quiet], held_out), "eval_set_path_outside_version")

    assert len(stored_comparisons(workspace)) == 1


def test_the_scorers_refusal_of_the_evaluation_manifest_is_reported(workspace, fake_litert, tmp_path):
    quiet = pushed_model(workspace, tmp_path / "quiet", QUIET)
    held_out = pushed_eval_set(workspace, tmp_path / "held-out", with_first_set(channel="Phone"))

    refused(compare(workspace, [quiet], held_out), "stream_scoring_evaluation_channel")

    assert stored_comparisons(workspace) == []


def test_an_artifacts_directory_that_git_would_track_is_refused(workspace):
    tracked = workspace.write_config("tracked.json", artifacts_directory="artifacts")

    result = workspace.run("compare", "model-0123abcd", "--eval", "eval-0123abcd", config=tracked)

    refused(result, "artifacts_directory_not_private")
    assert not (workspace.root / "artifacts").exists()


# ---------------------------------------------------------------------------- the metric summary of promote

def test_promote_records_the_latest_comparison_of_each_model(workspace, fake_litert, tmp_path):
    quiet = pushed_model(workspace, tmp_path / "quiet", QUIET)
    loud = pushed_model(workspace, tmp_path / "loud", LOUD)
    other = pushed_model(workspace, tmp_path / "other", b"logit 1")
    held_out = pushed_eval_set(workspace, tmp_path / "held-out", definition())
    noise = pushed_eval_set(workspace, tmp_path / "noise", noise_definition(), folders=("noise",))
    compared(workspace, [quiet, loud], held_out)
    # The newer comparison holds only the loud head.
    compared(workspace, [loud], noise)

    workspace.promoted(loud, "1.0.0")
    workspace.promoted(quiet, "minor")
    workspace.promoted(other, "minor")

    registered = workspace.registered()
    assert registered[loud["content_id"]]["metrics"] == {"eval_set": link(noise), "sets": [
        {"name": "noise", "channel": "phone_headset", "kind": "non-phrase", "passed": False,
         "wakes_after_warmup": 2}]}
    # The second head of the older comparison's report would be the loud one: the quiet head is its first.
    assert registered[quiet["content_id"]]["metrics"] == {"eval_set": link(held_out), "sets": [
        {"name": "typing", "channel": "phone_headset", "kind": "non-phrase", "passed": True,
         "wakes_after_warmup": 0},
        {"name": "phrases", "channel": "phone_microphone", "kind": "positive", "passed": False,
         "lowest_detection_rate": 0.0, "minimum_detection_rate": 0.5}]}
    assert "metrics" not in registered[other["content_id"]]


def test_a_further_head_gets_its_own_results_and_a_repeated_promote_keeps_them(workspace, fake_litert, tmp_path):
    quiet = pushed_model(workspace, tmp_path / "quiet", QUIET)
    loud = pushed_model(workspace, tmp_path / "loud", LOUD)
    held_out = pushed_eval_set(workspace, tmp_path / "held-out", definition())
    noise = pushed_eval_set(workspace, tmp_path / "noise", noise_definition(), folders=("noise",))
    compared(workspace, [quiet, loud], held_out)
    workspace.promoted(loud, "1.0.0")
    summary = workspace.registered()[loud["content_id"]]["metrics"]
    assert summary == {"eval_set": link(held_out), "sets": [
        {"name": "typing", "channel": "phone_headset", "kind": "non-phrase", "passed": False,
         "wakes_after_warmup": 4},
        {"name": "phrases", "channel": "phone_microphone", "kind": "positive", "passed": True,
         "lowest_detection_rate": 1.0, "minimum_detection_rate": 0.5}]}

    compared(workspace, [loud], noise)
    # Promoted again under its own number, a version only gains aliases.
    workspace.promoted(loud, "1.0.0", "on-phone")

    assert workspace.registered()[loud["content_id"]]["metrics"] == summary


def test_a_comparison_that_cannot_be_read_stops_the_promotion_of_a_model(workspace, tmp_path):
    quiet = pushed_model(workspace, tmp_path / "quiet", QUIET)
    workspace.server.s3().put_object(Bucket=DATA_BUCKET, Key="comparisons/9999-damaged.json", Body=b"{}")

    refused(workspace.promote(quiet, "1.0.0"), "comparison_invalid")

    assert not workspace.registry.exists()


# ---------------------------------------------------------------------------- LiteRT

LITERT_INSTALLED = (importlib.util.find_spec("ai_edge_litert") is not None
                    and importlib.util.find_spec("flatbuffers") is not None)


def one_operator_model(inputs_and_constants, output_shape, code, options_name) -> bytes:
    """A TFLite flatbuffer of one built-in operator. The first tensor is the float32 model input; each further
    one is a constant ``(array)``; the operator reads them all and writes the float32 output."""
    import flatbuffers
    from ai_edge_litert import schema_py_generated as schema

    model = schema.ModelT()
    model.version, model.buffers = 3, []

    def buffer(data=None):
        entry = schema.BufferT()
        entry.data = None if data is None else np.frombuffer(data.tobytes(), np.uint8)
        model.buffers.append(entry)
        return len(model.buffers) - 1

    def tensor(name, shape, kind, buffer_index):
        entry = schema.TensorT()
        entry.name, entry.shape, entry.type, entry.buffer = name.encode(), list(shape), kind, buffer_index
        return entry

    empty = buffer()
    input_shape, *constants = inputs_and_constants
    kinds = {np.dtype(np.float32): schema.TensorType.FLOAT32, np.dtype(np.int32): schema.TensorType.INT32}
    graph = schema.SubGraphT()
    graph.tensors = [tensor("input", input_shape, schema.TensorType.FLOAT32, empty),
                     *(tensor(f"constant{index}", array.shape, kinds[array.dtype], buffer(array))
                       for index, array in enumerate(constants)),
                     tensor("output", output_shape, schema.TensorType.FLOAT32, empty)]
    output = len(graph.tensors) - 1
    graph.inputs, graph.outputs = [0], [output]
    operator_code = schema.OperatorCodeT()
    operator_code.builtinCode = operator_code.deprecatedBuiltinCode = getattr(schema.BuiltinOperator, code)
    operator_code.version = 1
    operator = schema.OperatorT()
    operator.opcodeIndex, operator.inputs, operator.outputs = 0, list(range(output)), [output]
    operator.builtinOptionsType = getattr(schema.BuiltinOptions, options_name)
    operator.builtinOptions = getattr(schema, f"{options_name}T")()
    graph.operators = [operator]
    model.operatorCodes, model.subgraphs = [operator_code], [graph]
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), b"TFL3")
    return bytes(builder.Output())


def mel_model() -> bytes:
    """Any number of samples as rows of 32 values (a reshape)."""
    return one_operator_model([(1, STEP), np.array([1, 1, -1, 32], np.int32)], (1, 1, STEP // 32, 32), "RESHAPE",
                              "ReshapeOptions")


def zero_embedding_model() -> bytes:
    """A dense layer of zeros over the 76 by 32 mel rows: every step vector is zero."""
    return one_operator_model([(1, 76, 32, 1), np.zeros((96, 76 * 32), np.float32), np.zeros(96, np.float32)],
                              (1, 96), "FULLY_CONNECTED", "FullyConnectedOptions")


@pytest.mark.skipif(not LITERT_INSTALLED, reason="ai_edge_litert and flatbuffers are not installed")
def test_litert_scores_the_exported_head_fixtures_of_two_window_lengths(workspace, tmp_path):
    from tool.personal_wake_word.tests import head_export_cases as cases

    frontends = {"mel": mel_model(), "embedding": zero_embedding_model()}
    models, logits = [], []
    for windows in (16, 25):
        classifier = (CLASSIFIER_FIXTURES / f"classifier-{windows}-windows.tflite").read_bytes()
        models.append(pushed_model(workspace, tmp_path / f"head-{windows}", classifier, windows=windows,
                                   checkpoint=f"checkpoint {windows}".encode(),
                                   runtime={**RUNTIME, "threshold": 1}, **frontends))
        # Every window is zero, so each head gives the score of its reference arithmetic on zeros.
        profile = cases.build_profile(windows)
        score = cases.reference_score(profile, cases.analytic_weights(profile), np.zeros(profile.input_shape[1:]))
        logits.append(math.log(score / (1 - score)))
    held_out = pushed_eval_set(workspace, tmp_path / "held-out", definition())

    compared(workspace, models, held_out)
    second = compared(workspace, models, held_out)

    assert "step embeddings: 8 of 8 file offsets from the cache" in second
    report = stored_comparisons(workspace)[-1]["report"]
    heads = [report, *report["additional_heads"]]
    assert report["step_embedding_cache"]["frontend"]["litert_version"] != "fake"
    assert [head["runtime"]["window_count"] for head in heads] == [16, 25]
    for head, logit in zip(heads, logits):
        assert [offset["maximum_logit"] for offset in offsets_of(head)] == pytest.approx([logit] * 8, abs=1e-3)
        assert [entry["passed"] for entry in head["sets"]] == [True, False]
