"""The reader of clip sets: what a stage directory must hold to become a source or evaluation set."""

import json
import sys

import numpy
import pytest

from tool.artifact_store.file_list import require_file_list, require_relative_path
from tool.artifact_store.refusal import Refusal
from tool.artifact_store.stages import reader_for

from store_support import (STREAMING_SIZE, background_set, declare_sizes, digest, generated_set, public_records,
                           public_set, sample_file_set, sha256, tree, with_evaluation, write_array, write_json,
                           write_raw_pcm, write_wav)

read = reader_for("source-set")


def refused(name, directory):
    with pytest.raises(Refusal) as refusal:
        read("source-set", directory)
    assert refusal.value.name == name, refusal.value


def rewrite(directory, change):
    """Apply ``change`` to the parsed records of the set."""
    document = json.loads((directory / "records.json").read_bytes())
    change(document)
    write_json(directory / "records.json", document)


@pytest.fixture
def stage(tmp_path):
    return public_set(tmp_path / "stage", ["a", "b"])


def test_a_public_set_is_its_records_and_both_row_lists(tmp_path):
    staged = read("source-set", public_set(tmp_path / "stage", ["a"], heldout=["b"]))
    assert sorted(entry.path for entry in staged.files) == ["audio/a.wav", "audio/b.wav", "records.json"]
    assert staged.kind == "source-set" and staged.inputs == ()
    clips = sorted(entry.sha256 for entry in staged.files if entry.path.startswith("audio/"))
    assert staged.facts == {"sample_rate_hz": 16000, "channel_count": 1, "sample_format": "pcm_s16le",
                            "clip_count": 2, "clip_sha256": clips}


@pytest.mark.parametrize("report", [True, False], ids=["with a split report", "without one"])
def test_a_generated_set_is_its_documents_and_clips(tmp_path, report):
    staged = read("source-set", generated_set(tmp_path / "stage", ["a"], report=report))
    expected = ["audio/a.wav", "records.json", "registry.json", *(["split_report.json"] if report else [])]
    assert sorted(entry.path for entry in staged.files) == sorted(expected)


def test_a_background_set_is_its_records_and_the_recordings_they_name(tmp_path):
    stage = background_set(tmp_path / "stage", ["a", "b"], rate=44100)
    staged = read("source-set", stage)
    assert sorted(entry.path for entry in staged.files) == ["audio/a.wav", "audio/b.wav", "records.json"]
    records = next(entry for entry in staged.files if entry.path == "records.json")
    assert records.sha256 == sha256((stage / "records.json").read_bytes())
    clips = sorted(entry.sha256 for entry in staged.files if entry.path.startswith("audio/"))
    assert staged.facts == {"sample_rate_hz": 44100, "channel_count": 1, "sample_format": "pcm_s16le",
                            "clip_count": 2, "clip_sha256": clips}


def test_a_background_set_leaves_its_other_files_behind(tmp_path):
    stage = background_set(tmp_path / "stage", ["a"])
    (stage / "downloads").mkdir()
    (stage / "downloads" / "original.aiff").write_bytes(b"download")
    staged = read("source-set", stage)
    assert sorted(entry.path for entry in staged.files) == ["audio/a.wav", "records.json"]


@pytest.fixture
def background(tmp_path):
    return background_set(tmp_path / "stage", ["a", "b"])


def background_record_of(document, position=0):
    return document["recordings"][position]


@pytest.mark.parametrize("change", [
    pytest.param(lambda document: background_record_of(document)["licence"].pop("attribution"),
                 id="a licence without its attribution"),
    pytest.param(lambda document: background_record_of(document)["licence"].update(url=" "),
                 id="a licence url that is blank"),
    pytest.param(lambda document: background_record_of(document).pop("licence"), id="a record without a licence"),
    pytest.param(lambda document: background_record_of(document).pop("source_page"),
                 id="a record without its source page"),
    pytest.param(lambda document: background_record_of(document).update(split="holdout"), id="an unknown split"),
    pytest.param(lambda document: background_record_of(document).update(provider="other"), id="an unknown provider"),
    pytest.param(lambda document: background_record_of(document).update(background="beach"),
                 id="an unknown background kind"),
    pytest.param(lambda document: background_record_of(document)["audio"].pop("sha256"), id="a file without a digest"),
    pytest.param(lambda document: background_record_of(document)["provenance"].pop("frames"),
                 id="no frame count"),
    pytest.param(lambda document: background_record_of(document)["provenance"].update(sample_rate_hz="44100"),
                 id="a sample rate as text"),
    pytest.param(lambda document: background_record_of(document)["audio"].update(file="../outside.wav"),
                 id="a leaving path"),
    pytest.param(lambda document: background_record_of(document, 1).update(id=background_record_of(document)["id"]),
                 id="a recording identifier used twice"),
    pytest.param(lambda document: document["recordings"].append(document["recordings"][0]),
                 id="a recording recorded twice"),
    pytest.param(lambda document: document.update(recordings=[]), id="no recording"),
    pytest.param(lambda document: document.pop("recordings"), id="no recordings member"),
    pytest.param(lambda document: document.update(version=2), id="a later layout"),
])
def test_background_records_that_do_not_describe_a_set_are_refused(background, change):
    rewrite(background, change)
    refused("stage_document_invalid", background)


def test_a_background_recording_without_its_file_is_refused(background):
    (background / "audio" / "a.wav").unlink()
    refused("stage_file_missing", background)


def test_a_background_file_that_the_records_do_not_name_is_refused(background):
    write_wav(background / "audio" / "extra.wav", "extra")
    refused("stage_file_unlisted", background)


def test_a_background_file_of_another_letter_case_that_the_records_do_not_name_is_refused(background):
    write_wav(background / "audio" / "extra.WAV", "extra")
    refused("stage_file_unlisted", background)


def test_a_background_file_with_other_bytes_is_refused(background):
    path = background / "audio" / "a.wav"
    path.write_bytes(path.read_bytes() + b"\0\0")
    refused("file_digest_mismatch", background)


@pytest.mark.parametrize("member, value", [("sample_rate_hz", 8000), ("frames", 63)])
def test_a_background_recording_that_is_not_what_its_record_states_is_refused(background, member, value):
    rewrite(background, lambda document: background_record_of(document)["provenance"].update({member: value}))
    refused("clip_record_mismatch", background)


def test_a_background_recording_of_two_channels_is_refused(tmp_path):
    refused("clip_record_mismatch", background_set(tmp_path / "stage", ["a"], channels=2))


def test_a_background_recording_that_is_no_wav_file_is_refused(background):
    content = b"not audio"
    (background / "audio" / "a.wav").write_bytes(content)
    rewrite(background, lambda document: background_record_of(document)["audio"].update(
        sha256=sha256(content), bytes=len(content)))
    refused("clip_format_unsupported", background)


def test_a_background_set_of_two_audio_formats_is_refused(tmp_path):
    stage = background_set(tmp_path / "stage", ["a"])
    other = background_set(tmp_path / "other", ["b"], rate=8000)
    (stage / "audio" / "b.wav").write_bytes((other / "audio" / "b.wav").read_bytes())
    rewrite(stage, lambda document: document["recordings"].append(
        json.loads((other / "records.json").read_bytes())["recordings"][0]))
    refused("clip_formats_differ", stage)


@pytest.mark.parametrize("width, name", [(1, "pcm_u8"), (3, "pcm_s24le"), (4, "pcm_s32le")])
def test_the_sample_format_follows_the_wav_header(tmp_path, width, name):
    staged = read("source-set", public_set(tmp_path / "stage", ["a"], width=width, rate=8000, channels=2))
    assert (staged.facts["sample_format"], staged.facts["sample_rate_hz"], staged.facts["channel_count"]) == (
        name, 8000, 2)


def test_a_directory_with_neither_records_nor_recordings_is_refused(tmp_path):
    (tmp_path / "stage").mkdir()
    (tmp_path / "stage" / "notes.txt").write_text("no audio", encoding="utf-8")
    refused("stage_document_missing", tmp_path / "stage")
    refused("stage_directory_missing", tmp_path / "absent")


def test_a_generated_set_without_its_registry_is_refused(tmp_path):
    stage = generated_set(tmp_path / "stage", ["a"])
    (stage / "registry.json").unlink()
    refused("stage_document_missing", stage)


@pytest.mark.parametrize("change", [
    pytest.param(lambda document: document.update(version=2), id="a later layout"),
    pytest.param(lambda document: document.update(version=1.0), id="a version that is not an integer"),
    pytest.param(lambda document: document.update(schema="other-records"), id="another document"),
    pytest.param(lambda document: document.pop("heldout_rows"), id="no held-out rows"),
    pytest.param(lambda document: document.update(rows=[], heldout_rows=[]), id="no clip"),
    pytest.param(lambda document: document["rows"].append(document["rows"][0]), id="a clip recorded twice"),
    pytest.param(lambda document: document["rows"][0].pop("canonical"), id="a row without its audio facts"),
    pytest.param(lambda document: document["rows"][0]["canonical"].update(frames="64"), id="frames as text"),
    pytest.param(lambda document: document["rows"][0]["source"].update(path="../outside.wav"), id="a leaving path"),
    pytest.param(lambda document: document["rows"][0]["source"].update(path="C:/clip.wav"), id="a drive path"),
])
def test_records_that_do_not_describe_a_set_are_refused(stage, change):
    rewrite(stage, change)
    refused("stage_document_invalid", stage)


def test_records_that_are_no_json_are_refused(stage):
    (stage / "records.json").write_bytes(b"{")
    refused("stage_document_invalid", stage)


def test_a_missing_clip_is_refused(stage):
    (stage / "audio" / "a.wav").unlink()
    refused("stage_file_missing", stage)


def test_a_clip_with_other_bytes_is_refused(stage):
    path = stage / "audio" / "a.wav"
    path.write_bytes(path.read_bytes() + b"\0\0")
    refused("file_digest_mismatch", stage)


@pytest.mark.parametrize("member, value", [
    ("sample_rate_hz", 8000), ("channels", 2), ("sample_width_bytes", 4), ("frames", 63),
    ("pcm_sha256", digest("0"))])
def test_a_clip_whose_audio_is_not_what_its_record_states_is_refused(stage, member, value):
    rewrite(stage, lambda document: document["rows"][0]["canonical"].update({member: value}))
    refused("clip_record_mismatch", stage)


def test_a_clip_that_is_no_wav_file_is_refused(stage):
    content = b"not audio"
    (stage / "audio" / "a.wav").write_bytes(content)
    rewrite(stage, lambda document: document["rows"][0]["source"].update(sha256=sha256(content), bytes=len(content)))
    refused("clip_format_unsupported", stage)


def test_a_set_of_two_audio_formats_is_refused(tmp_path):
    stage = tmp_path / "stage"
    rows = [write_wav(stage / "audio" / "a.wav", "a"), write_wav(stage / "audio" / "b.wav", "b", rate=8000)]
    write_json(stage / "records.json", public_records(rows))
    refused("clip_formats_differ", stage)


# ---------------------------------------------------------------------------- a plain directory of WAV files

@pytest.mark.parametrize("kind, build, documents", [
    pytest.param("source-set", lambda directory: directory, [], id="source-set"),
    pytest.param("eval-set", with_evaluation, ["evaluation.json"], id="eval-set")])
def test_a_directory_without_records_is_its_wav_files(tmp_path, kind, build, documents):
    stage = tmp_path / "stage"
    write_wav(stage / "a.wav", "a")
    write_wav(stage / "session" / "B.WAV", "b")
    for name in ("notes.json", "a.npy", "session/take.pcm", "take.wav.partial"):
        (stage / name).write_bytes(b"beside the recordings")
    build(stage)
    before = tree(stage)

    staged = reader_for(kind)(kind, stage)

    assert sorted(entry.path for entry in staged.files) == ["a.wav", *documents, "session/B.WAV"]
    clips = sorted(entry.sha256 for entry in staged.files if entry.path not in documents)
    assert staged.facts == {"sample_rate_hz": 16000, "channel_count": 1, "sample_format": "pcm_s16le",
                            "clip_count": 2, "clip_sha256": clips}
    assert sorted(staged.left_out) == ["a.npy", "notes.json", "session/take.pcm", "take.wav.partial"]
    assert tree(stage) == before


def plain_directory(directory):
    write_wav(directory / "a.wav", "a")
    return directory


LAYOUTS = [pytest.param(lambda directory: public_set(directory, ["a"]), id="with records"),
           pytest.param(plain_directory, id="plain directory")]


@pytest.mark.parametrize("build", LAYOUTS)
def test_only_an_evaluation_set_keeps_its_evaluation_manifest(tmp_path, build):
    stage = with_evaluation(build(tmp_path / "stage"))

    held = {kind: [entry.path for entry in reader_for(kind)(kind, stage).files] for kind in ("eval-set", "source-set")}

    assert "evaluation.json" in held["eval-set"]
    assert "evaluation.json" not in held["source-set"]
    assert "evaluation.json" not in reader_for("eval-set")("eval-set", stage).left_out


@pytest.mark.parametrize("build", LAYOUTS)
def test_an_evaluation_set_without_its_evaluation_manifest_is_refused(tmp_path, build):
    stage = with_evaluation(build(tmp_path / "stage"))
    (stage / "evaluation.json").unlink()
    with pytest.raises(Refusal) as refusal:
        reader_for("eval-set")("eval-set", stage)
    assert (refusal.value.name, refusal.value.detail) == ("stage_document_missing", "evaluation.json")


@pytest.mark.parametrize("build", LAYOUTS)
def test_an_evaluation_manifest_that_is_no_json_object_is_refused(tmp_path, build):
    stage = build(tmp_path / "stage")
    (stage / "evaluation.json").write_bytes(b"[]")
    with pytest.raises(Refusal) as refusal:
        reader_for("eval-set")("eval-set", stage)
    assert refusal.value.name == "stage_document_invalid", refusal.value


def test_two_recordings_with_the_same_bytes_are_two_clips_with_one_digest(tmp_path):
    write_wav(tmp_path / "stage" / "a.wav", "a")
    write_wav(tmp_path / "stage" / "b.wav", "a")
    staged = read("source-set", tmp_path / "stage")
    assert (staged.facts["clip_count"], len(staged.facts["clip_sha256"])) == (2, 1)


@pytest.mark.parametrize("content", [b"not audio", b""], ids=["text", "empty"])
def test_a_wav_file_of_a_plain_directory_that_is_no_audio_is_refused(tmp_path, content):
    write_wav(tmp_path / "stage" / "a.wav", "a")
    (tmp_path / "stage" / "b.wav").write_bytes(content)
    refused("clip_format_unsupported", tmp_path / "stage")


def test_a_truncated_wav_file_of_a_plain_directory_is_refused(tmp_path):
    write_wav(tmp_path / "stage" / "a.wav", "a")
    path = tmp_path / "stage" / "a.wav"
    path.write_bytes(path.read_bytes()[:-10])
    refused("clip_format_unsupported", tmp_path / "stage")


# 64 frames of mono 16-bit samples, which ``write_wav`` puts behind a header of 44 bytes.
DATA_BYTES = 128


@pytest.mark.parametrize("riff", [STREAMING_SIZE, None], ids=["both sizes", "the data size only"])
def test_a_wav_file_written_as_a_stream_holds_the_samples_to_its_end(tmp_path, riff):
    write_wav(tmp_path / "stage" / "a.wav", "a")
    declare_sizes(tmp_path / "stage" / "a.wav", riff=riff)
    content = (tmp_path / "stage" / "a.wav").read_bytes()

    staged = read("source-set", tmp_path / "stage")

    assert [(entry.path, entry.bytes, entry.sha256) for entry in staged.files] == [
        ("a.wav", len(content), sha256(content))]
    assert staged.facts["clip_count"] == 1
    assert (tmp_path / "stage" / "a.wav").read_bytes() == content


def streamed_set(directory, **recorded):
    """A public set of one clip written as a stream, whose record states its audio and ``recorded``."""
    row = write_wav(directory / "audio" / "a.wav", "a")
    declare_sizes(directory / "audio" / "a.wav")
    row["source"].update(sha256=sha256((directory / "audio" / "a.wav").read_bytes()))
    row["canonical"].update(recorded)
    write_json(directory / "records.json", public_records([row]))
    return directory


def test_a_recorded_clip_written_as_a_stream_is_compared_with_the_samples_it_holds(tmp_path):
    staged = read("source-set", streamed_set(tmp_path / "stage"))
    assert sorted(entry.path for entry in staged.files) == ["audio/a.wav", "records.json"]


def test_a_recorded_clip_written_as_a_stream_with_other_frames_is_refused(tmp_path):
    refused("clip_record_mismatch", streamed_set(tmp_path / "stage", frames=STREAMING_SIZE // 2))


@pytest.mark.parametrize("sizes", [
    pytest.param({"data": DATA_BYTES + 2, "riff": None}, id="one sample more than present"),
    pytest.param({"data": STREAMING_SIZE - 1}, id="one below the placeholder"),
    pytest.param({"data": DATA_BYTES + 2}, id="only the RIFF size is the placeholder"),
    pytest.param({"riff": 36 + DATA_BYTES - 2}, id="a stream whose RIFF size ends before the file"),
])
def test_a_wav_file_whose_declared_sizes_do_not_fit_its_data_is_refused(tmp_path, sizes):
    write_wav(tmp_path / "stage" / "a.wav", "a")
    declare_sizes(tmp_path / "stage" / "a.wav", **sizes)
    refused("clip_format_unsupported", tmp_path / "stage")


@pytest.mark.parametrize("kept", [DATA_BYTES - 1, 0], ids=["ending inside a sample", "without a sample"])
def test_a_wav_file_written_as_a_stream_without_whole_samples_is_refused(tmp_path, kept):
    path = tmp_path / "stage" / "a.wav"
    write_wav(path, "a")
    declare_sizes(path)
    path.write_bytes(path.read_bytes()[:44 + kept])
    refused("clip_format_unsupported", tmp_path / "stage")


def test_a_plain_directory_of_two_audio_formats_is_refused(tmp_path):
    write_wav(tmp_path / "stage" / "a.wav", "a")
    write_wav(tmp_path / "stage" / "b.wav", "b", channels=2)
    refused("clip_formats_differ", tmp_path / "stage")


def link(path, target):
    """A directory link: a junction on Windows, which needs no privilege, else a symbolic link."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def test_a_linked_directory_inside_a_plain_directory_is_refused(tmp_path):
    write_wav(tmp_path / "stage" / "a.wav", "a")
    write_wav(tmp_path / "elsewhere" / "b.wav", "b")
    link(tmp_path / "stage" / "linked", tmp_path / "elsewhere")
    refused("stage_file_redirected", tmp_path / "stage")


# ---------------------------------------------------------------------------- a set of array and raw PCM files

@pytest.fixture
def arrays(tmp_path):
    return sample_file_set(tmp_path / "stage", ["a", "b"])


def sample_files(staged):
    return sorted(entry.sha256 for entry in staged.files if entry.path != "records.json")


def replace_listed_file(stage, relative, content):
    """Put ``content`` in the listed file ``relative`` and record its digest and size, so only its form differs."""
    (stage / relative).write_bytes(content)
    rewrite(stage, lambda document: next(item for item in document["files"] if item["path"] == relative).update(
        sha256=sha256(content), bytes=len(content)))


def test_a_set_of_array_files_is_its_records_and_the_files_they_list_with_the_format_they_state(arrays):
    (arrays / "notes.txt").write_text("beside the set", encoding="utf-8")
    write_wav(arrays / "take.wav", "take")
    before = tree(arrays)

    staged = read("source-set", arrays)

    assert sorted(entry.path for entry in staged.files) == ["arrays/a.npy", "arrays/b.npy", "records.json"]
    assert {entry.path: (entry.bytes, entry.sha256) for entry in staged.files} == {
        path: (len(content), sha256(content)) for path, content in before.items()
        if path not in ("notes.txt", "take.wav")}
    assert staged.facts == {"sample_rate_hz": 44100, "channel_count": 1, "sample_format": "pcm_f64le",
                            "clip_count": 2, "clip_sha256": sample_files(staged)}
    assert tree(arrays) == before


def test_a_set_of_raw_pcm_files_takes_its_format_from_its_records(tmp_path):
    staged = read("source-set", sample_file_set(tmp_path / "stage", ["a"], raw=True, rate=24000))
    assert sorted(entry.path for entry in staged.files) == ["a.pcm", "records.json"]
    assert staged.facts == {"sample_rate_hz": 24000, "channel_count": 1, "sample_format": "pcm_s16le",
                            "clip_count": 1, "clip_sha256": sample_files(staged)}


@pytest.mark.parametrize("build", [
    pytest.param(lambda directory: write_array(directory / "a.npy", "a"), id="array files"),
    pytest.param(lambda directory: write_raw_pcm(directory / "a.pcm", "a"), id="raw PCM files"),
])
def test_sample_files_without_the_records_that_state_their_format_are_refused(tmp_path, build):
    build(tmp_path / "stage")
    refused("stage_document_missing", tmp_path / "stage")


def first_file(document):
    return document["files"][0]


@pytest.mark.parametrize("change", [
    pytest.param(lambda document: document.pop("sample_rate_hz"), id="no sample rate"),
    pytest.param(lambda document: document.pop("channel_count"), id="no channel count"),
    pytest.param(lambda document: document.pop("sample_format"), id="no sample format"),
    pytest.param(lambda document: document.update(sample_rate_hz="44100"), id="a sample rate as text"),
    pytest.param(lambda document: document.update(channel_count=0), id="no channel"),
    pytest.param(lambda document: document.update(sample_format="float64"), id="an unknown sample format"),
    pytest.param(lambda document: document.pop("files"), id="no files member"),
    pytest.param(lambda document: document.update(files=[]), id="no file"),
    pytest.param(lambda document: first_file(document).pop("licence"), id="a file without a licence"),
    pytest.param(lambda document: first_file(document).update(licence=" "), id="a blank licence"),
    pytest.param(lambda document: first_file(document).pop("sha256"), id="a file without a digest"),
    pytest.param(lambda document: first_file(document).update(bytes="128"), id="a size as text"),
    pytest.param(lambda document: first_file(document).update(path="../outside.npy"), id="a leaving path"),
    pytest.param(lambda document: document["files"].append(first_file(document)), id="a file listed twice"),
    pytest.param(lambda document: document.update(version=2), id="a later layout"),
])
def test_sample_file_records_that_do_not_describe_a_set_are_refused(arrays, change):
    rewrite(arrays, change)
    refused("stage_document_invalid", arrays)


def test_a_listed_sample_file_that_is_missing_is_refused(arrays):
    (arrays / "arrays" / "a.npy").unlink()
    refused("stage_file_missing", arrays)


def test_a_listed_sample_file_with_other_bytes_is_refused(arrays):
    path = arrays / "arrays" / "a.npy"
    path.write_bytes(path.read_bytes() + b"\0" * 8)
    refused("file_digest_mismatch", arrays)


@pytest.mark.parametrize("name", ["extra.npy", "EXTRA.PCM"])
def test_a_sample_file_that_the_records_do_not_list_is_refused(arrays, name):
    write_raw_pcm(arrays / "arrays" / name, "extra")
    refused("stage_file_unlisted", arrays)


@pytest.mark.parametrize("change", [
    pytest.param(lambda document: document.update(sample_format="pcm_f32le"), id="another sample type"),
    pytest.param(lambda document: document.update(sample_format="pcm_s24le"), id="a type no array holds"),
    pytest.param(lambda document: document.update(channel_count=2), id="two channels"),
])
def test_an_array_file_that_is_not_of_the_stated_format_is_refused(arrays, change):
    rewrite(arrays, change)
    refused("clip_record_mismatch", arrays)


def array_bytes(tmp_path, **form):
    return write_array(tmp_path / "form.npy", "form", **form).read_bytes()


@pytest.mark.parametrize("content", [
    pytest.param(lambda tmp_path: array_bytes(tmp_path)[:-8], id="an array cut short"),
    pytest.param(lambda tmp_path: array_bytes(tmp_path) + b"\0" * 8, id="an array with bytes behind its samples"),
    pytest.param(lambda tmp_path: array_bytes(tmp_path, frames=0), id="an array of no sample"),
    pytest.param(lambda tmp_path: b"not an array", id="no array file"),
])
def test_an_array_file_that_does_not_hold_what_its_header_declares_is_refused(tmp_path, arrays, content):
    replace_listed_file(arrays, "arrays/a.npy", content(tmp_path))
    refused("clip_format_unsupported", arrays)


def test_an_array_of_two_dimensions_is_refused(tmp_path, arrays):
    two_dimensions = tmp_path / "two.npy"
    numpy.save(two_dimensions, numpy.zeros((32, 2)))
    replace_listed_file(arrays, "arrays/a.npy", two_dimensions.read_bytes())
    refused("clip_format_unsupported", arrays)


@pytest.mark.parametrize("content", [b"\0\0\0", b""], ids=["half a frame", "no frame"])
def test_a_raw_pcm_file_that_does_not_hold_whole_frames_is_refused(tmp_path, content):
    stage = sample_file_set(tmp_path / "stage", ["a"], raw=True)
    replace_listed_file(stage, "a.pcm", content)
    refused("clip_format_unsupported", stage)


def test_a_listed_file_that_is_neither_an_array_nor_raw_pcm_is_refused(arrays):
    write_wav(arrays / "arrays" / "c.wav", "c")
    rewrite(arrays, lambda document: document["files"].append(
        {**first_file(document), "path": "arrays/c.wav", "sha256": sha256((arrays / "arrays" / "c.wav").read_bytes()),
         "bytes": (arrays / "arrays" / "c.wav").stat().st_size}))
    refused("clip_format_unsupported", arrays)
