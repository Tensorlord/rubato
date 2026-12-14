"""A small world of upstream documents for the row catalogue tests: every document is built here, with values the
tests state again by hand, and a test changes one thing in it to get a refusal."""

from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import tempfile

from .. import row_catalogue
from ..document_kinds import DEVELOPMENT_GATE_MATERIAL, INTAKE_DOCUMENT_SCHEMAS, write_kind
from ..prepared_runtime import stream_evaluation_inputs as evaluation_inputs

TRAIN_VOICE, FINAL_VOICE, DEVELOPMENT_VOICE = "piper-voice-train", "piper-voice-final", "piper-voice-development"
OWNER_BACKGROUND_PROVIDER = "owner_recorded"


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def occasion(name):
    return {"id": name, "authority": "test", "recording_date": None}


def source_of(path, label):
    return {"path": path, "sha256": sha(label.encode())}


def intake_row(clip_id, *, provider, voice, role="negative", split="train", kind=None, group=None, frames=16000,
               path=None, **more):
    row = {"id": clip_id, "base_id": clip_id, "provider": provider, "voice": voice, "role": role,
           "variant": "negative" if role == "negative" else "clean", "background": None, "split": split,
           "source": source_of(path or f"audio/{clip_id}.wav", "file " + clip_id),
           "canonical": {"frames": frames, "pcm_sha256": sha(("pcm " + clip_id).encode())},
           "target_interval": None, "occasion": occasion(f"{provider}-{split}"), "lineage": [f"{provider}-{split}"],
           "train_admitted": False, "status": "prepared_not_admitted", **more}
    if kind is not None:
        row["negative_kind"] = kind
    if group is not None:
        row["split_group"] = group
    return row


def generator(text_id, text, kind, level, speaker_id, **more):
    return {"name": "piper", "text_id": text_id, "text": text, "text_kind": kind, "level_dbfs": level,
            "speaker_id": speaker_id, **more}


def synthetic_clip(clip_id, split, voice, generator_block, kind="near_miss"):
    return {"row": intake_row(clip_id, provider="piper", voice=voice, split=split, kind=kind, group=voice),
            "generator": generator_block}


def fleurs_row(clip_id, split, published, native, sentence):
    row = intake_row(clip_id, provider="fleurs-pl", voice=f"fleurs-pl-{published}", split=split, kind="speech",
                     group=f"fleurs-pl-{published}", path=f"audio/{split}/{clip_id}.wav")
    provenance = {"native_id": native, "published_split": published, "sentence_id": sentence,
                  "level": {"result_dbfs": -30.0}}
    return row, provenance


def base_documents():
    """The upstream documents as dictionaries (the world writes them to files)."""
    near_miss_train = synthetic_clip(
        "near-miss-aaa-train-0", "train", TRAIN_VOICE,
        generator("aaa", "stop spotify", "near_miss", -25.5, 3, text_group="train", text_family="stop-words"))
    near_miss_final = synthetic_clip(
        "near-miss-bbb-final-0", "final", FINAL_VOICE, generator("bbb", "hey specify", "near_miss", -30.0, 7))
    speech_train = synthetic_clip(
        "speech-ddd-train-0", "train", TRAIN_VOICE, generator("ddd", "turn it down", "speech", -27.0, 4), kind="speech")
    speech_development = synthetic_clip(
        "speech-ccc-development-0", "development", DEVELOPMENT_VOICE, generator("ccc", "play some jazz", "speech", -28.0, 9),
        kind="speech")
    fleurs_train, train_provenance = fleurs_row("fleurs-pl-train-1-0-100", "train", "train", "1.wav", "s1")
    fleurs_final, final_provenance = fleurs_row("fleurs-pl-test-2-0-100", "final", "test", "2.wav", "s2")

    def item(clip, **more):
        return {**copy.deepcopy(clip), **more}

    positive_clean = intake_row("redmi-pos-1", provider="redmi", voice="owner", role="positive",
                                target_interval={"samples": [8000, 20000]})
    foreground_positive = intake_row("azure-pos-2", provider="azure", voice="alloy", role="positive", frames=5000)
    mixed_positive = item(foreground_positive, id="azure-pos-2__gym5-seg1__m20dbfs", variant="mixed", background="gym",
                          background_id="gym5-seg1", background_target_dbfs=-20.0,
                          placement={"context_frames": 100, "leading_frames": 400, "trailing_frames": 300},
                          background_source=intake_row("gym5-seg1", provider=OWNER_BACKGROUND_PROVIDER, voice="ambient",
                                                       role="background"),
                          foreground_source=foreground_positive, target_interval={"samples": [900, 4400]})
    over_background = item(near_miss_train["row"], id="near-miss-aaa-train-0__street-seg2__m30dbfs", variant="negative",
                           background="street6", background_id="street-seg2", background_target_dbfs=-30.0,
                           placement={"context_frames": 100, "leading_frames": 2000, "trailing_frames": 2000},
                           background_source=intake_row("street-seg2", provider=OWNER_BACKGROUND_PROVIDER, voice="ambient",
                                                        role="background"),
                           foreground_source=near_miss_train["row"])
    excerpt = intake_row("near-miss-aaa-train-0-100-9000", provider="piper", voice=TRAIN_VOICE, kind="near_miss",
                         group=TRAIN_VOICE, frames=8900)
    excerpt["lineage"] = ["piper-train", "near-miss-aaa-train-0"]
    cut_over_background = item(near_miss_train["row"], id="near-miss-aaa-train-0-100-9000__gym5-seg1__m25dbfs",
                               variant="negative", background="gym", background_id="gym5-seg1",
                               background_target_dbfs=-25.0,
                               placement={"context_frames": 100, "leading_frames": 700, "trailing_frames": 900},
                               background_source=over_background["background_source"], foreground_source=excerpt)
    plain_fleurs = item(fleurs_train)
    over_public_background = item(speech_train["row"], id="speech-ddd-train-0__ambience-seg3__m35dbfs", variant="negative",
                                  background="street6", background_id="ambience-seg3", background_target_dbfs=-35.0,
                                  placement={"context_frames": 100, "leading_frames": 300, "trailing_frames": 500},
                                  background_source=intake_row("ambience-seg3", provider="esc50", voice="ambient",
                                                               role="background"),
                                  foreground_source=speech_train["row"])
    plain_synthetic = item(speech_train["row"], id="speech-ddd-train-0")
    owner_negative = intake_row("owner-room-1", provider=OWNER_BACKGROUND_PROVIDER, voice="owner", kind="quiet_room")
    items = [positive_clean, mixed_positive, over_background, cut_over_background, plain_fleurs, owner_negative,
             over_public_background, plain_synthetic]
    manifest = {"schema": INTAKE_DOCUMENT_SCHEMAS["envelope"][0], "selection": {"items": items}}
    registry = {"schema": INTAKE_DOCUMENT_SCHEMAS["registry"][0], "entries": [
        {"identities": ["redmi-pos-1"], "occasions": [occasion("redmi")], "split": "train", "ancestors": [],
         "provider": "redmi", "voice": "owner", "role": "positive", "split_group": "owner-session-1"},
        {"identities": ["owner-room-1"], "occasions": [occasion("owner")], "split": "train", "ancestors": [],
         "provider": OWNER_BACKGROUND_PROVIDER, "voice": "owner", "role": "negative"}]}
    index = {"origin": {}, "rows": [{"id": entry["id"], "label": int(entry["role"] == "positive")} for entry in items]}
    background_metadata = {"backgrounds": [{"background_id": "gym5-seg1", "category": "gym"},
                                           {"background_id": "street-seg2", "category": "street6"},
                                           {"background_id": "ambience-seg3", "category": "street6"}]}
    synthetic = {"set": "synthetic-speech", "records": [near_miss_train, near_miss_final, speech_train, speech_development]}
    public = {"source": "fleurs-pl", "rows": [fleurs_train], "heldout_rows": [fleurs_final],
              "provenance": {fleurs_train["id"]: train_provenance, fleurs_final["id"]: final_provenance}}
    tables = {"train": {"1.wav": {"sentence_id": "s1", "raw": "Zdanie jeden.", "normalised": "zdanie jeden",
                                  "gender": "MALE"}},
              "test": {"2.wav": {"sentence_id": "s2", "raw": "Zdanie dwa.", "normalised": "zdanie dwa",
                                 "gender": "FEMALE"}}}
    clip_entry = {"source": "synthetic-speech", "path": "/set/audio/x.wav"}
    development_clip = speech_development["row"]
    gate_material = write_kind({"profile": {"identity": "test", "sha256": "0" * 64}, "sets": [{
        "name": "speech-development", "maximum_wakes_per_minute": 1.0, "minimum_exposure_minutes": 1.0,
        "streams": [{"id": f"speech-development/{DEVELOPMENT_VOICE}/000", "split_group": DEVELOPMENT_VOICE,
                     "samples": 16000, "windows": 5, "array": "a.npy",
                     "clips": [{"id": development_clip["id"], "kind": "speech", **clip_entry, "frames": 16000,
                                "file_sha256": development_clip["source"]["sha256"],
                                "pcm_sha256": development_clip["canonical"]["pcm_sha256"]}]}]}]},
        DEVELOPMENT_GATE_MATERIAL)
    final_row, fleurs_final_row = near_miss_final["row"], fleurs_final
    stream_map = {
        "schema": evaluation_inputs.MAP_SCHEMA, "version": evaluation_inputs.DOCUMENT_VERSION, "split": "final",
        "streams": [
            {"set": "synthetic-speech-final-near-miss", "file": "000.wav", "split_group": FINAL_VOICE,
             "kind": "near_miss", "source": "synthetic-speech",
             "clips": [{"id": final_row["id"], "kind": "near_miss", "start": 1000, "end": 17000,
                        "pcm_sha256": final_row["canonical"]["pcm_sha256"],
                        "catalogue": {"provider": "piper", "voice": FINAL_VOICE, "text_id": "bbb",
                                      "text": "hey specify", "text_kind": "near_miss", "foreground_level_dbfs": -30.0}}]},
            {"set": "fleurs-pl-final-speech", "file": "000.wav", "split_group": "fleurs-pl-test", "kind": "speech",
             "source": "fleurs-pl",
             "clips": [{"id": fleurs_final_row["id"], "kind": "speech", "start": 500, "end": 16500,
                        "pcm_sha256": fleurs_final_row["canonical"]["pcm_sha256"],
                        "catalogue": {"provider": "fleurs-pl", "voice": "fleurs-pl-test"}}]}]}
    return {"index": index, "background_metadata": background_metadata, "manifest": manifest, "registry": registry,
            "synthetic": synthetic, "public": public, "tables": tables, "gate_material": gate_material,
            "stream_map": stream_map}


def table_text(rows):
    """A FLEURS table: sentence id, file name, raw, normalised, characters, samples, gender (no header)."""
    return "".join("\t".join([entry["sentence_id"], name, entry["raw"], entry["normalised"], "10", "16000",
                              entry["gender"]]) + "\n" for name, entry in rows.items())


@contextmanager
def written(edit=None, *, gate=True, evaluation=True):
    """The documents as files in a temporary directory, after ``edit(documents)``, and the loaded inputs."""
    documents = copy.deepcopy(base_documents())
    if edit is not None:
        edit(documents)
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)

        def dump(file, document):
            path = root / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(json.dumps(document).encode())
            return path

        manifest, registry = dump("manifest.json", documents["manifest"]), dump("registry.json", documents["registry"])
        documents["index"]["origin"] = {"manifest_sha256": sha(manifest.read_bytes()),
                                        "registry_sha256": sha(registry.read_bytes())}
        paths = {"index": dump("index.json", documents["index"]),
                 "background_metadata": dump("background-metadata.json", documents["background_metadata"]),
                 "manifest": manifest, "registry": registry}
        dump("synthetic/records.json", documents["synthetic"])
        dump("public/records.json", documents["public"])
        tables = {}
        for published, rows in documents["tables"].items():
            (root / f"{published}.tsv").write_text(table_text(rows), encoding="utf-8")
            tables[published] = root / f"{published}.tsv"
        gate_path = dump("gate-material.json", documents["gate_material"]) if gate else None
        map_path = dump("stream-map.json", documents["stream_map"]) if evaluation else None
        yield root, dict(**paths, record_directories=[root / "synthetic", root / "public"], fleurs_tables=tables,
                         gate_material=gate_path, stream_map=map_path)


def built_rows(edit=None, **options):
    """``{id: row}`` of the catalogue built from the world after ``edit``."""
    with written(edit, **options) as (_, arguments):
        rows = row_catalogue.build_rows(row_catalogue.load_inputs(**arguments))
    return {row["id"]: row for row in rows}
