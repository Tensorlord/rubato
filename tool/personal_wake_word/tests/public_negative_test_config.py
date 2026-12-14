"""Builders and expectations for the public negative importer tests.

Sources are small synthetic archives shaped like the real ones: a FLEURS tar.gz with its tab-separated
table, the ESC-50 catalog, LICENSE file and WAV clips, and a Free Music Archive zip with MP3 members, its
checksums file and the two metadata tables. Expected counts and splits follow the import rules
(train folds and published splits, dropped Sampling+ clips, the per-artist limit), written
here as literals, not read from the importers.
"""

from copy import deepcopy
import csv
import hashlib
import io
import tarfile
import zipfile

import numpy as np
import soundfile as sf

from .shared_negative_source_test_config import noise

SEED = 20261110
CLIP_SECONDS = 3
# Distinct deterministic noise per clip: a seed offset, a source rate and a loudness.
SPEECH_RATE = 16000
CLICK_RATE = 44100
MUSIC_RATE = 44100
PHRASE_TRANSCRIPT = "hey spotify odtwórz muzykę"
NEAR_MISS_TRANSCRIPT = "spotkanie w sprawie projektu"
FLEURS_REVISION = "0123456789abcdef0123456789abcdef01234567"
ESC_COMMIT = "89abcdef0123456789abcdef0123456789abcdef"


def configuration(**sections):
    """A valid configuration for small synthetic sources; a keyword replaces a whole section."""
    document = {
        "schema": "public-negative-sources", "version": 1,
        "normalization_policy": "manifests/shared-negative-policy.json", "selection_seed": SEED,
        "levels": {
            "speech": {"measure": "rms", "targets_dbfs": [-30.0, -24.0]},
            "keyboard": {"measure": "peak", "targets_dbfs": [-30.0, -20.0]},
            "mouse": {"measure": "peak", "targets_dbfs": [-30.0, -20.0]},
            "knock_tap": {"measure": "peak", "targets_dbfs": [-30.0, -20.0]},
            "music": {"measure": "rms", "targets_dbfs": [-36.0, -30.0]},
        },
        "fleurs_polish": {
            "file_base_url": "https://files.invalid/fleurs", "tree_api_url": "https://api.invalid/fleurs",
            "revision": FLEURS_REVISION, "language_directory": "data/pl_pl",
            "splits": {"train": "train", "test": "final"}, "dropped_splits": ["dev"]},
        "esc50": {
            "raw_base_url": "https://files.invalid/esc50", "commit": ESC_COMMIT,
            "categories": {"keyboard_typing": "keyboard", "mouse_click": "mouse", "door_wood_knock": "knock_tap"},
            "fold_splits": {"1": "train", "2": "train", "3": "train", "4": "development", "5": "final"},
            "excluded_clip_licences": ["CC-Sampling+"]},
        "licensed_music": {
            "archive_url": "https://files.invalid/fma_medium.zip", "archive_directory": "fma_medium",
            "metadata_url": "https://files.invalid/fma_metadata.zip", "subsets": ["small", "medium"],
            "split_names": {"training": "train", "validation": "development", "test": "final"},
            "tracks_per_split": {"train": 3, "development": 1, "final": 1}, "max_tracks_per_artist": 2,
            "excluded_genres": ["Spoken"], "excluded_file_prefixes": ["music/WFMU/"],
            "page_request_interval_seconds": 0},
    }
    document.update(deepcopy(sections))
    return document


def wav_bytes(samples, rate):
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def clip_samples(seed, rate, channels=1, seconds=CLIP_SECONDS, level=3000):
    return noise(seconds, rate, channels=channels, level=level, seed=seed)


# ---- FLEURS ----------------------------------------------------------------

def fleurs_table(rows):
    """Tab-separated FLEURS table without header; rows are (sentence id, file name, transcript)."""
    lines = []
    for sentence_id, name, transcript in rows:
        lines.append("\t".join([str(sentence_id), name, transcript, transcript.lower(), "20", "48000", "FEMALE"]))
    return "\n".join(lines) + "\n"


def fleurs_archive(directory, published, utterances):
    """A tar.gz of `<published>/<name>.wav` members and the matching table; utterances are (sid, name, text)."""
    archive = directory / f"{published}.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        for index, (_, name, _) in enumerate(utterances):
            data = wav_bytes(clip_samples(1000 + index + (0 if published == "train" else 500), SPEECH_RATE), SPEECH_RATE)
            member = tarfile.TarInfo(f"{published}/{name}")
            member.size = len(data)
            output.addfile(member, io.BytesIO(data))
    table = directory / f"{published}.tsv"
    table.write_text(fleurs_table(utterances), encoding="utf-8")
    return {"table": table, "archive": archive, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}


# ---- ESC-50 ----------------------------------------------------------------

def esc_licence_line(key, title, author, licence):
    return f"- [{key}.ogg]: clip derived from {title} (http://www.freesound.org/people/{author}/sounds/1/) by {author} [{licence}]"


def esc_source(directory, clips):
    """Catalog, LICENSE text and WAV clips; clips are (fold, source, category, target, author, licence)."""
    audio = directory / "audio"
    audio.mkdir()
    catalog = ["filename,fold,target,category,esc10,src_file,take"]
    licence = ["# ESC-50", "", "## Licensing/attribution details for individual clips:", "", "101 - Class:"]
    for index, (fold, source, category, target, author, clip_licence) in enumerate(clips):
        filename = f"{fold}-{source}-A-{target}.wav"
        catalog.append(f"{filename},{fold},{target},{category},False,{source},A")
        licence.append(esc_licence_line(f"{fold}-{source}-A", f"{category} {index}.wav", author, clip_licence))
        (audio / filename).write_bytes(wav_bytes(clip_samples(2000 + index, CLICK_RATE, seconds=5), CLICK_RATE))
    catalog_path, text_path = directory / "esc50.csv", directory / "LICENSE"
    catalog_path.write_text("\n".join(catalog) + "\n", encoding="utf-8")
    text_path.write_text("\n".join(licence) + "\n", encoding="utf-8")
    return {"catalog": catalog_path, "licence_text": text_path, "audio": audio}


# ---- Free Music Archive -----------------------------------------------------

TRACK_COLUMNS = ["track_id", "artist_id", "artist_name", "license_url", "license_title", "track_file",
                 "track_title", "track_url"]


def fma_track(track_id, artist, split, genre="Rock", subset="small", licence="http://creativecommons.org/licenses/by/3.0/",
              file_prefix="music/a/", title=None):
    return {"track_id": track_id, "artist": artist, "split": split, "genre": genre, "subset": subset,
            "licence": licence, "file_prefix": file_prefix, "title": title or f"Track {track_id}"}


def fma_source(directory, tracks, corrupt_checksums=()):
    """The two metadata tables, a zip of MP3 members with its checksums file; returns inputs and the zip path.

    The checksums file of the tracks named in `corrupt_checksums` states a wrong digest.
    """
    with (directory / "tracks.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["", "set", "set", "track"])
        writer.writerow(["", "split", "subset", "genre_top"])
        writer.writerow(["track_id", "", "", ""])
        for track in tracks:
            writer.writerow([track["track_id"], track["split"], track["subset"], track["genre"]])
    with (directory / "raw_tracks.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(TRACK_COLUMNS)
        for track in tracks:
            writer.writerow([track["track_id"], track["artist"], f"Artist {track['artist']}", track["licence"],
                             "Attribution", f"{track['file_prefix']}{track['track_id']}.mp3", track["title"],
                             f"http://freemusicarchive.org/music/Artist_{track['artist']}/{track['track_id']}"])
    archive_path = directory / "fma_medium.zip"
    checksums = []
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_STORED) as archive:
        for index, track in enumerate(tracks):
            buffer = io.BytesIO()
            sf.write(buffer, clip_samples(3000 + index, MUSIC_RATE, channels=2, seconds=4, level=2000).astype("float32") / 32768,
                     MUSIC_RATE, format="MP3")
            name = f"{track['track_id']:06d}"
            archive.writestr(f"fma_medium/{name[:3]}/{name}.mp3", buffer.getvalue())
            stated = "0" * 40 if track["track_id"] in corrupt_checksums else hashlib.sha1(buffer.getvalue()).hexdigest()
            checksums.append(f"{stated}  {name[:3]}/{name}.mp3")
        archive.writestr("fma_medium/checksums", "\n".join(checksums) + "\n")
    return {"tracks": directory / "tracks.csv", "raw_tracks": directory / "raw_tracks.csv"}, archive_path


def page_reader(tracks, overrides=None, status=200):
    """A licence-page reader: each track page shows the licence the metadata gave, unless overridden.

    `overrides` maps a track id to the licence URL its page shows now (None: the page is gone).
    """
    by_page = {f"/{track['track_id']}": track["licence"] for track in tracks}
    by_page.update({f"/{track_id}": url for track_id, url in (overrides or {}).items()})

    def read(url):
        licence_url = by_page["/" + url.rsplit("/", 1)[1]]
        if licence_url is None:
            return {"http_status": 404, "licence_url": None}
        return {"http_status": status, "licence_url": licence_url}
    return read
