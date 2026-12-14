#!/usr/bin/env python3
"""Safely acquire bounded, licensed public negatives into an ignored directory."""

from __future__ import annotations
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from prepared_runtime import private_destination
from prepared_runtime.dataset import FORMAT
from prepared_runtime.document_schema import EXTERNAL_NEGATIVES

LIBRI_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
LIBRI_MD5_URL = "https://www.openslr.org/resources/12/md5sum.txt"
LIBRI_MD5 = "42e2234ba48799c1f50f24a7926300a1"
ZENODO_URL = "https://zenodo.org/api/records/1227121"
DEMAND = {
    "npark": ("NPARK_16k.zip", "80f1385a34d7f1705758926b57f138ce"),
    "straffic": ("STRAFFIC_16k.zip", "2efa87262f272bbf9ba578088e81939c"),
    "ooffice": ("OOFFICE_16k.zip", "7b61cc2d182d5a654cb9c3101ddd4041"),
}
# Pattern screen of transcripts for the wake phrase (LibriSpeech here, FLEURS Polish in negative_sources). A match
# quarantines the clip; a non-match is not proof of absence.
TARGET = re.compile(r"\bhey\s*(?:spotify|spot\s*ify)\b|\bspotify\b", re.I)


def checksum(p: Path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def get(url, p):
    if p.exists():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_suffix(p.suffix + ".partial")
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "spc-public-negatives/1"}),
        timeout=120,
    ) as r, part.open("wb") as w:
        shutil.copyfileobj(r, w, 1048576)
    part.replace(p)


def verify(p, expected, algorithm="md5"):
    if checksum(p, algorithm).lower() != expected.lower():
        raise RuntimeError(f"publisher digest mismatch: {p.name}")


def run(*args):
    subprocess.run(args, check=True)


def seconds(p):
    return float(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(p),
            ],
            text=True,
            capture_output=True,
            check=True,
        ).stdout
    )


def convert(source, dest, limit=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source)]
    if limit:
        command += ["-t", str(limit)]
    run(*command, "-ac", str(FORMAT["channels"]), "-ar", str(FORMAT["sample_rate"]), "-c:a", FORMAT["encoding"], str(dest))


def safe_tar(archive, dest):
    with tarfile.open(archive) as f:
        members = f.getmembers()
        if any(
            PurePosixPath(m.name).is_absolute()
            or ".." in PurePosixPath(m.name).parts
            or m.issym()
            or m.islnk()
            or m.isdev()
            for m in members
        ):
            raise RuntimeError("unsafe tar member")
        f.extractall(dest, members=members, filter="data")


def safe_zip(archive, dest):
    with zipfile.ZipFile(archive) as f:
        for m in f.infolist():
            n = PurePosixPath(m.filename)
            if (
                n.is_absolute()
                or ".." in n.parts
                or ((m.external_attr >> 16) & 0o170000) == 0o120000
            ):
                raise RuntimeError("unsafe zip member")
        f.extractall(dest)


def git_guard(destination, git_root):
    try:
        private_destination.require_private_destination(destination, repository=git_root)
    except private_destination.PrivateDestinationRefused as refusal:
        if refusal.reason == private_destination.TRACKED:
            raise RuntimeError("destination is tracked") from None
        raise RuntimeError("destination is not ignored") from None


def splits(readers):
    ranked = sorted(
        readers,
        key=lambda r: hashlib.sha256(
            f"librispeech-dev-clean-reader-{r}".encode()
        ).hexdigest(),
    )
    n = len(ranked)
    dev = max(2, round(n * 0.15))
    held = max(2, round(n * 0.15))
    train = n - dev - held
    if train < 1:
        raise RuntimeError("insufficient reader groups for stable 70/15/15 split")
    return {
        r: ("train" if i < train else "development" if i < train + dev else "held_out")
        for i, r in enumerate(ranked)
    }


def locked_splits(readers, provenance):
    lock = provenance / "reader-split-assignment.json"
    generated = splits(readers)
    if lock.exists():
        saved = json.loads(lock.read_text(encoding="utf-8"))
        if saved != generated:
            raise RuntimeError("reader selection conflicts with persisted split lock")
        return saved
    lock.write_text(
        json.dumps(generated, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--git-root", type=Path, required=True)
    parser.add_argument("--max-speech-seconds", type=int, default=7200)
    parser.add_argument("--noise-seconds", type=int, default=300)
    a = parser.parse_args()
    root = a.destination
    git_guard(root, a.git_root)  # Must happen before any destination write.
    if min(a.max_speech_seconds, a.noise_seconds) <= 0:
        raise RuntimeError("durations must be positive")
    archives, extracted, audio, prov = [
        root / x for x in ("archives", "extracted", "audio", "provenance")
    ]
    for d in (archives, extracted, audio, prov):
        d.mkdir(parents=True, exist_ok=True)
    md5list = prov / "openslr-12-md5sum.txt"
    get(LIBRI_MD5_URL, md5list)
    if f"{LIBRI_MD5}  dev-clean.tar.gz" not in md5list.read_text(encoding="utf-8"):
        raise RuntimeError("OpenSLR publisher listing changed")
    record_path = prov / "zenodo-1227121.json"
    get(ZENODO_URL, record_path)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    zfiles = {x["key"]: x for x in record["files"]}
    la = archives / "dev-clean.tar.gz"
    get(LIBRI_URL, la)
    verify(la, LIBRI_MD5)
    libri = extracted / "LibriSpeech" / "dev-clean"
    if not libri.exists():
        safe_tar(la, extracted)
    demand = {}
    for env, (name, md5) in DEMAND.items():
        if zfiles[name]["checksum"] != f"md5:{md5}":
            raise RuntimeError(f"Zenodo listing changed for {name}")
        archive = archives / name
        get(zfiles[name]["links"]["self"], archive)
        verify(archive, md5)
        d = extracted / env
        if not d.exists():
            safe_zip(archive, d)
        demand[env] = d
    pdf = prov / "DEMAND.pdf"
    get(zfiles["DEMAND.pdf"]["links"]["self"], pdf)
    verify(pdf, zfiles["DEMAND.pdf"]["checksum"].removeprefix("md5:"))
    text = {}
    for t in libri.rglob("*.trans.txt"):
        for line in t.read_text(encoding="utf-8").splitlines():
            u, s = line.split(" ", 1)
            text[u] = s
    groups = defaultdict(list)
    for f in libri.rglob("*.flac"):
        groups[f.relative_to(libri).parts[0]].append(f)
    chosen = []
    total = 0.0
    for reader in sorted(groups):
        length = sum(seconds(p) for p in groups[reader])
        if len(chosen) >= 6 and total + length > a.max_speech_seconds:
            continue
        chosen.append(reader)
        total += length
    if len(chosen) < 6:
        raise RuntimeError("need six whole reader groups")
    assigned = locked_splits(chosen, prov)
    files = []
    quarantined = []

    def row(
        relative, role, source, lic, attrib, session, split, condition, screen, lineage
    ):
        return {
            "name": relative.as_posix(),
            "sha256": checksum(root / relative),
            "source_kind": "external_licensed",
            "role": role,
            "source_id": source,
            "license_id": lic,
            "attribution_id": attrib,
            "source_session": session,
            "split": split,
            "microphone_route": "dataset_original_unknown",
            "condition": condition,
            "transcript_screen_status": screen,
            "lineage": lineage,
        }

    for reader in chosen:
        session = f"librispeech-dev-clean-reader-{reader}"
        for flac in sorted(groups[reader]):
            u = flac.stem
            sentence = text.get(u)
            if sentence is None:
                raise RuntimeError(f"missing transcript for {u}")
            if TARGET.search(" ".join(sentence.casefold().split())):
                quarantined.append(
                    {
                        "source_id": "librispeech-dev-clean",
                        "utterance_id": u,
                        "reason": "normalized_target_phrase_match",
                    }
                )
                continue
            relative = Path("audio") / "librispeech-dev-clean" / reader / f"{u}.wav"
            convert(flac, root / relative)
            files.append(
                row(
                    relative,
                    "speech_negative",
                    "librispeech-dev-clean",
                    "cc-by-4.0",
                    "librispeech-attribution",
                    session,
                    assigned[reader],
                    "public_read_speech",
                    "target_phrase_absent",
                    [f"original-flac:{u}", session],
                )
            )
    for env, d in demand.items():
        original = next(
            (
                p
                for p in sorted(d.rglob("*.wav"))
                if p.stem.casefold() in {"ch01", "channel01"}
            ),
            None,
        )
        if original is None:
            raise RuntimeError(f"no channel 01 for {env}")
        relative = Path("audio") / "demand" / f"{env}-ch01-first-{a.noise_seconds}s.wav"
        convert(original, root / relative, a.noise_seconds)
        session = f"demand-{env}-original-recording"
        files.append(
            row(
                relative,
                "ambient_negative",
                f"demand-{env}-16k-v1.0",
                "cc-by-sa-3.0",
                "demand-attribution",
                session,
                "train",
                "public_environment",
                "source_description_only",
                [f"original-wav:demand-{env}-{original.name}", session],
            )
        )
    (prov / "transcript-screening-quarantine.json").write_text(
        json.dumps(quarantined, indent=2) + "\n", encoding="utf-8"
    )
    sources = {
        "librispeech-dev-clean": {
            "release": "LibriSpeech ASR corpus dev-clean",
            "url": "https://www.openslr.org/12",
            "archive_url": LIBRI_URL,
            "publisher_md5": LIBRI_MD5,
            "archive_sha256": checksum(la),
            "publisher_checksum_url": LIBRI_MD5_URL,
        }
    }
    sources.update(
        {
            f"demand-{e}-16k-v1.0": {
                "release": "DEMAND v1.0 16 kHz",
                "url": "https://zenodo.org/records/1227121",
                "archive_url": zfiles[n]["links"]["self"],
                "publisher_md5": m,
                "archive_sha256": checksum(archives / n),
                "publisher_record_url": ZENODO_URL,
            }
            for e, (n, m) in DEMAND.items()
        }
    )
    manifest = {
        **EXTERNAL_NEGATIVES.fields(),
        "format": dict(FORMAT),
        "files": files,
        "sources": sources,
        "licenses": {
            "cc-by-4.0": {
                "name": "Creative Commons Attribution 4.0 International",
                "url": "https://creativecommons.org/licenses/by/4.0/",
            },
            "cc-by-sa-3.0": {
                "name": "Creative Commons Attribution-ShareAlike 3.0 Unported",
                "url": "https://creativecommons.org/licenses/by-sa/3.0/",
            },
        },
        "attributions": {
            "librispeech-attribution": {
                "credit": "LibriSpeech corpus, Panayotov et al.; OpenSLR resource 12."
            },
            "demand-attribution": {
                "credit": "DEMAND dataset by Joachim Thiemann, Nobutaka Ito, and Emmanuel Vincent; supported by Inria VERSAMUS."
            },
        },
        "screening": {
            "speech": "normalized transcript target-variant regex; matches quarantined before conversion; no human verification claimed",
            "ambient": "source description only: environmental recordings can contain intelligible speech; no target-phrase absence claim and no development/final use",
        },
        "transformation": {
            "tool": "acquire_public_negatives.py",
            "audio": "ffmpeg mono 16 kHz PCM signed 16-bit WAV; DEMAND first configured seconds from original channel 01",
            "source_split_rule": "LibriSpeech whole-reader groups use stable SHA-256 ranked 70/15/15 allocation; DEMAND recording groups train-only and one simultaneous channel only",
            "laboratory_scope": "DEMAND exposure is training/laboratory stress audio, not verified false-activation evidence",
        },
        "reader_split_assignment": assigned,
    }
    (root / "external_licensed_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "files": len(files),
                "speech_seconds": round(
                    sum(
                        seconds(root / x["name"])
                        for x in files
                        if x["role"] == "speech_negative"
                    ),
                    1,
                ),
                "ambient_seconds": round(
                    sum(
                        seconds(root / x["name"])
                        for x in files
                        if x["role"] == "ambient_negative"
                    ),
                    1,
                ),
                "quarantined_transcript_matches": len(quarantined),
                "reader_split_assignment": assigned,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
