"""Import ESC-50 keyboard, mouse and knock clips as `keyboard`, `mouse` and `knock_tap` negatives.

The dataset as a whole is CC BY-NC 3.0 (the `LICENSE` file of the repository), so every record states
that id and the non-commercial term; each clip's own Freesound licence and author are kept in its
attribution. The fold is the split group and the configuration maps folds to splits. ESC-50 keeps a
source recording inside one fold, but one uploader can appear in several, so a clip of an uploader who
also has a clip in an earlier split is left out of the later split. Clips under a licence the owner
excluded (CC Sampling+) are left out and the exclusion is recorded.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Callable

from .clip_preparation import prepare_clips
from .http_sources import fetch_file
from .native_audio import decode_native, load_normalization_policy
from .negative_records import Licence, RecordSet
from .source_configuration import SPLITS

SOURCE = "esc50"
LICENCE_ID = "CC-BY-NC-3.0"
LICENCE_NAME = "Creative Commons Attribution-NonCommercial 3.0 Unported"
LICENCE_URL = "http://creativecommons.org/licenses/by-nc/3.0/"
CITATION = "ESC-50 (Piczak 2015, doi 10.1145/2733373.2806390)"
# Licences a clip can carry in the repository's LICENSE file.
CLIP_LICENCES = ("CC0", "CC-BY", "CC-BY-NC", "CC-Sampling+")
MAXIMUM_LICENCE_LINE = 2000
DERIVATION_PREFIX = "clip derived from "
MAXIMUM_CLIP_BYTES = 8 << 20
CATALOG_COLUMNS = ("filename", "fold", "target", "category", "src_file", "take")
OWNER_EXCLUSION_NOTE = "clips under the retired CC Sampling+ licence are dropped"


def parse_clip_licences(text: str) -> dict[str, dict]:
    """Clip key (`<fold>-<source>-<take>`) to its title, Freesound URL, author and licence.

    The `LICENSE` file lists a clip as
    `- [<key>.ogg]: clip derived from <title> (<url>) by <author> [<licence>]`. The grammar is read from
    the ends of the line inwards, because a title may itself hold brackets, parentheses or " by ".
    """
    clips = {}
    for line in text.splitlines():
        if not line.startswith("- ["):
            continue
        if len(line) > MAXIMUM_LICENCE_LINE:
            raise ValueError("esc50_licence_line")
        key, marker, rest = line[3:].partition(".ogg]:")
        rest = rest.strip().removeprefix(DERIVATION_PREFIX) if rest.strip().startswith(DERIVATION_PREFIX) else None
        if not marker or rest is None:
            raise ValueError("esc50_licence_line")
        body, bracket, licence = rest.rpartition(" [")
        if not bracket or not licence.endswith("]"):
            raise ValueError("esc50_licence_line")
        title_and_url, by, author = body.rpartition(" by ")
        opening = title_and_url.rfind("(")
        if not by or opening < 0 or not title_and_url.endswith(")"):
            raise ValueError("esc50_licence_line")
        clips[key] = {"title": title_and_url[:opening].strip(), "url": title_and_url[opening + 1:-1],
                      "author": author.strip(), "licence": licence[:-1]}
    return clips


def read_catalog(path: Path) -> list[dict]:
    """The rows of `meta/esc50.csv`."""
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(CATALOG_COLUMNS) <= set(reader.fieldnames or ()):
            raise ValueError("esc50_catalog_columns")
        return list(reader)


def clip_key(filename: str) -> str:
    """`1-137-A-32.wav` to `1-137-A` (the target number is not part of the licence key)."""
    return filename.rsplit(".", 1)[0].rsplit("-", 1)[0]


def acquire(configuration: dict, source_directory: Path, fetch=fetch_file) -> dict:
    """Download the catalog, the LICENSE file and the audio of the configured categories."""
    section = configuration["esc50"]
    base = f"{section['raw_base_url']}/{section['commit']}"
    downloads = Path(source_directory) / "downloads"
    catalog, licence = downloads / "esc50.csv", downloads / "LICENSE"
    fetch(f"{base}/meta/esc50.csv", catalog)
    fetch(f"{base}/LICENSE", licence)
    audio = downloads / "audio"
    for row in read_catalog(catalog):
        if row["category"] in section["categories"]:
            fetch(f"{base}/audio/{row['filename']}", audio / row["filename"])
    return {"catalog": catalog, "licence_text": licence, "audio": audio}


def _licence(clip: dict, row: dict) -> Licence:
    return Licence(
        id=LICENCE_ID, name=LICENCE_NAME, url=LICENCE_URL, non_commercial=True,
        attribution=(f"{clip['author']}, \"{clip['title']}\", Freesound {clip['url']} (clip licence "
                     f"{clip['licence']}); {CITATION}, fold {row['fold']}, licence CC BY-NC 3.0, "
                     "non-commercial use only; modified: resampled to 16 kHz mono and level-scaled"))


def _author_splits(selected: list[dict]) -> dict[str, str]:
    """The earliest split in which each uploader has a clip."""
    earliest = {}
    for item in selected:
        author, split = item["clip"]["author"], item["split"]
        if author not in earliest or SPLITS.index(split) < SPLITS.index(earliest[author]):
            earliest[author] = split
    return earliest


def import_esc50(configuration: dict, source_directory: Path, inputs: dict,
                 progress: Callable[[str], None] = lambda message: None) -> Path:
    """Convert the configured categories to canonical clips and write the records document."""
    section = configuration["esc50"]
    policy = load_normalization_policy(configuration["normalization_policy"])
    recordset = RecordSet(SOURCE, source_directory, policy.target_rate)
    licences = parse_clip_licences(Path(inputs["licence_text"]).read_text(encoding="utf-8"))
    exclusions, selected = [], []
    for row in read_catalog(inputs["catalog"]):
        if row["category"] not in section["categories"]:
            continue
        split = section["fold_splits"].get(row["fold"])
        clip = licences.get(clip_key(row["filename"]))
        if split is None:
            exclusions.append({"id": row["filename"], "reason": "fold_not_assigned"})
        elif clip is None:
            exclusions.append({"id": row["filename"], "split": split, "reason": "licence_missing"})
        elif clip["licence"] in section["excluded_clip_licences"]:
            exclusions.append({"id": row["filename"], "split": split, "reason": "clip_licence_excluded",
                               "clip_licence": clip["licence"], "decision": OWNER_EXCLUSION_NOTE})
        elif clip["licence"] not in CLIP_LICENCES:
            exclusions.append({"id": row["filename"], "split": split, "reason": "clip_licence_unknown"})
        else:
            selected.append({"row": row, "clip": clip, "split": split})
    earliest = _author_splits(selected)
    selected.sort(key=lambda item: (SPLITS.index(item["split"]), item["row"]["filename"]))
    for item in selected:
        row, clip, split = item["row"], item["clip"], item["split"]
        if earliest[clip["author"]] != split:
            exclusions.append({"id": row["filename"], "split": split, "reason": "author_in_earlier_split",
                               "author": clip["author"], "earlier_split": earliest[clip["author"]]})
            continue
        path = Path(inputs["audio"]) / row["filename"]
        if path.stat().st_size > MAXIMUM_CLIP_BYTES:
            exclusions.append({"id": row["filename"], "split": split, "reason": "clip_too_large"})
            continue
        content = path.read_bytes()
        native, rate, subtype = decode_native(content)
        kind = section["categories"][row["category"]]
        exclusions += prepare_clips(
            recordset=recordset, native=native, rate=rate, policy=policy, level=configuration["levels"][kind],
            seed=configuration["selection_seed"], base_id=f"{SOURCE}-{Path(row['filename']).stem}", kind=kind,
            split=split, split_group=f"{SOURCE}-fold-{row['fold']}", licence=_licence(clip, row),
            occasion_authority="retained_source_occasion", phrase_absence=None,
            provenance={"native_id": row["filename"], "category": row["category"], "fold": row["fold"],
                        "freesound_url": clip["url"], "author": clip["author"], "clip_licence": clip["licence"],
                        "native_subtype": subtype, "native_file_sha256": hashlib.sha256(content).hexdigest(),
                        "commit": section["commit"]})
    progress(f"{len(recordset.clips)} clips, {len(exclusions)} exclusions")
    phrase_absence = {"method": "none", "scope": "non-voice categories",
                      "note": "ESC-50 categories are keyboard, mouse and knock sounds; the clips were not "
                              "screened for speech and no absence of the phrase is claimed"}
    licence_terms = {"id": LICENCE_ID, "name": LICENCE_NAME, "url": LICENCE_URL, "non_commercial": True,
                     "evidence": "LICENSE file of the ESC-50 repository at the pinned commit: the dataset as a "
                                 "whole is available under the Creative Commons Attribution-NonCommercial license",
                     "consequence": "a head trained on these clips stays non-commercial",
                     "clip_licences_excluded": section["excluded_clip_licences"],
                     "exclusion_decision": OWNER_EXCLUSION_NOTE}
    document = recordset.document(licence_terms=licence_terms, phrase_absence=phrase_absence,
                                  configuration=section, exclusions=exclusions, quarantine=[])
    return recordset.write(document)
