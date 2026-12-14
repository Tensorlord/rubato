"""Import FLEURS Polish read speech as `speech` negatives.

FLEURS has no speaker field, so the published split is the split group: the corpus guarantees different
speakers between its train and test splits only, hence the train split goes to `train`, the test split
to the held-out `final` split, and the dev split is dropped (its speakers cannot be placed). Every
transcript, raw and normalised, goes through a pattern screen for the wake phrase; a match quarantines the
utterance before any audio is read. The screen is a regular expression: a non-match is not proof that the
phrase is absent (it misses spellings it did not anticipate). The licence is CC BY 4.0 (Hugging Face dataset card of `google/fleurs`).
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
from typing import Callable

from .clip_preparation import prepare_clips
from .http_sources import DownloadError, fetch_document, fetch_file
from .native_audio import decode_native, load_normalization_policy
from .negative_records import Licence, RecordSet
from .source_configuration import SPLITS

# `native_audio` has put the package directory on `sys.path`, where the top-level modules live.
from acquire_public_negatives import TARGET  # noqa: E402

SOURCE = "fleurs-pl"
KIND = "speech"
LICENCE_ID = "CC-BY-4.0"
LICENCE_NAME = "Creative Commons Attribution 4.0 International"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
CITATION = "FLEURS (Conneau et al. 2022, arXiv:2205.12446), Google"
SCREEN = ("pattern screen (regular expression TARGET of acquire_public_negatives: hey spotify, spot ify, spotify) on "
          "the casefolded transcripts; a match quarantines the clip, a non-match is not proof of absence")
# Columns of a FLEURS table (no header row): sentence id, file name, raw transcription, normalised
# transcription, characters, sample count, gender.
SENTENCE_ID, FILE_NAME, RAW_TRANSCRIPT, NORMALISED_TRANSCRIPT = 0, 1, 2, 3
MINIMUM_COLUMNS = 7
MAXIMUM_MEMBER_BYTES = 64 << 20
MAXIMUM_TABLE_BYTES = 64 << 20


def _words(text: str) -> str:
    """Casefolded words separated by single spaces; punctuation only separates (a scanner, not a pattern)."""
    return " ".join("".join(character if character.isalnum() else " " for character in text.casefold()).split())


def contains_phrase(*transcripts: str) -> bool:
    """Whether the pattern screen matches any transcript (the pattern the LibriSpeech acquisition uses).

    A match quarantines the clip; a non-match does not show that the phrase is absent.
    """
    return any(TARGET.search(_words(text)) is not None for text in transcripts)


def read_table(path: Path) -> dict[str, dict]:
    """File name to its row of a FLEURS table; a repeated file name or a short row is refused."""
    if Path(path).stat().st_size > MAXIMUM_TABLE_BYTES:
        raise DownloadError("table_too_large")
    table = {}
    text = Path(path).read_text(encoding="utf-8-sig")
    for row in csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE):
        if len(row) < MINIMUM_COLUMNS:
            raise ValueError("fleurs_table_row")
        if row[FILE_NAME] in table:
            raise ValueError("fleurs_table_duplicate")
        table[row[FILE_NAME]] = {"sentence_id": row[SENTENCE_ID], "raw": row[RAW_TRANSCRIPT],
                                 "normalised": row[NORMALISED_TRANSCRIPT], "gender": row[MINIMUM_COLUMNS - 1]}
    return table


def acquire(configuration: dict, source_directory: Path, fetch=fetch_file) -> dict:
    """Download the tables and audio archives of the configured splits; return their paths and digests.

    Each archive is verified against the sha256 the Hugging Face tree listing of the pinned revision
    states for it.
    """
    section = configuration["fleurs_polish"]
    revision, directory = section["revision"], section["language_directory"]
    listing = json.loads(fetch_document(f"{section['tree_api_url']}/{revision}/{directory}/audio"))
    published_digest = {PurePosixPath(item["path"]).name: item["lfs"]["oid"] for item in listing if "lfs" in item}
    inputs = {}
    for published in section["splits"]:
        base = f"{section['file_base_url']}/{revision}/{directory}"
        table = Path(source_directory) / "downloads" / f"{published}.tsv"
        archive = Path(source_directory) / "downloads" / f"{published}.tar.gz"
        expected = published_digest.get(f"{published}.tar.gz")
        if expected is None:
            raise DownloadError("publisher_digest_missing")
        fetch(f"{base}/{published}.tsv", table)
        digest = fetch(f"{base}/audio/{published}.tar.gz", archive, expected)
        inputs[published] = {"table": table, "archive": archive, "archive_sha256": digest}
    return inputs


def _licence(published: str, stem: str, sentence_id: str) -> Licence:
    return Licence(
        id=LICENCE_ID, name=LICENCE_NAME, url=LICENCE_URL, non_commercial=False,
        attribution=(f"{CITATION}; Polish {published} utterance {stem}, sentence {sentence_id}; licence CC BY 4.0; "
                     "modified: cropped, resampled to 16 kHz mono and level-scaled"))


def import_fleurs_polish(configuration: dict, source_directory: Path, inputs: dict,
                         progress: Callable[[str], None] = lambda message: None) -> Path:
    """Convert the archives to canonical clips and write the records document; return its path."""
    section = configuration["fleurs_polish"]
    policy = load_normalization_policy(configuration["normalization_policy"])
    recordset = RecordSet(SOURCE, source_directory, policy.target_rate)
    level = configuration["levels"][KIND]
    exclusions, quarantine = [], []
    ordered = sorted(section["splits"].items(), key=lambda item: SPLITS.index(item[1]))
    for published, split in ordered:
        table = read_table(inputs[published]["table"])
        group = f"{SOURCE}-{published}"
        seen = set()
        with tarfile.open(inputs[published]["archive"], "r|gz") as archive:
            for member in archive:
                name = PurePosixPath(member.name).name
                if not member.isfile() or not name.endswith(".wav"):
                    continue
                row = table.get(name)
                if row is None:
                    exclusions.append({"id": name, "split": split, "reason": "member_without_transcript"})
                    continue
                seen.add(name)
                stem = PurePosixPath(name).stem
                if contains_phrase(row["raw"], row["normalised"]):
                    quarantine.append({"id": f"{SOURCE}-{published}-{stem}", "split": split,
                                       "sentence_id": row["sentence_id"], "reason": "normalized_target_phrase_match"})
                    continue
                if member.size > MAXIMUM_MEMBER_BYTES:
                    exclusions.append({"id": name, "split": split, "reason": "member_too_large"})
                    continue
                native, rate, subtype = decode_native(archive.extractfile(member).read())
                exclusions += prepare_clips(
                    recordset=recordset, native=native, rate=rate, policy=policy, level=level,
                    seed=configuration["selection_seed"], base_id=f"{SOURCE}-{published}-{stem}", kind=KIND,
                    split=split, split_group=group, licence=_licence(published, stem, row["sentence_id"]),
                    occasion_authority="conservative_group_not_independent_occasion_claim",
                    phrase_absence={"method": "transcript_check",
                                    "reference": f"{SOURCE} {published} sentence {row['sentence_id']} "
                                                 f"revision {section['revision']}: {SCREEN}"},
                    provenance={"native_id": name, "published_split": published,
                                "sentence_id": row["sentence_id"], "gender": row["gender"],
                                "native_subtype": subtype, "archive_sha256": inputs[published]["archive_sha256"],
                                "revision": section["revision"]})
        for name in sorted(set(table) - seen):
            exclusions.append({"id": name, "split": split, "reason": "transcript_without_member"})
        progress(f"{published}: {len(recordset.clips)} clips so far, {len(quarantine)} quarantined")
    # `transcript_check` is the schema's value for a transcript-based record (PHRASE_ABSENCE_METHODS); the
    # check behind it is the pattern screen described in SCREEN.
    phrase_absence = {"method": "transcript_check", "scope": "every clip", "screen": SCREEN,
                      "quarantined_utterances": len(quarantine),
                      "dropped_splits": section["dropped_splits"],
                      "dropped_reason": "the corpus gives no speaker field and its card and paper disagree on "
                                        "which splits the dev speakers are disjoint from"}
    licence_terms = {"id": LICENCE_ID, "name": LICENCE_NAME, "url": LICENCE_URL, "non_commercial": False,
                     "attribution": f"{CITATION}; indicate modifications (cropping, resampling, level scaling)",
                     "evidence": "Hugging Face dataset card google/fleurs, field license: cc-by-4.0"}
    document = recordset.document(licence_terms=licence_terms, phrase_absence=phrase_absence,
                                  configuration=section, exclusions=exclusions, quarantine=quarantine)
    return recordset.write(document)
