"""Import Creative Commons music as `music` negatives (Free Music Archive, small and medium subsets).

A track is eligible when its licence in the 2017 metadata is CC BY (any version or port), CC0 or Public
Domain Mark, its genre is not excluded and its file is not under an excluded prefix (the WFMU live
sessions, whose licences changed). Licences have changed since 2017, so a track is taken only when its
current page shows the same licence; a page that is gone or differs excludes the track, and both
readings are recorded with the date of the second. Artists never cross splits: the corpus split is by
artist. At most N tracks per artist are taken, in a seeded order stratified by genre.

Phrase absence: vocal music is assumed not to contain the phrase, with no listening check. The records
say so as an owner's assumption; nothing here verifies it.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
import hashlib
from pathlib import Path
import time
from typing import Callable
import urllib.parse
import zipfile

import soundfile as sf

from .clip_preparation import prepare_clips
from .http_sources import RangeFile, http_range_reader, probe_document
from .native_audio import decode_native, load_normalization_policy
from .negative_records import Licence, RecordSet
from .source_configuration import SPLITS

SOURCE = "fma"
KIND = "music"
CITATION = "Free Music Archive; FMA dataset (Defferrard et al., ISMIR 2017, arXiv:1612.01840)"
TRACK_TABLE = "fma_metadata/tracks.csv"
RAW_TRACK_TABLE = "fma_metadata/raw_tracks.csv"
LICENCE_HOST = "creativecommons.org"
# Licence families the owner's rule admits: CC BY, CC0 and Public Domain Mark. Everything else (NC, SA,
# ND, the retired public-domain tag) is refused.
ALLOWED_FAMILIES = {("licenses", "by"): "CC-BY", ("publicdomain", "zero"): "CC0", ("publicdomain", "mark"): "PDM"}
MAXIMUM_PAGE_BYTES = 4 << 20
MAXIMUM_TRACK_BYTES = 64 << 20
MAXIMUM_FIELD_BYTES = 1 << 24
OWNER_ASSUMPTION = {
    "method": "owner_assumption",
    "decision": "tracks are taken on this assumption, without a listening check or a transcript screen",
    "statement": "vocal music from the Free Music Archive is assumed not to contain the wake phrase",
    "listening_check": False,
    "transcript_screen": False,
    "verified": False,
}


@dataclass(frozen=True)
class Candidate:
    track_id: int
    split: str
    artist_id: str
    artist_name: str
    genre: str
    title: str
    page_url: str
    file_name: str
    licence_url: str
    licence_title: str


def licence_identity(url: str) -> tuple[str, str] | None:
    """`(licence id, canonical url)` of an admitted licence URL, else None.

    `/licenses/by/3.0/us/` is `CC-BY-3.0-US`, `/publicdomain/zero/1.0/` is `CC0-1.0`; the canonical URL
    ignores scheme and trailing slash so that two spellings of one licence compare equal.
    """
    parsed = urllib.parse.urlparse(url.strip())
    segments = [part for part in parsed.path.split("/") if part]
    if parsed.hostname is None or parsed.hostname.lower() != LICENCE_HOST or len(segments) < 3:
        return None
    family = ALLOWED_FAMILIES.get((segments[0], segments[1]))
    if family is None:
        return None
    suffix = "-".join(part.upper() for part in [segments[2], *segments[3:]])
    return f"{family}-{suffix}", f"{LICENCE_HOST}/{'/'.join(segments)}"


class _LicenceLink(HTMLParser):
    """The first `<a>` or `<link>` whose `rel` has the token `license`."""

    def __init__(self):
        super().__init__()
        self.href = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if self.href is None and tag in ("a", "link") and "license" in (values.get("rel") or "").split():
            self.href = values.get("href")


def read_page_licence(page_url: str) -> dict:
    """The licence a track page declares today: `{http_status, licence_url}`."""
    status, body = probe_document(page_url.replace("http://", "https://", 1), MAXIMUM_PAGE_BYTES)
    parser = _LicenceLink()
    if status == 200:
        parser.feed(body.decode("utf-8", errors="replace"))
    return {"http_status": status, "licence_url": parser.href}


def _columns(header: list[str], names: tuple[str, ...]) -> list[int]:
    return [header.index(name) for name in names]


def read_candidates(tracks_csv: Path, raw_tracks_csv: Path, section: dict) -> tuple[list[Candidate], dict]:
    """The eligible tracks of the configured subsets and a count of what each filter removed."""
    previous_limit = csv.field_size_limit(MAXIMUM_FIELD_BYTES)
    try:
        with Path(tracks_csv).open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            groups, names = next(reader), next(reader)
            next(reader)
            pairs = list(zip(groups, names))
            split_column, subset_column, genre_column = (pairs.index(pair) for pair in
                                                         (("set", "split"), ("set", "subset"), ("track", "genre_top")))
            tracks = {int(row[0]): (row[split_column], row[subset_column], row[genre_column]) for row in reader}
        counts = Counter()
        candidates = []
        with Path(raw_tracks_csv).open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            header = next(reader)
            (id_at, artist_at, artist_name_at, licence_at, licence_title_at,
             file_at, title_at, url_at) = _columns(header, (
                "track_id", "artist_id", "artist_name", "license_url", "license_title",
                "track_file", "track_title", "track_url"))
            for row in reader:
                track_id = int(row[id_at])
                split_name, subset, genre = tracks.get(track_id, ("", "", ""))
                if subset not in section["subsets"] or split_name not in section["split_names"]:
                    counts["outside_subsets"] += 1
                elif genre in section["excluded_genres"]:
                    counts["excluded_genre"] += 1
                elif any(row[file_at].startswith(prefix) for prefix in section["excluded_file_prefixes"]):
                    counts["excluded_file_prefix"] += 1
                elif licence_identity(row[licence_at]) is None:
                    counts["licence_not_admitted"] += 1
                else:
                    counts["eligible"] += 1
                    candidates.append(Candidate(
                        track_id=track_id, split=section["split_names"][split_name], artist_id=row[artist_at],
                        artist_name=row[artist_name_at], genre=genre, title=row[title_at], page_url=row[url_at],
                        file_name=f"{track_id:06d}", licence_url=row[licence_at], licence_title=row[licence_title_at]))
    finally:
        csv.field_size_limit(previous_limit)
    return candidates, dict(counts)


def selection_order(candidates: list[Candidate], split: str, seed: int):
    """The split's tracks in a seeded order that cycles through the genres."""
    def key(candidate):
        return hashlib.sha256(f"{seed}:{candidate.track_id}".encode()).digest()

    by_genre = {}
    for candidate in sorted((item for item in candidates if item.split == split), key=key):
        by_genre.setdefault(candidate.genre, []).append(candidate)
    queues = [by_genre[genre] for genre in sorted(by_genre)]
    while any(queues):
        for queue in queues:
            if queue:
                yield queue.pop(0)


def checksum_table(archive: zipfile.ZipFile, directory: str) -> dict[str, str]:
    """`<subdirectory>/<file>.mp3` to the sha1 the archive's own `checksums` file states."""
    lines = archive.read(f"{directory}/checksums").decode("utf-8").splitlines()
    return {name.strip(): digest for digest, _, name in (line.partition("  ") for line in lines) if name}


def acquire(configuration: dict, source_directory: Path, open_zip: Callable[[str], zipfile.ZipFile] = None) -> dict:
    """Extract the two metadata tables from the metadata archive (read by byte ranges)."""
    section = configuration["licensed_music"]
    open_zip = open_zip or open_remote_zip
    downloads = Path(source_directory) / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    paths = {}
    with open_zip(section["metadata_url"]) as archive:
        for key, member in (("tracks", TRACK_TABLE), ("raw_tracks", RAW_TRACK_TABLE)):
            target = downloads / Path(member).name
            if not target.exists():
                partial = target.with_name(target.name + ".partial")
                with archive.open(member) as source, partial.open("wb") as output:
                    while block := source.read(1 << 20):
                        output.write(block)
                partial.replace(target)
            paths[key] = target
    return paths


def open_remote_zip(url: str) -> zipfile.ZipFile:
    """A zip archive on a server that honours byte ranges, read without downloading it."""
    return zipfile.ZipFile(RangeFile(*http_range_reader(url)))


def _licence(candidate: Candidate, identity: str) -> Licence:
    return Licence(
        id=identity, name=candidate.licence_title or identity, url=candidate.licence_url.strip(),
        non_commercial=False,
        attribution=(f"{candidate.artist_name}, \"{candidate.title}\", {candidate.page_url} (licence {identity}); "
                     f"{CITATION}; modified: resampled to 16 kHz mono and level-scaled"))


def import_licensed_music(configuration: dict, source_directory: Path, inputs: dict,
                          open_archive: Callable[[], zipfile.ZipFile],
                          read_licence: Callable[[str], dict] = read_page_licence,
                          now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                          pause: Callable[[float], None] = time.sleep,
                          progress: Callable[[str], None] = lambda message: None) -> Path:
    """Select, check, decode and convert tracks; write the records document and return its path."""
    section = configuration["licensed_music"]
    policy = load_normalization_policy(configuration["normalization_policy"])
    recordset = RecordSet(SOURCE, source_directory, policy.target_rate)
    candidates, filtered = read_candidates(inputs["tracks"], inputs["raw_tracks"], section)
    exclusions, taken = [], Counter()
    with open_archive() as archive:
        checksums = checksum_table(archive, section["archive_directory"])
        for split in sorted(section["tracks_per_split"], key=SPLITS.index):
            accepted, per_artist = 0, Counter()
            for candidate in selection_order(candidates, split, configuration["selection_seed"]):
                if accepted >= section["tracks_per_split"][split]:
                    break
                if per_artist[candidate.artist_id] >= section["max_tracks_per_artist"]:
                    continue
                track = f"{SOURCE}-track-{candidate.track_id}"
                reading_2017 = licence_identity(candidate.licence_url)
                reading_now = read_licence(candidate.page_url)
                pause(section["page_request_interval_seconds"])
                current = licence_identity(reading_now["licence_url"]) if reading_now["licence_url"] else None
                if reading_now["http_status"] != 200:
                    exclusions.append({"id": track, "split": split, "reason": "licence_page_unavailable",
                                       "http_status": reading_now["http_status"]})
                    continue
                if current is None or current[1] != reading_2017[1]:
                    exclusions.append({"id": track, "split": split, "reason": "licence_changed",
                                       "licence_2017": candidate.licence_url, "licence_now": reading_now["licence_url"]})
                    continue
                relative = f"{section['archive_directory']}/{candidate.file_name[:3]}/{candidate.file_name}.mp3"
                try:
                    member = archive.getinfo(relative)
                except KeyError:
                    exclusions.append({"id": track, "split": split, "reason": "archive_member_missing"})
                    continue
                if member.file_size > MAXIMUM_TRACK_BYTES:
                    exclusions.append({"id": track, "split": split, "reason": "track_too_large"})
                    continue
                content = archive.read(member)
                if hashlib.sha1(content).hexdigest() != checksums.get(f"{candidate.file_name[:3]}/{candidate.file_name}.mp3"):
                    exclusions.append({"id": track, "split": split, "reason": "archive_checksum_mismatch"})
                    continue
                try:
                    native, rate, subtype = decode_native(content)
                except (sf.LibsndfileError, RuntimeError):
                    exclusions.append({"id": track, "split": split, "reason": "decode_failed"})
                    continue
                before = len(recordset.clips)
                exclusions += prepare_clips(
                    recordset=recordset, native=native, rate=rate, policy=policy, level=configuration["levels"][KIND],
                    seed=configuration["selection_seed"], base_id=track, kind=KIND, split=split,
                    split_group=f"{SOURCE}-artist-{candidate.artist_id}", licence=_licence(candidate, reading_2017[0]),
                    occasion_authority="retained_source_occasion", phrase_absence=None,
                    provenance={
                        "native_id": relative, "track_id": candidate.track_id, "artist_id": candidate.artist_id,
                        "artist_name": candidate.artist_name, "title": candidate.title, "genre_top": candidate.genre,
                        "track_url": candidate.page_url, "native_subtype": subtype, "archive_sha1": hashlib.sha1(content).hexdigest(),
                        "licence_2017": {"url": candidate.licence_url, "source": "fma_metadata raw_tracks.csv, release 2017"},
                        "licence_page": {"url": candidate.page_url, "licence_url": reading_now["licence_url"],
                                         "http_status": reading_now["http_status"], "read_at": now().isoformat()}})
                if len(recordset.clips) > before:
                    accepted += 1
                    per_artist[candidate.artist_id] += 1
                    taken[split] += 1
            progress(f"{split}: {accepted} tracks of {section['tracks_per_split'][split]}")
    licence_terms = {"id": "per track", "evidence": "license_url of raw_tracks.csv (FMA metadata release 2017) and the "
                                                     "rel=license link of the track page, compared at import",
                     "admitted": "CC BY (any version or port), CC0, Public Domain Mark", "non_commercial": False,
                     "attribution": CITATION}
    document = recordset.document(
        licence_terms=licence_terms, phrase_absence=dict(OWNER_ASSUMPTION), configuration=section,
        exclusions=exclusions, quarantine=[],
        selection={"candidate_filters": filtered, "tracks_taken": dict(taken),
                   "tracks_requested": section["tracks_per_split"], "seed": configuration["selection_seed"]})
    return recordset.write(document)
