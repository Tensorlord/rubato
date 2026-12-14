"""Bookkeeping for the owner's recording sessions: which recordings exist, which split they belong to,
and whether the phrase was confirmed absent.

The recordings are private: the plan, the manifest and the audio live in one directory outside every
repository, ``<root>/<session>/`` holding the audio of each session. Files and commands:

    <root>/recording-plan.json       written by hand: sessions and the list of recordings to make
    <root>/recording-manifest.json   written by this tool: what was attached and confirmed

    python -m tool.personal_wake_word.recording_session --root <root> take --entry <id> [--adb <adb.exe>]
    python -m tool.personal_wake_word.recording_session --root <root> attach --entry <id> --wav <file>
    python -m tool.personal_wake_word.recording_session --root <root> import-wav --entry <id> --wav <file>
        --device <name> --settings <text> --recorded-at <ISO 8601 with offset> [--note <text>]
    python -m tool.personal_wake_word.recording_session --root <root> confirm --entry <id> --reference <text>
    python -m tool.personal_wake_word.recording_session --root <root> status

``take`` counts down, asks the phone for the entry's recording, pulls it, and attaches it as
``<root>/<session>/<entry>.wav``; every pulled recording is first kept in ``<root>/incoming/``, which is
never read as a session. ``import-wav`` takes a WAV the owner recorded on the PC with the headset microphone (16 kHz
mono 16-bit only; any other format is refused, not converted), copies it into its session directory and attaches it with a
source record (route, device, Windows settings, recorded at) in place of the phone's sidecar. A plan entry may name its
audio file (``file``, a free name; default ``<id>.wav``) and list ``exclusions`` (intervals of that file that are not
used, each with a reason; ``end_seconds`` null means the end of the file). ``status`` recomputes everything from the
files (usable duration, format, hash, sidecar or source record) and exits 0 only when every planned recording is present
and valid. A session is a split group (owner session); the two sessions of a plan must be different, and a recording
must lie under its own session's directory. A music track is a split group too: the plan refuses the same track
(title and artist, compared after normalizing case, width and spacing) in entries of both sessions.

``take``, ``attach``, ``import-wav`` and ``confirm`` refuse a ``--root`` that lies inside any repository, ignored or not
(the shared private-destination decision finds the repository); ``status`` only reads.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import unicodedata
import wave

from tool.personal_wake_word import wake_stream_capture as capture
from tool.personal_wake_word.intake.typed_metadata import NEGATIVE_KINDS, PHRASE_ABSENCE_KINDS, PHRASE_ABSENCE_METHODS
from tool.personal_wake_word.prepared_runtime import private_destination

PLAN_FILE = "recording-plan.json"
MANIFEST_FILE = "recording-manifest.json"
PLAN_SCHEMA = "owner-recording-plan"
MANIFEST_SCHEMA = "owner-recording-manifest"
DOCUMENT_VERSION = 1
SESSIONS = ("train", "test")
POSITIVE_KIND = "positive"
# Kinds an owner recording can have: the intake's negative kinds the owner can record, and the phrase itself.
RECORDABLE_KINDS = ("quiet_room", "keyboard", "mouse", "knock_tap", "speech", "near_miss", "music", POSITIVE_KIND)
POSITIVE_EFFORTS = ("quiet", "normal", "raised")  # a worn headset has a fixed distance; the take varies the effort
OWNER_PRIVATE_LICENSE_KIND = "owner_private_recording"
# Routes an owner recording can come from when it has no phone sidecar.
SOURCE_ROUTES = ("pc-bluetooth-headset",)
SAMPLE_RATE_HZ = 16_000
SAMPLE_WIDTH_BYTES = 2
SIDECAR_SCHEMA_VERSION = 1
INCOMING_DIRECTORY = "incoming"
COUNTDOWN_SECONDS = 10
# The app writes the files up to 3 s after the last sample (the evaluator's grace); the rest is adb and polling.
PULL_GRACE_SECONDS = 30
POLL_SECONDS = 2


class SessionError(Exception):
    """The plan, the manifest or an attached file is not acceptable; the message says why."""


def _read_json(path, what):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SessionError(f"{what} not found: {path}") from error
    except ValueError as error:
        raise SessionError(f"{what} is not valid JSON: {error}") from error


def _write_json(path, document):
    temporary = Path(f"{path}.tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _nonblank(value):
    return isinstance(value, str) and value.strip() != ""


def require_private_root(root):
    """Refuse a recordings directory inside any repository: owner audio never lives where ``git add`` can reach it.

    The repository is found by the shared private-destination decision. Its refusal "no repository" is the accepted
    case here; every other outcome (a repository found, ignored or not, a refusal, or no usable Git) refuses."""
    root = Path(root)
    try:
        private_destination.require_private_destination(root)
    except private_destination.PrivateDestinationRefused as refusal:
        if refusal.reason == private_destination.NO_REPOSITORY:
            return
        raise SessionError(f"{root} lies inside a repository or its location cannot be judged ({refusal.reason}); "
                           "private recordings stay outside every repository") from None
    except OSError as error:
        raise SessionError(f"cannot tell whether {root} lies inside a repository: {error}") from error
    raise SessionError(f"{root} lies inside a repository (even an ignored directory); "
                       "private recordings stay outside every repository")


def _normalized(text):
    """A title or artist as compared across entries: Unicode compatibility form, case-folded, spacing collapsed."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def track_identity(entry):
    """(title, artist) of the music track of a plan entry, normalized; None when the entry states none."""
    licence = entry.get("license")
    if entry["kind"] != "music" or not isinstance(licence, dict):
        return None
    return _normalized(licence["track_title"]), _normalized(licence["track_artist"])


def _check_tracks_do_not_cross_sessions(entries):
    """A music track is a split group: the same track must not be in entries of both sessions."""
    sessions_of = {}
    for entry in entries:
        identity = track_identity(entry)
        if identity is not None:
            sessions_of.setdefault(identity, {}).setdefault(entry["session"], []).append(entry["id"])
    for by_session in sessions_of.values():
        if len(by_session) > 1:
            names = ", ".join(sorted(name for ids in by_session.values() for name in ids))
            raise SessionError(f"entries {names} carry the same music track in both sessions; "
                               "test music must use tracks that are not in the training music")


def load_plan(root):
    """The plan of ``root``, validated: sessions, unique entries, known kinds, positive durations."""
    plan = _read_json(Path(root) / PLAN_FILE, "plan")
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA or plan.get("version") != DOCUMENT_VERSION:
        raise SessionError(f"plan must be a {PLAN_SCHEMA} document of version {DOCUMENT_VERSION}")
    sessions = plan.get("sessions")
    if not isinstance(sessions, dict) or set(sessions) != set(SESSIONS):
        raise SessionError(f"plan sessions must be exactly {list(SESSIONS)}")
    identities = [sessions[name].get("session_id") if isinstance(sessions[name], dict) else None for name in SESSIONS]
    if not all(_nonblank(identity) for identity in identities):
        raise SessionError("every session needs a nonblank session_id")
    if len({identity.strip().casefold() for identity in identities}) != len(identities):
        raise SessionError("the training and test sessions must have different session_id values (a group never crosses splits)")
    entries = plan.get("entries")
    if not isinstance(entries, list) or not entries:
        raise SessionError("plan needs a non-empty list of entries")
    seen, locations = set(), set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise SessionError("every plan entry must be an object")
        name = entry.get("id")
        if not _nonblank(name) or name in seen:
            raise SessionError(f"entry id {name!r} is blank or repeated")
        seen.add(name)
        if entry.get("session") not in SESSIONS:
            raise SessionError(f"entry {name}: session must be one of {list(SESSIONS)}")
        if entry.get("kind") not in RECORDABLE_KINDS:
            raise SessionError(f"entry {name}: kind must be one of {list(RECORDABLE_KINDS)}")
        if entry["kind"] != POSITIVE_KIND and entry["kind"] not in NEGATIVE_KINDS:
            raise SessionError(f"entry {name}: kind {entry['kind']!r} is not an intake negative kind")
        seconds = entry.get("required_seconds")
        if type(seconds) is not int or seconds <= 0:
            raise SessionError(f"entry {name}: required_seconds must be a positive integer")
        if type(entry.get("phrase_absence_required")) is not bool:
            raise SessionError(f"entry {name}: phrase_absence_required must be true or false")
        if entry["kind"] == POSITIVE_KIND and entry["phrase_absence_required"]:
            raise SessionError(f"entry {name}: a positive recording cannot require phrase absence")
        if entry["kind"] in PHRASE_ABSENCE_KINDS and not entry["phrase_absence_required"]:
            raise SessionError(f"entry {name}: a {entry['kind']} recording must require phrase absence")
        problem = _license_problem(entry)
        if problem:
            raise SessionError(f"entry {name}: {problem}")
        file_name = entry.get("file")
        if file_name is not None and not (_nonblank(file_name) and file_name == Path(file_name).name
                                          and file_name.lower().endswith(".wav")):
            raise SessionError(f"entry {name}: file must be a plain .wav file name")
        location = (entry["session"], entry_file_name(entry).casefold())
        if location in locations:
            raise SessionError(f"entry {name}: audio file {entry_file_name(entry)!r} is used by another entry of the session")
        locations.add(location)
        _validate_exclusions(entry)
        effort = entry.get("vocal_effort")
        if effort is not None and (entry["kind"] != POSITIVE_KIND or effort not in POSITIVE_EFFORTS):
            raise SessionError(f"entry {name}: vocal_effort is for positives and must be one of {list(POSITIVE_EFFORTS)}")
    _check_tracks_do_not_cross_sessions(entries)
    return plan


def entry_file_name(entry):
    """The audio file name of a plan entry inside its session directory: the owner's own name, or ``<id>.wav``."""
    return entry.get("file") or f"{entry['id']}.wav"


def _license_problem(entry):
    """Why the licence record of a plan entry is unacceptable, or None. Only music carries one in practice."""
    licence = entry.get("license")
    if licence is None:
        return None
    if isinstance(licence, dict) and "kind" in licence:
        if licence["kind"] != OWNER_PRIVATE_LICENSE_KIND or entry["kind"] != "music":
            return f"license kind must be {OWNER_PRIVATE_LICENSE_KIND!r} and only music takes it"
        if not (_nonblank(licence.get("track_title")) and _nonblank(licence.get("track_artist"))
                and licence.get("redistribution_allowed") is False):
            return "an owner-private license needs a nonblank track_title and track_artist and redistribution_allowed false"
        return None
    if not (isinstance(licence, dict) and _nonblank(licence.get("id")) and _nonblank(licence.get("attribution"))):
        return "license needs a nonblank id and attribution"
    if entry["kind"] == "music" and not (_nonblank(licence.get("track_title")) and _nonblank(licence.get("track_artist"))):
        return "a music license record needs a nonblank track_title and track_artist (the track is a split group)"
    return None


def _validate_exclusions(entry):
    previous_end = 0.0
    for interval in entry.get("exclusions", []):
        start, end = (interval.get("start_seconds"), interval.get("end_seconds")) if isinstance(interval, dict) else (None, None)
        numbers = all(type(value) in (int, float) and value >= 0 for value in (start,)) and (
            end is None or (type(end) in (int, float) and end > start))
        if not (numbers and _nonblank(interval.get("reason"))):
            raise SessionError(f"entry {entry['id']}: every exclusion needs start_seconds, a later end_seconds (or null) and a reason")
        if start < previous_end:
            raise SessionError(f"entry {entry['id']}: exclusions must be in order and must not overlap")
        previous_end = float("inf") if end is None else end


def kept_intervals(entry, duration_seconds):
    """The (start, end) intervals of the entry's audio that are used: the whole file minus its exclusions."""
    kept, position = [], 0.0
    for interval in entry.get("exclusions", []):
        start = min(interval["start_seconds"], duration_seconds)
        if start > position:
            kept.append((position, start))
        end = interval["end_seconds"]
        position = duration_seconds if end is None else max(position, min(end, duration_seconds))
    if position < duration_seconds:
        kept.append((position, duration_seconds))
    return kept


def load_manifest(root):
    path = Path(root) / MANIFEST_FILE
    if not path.exists():
        return {"schema": MANIFEST_SCHEMA, "version": DOCUMENT_VERSION, "entries": {}}
    manifest = _read_json(path, "manifest")
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("version") != DOCUMENT_VERSION:
        raise SessionError(f"manifest must be a {MANIFEST_SCHEMA} document of version {DOCUMENT_VERSION}")
    return manifest


def _plan_entry(plan, entry_id):
    for entry in plan["entries"]:
        if entry["id"] == entry_id:
            return entry
    raise SessionError(f"entry {entry_id!r} is not in the plan")


def inspect_wav(path):
    """Format, duration and SHA-256 of the PCM of a 16 kHz mono 16-bit WAV; anything else is refused."""
    try:
        with wave.open(str(path), "rb") as source:
            if (source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getcomptype()) != (
                    SAMPLE_RATE_HZ, 1, SAMPLE_WIDTH_BYTES, "NONE"):
                raise SessionError(f"{Path(path).name} is not 16 kHz mono 16-bit PCM")
            frames = source.getnframes()
            pcm = source.readframes(frames)
    except (wave.Error, EOFError, FileNotFoundError) as error:
        raise SessionError(f"{Path(path).name} is not a readable WAV file: {error}") from error
    return {"samples": frames, "duration_seconds": frames / SAMPLE_RATE_HZ,
            "pcm_sha256": hashlib.sha256(pcm).hexdigest()}


def _sidecar_problems(wav_path, facts):
    """Problems of the capture sidecar beside a WAV (``<stem>.json``); a file without one is not a capture."""
    sidecar_path = Path(wav_path).with_suffix(".json")
    if not sidecar_path.exists():
        return [], None
    sidecar = _read_json(sidecar_path, "sidecar")
    problems = []
    if sidecar.get("schema_version") != SIDECAR_SCHEMA_VERSION:
        problems.append("sidecar schema_version is not 1")
    if sidecar.get("pcm_sha256") != facts["pcm_sha256"] or sidecar.get("sample_count") != facts["samples"]:
        problems.append("sidecar does not describe this WAV (hash or sample count differs)")
    if sidecar.get("scores_complete") is not True:
        problems.append("sidecar scores are incomplete (scores_complete is not true)")
    return problems, sidecar.get("start_time_utc")


def _source_problem(source):
    """Why a source record (route, device, Windows settings, recorded at) is unacceptable, or None."""
    if not isinstance(source, dict):
        return "source record must be an object"
    if source.get("route") not in SOURCE_ROUTES:
        return f"source route must be one of {list(SOURCE_ROUTES)}"
    for name in ("device", "settings"):
        if not _nonblank(source.get(name)):
            return f"source {name} must be nonblank"
    try:
        recorded_at = datetime.fromisoformat(source["recorded_at"])
    except (KeyError, TypeError, ValueError):
        return "source recorded_at must be an ISO 8601 date-time"
    if recorded_at.tzinfo is None:
        return "source recorded_at needs a UTC offset"
    if "note" in source and not _nonblank(source["note"]):
        return "source note must be nonblank when present"
    return None


def make_source(route, device, settings, recorded_at, note=None):
    source = {"route": route, "device": device, "settings": settings, "recorded_at": recorded_at}
    if note is not None:
        source["note"] = note
    problem = _source_problem(source)
    if problem:
        raise SessionError(problem)
    return source


def attach(root, entry_id, wav_path, source=None):
    """Record ``wav_path`` as the recording of ``entry_id``. It must lie under the entry's session directory.

    A phone capture carries its sidecar; any other file needs a ``source`` record in its place."""
    root = Path(root).resolve()
    require_private_root(root)
    plan = load_plan(root)
    entry = _plan_entry(plan, entry_id)
    wav = Path(wav_path).resolve()
    session_directory = root / entry["session"]
    if session_directory not in wav.parents:
        raise SessionError(f"{wav.name} must lie under {session_directory} (the {entry['session']} session)")
    facts = inspect_wav(wav)
    problems, _ = _sidecar_problems(wav, facts)
    if problems:
        raise SessionError("; ".join(problems))
    if source is None and not wav.with_suffix(".json").exists():
        raise SessionError(f"{wav.name} has no capture sidecar and no source record (use import-wav for a PC recording)")
    if source is not None and _source_problem(source):
        raise SessionError(_source_problem(source))
    manifest = load_manifest(root)
    relative = wav.relative_to(root).as_posix()
    for other_id, other in manifest["entries"].items():
        if other_id != entry_id and (other["wav"] == relative or other["pcm_sha256"] == facts["pcm_sha256"]):
            raise SessionError(f"{wav.name} is already attached to entry {other_id}")
    manifest["entries"][entry_id] = {"wav": relative, **facts}
    if source is not None:
        manifest["entries"][entry_id]["source"] = source
    _write_json(root / MANIFEST_FILE, manifest)
    return manifest["entries"][entry_id]


def import_wav(root, entry_id, wav_path, source, replace=False):
    """Copy a PC-recorded WAV into the entry's session directory and attach it with its source record.

    The audio is private: the recordings directory must not lie inside a repository, and the original is left where it is."""
    root = Path(root).resolve()
    require_private_root(root)
    plan = load_plan(root)
    entry = _plan_entry(plan, entry_id)
    problem = _source_problem(source)
    if problem:
        raise SessionError(problem)
    if entry_id in load_manifest(root)["entries"] and not replace:
        raise SessionError(f"entry {entry_id} already has a recording; pass --replace to import it again")
    original = Path(wav_path).resolve()
    inspect_wav(original)  # refuses other formats before anything is copied
    target = root / entry["session"] / entry_file_name(entry)
    if target != original:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
    return attach(root, entry_id, target, source)


def confirm(root, entry_id, method, reference, confirmed_at_utc):
    """Record that the phrase is absent from the attached recording, bound to that recording's hash."""
    root = Path(root).resolve()
    require_private_root(root)
    plan = load_plan(root)
    entry = _plan_entry(plan, entry_id)
    if not entry["phrase_absence_required"]:
        raise SessionError(f"entry {entry_id} does not take a phrase-absence confirmation")
    if method not in PHRASE_ABSENCE_METHODS:
        raise SessionError(f"method must be one of {list(PHRASE_ABSENCE_METHODS)}")
    if not _nonblank(reference):
        raise SessionError("a confirmation needs a nonblank reference (what was heard or read, and by whom)")
    manifest = load_manifest(root)
    recorded = manifest["entries"].get(entry_id)
    if recorded is None:
        raise SessionError(f"entry {entry_id} has no attached recording to confirm")
    recorded["phrase_absence"] = {"method": method, "reference": reference.strip(),
                                  "confirmed_at_utc": confirmed_at_utc, "pcm_sha256": recorded["pcm_sha256"]}
    _write_json(root / MANIFEST_FILE, manifest)
    return recorded["phrase_absence"]


def take(root, entry_id, run, package, countdown_seconds, replace=False, sleep=time.sleep, say=print):
    """Record one plan entry on the phone, pull it and attach it. The owner performs the activity during the wait."""
    root = Path(root).resolve()
    require_private_root(root)
    plan = load_plan(root)
    entry = _plan_entry(plan, entry_id)
    if entry_id in load_manifest(root)["entries"] and not replace:
        raise SessionError(f"entry {entry_id} already has a recording; pass --replace to record it again")
    incoming = root / INCOMING_DIRECTORY
    capture.pull_recordings(run, package, incoming, report=lambda line: None)  # everything older stays out of this take
    known = {path.stem for path in incoming.glob("*.wav")}
    say(f"{entry_id}: {entry['required_seconds']} s of {entry['kind']} ({entry['session']} session). {entry.get('instructions', '')}".rstrip())
    for remaining in range(countdown_seconds, 0, -1):
        say(f"  starting in {remaining} s")
        sleep(1)
    capture.request_recording(run, package, entry["required_seconds"])
    say("RECORDING NOW ")
    sleep(entry["required_seconds"])
    waited = 0
    fresh = []
    while not fresh:
        fresh = [path for path in capture.pull_recordings(run, package, incoming, entry["required_seconds"], report=say)
                 if path.stem not in known]
        if fresh:
            break
        if waited >= PULL_GRACE_SECONDS:
            raise SessionError("no new recording reached the phone's storage; is wake listening on and the app a debug build?")
        sleep(POLL_SECONDS)
        waited += POLL_SECONDS
    if len(fresh) != 1:
        raise SessionError(f"expected one new recording, found {len(fresh)}: {[path.name for path in fresh]}")
    say("DONE ")
    target = root / entry["session"] / entry_file_name(entry)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fresh[0], target)
    shutil.copyfile(fresh[0].with_suffix(".json"), target.with_suffix(".json"))
    return attach(root, entry_id, target)


def evaluate(root):
    """Check every planned recording against the files. Returns the report: rows, problems, totals, complete."""
    root = Path(root).resolve()
    plan = load_plan(root)
    manifest = load_manifest(root)
    rows, problems = [], []
    totals = {name: 0.0 for name in SESSIONS}
    unknown = sorted(set(manifest["entries"]) - {entry["id"] for entry in plan["entries"]})
    problems.extend(f"manifest names {name}, which is not in the plan" for name in unknown)
    seen_hashes, owner_private = {}, []
    for entry in plan["entries"]:
        row = {"id": entry["id"], "session": entry["session"], "kind": entry["kind"],
               "required_seconds": entry["required_seconds"], "state": "missing", "problems": []}
        rows.append(row)
        recorded = manifest["entries"].get(entry["id"])
        if recorded is None:
            continue
        wav = root / recorded["wav"]
        if root / entry["session"] not in wav.resolve().parents:
            row["problems"].append(f"file is outside the {entry['session']} session directory")
        try:
            facts = inspect_wav(wav)
        except (SessionError, capture.CaptureError) as error:
            row["problems"].append(str(error))
            row["state"] = "invalid"
            problems.extend(f"{entry['id']}: {text}" for text in row["problems"])
            continue
        if facts["pcm_sha256"] != recorded["pcm_sha256"]:
            row["problems"].append("file changed since it was attached (hash differs)")
        for interval in entry.get("exclusions", []):
            if interval["start_seconds"] >= facts["duration_seconds"] or (
                    interval["end_seconds"] is not None and interval["end_seconds"] > facts["duration_seconds"]):
                row["problems"].append(f"exclusion {interval['start_seconds']}-{interval['end_seconds']} s lies beyond the end of the audio")
        kept = kept_intervals(entry, facts["duration_seconds"])
        usable = sum(end - start for start, end in kept)
        row["kept_intervals"] = [list(interval) for interval in kept]
        row["usable_seconds"] = usable
        if usable < entry["required_seconds"]:
            wording = "usable" if entry.get("exclusions") else "recorded"
            row["problems"].append(f"{usable:.1f} s {wording}, {entry['required_seconds']} s required")
        if facts["pcm_sha256"] in seen_hashes:
            row["problems"].append(f"same audio as entry {seen_hashes[facts['pcm_sha256']]}")
        seen_hashes[facts["pcm_sha256"]] = entry["id"]
        sidecar_problems, started = _sidecar_problems(wav, facts)
        row["problems"].extend(sidecar_problems)
        row["started_at_utc"] = started
        source = recorded.get("source")
        if source is not None:
            row["source_route"] = source.get("route") if isinstance(source, dict) else None
            if _source_problem(source):
                row["problems"].append(_source_problem(source))
        elif not wav.with_suffix(".json").exists():
            row["problems"].append("no capture sidecar and no source record")
        row["duration_seconds"] = facts["duration_seconds"]
        if entry["phrase_absence_required"]:
            confirmation = recorded.get("phrase_absence")
            if not confirmation:
                row["problems"].append("phrase-absence confirmation missing")
            elif confirmation.get("pcm_sha256") != facts["pcm_sha256"]:
                row["problems"].append("phrase-absence confirmation belongs to different audio")
            else:
                row["phrase_absence"] = confirmation["method"]
        if entry["kind"] == "music" and not entry.get("license"):
            row["problems"].append("music needs the track's license record (CC id and attribution, or an owner-private record) in the plan")
        if (entry.get("license") or {}).get("kind") == OWNER_PRIVATE_LICENSE_KIND:
            owner_private.append(entry["id"])
        row["state"] = "invalid" if row["problems"] else "complete"
        if row["state"] == "complete":
            totals[entry["session"]] += usable
        problems.extend(f"{entry['id']}: {text}" for text in row["problems"])
    complete = all(row["state"] == "complete" for row in rows) and not problems
    return {"rows": rows, "problems": problems, "complete_seconds": totals, "complete": complete,
            "owner_private_entries": owner_private}


def format_report(report):
    lines = [f"{'entry':34} {'session':7} {'kind':10} {'need s':>6} {'have s':>7}  state"]
    for row in report["rows"]:
        have = f"{row['duration_seconds']:.1f}" if "duration_seconds" in row else "-"
        note = "; ".join(row["problems"])
        lines.append(f"{row['id']:34} {row['session']:7} {row['kind']:10} {row['required_seconds']:>6} {have:>7}  "
                     f"{row['state']}{(' (' + note + ')') if note else ''}")
    for name in SESSIONS:
        lines.append(f"{name} session: {report['complete_seconds'][name]:.0f} s of usable audio in complete recordings")
    if report["owner_private_entries"]:
        lines.append(f"owner-private recordings ({', '.join(report['owner_private_entries'])}): the dataset, the recordings "
                     "and any model trained on them must not be published")
    lines.append("COMPLETE" if report["complete"] else "INCOMPLETE")
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, type=Path, help="private recordings directory")
    commands = parser.add_subparsers(dest="command", required=True)
    take_command = commands.add_parser("take", help="record a plan entry on the phone, pull and attach it")
    take_command.add_argument("--entry", required=True)
    take_command.add_argument("--adb", help="path to adb; defaults to the one on PATH")
    take_command.add_argument("--serial", help="device serial when more than one device is attached")
    take_command.add_argument("--package", default=capture.APPLICATION_ID)
    take_command.add_argument("--countdown-seconds", type=int, default=COUNTDOWN_SECONDS)
    take_command.add_argument("--replace", action="store_true", help="record again over an attached recording")
    attach_command = commands.add_parser("attach", help="record a WAV as the recording of a plan entry")
    attach_command.add_argument("--entry", required=True)
    attach_command.add_argument("--wav", required=True, type=Path)
    import_command = commands.add_parser("import-wav", help="copy a PC-recorded WAV into its session and attach it with a source record")
    import_command.add_argument("--entry", required=True)
    import_command.add_argument("--wav", required=True, type=Path)
    import_command.add_argument("--route", default=SOURCE_ROUTES[0], choices=SOURCE_ROUTES)
    import_command.add_argument("--device", required=True, help="microphone device name")
    import_command.add_argument("--settings", required=True, help="the Windows and recorder settings the owner noted")
    import_command.add_argument("--recorded-at", required=True, help="ISO 8601 date-time with UTC offset")
    import_command.add_argument("--note")
    import_command.add_argument("--replace", action="store_true", help="import again over an attached recording")
    confirm_command = commands.add_parser("confirm", help="record that the phrase is absent from an entry's recording")
    confirm_command.add_argument("--entry", required=True)
    confirm_command.add_argument("--method", default="owner_listening", choices=PHRASE_ABSENCE_METHODS)
    confirm_command.add_argument("--reference", required=True)
    commands.add_parser("status", help="check the plan against the files; exit 0 only when complete")
    return parser


def main(argv=None, clock=None, runner=None, sleep=time.sleep):
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.command == "take":
            if runner is None:
                adb = arguments.adb or shutil.which("adb")
                if not adb:
                    raise SessionError("adb was not found on PATH; pass --adb with its full path")
                runner = capture.adb_runner(adb, arguments.serial)
            recorded = take(arguments.root, arguments.entry, runner, arguments.package, arguments.countdown_seconds,
                            arguments.replace, sleep)
            print(f"{arguments.entry}: {recorded['duration_seconds']:.1f} s attached, {recorded['wav']}")
        elif arguments.command == "attach":
            recorded = attach(arguments.root, arguments.entry, arguments.wav)
            print(f"{arguments.entry}: {recorded['duration_seconds']:.1f} s, {recorded['wav']}")
        elif arguments.command == "import-wav":
            source = make_source(arguments.route, arguments.device, arguments.settings, arguments.recorded_at, arguments.note)
            recorded = import_wav(arguments.root, arguments.entry, arguments.wav, source, arguments.replace)
            print(f"{arguments.entry}: {recorded['duration_seconds']:.1f} s imported, {recorded['wav']}")
        elif arguments.command == "confirm":
            if clock is None:
                clock = lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            confirm(arguments.root, arguments.entry, arguments.method, arguments.reference, clock())
            print(f"{arguments.entry}: phrase absence recorded ({arguments.method})")
        else:
            report = evaluate(arguments.root)
            print(format_report(report))
            return 0 if report["complete"] else 1
    except (SessionError, capture.CaptureError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
