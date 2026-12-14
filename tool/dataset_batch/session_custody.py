"""Recording sessions held out from training: no training row comes from a session with development or final material.

A session is assigned to a split by the sources recorded in it. A session that any source assigns to the development or
final split is held out whole: another recording of it listed as training material (or a background of it that only its
split keeps out of training, such as one on a route training also uses) must not back or give a training row. The
sessions of a row are the occasions of the row and of the sources it was mixed from, the capture session of a
re-recording (`original.source_session`) and any session its lineage names.

- The guard (`check_sessions`) refuses such a training row (`held_out_session_train_row`). The planner asks it with
  the sessions of the whole catalogue, before anything is left out or sampled; so do render and verification (of the
  planned rows and of a rendered set), the profile view and the preparation documents, the last two with the sessions
  the source configuration assigns (`declared_held_out_sessions`): those of its additional recordings and live sessions
  and the capture sessions of its held-out re-recordings.
- A set also holds its own sessions: a training row sharing one with a row of a held-out split is refused whatever else
  is known.
- The partition registry carries the declaration: one entry per held-out session, in its split
  (`session_registry_entries`), so the intake and the issued route know the session without a row of it.
"""
from pathlib import Path

from tool.personal_wake_word.intake.admission import identity_tokens

from .channel_holdout import ENTRY_SOURCE, OCCASION_AUTHORITY, SOURCE_GROUPS, is_training
from .cohorts.catalog import additional_recordings, re_recording_splits
from .cohorts.owner_live_sessions import declared_live_sessions
from .custody import HELD_OUT_SPLITS, parse_json, require, safe_path

POLICY_FILE = Path(__file__).with_name("cohorts") / "policy.json"
CAPTURE_SESSION_MEMBER = "source_session"
SOURCE_KEYS = ("foreground_source", "background_source")
# The registry identity of a held-out session. The session id itself stays an occasion, never an identity.
IDENTITY_PREFIX = "held-out-session:"
ENTRY_ROLE = "background"


def _parts(row):
    yield row
    for key in SOURCE_KEYS:
        if key in row:
            yield from _parts(row[key])


def recorded_sessions(row):
    """The sessions `row` and its sources were recorded or generated in: occasions and capture sessions."""
    found = []
    for part in _parts(row):
        found.append(part["occasion"]["id"])
        original = part.get("original")
        if isinstance(original, dict) and CAPTURE_SESSION_MEMBER in original:
            found.append(original[CAPTURE_SESSION_MEMBER])
    return list(dict.fromkeys(found))


def held_out_sessions(rows, entries=()):
    """`{session: split}` of every session a source of the development or final split was recorded in.

    `rows` are catalogue or dataset rows, `entries` registry entries (the clips of a held-out split that are not
    catalogue rows). A session assigned to both held-out splits is refused: custody gives a session one split.
    """
    found = {}
    sessions = [(session, row["split"]) for row in rows if row["split"] in HELD_OUT_SPLITS
                for session in recorded_sessions(row)]
    sessions += [(occasion["id"], entry["split"]) for entry in entries if entry["split"] in HELD_OUT_SPLITS
                 for occasion in entry["occasions"]]
    for session, split in sessions:
        require(found.setdefault(session, split) == split,
                "held_out_session_in_two_splits: %s: %s, %s" % (session, found[session], split))
    return found


def _capture_entries(captures):
    """Each capture `{"capture_session", "split"}` in the shape `held_out_sessions` takes entries in."""
    return [{"split": capture["split"], "occasions": [{"id": capture["capture_session"]}]} for capture in captures]


def catalog_held_out_sessions(catalog):
    """`held_out_sessions` of a whole source catalogue: its sources, the registry entries of its held-out clips and the
    capture sessions of its held-out re-recordings."""
    rows = [row for group in (*SOURCE_GROUPS, "recordings") for row in catalog.get(group, [])]
    captures = _capture_entries(catalog.get("re_recordings", {}).values())
    return held_out_sessions(rows, [*catalog.get("held_out_registry_entries", []), *captures])


def declared_held_out_sessions(config):
    """`held_out_sessions` the source configuration of the runtime `config` assigns by session.

    For a stage that has a rendered set and no catalogue. A configuration assigns a session to a split with an
    additional recording or a live session, whose entry states both, and with a re-recording, whose capture session has
    the split of the originals its playlist plays.
    """
    policy = parse_json(POLICY_FILE.read_bytes())
    source_config = parse_json(safe_path(config["source_config"]).read_bytes())
    return held_out_sessions(additional_recordings(source_config, [], [], policy),
                             [*declared_live_sessions(source_config),
                              *_capture_entries(re_recording_splits(source_config, policy))])


def check_sessions(items, held=None):
    """Refuse a training row from a held-out session: one of the set's own, or one `held` (`held_out_sessions`) names."""
    known = {identity_tokens(session): session for session in held_out_sessions(items)}
    known.update({identity_tokens(session): session for session in held or {}})
    if not known:
        return items
    for row in items:
        if not is_training(row):
            continue
        labels = [*recorded_sessions(row), *(label for part in _parts(row) for label in part["lineage"])]
        found = sorted({known[identity_tokens(label)] for label in labels if identity_tokens(label) in known})
        require(not found, "held_out_session_train_row: %s: %s" % (row["id"], ", ".join(found)))
    return items


def session_registry_entries(sessions):
    """One registry entry per held-out session of `sessions` (`held_out_sessions`), in the session's split."""
    return [{"identities": [IDENTITY_PREFIX + session], "split": split, "ancestors": [], "provider": ENTRY_SOURCE,
             "voice": ENTRY_SOURCE, "role": ENTRY_ROLE,
             "occasions": [{"id": session, "authority": OCCASION_AUTHORITY, "recording_date": None}]}
            for session, split in sorted(sessions.items())]
