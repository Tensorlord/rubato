"""Texts held out from training: no training row of a text that a development or final clip was rendered from.

A clip of a held-out text carries the identity `text:<id>` (`speech_texts.text_identity`) in its lineage, and the
registry entries of the held-out clips list it. A text is held out as soon as a source of a development or final split
names it: a catalogue row, a row of a rendered set or a registry entry. A training row that names it, in its own
lineage or in a source's, is refused (`held_out_text_train_row`), as a training row of a held-out session is
(`session_custody`). The planner asks it with the texts of the whole catalogue, before anything is left out; render and
verification ask it of the planned rows and of a rendered set, the profile view and the preparation documents of the
rows of the set and the registry entries of its sets. The issued route reaches the same texts through the registry's
ancestry (`issued_training._selection_rows`).
"""
from tool.personal_wake_word.negative_sources.speech_texts import TEXT_IDENTITY_PREFIX

from .channel_holdout import is_training
from .custody import HELD_OUT_SPLITS, require
from .partition_registry import nested_rows

SOURCE_GROUPS = ("positives", "negatives")


def _texts(labels):
    return {label for label in labels if label.startswith(TEXT_IDENTITY_PREFIX)}


def held_out_texts(rows, entries=()):
    """The text identities named by a row of a held-out split or by a registry entry of one, sorted."""
    found = set()
    for row in rows:
        if not is_training(row):
            for part in nested_rows(row):
                found |= _texts(part["lineage"])
    for entry in entries:
        if entry["split"] in HELD_OUT_SPLITS:
            found |= _texts(entry["identities"])
    return sorted(found)


def catalog_held_out_texts(catalog):
    """`held_out_texts` of a whole source catalogue: its sources and the registry entries of its held-out clips."""
    rows = [row for group in SOURCE_GROUPS for row in catalog.get(group, [])]
    return held_out_texts(rows, catalog.get("held_out_registry_entries", []))


def check_texts(items, held=()):
    """Refuse a training row of a held-out text: one the set's own rows hold out, or one `held` names."""
    known = set(held) | set(held_out_texts(items))
    if not known:
        return items
    for row in items:
        if is_training(row):
            found = sorted({label for part in nested_rows(row) for label in part["lineage"] if label in known})
            require(not found, "held_out_text_train_row: %s: %s" % (row["id"], ", ".join(found)))
    return items
