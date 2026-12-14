"""The reviewed list of non-phrase speech, near-miss phrases and positive texts that the speech generator renders.

The list is configuration the owner approves (``speech_texts.json``). Generation refuses a list
without an approval record, a list edited after its approval, and any negative entry that is, or contains
after normalization, the wake phrase or a positive text: a negative must not hold the phrase, and the record of
such a negative states that the text was checked.

The ``positive`` member is optional: the spellings the owner declares to be the phrase. They are rendered as
positives, split by voice like speech.

Version 2 gives every near-miss entry a text group (``train``, ``control`` or ``heldout``) and a family
the owner declared in the list. The group and the family are written by the owner, never derived from
the text: an entry without them, or with a family the list does not declare, is refused. A held-out
entry also names the held-out split it is rendered in, and is never rendered in ``train`` (nor in the
other held-out split). The approval digest covers the declared families and every entry with its group.
"""

from dataclasses import dataclass
from datetime import date
import hashlib
import json
from pathlib import Path

from ..intake.admission import identity_tokens
from ..intake.profile import digest
from .refusal import GenerationRefused, require

TEXTS_PATH = Path(__file__).with_name("speech_texts.json")
SCHEMA = "synthetic-speech-texts"
VERSION = 2
MEMBERS = {"schema", "version", "wake_phrase", "families", "approval", "near_miss", "speech"}
OPTIONAL_MEMBERS = {"positive"}
APPROVAL_MEMBERS = {"owner", "date", "reference", "entries_sha256"}
FAMILY_MEMBERS = {"id", "description"}
NEAR_MISS_MEMBERS = {"text", "group", "family"}
# The group of a text decides where it may be rendered: ``train`` and ``control`` texts are trained
# (a control text is also read by held-out voices); a ``heldout`` text is never trained.
TEXT_GROUPS = ("train", "control", "heldout")
HELDOUT_GROUP = "heldout"
HELDOUT_SPLITS = ("development", "final")
TRAIN_SPLIT = "train"
# The negative text kinds are negative kinds of the intake (``typed_metadata.NEGATIVE_KINDS``); a positive text is
# the phrase.
NEGATIVE_TEXT_KINDS = ("near_miss", "speech")
POSITIVE_KIND = "positive"
TEXT_KINDS = (*NEGATIVE_TEXT_KINDS, POSITIVE_KIND)
TEXT_ID_HEX_DIGITS = 12
TEXT_IDENTITY_PREFIX = "text:"


def normalized_text(text):
    """Case-folded alphanumeric tokens joined by one space: the form entries are compared in."""
    return " ".join(identity_tokens(text))


def contains_phrase(text, phrase):
    """True when the phrase, spelled with or without spaces and punctuation, occurs in the text."""
    return "".join(identity_tokens(phrase)) in "".join(identity_tokens(text))


def positive_texts(document):
    """The positive entries; a list may have none."""
    return document[POSITIVE_KIND] if POSITIVE_KIND in document else []


def holds_phrase(text, document):
    """True when a text holds the wake phrase or one of the spellings listed as positive."""
    return any(contains_phrase(text, phrase) for phrase in (document["wake_phrase"], *positive_texts(document)))


def text_id(text):
    """Stable identity of an entry: independent of its place in the list, case and punctuation."""
    return hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest()[:TEXT_ID_HEX_DIGITS]


def text_identity(identifier):
    """The identity a held-out text carries downstream (``text:<id>``): the held-out registry entries list it,
    and a train row of the text refers to it, so the issued route's ancestry check reaches a held-out entry."""
    return TEXT_IDENTITY_PREFIX + identifier


def entries_digest(document):
    """Digest of what an approval covers: the declared families and every list with its groups, in order."""
    return digest({"families": document["families"],
                   **{kind: document[kind] for kind in TEXT_KINDS if kind in document}})


def _nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def _validate_approval(approval, document):
    if approval is None:
        return
    require(isinstance(approval, dict) and set(approval) == APPROVAL_MEMBERS, "speech_list_approval_shape")
    require(all(_nonblank(approval[member]) for member in APPROVAL_MEMBERS), "speech_list_approval_shape")
    try:
        date.fromisoformat(approval["date"])
    except ValueError:
        raise GenerationRefused("speech_list_approval_shape", "date") from None
    require(approval["entries_sha256"] == entries_digest(document), "speech_list_changed_since_approval")


def _validate_families(families):
    """The families the owner declared: ``{id, description}``, each id once. Returns the set of ids."""
    require(isinstance(families, list) and bool(families), "speech_list_families")
    declared = set()
    for index, family in enumerate(families):
        where = f"families[{index}]"
        require(isinstance(family, dict) and set(family) == FAMILY_MEMBERS, "speech_list_families", where)
        require(all(_nonblank(family[member]) for member in FAMILY_MEMBERS), "speech_list_families", where)
        require(family["id"] == family["id"].strip() and family["id"] not in declared, "speech_list_families",
                f"{where} {family['id']!r}")
        declared.add(family["id"])
    return declared


def _entry_text(kind, entry, where):
    """The text of an entry; a near-miss entry is a declared object, any other entry is the text."""
    if kind != "near_miss":
        return entry
    require(isinstance(entry, dict), "speech_list_entry", where)
    return entry.get("text")


def _validate_near_miss_declaration(entry, families, where):
    """Group, family and held-out split are the owner's declarations: no default, no inference from the text."""
    members = NEAR_MISS_MEMBERS | ({"split"} if entry.get("group") == HELDOUT_GROUP else set())
    require(set(entry) == members, "speech_list_entry_members", where)
    require(entry["group"] in TEXT_GROUPS, "speech_list_group", f"{where} {entry['group']!r}")
    require(entry["family"] in families, "speech_list_family_undeclared", f"{where} {entry['family']!r}")
    if entry["group"] == HELDOUT_GROUP:
        require(entry["split"] in HELDOUT_SPLITS, "speech_list_heldout_split", f"{where} {entry['split']!r}")


def validate_texts(document):
    """Check the list document and return it; every refusal names the entry."""
    require(isinstance(document, dict) and MEMBERS <= set(document) <= MEMBERS | OPTIONAL_MEMBERS,
            "speech_list_members")
    require(document["schema"] == SCHEMA and document["version"] == VERSION
            and type(document["version"]) is int, "speech_list_schema")
    require(_nonblank(document["wake_phrase"]) and identity_tokens(document["wake_phrase"]),
            "speech_list_wake_phrase")
    families = _validate_families(document["families"])
    seen = {}
    # Positive texts first: every negative entry is checked against their spellings.
    for kind in (POSITIVE_KIND, *NEGATIVE_TEXT_KINDS):
        if kind not in document:
            continue
        entries = document[kind]
        require(isinstance(entries, list) and bool(entries), "speech_list_empty", kind)
        for index, entry in enumerate(entries):
            where = f"{kind}[{index}]"
            text = _entry_text(kind, entry, where)
            require(_nonblank(text) and bool(identity_tokens(text)), "speech_list_entry", where)
            if kind == "near_miss":
                _validate_near_miss_declaration(entry, families, where)
            require(kind == POSITIVE_KIND or not holds_phrase(text, document), "speech_list_phrase_entry",
                    f"{where} {text!r}")
            key = normalized_text(text)
            require(key not in seen, "speech_list_duplicate", f"{where} repeats {seen.get(key)}")
            seen[key] = where
    _validate_approval(document["approval"], document)
    return document


def load_texts(path=TEXTS_PATH):
    return validate_texts(json.loads(Path(path).read_text(encoding="utf-8")))


def require_approved(document):
    """Generation needs the owner's approval record for exactly these entries."""
    require(document["approval"] is not None, "speech_list_unapproved")
    return document


@dataclass(frozen=True)
class TextEntry:
    """One text to render. ``group``, ``family`` and ``split`` are None for a speech or positive text and, for
    ``split``, for every near-miss text that is not held out."""

    kind: str
    id: str
    text: str
    group: str | None
    family: str | None
    split: str | None


def text_entries(document):
    """The entries in list order, near-miss phrases first, with the owner's declarations."""
    entries = []
    for kind in TEXT_KINDS:
        for entry in positive_texts(document) if kind == POSITIVE_KIND else document[kind]:
            if kind != "near_miss":
                entries.append(TextEntry(kind, text_id(entry), entry, None, None, None))
            else:
                entries.append(TextEntry(kind, text_id(entry["text"]), entry["text"], entry["group"],
                                         entry["family"], entry.get("split")))
    return entries


def heldout_violation(group, text_split, clip_split):
    """The refusal reason when a clip of a text of this group may not be in ``clip_split``, else None.

    A held-out text is never in ``train`` and only in the held-out split its entry names.
    """
    if group != HELDOUT_GROUP:
        return None
    if clip_split == TRAIN_SPLIT:
        return "heldout_text_in_train"
    return None if clip_split == text_split else "heldout_text_in_other_split"


def generator_violation(generator, clip_split):
    """:func:`heldout_violation` from the facts a clip's generator record states about its text."""
    return heldout_violation(generator.get("text_group"), generator.get("text_split"), clip_split)
