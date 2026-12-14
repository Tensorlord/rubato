"""Keep a rendered speech set in step with the approved text list: refuse stale texts, or write the set without them.

A rendered speech set records, per clip, the text it was rendered from (``generator.text``, ``generator.text_id``)
and, from list version 2, the text's group, family and held-out split.
When the owner removes a text from the reviewed list, clips already rendered from that text stay in the old set
directory. :func:`require_texts_in_list` refuses such a set; :func:`restrict_set` writes a new set directory with
only the clips whose text is still on the list. The kept clips are byte-identical to the old ones (the same audio
files, the same rows), so nothing is re-rendered: Piper is not seeded and a new rendering would sound different, and
dropping an entry moves the voice assignment of every later entry.

The list is also the authority on groups: a clip of a text that the list holds out is refused when it is in ``train``
or in the other held-out split, and a clip whose recorded group, family or split differs from the list is refused
(``set_text_attributes_drift``). A set cannot be restricted out of either problem; it is rendered again.
"""

import json
from pathlib import Path

from ..intake.profile import load_profile
from ..prepared_runtime.geometry import PROFILES_PATH
from .generated_set import (POSITIVE_ROLE, RECORDS_FILE, GeneratedClip, frontend_format, read_wav, set_records,
                            sha256_hex, verify_set, write_set)
from .refusal import GenerationRefused, require
from .speech_texts import (POSITIVE_KIND, entries_digest, heldout_violation, require_approved, text_entries,
                           text_id)

SET_SCHEMA = "synthetic-negative-set"
# The generator members that state the owner's declarations for a text (list version 2).
DECLARATIONS = ("text_group", "text_family", "text_split")


def _generator(record):
    return record["generator"]


def _spoken(records):
    """The records that were rendered from a listed text (speech sets); silence records have none."""
    return [record for record in records if "text_id" in _generator(record)]


def _spoken_records(document):
    return _spoken(set_records(document))


def _current_entries(texts):
    return {entry.id: entry for entry in text_entries(require_approved(texts))}


def stale_records(document, texts):
    """The ``(clip id, text id, text)`` of every record whose text is not on the approved list as the same kind."""
    spoken = _spoken_records(document)
    if not spoken:
        return []
    current = _current_entries(texts)
    stale = []
    for record in spoken:
        generator = _generator(record)
        require(text_id(generator["text"]) == generator["text_id"], "set_text_id_drift", record["row"]["id"])
        entry = current.get(generator["text_id"])
        if entry is None or entry.kind != generator["text_kind"]:
            stale.append((record["row"]["id"], generator["text_id"], generator["text"]))
    return stale


def require_groups_match_list(records, texts):
    """Refuse a clip of a held-out text outside its held-out split, or one whose recorded declarations drifted.

    The held-out check comes first and uses the list, not the recorded facts, so a clip that was planted
    with another group's facts is refused as well. A record from before list version 2 states no
    declarations and is only subject to the held-out check.
    """
    spoken = _spoken(records)
    if not spoken:
        return
    current = _current_entries(texts)
    for record in spoken:
        entry = current[_generator(record)["text_id"]]
        clip_id, split = record["row"]["id"], record["row"]["split"]
        reason = heldout_violation(entry.group, entry.split, split)
        if reason:
            raise GenerationRefused(reason, f"{clip_id} of {entry.text!r} in {split}")
    for record in spoken:
        entry, generator = current[_generator(record)["text_id"]], _generator(record)
        recorded = {name: generator[name] for name in DECLARATIONS if name in generator}
        listed = {"text_group": entry.group, "text_family": entry.family, "text_split": entry.split}
        require(all(listed[name] == value for name, value in recorded.items()), "set_text_attributes_drift",
                f"{record['row']['id']} of {entry.text!r}")


def require_texts_in_list(directory, texts):
    """Refuse a set with a clip rendered from a text that is not on the approved list, or placed against its group."""
    document = json.loads((Path(directory) / RECORDS_FILE).read_bytes())
    stale = stale_records(document, texts)
    require(not stale, "set_text_not_in_list",
            f"{len(stale)} clips, texts {sorted({text for _, _, text in stale})!r}; restrict the set to the list")
    require_groups_match_list(set_records(document), texts)


def _clip(record, directory, frontend):
    row, generator = record["row"], _generator(record)
    pcm = read_wav((directory / row["source"]["path"]).read_bytes(), frontend)
    positive = row["role"] == POSITIVE_ROLE
    return GeneratedClip(
        id=row["id"], kind=POSITIVE_KIND if positive else row["negative_kind"], split=row["split"],
        split_group=row["split_group"], provider=row["provider"], voice=row["voice"], pcm=pcm,
        license=record["license"] if positive else row["license"],
        phrase_absence=row.get("phrase_absence"), generator=generator)


def restrict_set(source, output, texts, profile_id, profiles_path=PROFILES_PATH):
    """Write ``output`` with the clips of ``source`` whose text is on the approved list; returns the facts.

    The source must verify against the intake first, and so must the result; a kept row must come out equal to
    the source row. ``output`` follows the set writer's rule (new or empty directory).
    """
    source = Path(source)
    verify_set(source, profile_id, profiles_path)
    records_bytes = (source / RECORDS_FILE).read_bytes()
    document = json.loads(records_bytes)
    require(document["schema"] == SET_SCHEMA and _spoken_records(document), "set_without_texts")
    require(len(_spoken_records(document)) == len(set_records(document)), "set_mixed_records")
    stale_ids = {clip_id for clip_id, _, _ in stale_records(document, texts)}
    kept = [record for record in set_records(document) if record["row"]["id"] not in stale_ids]
    require_groups_match_list(kept, texts)
    excluded = sorted({_generator(record)["text"] for record in set_records(document)
                       if record["row"]["id"] in stale_ids})
    frontend = frontend_format(load_profile(profiles_path, profile_id))
    provenance = {**document["provenance"], "restricted_to_list": {
        "entries_sha256": entries_digest(texts), "approval": texts["approval"],
        "source_records_sha256": sha256_hex(records_bytes), "excluded_texts": excluded,
        "excluded_clips": len(stale_ids)}}
    report = write_set(output, document["set"], [_clip(record, source, frontend) for record in kept],
                       frontend, provenance)
    written = json.loads((Path(output) / RECORDS_FILE).read_bytes())
    require([record["row"] for record in set_records(written)] == [record["row"] for record in kept],
            "set_row_changed")
    for record in kept:
        require((Path(output) / record["row"]["source"]["path"]).read_bytes()
                == (source / record["row"]["source"]["path"]).read_bytes(), "set_audio_changed", record["row"]["id"])
    require_texts_in_list(output, texts)
    return {"set": str(Path(output).resolve()), "kept_clips": len(kept), "excluded_clips": len(stale_ids),
            "excluded_texts": excluded, "split_report": report,
            "intake": verify_set(output, profile_id, profiles_path)}
