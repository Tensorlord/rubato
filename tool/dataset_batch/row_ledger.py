"""The row ledger of a rendered set: one line per row, with the facts an extension of the set needs.

An extension appends clips to a set without rendering the rows it already holds, so it cannot read those rows. The
ledger holds what it asks of them, so that neither the manifest (about 13 kB a row) nor the audio is read to plan:

- the row's digest (`row_sha256`), the digest of the row less the locations of its files (`row_view_sha256`, `row_view`)
  and the digest of the row as planned (`decision_sha256`, `decision_view`: the row less what the renderer adds and less
  locations), which the canary compares with the plan of the current code and, once the canary has rendered the row
  again, with the row the current code renders;
- the digest and size of its audio, which the canary compares with the audio the current code renders;
- the clip it is a rendering of (`catalog_clip`), the digest of the clip's source file and the digest of the clip as the
  plan cuts it (`clip_sha256`, `clip_view`: every member of the clip but where its files are), which decide what the
  extension adds and whether the clips it already holds are as they were;
- the facts the whole-set checks read (`row_of_line`): class, kind, context, channel and its rendered facts, the family
  draw, the drawn foreground level, the split and text groups.

The file is JSON lines. The first line is the header: the identity of the part, its rules (`plan_identity.rules_document`),
the digest of its manifest, the digests of the sources it was made from, the background pool, the channel material and the
part it extends; the others are the rows, in the order of the manifest. A part writes it at completion and binds it in
`completion.json`. The ledger of a set that was rendered whole (no `extends`) is derived from its manifest by
`derive_ledger`, which only reads the set.

Locations are not identity: where a file is says nothing of what a row takes from it, so every view here leaves out the
path of every file reference, wherever it sits (`without_locations`): a source, an original, the float a corrected
text-to-speech clip reuses, the audio of a row. A base whose files moved with their bytes is the same base; its rows keep
the paths they were rendered with.

Both are made by `ledger_lines`, so the ledger a part writes and the ledger derived from its manifest are the same bytes.
"""
import re

from tool.personal_wake_word.intake.typed_metadata import CHANNEL_VOICE_SIMULATION

from .background_contexts import contexts_of
from .channel_family import FamilyDraw, sample_chain_with_draw
from .channel_rows import RENDERED_MEMBERS, channels_of, context_name, mix_id
from .custody import canonical, digest, parse_json, require
from .foreground_level import TARGET as FOREGROUND_TARGET
from .plan_statistics import eligible_hops
from .row_attributes import foreground_of
from .source_route import TRANSFORM

# The name of the ledger a part writes in its root; a ledger derived from a set may be written anywhere.
LEDGER_FILE = "ledger.jsonl"
SCHEMA = "dataset-row-ledger"
# Written in the header, so a reader refuses a ledger of another layout; the file name carries no version. 2 added the
# segment (`background_id`) a row is made over, by which the canary samples the backgrounds alone; 3 the cut of the clip
# (`cut_sha256`), by which an extension sees a clip cut otherwise from the same file; 4 replaced it by the whole clip
# (`clip_sha256`), left the locations out of every view (`row_view_sha256`, `decision_sha256`, the pool) and added the
# channel material to the header.
VERSION = 4

# What `render_item` adds to a planned row (`runtime`): the measured mix, the audio binding, the preparation result of a
# row used as it is, the mapping of a mixed row's target and the receipt of a channel step.
RENDERED_ITEM_MEMBERS = ("mix", "prepared_object", "preparation_result", "target_mapping", "channel_receipt")
# A file reference, wherever it sits in a row, is an object that holds the path of a file beside its digest (the shape of
# `custody.file_identity` and of the intake schema's `source`: `path` and `sha256`, often `bytes` and facts of the file).
# The path says where the file is, the digest what it is. Told by this shape, not by the member that holds it, so a file a
# later member refers to is covered without a change here.
LOCATION = "path"
DIGEST = "sha256"
# What a row that is its own foreground (a plain negative, a positive of a clean context) holds beside the clip it is made
# from: its id (the clip's, with the row's channel), its attributes and its channel. `catalog_clip` names the clip.
ROW_MEMBERS = ("id", "attributes", "channel")


def is_file_reference(value):
    """Whether `value` refers to a file: an object holding its path and its digest."""
    return isinstance(value, dict) and LOCATION in value and DIGEST in value


def without_locations(value):
    """`value` (a row or any part of it) without the path of any file it refers to (`is_file_reference`), at every depth:
    the source and original of a clip, the corrected float of its preparation, the audio of a row, and so in the foreground
    and the background a mix embeds and in the preparation the renderer records too. The digests and every other member of
    a reference stay."""
    if isinstance(value, dict):
        reference = is_file_reference(value)
        return {key: without_locations(item) for key, item in value.items() if not (reference and key == LOCATION)}
    if isinstance(value, list):
        return [without_locations(item) for item in value]
    return value


def without_signal_hash(row):
    """`row` without the hash of its prepared signal, which the digest of the source file and the preparation that cuts it
    decide (`sources.prepare_source` refuses a row whose canonical audio is not the one they give)."""
    if "canonical" not in row:
        return row
    return {**row, "canonical": {key: value for key, value in row["canonical"].items() if key != "pcm_sha256"}}


def row_view(item):
    """A rendered row less locations: the row the canary compares with the one the current code renders."""
    return without_locations(item)


def decision_view(row):
    """The row as planned: what the renderer adds, the hash of the signal and the locations of its files left out.

    A planned row and the rendered row of the same plan have the same view. The hash of the prepared signal is left out
    because the view already holds what decides it: the digest of the source file and the preparation that cuts it. An
    extension holds every clip of its base to its whole view (`clip_view`), not only the clips its canary samples.
    """
    view = {key: value for key, value in without_signal_hash(row).items() if key not in RENDERED_ITEM_MEMBERS}
    if "channel" in row:
        view["channel"] = {key: value for key, value in row["channel"].items() if key not in RENDERED_MEMBERS}
    return without_locations(view)


def row_clip(item):
    """The foreground of the rendered row `item` as the plan cut it; None for a background segment alone.

    A mix embeds the cut clip as it is (`foreground_source`). A row that is its own foreground (a plain row) was planned
    with the hash of the clip's signal, and the renderer replaced it with the hash of the signal its channel delivered,
    after it checked that the signal it prepared was the planned one: the receipt of a channel's chain holds that hash
    (`input_sha256`), and a row no chain passed delivers the signal it prepared.
    """
    foreground = foreground_of(item)
    if foreground is not item:
        return foreground
    receipt = item.get("channel_receipt")
    if receipt is None:
        return item
    return {**item, "canonical": {**item["canonical"], "pcm_sha256": receipt["input_sha256"]}}


def clip_view(foreground):
    """The clip a row is made from, as the plan cuts it, less what is not the clip's: every member but locations.

    `foreground` is the clip of a rendered row (`row_clip`) or a clip as the plan cuts it (`cli.cut_clips`: a positive as
    the catalog holds it, a negative's excerpt or trimmed span). A row that is its own foreground also holds `ROW_MEMBERS`
    and what the renderer adds, which are left out. The view is every other member by construction, not a list of the
    members that decide a row: a member added to the clips later is bound without a change here, and a member added to
    the rows alone makes every base differ (loud, never a silent pass).
    """
    view = {key: value for key, value in foreground.items() if key not in ROW_MEMBERS and key not in RENDERED_ITEM_MEMBERS}
    return without_locations(view)


def catalog_clip(item):
    """The id of the catalog clip a row is a rendering of; None for a background segment alone.

    The foreground of a row is the catalog clip, or a cut of it (`negative_rendering.excerpt_row`: the clip's id, the cut's
    first and last sample, and the clip's id last in the lineage); an id of that shape names the clip it was cut from.
    """
    foreground = foreground_of(item)
    if foreground is None:
        return None
    identifier = mix_id(foreground) if foreground is item else foreground["id"]
    original = foreground["lineage"][-1] if foreground["lineage"] else None
    if original is not None and re.fullmatch(re.escape(original) + r"-\d+-\d+", identifier):
        return original
    return identifier


def clip_sha256(foreground):
    """The digest of `clip_view(foreground)`."""
    return digest(clip_view(foreground))


def family_draw(item, channels):
    """The `FamilyDraw` of a row of a sampled family, drawn again from the row's own seed; None for any other row."""
    member = item.get("channel")
    if member is None or member["rule"] != TRANSFORM or "family_digest" not in member:
        return None
    channel = next(channel for channel in channels if channel.id == member["id"])
    return sample_chain_with_draw(channel.chain, channel.id, member["seed"])[1]


def _channel_facts(member):
    facts = {"id": member["id"], "rule": member["rule"], **{key: member[key] for key in RENDERED_MEMBERS}}
    if CHANNEL_VOICE_SIMULATION in member:
        facts["voice_simulation"] = member[CHANNEL_VOICE_SIMULATION]["id"]
    return facts


def ledger_line(item, config, contexts, channels, profile):
    """The ledger line of one rendered row `item`; `contexts` and `channels` come from the configuration, `profile` is the
    input profile."""
    attributes = item.get("attributes", {})
    line = {"id": item["id"], "clip": catalog_clip(item), "row_sha256": digest(item),
            "row_view_sha256": digest(row_view(item)), "decision_sha256": digest(decision_view(item)),
            "audio": {key: item["prepared_object"][key] for key in ("sha256", "bytes")},
            "role": item["role"], "variant": item["variant"], "background": item.get("background"),
            "background_id": item.get("background_id"),
            "context": context_name(item, contexts), "split": item["split"],
            "eligible_hops": eligible_hops(item, profile)}
    for member, value in (("negative_kind", item.get("negative_kind")), ("split_group", item.get("split_group")),
                          ("text_group", attributes.get("text_group")), ("text_family", attributes.get("text_family")),
                          ("background_level_dbfs", item.get("background_target_dbfs")),
                          ("foreground_level_dbfs", item.get(FOREGROUND_TARGET))):
        if value is not None:
            line[member] = value
    foreground = row_clip(item)
    if foreground is not None:
        line["source_sha256"] = foreground["source"]["sha256"]
        line["clip_sha256"] = clip_sha256(foreground)
    if FOREGROUND_TARGET in item:
        line["common_attenuation_db"] = item["mix"]["common_attenuation_db"]
    if "channel" in item:
        line["channel"] = _channel_facts(item["channel"])
    draw = family_draw(item, channels)
    if draw is not None:
        line["draw"] = {"taken": draw.taken, "values": [[place, name, value] for (place, name), value in draw.values.items()]}
    return line


def ledger_lines(items, config, selection_profile, profile):
    """The ledger lines of the rendered rows `items`, in their order."""
    contexts, channels = contexts_of(config, selection_profile), channels_of(config)
    return [ledger_line(item, config, contexts, channels, profile) for item in items]


def row_of_line(line):
    """A row with the members the whole-set checks read (`plan_statistics`, `channel_rows`, `zero_run_symmetry`)."""
    row = {"id": line["id"], "role": line["role"], "variant": line["variant"], "background": line["background"],
           "split": line["split"]}
    if "negative_kind" in line:
        row["negative_kind"] = line["negative_kind"]
    if "foreground_level_dbfs" in line:
        row[FOREGROUND_TARGET] = line["foreground_level_dbfs"]
    if "channel" in line:
        row["channel"] = {key: value for key, value in line["channel"].items() if key != "voice_simulation"}
    return row


def draw_of_line(line):
    """The `FamilyDraw` a line records, or None."""
    if "draw" not in line:
        return None
    return FamilyDraw(taken=list(line["draw"]["taken"]),
                      values={(place, name): value for place, name, value in line["draw"]["values"]})


def ledger_bytes(header, lines):
    """The file: the header and the lines, one canonical JSON object each."""
    return b"".join(canonical(entry) + b"\n" for entry in (header, *lines))


def same_ledger(content, other):
    """Whether two ledgers (bytes) are the same one, apart from where the part below was found (`extends.root`, `extends.ledger.path`):
    those are hints that follow a move of the base, and the identity and the digests beside them are what binds."""
    def without_locations(entries):
        header, lines = entries
        below = header.get("extends")
        if below is not None:
            header = {**header, "extends": {"identity": below["identity"],
                                            "ledger": {key: below["ledger"][key] for key in ("sha256", "bytes")}}}
        return header, lines
    return without_locations(parse_ledger(content)) == without_locations(parse_ledger(other))


def parse_ledger(content):
    """`(header, lines)` of the bytes of a ledger; a file that is no ledger of this layout is refused."""
    entries = [parse_json(text) for text in content.split(b"\n") if text]
    require(bool(entries) and entries[0].get("schema") == SCHEMA and entries[0].get("version") == VERSION,
            "extension_base_ledger_invalid: header")
    header, lines = entries[0], entries[1:]
    require(header["rows"] == len(lines), "extension_base_ledger_invalid: rows")
    return header, lines
