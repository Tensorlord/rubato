"""The channel step of rendering: one pass of a row's channel chain over its mix, and what it leaves behind.

A row planned in a channel (`channel_rows`) is rendered as its mix, or prepared as it is, and then meets its channel
once: a `transform` row is passed through the channel's chain by `microphone_channel.apply_chain`, or, in a family,
through the concrete chain its member records; an `as_is` row is already in the channel and is not passed through
anything. Nothing else touches the signal afterwards, so the bytes that are hashed and written are the bytes the channel
delivers. A channel that lists `splits` meets no row of another split (`Channel.takes`).

What the step records on the row:

- `channel.zero_runs_added`, `channel.level_after_dbfs` and `channel.delivered`, together, for every channel row
  (`channel_rows`); `delivered` is the zero-run and floor facts of the delivered signal (`delivered_signal`), measured on
  the PCM that is hashed and written, whatever the row's rule;
- `channel_receipt` for a `transform` row: the hash of the signal that entered the chain (the guard against a source
  that changed since the plan compares it) and, for each transform of the chain, its kind, its seed and the facts it
  reports (`microphone_channel.apply_chain`). The hash of the signal that left it is the row's `canonical.pcm_sha256`.

Voice simulation. A row whose channel member carries `voice_simulation` (`channel_rows`, "Foreign voices") is an `as_is` row
in a channel of recorded routes: its background is recorded in that channel and is never passed through anything, but its
foreign voice is. Before the mix is made the renderer passes the voice alone through the family member the row records
(`simulate_voice`: the voice at its mix level, turned down to the recipe's `headroom_peak` when its peak needs it, quantized
to PCM16 and passed through the recorded concrete chain), then mixes the result over the background as for any row. The
row's `channel_receipt` is that pass: the hash of the voice that entered it, `input_attenuation_db` when the voice was
turned down, and the transforms with their seeds and facts. `check_material_custody` asks of such a row, and of every
family a recorded channel that lists `splits` names, the same of the family's material as of a `transform` row.

Zero run. A maximal stretch of exact zero samples. A run the channel added is a run of the output that shares no sample
with a run of the input, so the long silences of a clean mix that the channel keeps, or extends, are not counted
again. What a channel may leave is decided by its zero-run envelope, on the delivered signal (`delivered_signal`): a
row whose delivered signal leaves it is refused here, at render, by name; a `digital_silence` negative is exempt.

Level. The RMS level of the whole row in dBFS, at the registry's lowest level (`MINIMUM_LEVEL_DBFS`) for a row that is
exact zeros or lower.

Material custody. A chain's `noise_floor` may name recorded material, and its `impulse_response` names the responses it
chooses from. The caller of the renderer supplies each as a source (`material(material_id)`, with its `metadata` and
`samples`; `catalog_material` for the catalogue's). Recorded noise is train material on a row of any split. A response
is train material or material of the row's own split: a train row meets train responses only, and a held-back response
reaches only rows of its own split. The step records the id and the hash of the samples it used, so a row's bytes trace
to the exact material. Every id the chain names is checked, chosen or not, and a source of a split the row may not use
is refused by name. `check_material_custody` asks the same of all planned rows before anything is rendered. Samples are
asked for only of the material a transform uses; material that no chain of the row names is never read.
"""
from collections import namedtuple
from collections.abc import Mapping
from functools import cached_property
import hashlib

import numpy as np

from tool.personal_wake_word.document_kinds import TRAIN_SPLIT

from .channel_family import possible_transforms, possible_values
from .channel_rows import VOICE_SIMULATION, channels_of
from .custody import require
from .delivered_signal import delivered_facts, envelope_refusal
from .microphone_channel import MINIMUM_LEVEL_DBFS, PCM16_SCALE, apply_chain, chain_digest
from .mixing import quantize_pcm16, zero_run_spans
from .render_timing import RowTiming
from .row_attributes import HELD_OUT_SPLITS
from .source_route import TRANSFORM

# What a row's channel step gives the renderer: the delivered PCM, the row's `channel` member with the rendered
# members, the hash of the PCM that entered the step, and the `channel_receipt` (None for a row used as it is).
ChannelStep = namedtuple("ChannelStep", ("pcm", "member", "input_sha256", "receipt"))


def _named_material(chain):
    """`(transform kind, material id)` of the recorded material the chain's transforms name, in chain order."""
    found = []
    for entry in possible_transforms(chain):
        kind = entry["kind"]
        if kind == "noise_floor":
            found.extend((kind, value) for value in possible_values(entry["parameters"]["material_id"])
                         if value is not None)
        elif kind == "impulse_response":
            for identifiers in possible_values(entry["parameters"]["material_ids"]):
                found.extend((kind, identifier) for identifier in identifiers)
    return found


def material_ids(chain):
    """The ids of the recorded material the chain's transforms name, in chain order.

    Of a family chain (`channel_family`) these are all the ids a row can get: those of optional entries, of every
    branch and of every value of a `choice`.
    """
    return [identifier for _, identifier in _named_material(chain)]


def _material_splits(kind, row_split):
    """The splits whose material a transform of `kind` may use on a row of `row_split` (see the module doc)."""
    if kind != "impulse_response":
        return (TRAIN_SPLIT,)
    if row_split in HELD_OUT_SPLITS:
        return (TRAIN_SPLIT, row_split)
    # A row of a split the rule does not name may use no response at all.
    return (TRAIN_SPLIT,) if row_split == TRAIN_SPLIT else ()


class _CatalogSource:
    """A material row of the catalogue; its audio is prepared the first time its samples are asked for."""

    def __init__(self, row, prepare):
        self.metadata = row
        self._prepare = prepare

    @cached_property
    def samples(self):
        return self._prepare(self.metadata).samples


def catalog_material(rows, prepare):
    """The `material` callable of a render over the material `rows` of the catalogue, prepared with `prepare`."""
    by_id = {row["id"]: row for row in rows}

    def material(identifier):
        require(identifier in by_id, "channel_material_unavailable: " + identifier)
        return _CatalogSource(by_id[identifier], prepare)
    return material


class _MaterialSamples(Mapping):
    """`{material id: samples}` over admitted sources, asking a source for its samples when its id is looked up."""

    def __init__(self, sources, timing):
        self._sources = sources
        self._timing = timing

    def __getitem__(self, identifier):
        with self._timing.preparing():
            return self._sources[identifier].samples

    def __contains__(self, identifier):
        return identifier in self._sources

    def __iter__(self):
        return iter(self._sources)

    def __len__(self):
        return len(self._sources)


def channel_materials(chain, material, row_split, timing=None):
    """`{material id: samples}` for the material `chain` names, on a row of `row_split`.

    Each must be a source with that id, of a split the transform that names it may use on such a row
    (`_material_splits`). `material` is a callable from an id to a prepared source (`samples` and `metadata`); without
    one a chain that names material cannot be rendered. No samples are read here; `timing` counts a later read as
    preparation.
    """
    found = {}
    for kind, identifier in _named_material(chain):
        require(material is not None, "channel_material_unavailable: " + identifier)
        prepared = material(identifier)
        source = prepared.metadata
        require(source.get("id") == identifier, "channel_material_identity: " + identifier)
        require(source.get("split") in _material_splits(kind, row_split),
                "channel_material_split: %s: %s" % (identifier, source.get("split")))
        found[identifier] = prepared
    return _MaterialSamples(found, timing or RowTiming())


def check_material_custody(rows, config, material):
    """Refuse planned rows whose channel names material their split may not use, before anything is rendered.

    The channel step holds each row to the same rule (`channel_materials`); asking about all rows first leaves no
    output behind a refusal. A channel is asked about once per row split, and a channel that lists `splits` also once
    per listed split, so that a response one of them may not use is refused although no row of it is planned yet.
    """
    channels = channels_of(config)
    chains = {channel.id: channel.chain for channel in channels}
    checked = set()

    def check(identifier, split, row):
        if (identifier, split) not in checked:
            require(identifier in chains, "channel_unknown: %s: %s" % (row["id"], identifier))
            channel_materials(chains[identifier], material, split)
            checked.add((identifier, split))
    for row in rows:
        member = row.get("channel")
        if member is None:
            continue
        if member["rule"] == TRANSFORM:
            check(member["id"], row.get("split"), row)
        if VOICE_SIMULATION in member:
            check(member[VOICE_SIMULATION]["id"], row.get("split"), row)
    for channel in channels:
        for split in channel.splits or ():
            if (channel.id, split) not in checked:
                channel_materials(channel.chain, material, split)
            for family in channel.voice_families:
                check(family.id, split, {"id": channel.id})


def zero_runs_added(before, after):
    """How many zero runs of `after` share no sample with a zero run of `before` (both PCM arrays of one length)."""
    require(len(before) == len(after), "channel_frame_count_changed")
    zeros_before = np.concatenate(([0], np.cumsum(np.asarray(before) == 0)))
    spans = zero_run_spans(after)
    return int(np.count_nonzero(zeros_before[spans[:, 1]] == zeros_before[spans[:, 0]]))


def level_after_dbfs(pcm):
    """RMS level of the whole signal in dBFS, no lower than `MINIMUM_LEVEL_DBFS`."""
    signal = np.asarray(pcm, dtype=np.float64) / PCM16_SCALE
    rms = float(np.sqrt(np.mean(np.square(signal))))
    return max(MINIMUM_LEVEL_DBFS, 20 * float(np.log10(rms))) if rms > 0 else MINIMUM_LEVEL_DBFS


def _planned_chain(row, channel):
    """The chain a `transform` row was planned with: a fixed channel's chain, a family row's recorded concrete chain.

    The configuration's channel must still be the one that gave it (a family by its digest, nothing is drawn again), and
    the member's kinds and parameter digest must be that chain's.
    """
    member = row["channel"]
    changed = "channel_chain_changed: " + row["id"]
    require(member.get("family_digest") == channel.family_digest, changed)
    chain = channel.chain if channel.family_digest is None else member["concrete_chain"]
    require(member["chain"] == [entry["kind"] for entry in chain] and member["parameter_digest"] == chain_digest(chain),
            changed)
    return chain


def simulating_family(member, config):
    """The configured family that `member`'s `voice_simulation` names; one the configuration no longer has is refused."""
    identifier = member[VOICE_SIMULATION]["id"]
    family = {entry.id: entry for entry in channels_of(config)}.get(identifier)
    require(family is not None, "channel_unknown: %s: %s" % (member["id"], identifier))
    return family


def simulate_voice(simulation, family, sound, config, split, material=None, timing=None):
    """`(samples, receipt)`: the foreign voice `sound` (float samples at its mix level) passed alone through `family`.

    `simulation` is the row's `voice_simulation`; its concrete chain must be the one `family` still gives (its digest, kinds
    and parameter digest), nothing is drawn again. The voice is turned down to the recipe's `headroom_peak` when its peak is
    above it (the receipt then holds `input_attenuation_db`), quantized to PCM16, passed through the chain with the
    simulation's seed and returned as float samples of the same length.
    """
    changed = "channel_chain_changed: " + simulation["id"]
    chain = simulation["concrete_chain"]
    require(simulation["family_digest"] == family.family_digest and simulation["chain"] == [entry["kind"] for entry in chain]
            and simulation["parameter_digest"] == chain_digest(chain), changed)
    voice = np.asarray(sound, dtype=np.float64)
    peak = float(np.max(np.abs(voice)))
    scale = min(1.0, config["recipe"]["headroom_peak"] / peak) if peak > 0 else 1.0
    heard = quantize_pcm16(voice * scale)
    materials = channel_materials(family.chain, material, split, timing)
    output, applied = apply_chain(chain, heard, config["recipe"]["sample_rate_hz"], simulation["seed"], materials, timing)
    require(len(output) == len(heard), "channel_frame_count_changed")
    receipt = {"input_sha256": applied["input_sha256"], "transforms": applied["transforms"]}
    if scale < 1.0:
        receipt["input_attenuation_db"] = 20 * float(np.log10(scale))
    return output.astype(np.float64) / PCM16_SCALE, receipt


def channel_step(row, config, pcm, material=None, timing=None):
    """Pass `pcm`, the row's mix or prepared signal, through the row's channel once; return a `ChannelStep`.

    The row's own `channel` member names the chain it was planned with (`_planned_chain`); a row whose channel no longer
    gives it is refused (`channel_chain_changed`), and so is a row of a split the channel does not list. `timing`
    (`render_timing.RowTiming`) collects the time of the chain's transforms.
    """
    timing = timing or RowTiming()
    member = row["channel"]
    channel = {entry.id: entry for entry in channels_of(config)}.get(member["id"])
    require(channel is not None, "channel_unknown: %s: %s" % (row["id"], member["id"]))
    require(channel.takes(row), "channel_split_not_listed: %s: %s" % (row["id"], row.get("split")))
    if member["rule"] == TRANSFORM:
        materials = channel_materials(channel.chain, material, row.get("split"), timing)
        output, applied = apply_chain(_planned_chain(row, channel), pcm, config["recipe"]["sample_rate_hz"],
                                      member["seed"], materials, timing)
        receipt = {"input_sha256": applied["input_sha256"], "transforms": applied["transforms"]}
        input_sha256 = applied["input_sha256"]
    else:
        output, receipt = pcm, None
        input_sha256 = hashlib.sha256(np.asarray(pcm).astype("<i2", copy=False).tobytes()).hexdigest()
    require(len(output) == len(pcm), "channel_frame_count_changed")
    facts = delivered_facts(output, config["recipe"]["sample_rate_hz"])
    refusal = envelope_refusal(row, output, facts, channel.zero_run_envelope)
    require(refusal is None, refusal)
    rendered = {**member, "zero_runs_added": zero_runs_added(pcm, output), "level_after_dbfs": level_after_dbfs(output),
                "delivered": facts}
    return ChannelStep(output, rendered, input_sha256, receipt)
