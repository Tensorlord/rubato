"""Planning an extension: what the base must still be, which clips are new, and what an edited renderer may not change.

An extension renders only the clips a rendered set (the base, `extension_base`) lacks, under the rules the base was made
under. Every refusal below stops the plan before any file is written, names the member or the row that is the cause, and
means one thing: this change needs a new base (render, extract and issue in full), because it would touch rows the base
already holds or would give rows that the full build of the same configuration does not give.

| Refusal | Cause |
|---|---|
| `extension_row_decision_not_per_row: <member>` | a member decides a row from other rows (a rank, a cap, a sample) |
| `extension_config_changed: <member path>` | a row-deciding member differs from the base's (`plan_identity.rules_document`) |
| `extension_base_clip_missing: <clips>` | a clip of the base is no longer in the catalog |
| `extension_base_source_changed: <clips>` | the source file of a clip of the base changed |
| `extension_pool_changed: <segment>` | the background pool differs from the one the base drew from: a segment missing, added or with any member other than a location changed |
| `extension_material_changed: <material>` | a material file the channel chains name (an impulse response) is missing, added or changed |
| `extension_base_rows_changed: clip: <clips>` | a clip of the base is not, as the plan cuts it, the clip the base's rows hold: any member but a location (its cut, target interval, split, text, occasion, ...); every clip of the base, not a sample, and the first differing member is named |
| `extension_clip_in_base: <row>` | a row planned for a new clip is already in the base |
| `extension_base_rows_changed: <what>: <rows>` | the plan or the rendering of a sample of the base's rows (the canary) gives other rows or other audio than the base holds |
| `extension_size_bound: <document> <size> > <bound>` | a document of the composed set would pass its bound (`document_sizes`) |

The set-wide checks (both classes in each context, every negative kind, family and level symmetry, zero-run symmetry) run
over the ledger of the base and the delta (`union_checks`), so a delta of one class or kind is judged against the whole set.
The code of the renderer is not compared, and no list of changed files is reported (every extension edits some): the canary
decides whether an edit matters, by planning and rendering a sample of the base's rows again and comparing them with the ledger.
Inputs are not left to the sample: every clip, segment and material file of the base is compared whole, less the locations
of its files (a base whose files moved with their bytes is the same base).
"""
from collections import OrderedDict, defaultdict
import hashlib

from .background_contexts import RANKED
from .custody import digest, require
from .cohorts.impulse_responses import CATALOG_MEMBER as MATERIAL
from .extension_base import base_item, load_base, material_entries, named_material, pool_entry
from .plan_identity import differences, first_difference, rules_document
from .row_ledger import catalog_clip, clip_sha256, clip_view, decision_view, row_clip, row_view
from .runtime import render_item

# How many ids a refusal lists before it counts the rest.
LISTED_IDS = 5


def listed(identifiers):
    """`a, b, c (and 4 more)`: the first `LISTED_IDS` ids of a refusal, sorted."""
    return listed_in_order(sorted(identifiers))


def listed_in_order(names):
    """`a, b, c (and 4 more)`: the first `LISTED_IDS` of `names`, in the order given."""
    text = ", ".join(names[:LISTED_IDS])
    return text + (" (and %d more)" % (len(names) - LISTED_IDS) if len(names) > LISTED_IDS else "")


def refuse_not_per_row(config):
    """Refuse a member whose row decisions depend on other rows, so that a clip appended later would move rows of the base.

    Hashed levels, draws seeded by the row, a channel chosen from the clip alone and the draws of a family are decided by
    the row's own identity. A level ranked over all clips of a kind (the top-level `negative_rendering` ranks, as the
    contexts' `level_assignment: ranked` does), a cap on the rows one segment backs (the draws then follow a shared order)
    and a sample of the catalog are not.
    """
    if "catalog_sample" in config:
        raise ValueError("extension_row_decision_not_per_row: catalog_sample")
    if "negative_rendering" in config:
        raise ValueError("extension_row_decision_not_per_row: negative_rendering (the top-level form ranks the levels)")
    if "background_pairing" in config and "maximum_rows_per_segment_and_level" in config["background_pairing"]:
        raise ValueError("extension_row_decision_not_per_row: background_pairing.maximum_rows_per_segment_and_level")
    for index, context in enumerate(config.get("contexts", ())):
        place = "contexts[%d]" % index
        if context.get("negative_rendering", {}).get("level_assignment") == RANKED:
            raise ValueError("extension_row_decision_not_per_row: %s.negative_rendering.level_assignment" % place)
        if "maximum_rows_per_segment_and_level" in context.get("background_pairing", {}):
            raise ValueError("extension_row_decision_not_per_row: %s.background_pairing.maximum_rows_per_segment_and_level" % place)


class Extension:
    """The configuration's `extends`, checked against its base; the plan asks it about the catalog and the rows."""

    def __init__(self, config, base, rules):
        self.config, self.base, self.rules = config, base, rules
        self.settings = config["extends"]
        self.clips = base.clips

    @classmethod
    def open(cls, config, lock, selection_document, input_profile):
        """The extension of `config`, after the refusals that need only the configuration and the base.

        The rules of the base (its ledger's) are compared with the rules of this configuration, member by member.
        """
        refuse_not_per_row(config)
        base = load_base(config["extends"], config["limits"])
        rules = rules_document(config, input_profile, lock, selection_document)
        member = first_difference(base.rules, rules)
        require(member is None, "extension_config_changed: " + str(member))
        return cls(config, base, rules)

    # --- the catalog ------------------------------------------------------------------------------

    def delta_catalog(self, catalog, profile, cut):
        """`catalog` less the clips of the base, after the refusals about the clips, the pool and the material.

        The base's clips must all be in the catalog with the source files they had, the pool the rows are drawn over and the
        material the channels read must be the base's. Then each clip of the base must be, as the plan cuts it, the clip its
        rows hold (`check_clips`); `cut(catalog)` gives the rows the plan cuts from the clips of a catalog (`cli.cut_clips`).
        What is left is the delta: the clips of the catalog that the base does not hold.
        """
        clips = {row["id"]: row for group in ("positives", "negatives") for row in catalog[group]}
        missing = [clip for clip in self.clips if clip not in clips]
        require(not missing, "extension_base_clip_missing: " + listed(missing))
        changed = [clip for clip, sha256 in self.clips.items() if clips[clip]["source"]["sha256"] != sha256]
        require(not changed, "extension_base_source_changed: " + listed(changed))
        self.check_pool(catalog, profile)
        self.check_material(catalog)
        self.check_clips(self.cut_base_clips(catalog, cut))
        return {**catalog, **{group: [row for row in catalog[group] if row["id"] not in self.clips]
                              for group in ("positives", "negatives")}}

    def cut_base_clips(self, catalog, cut):
        """The clips of the base as the plan cuts them from `catalog`; a clip the plan refuses to cut (its audio is not the
        one its row states, say) is a change of the base's rows, named by the clip and the plan's reason."""
        def part(clips):
            return {**catalog, **{group: [row for row in catalog[group] if row["id"] in clips]
                                  for group in ("positives", "negatives")}}
        try:
            return cut(part(self.clips))
        except ValueError as error:
            for clip in sorted(self.clips):
                try:
                    cut(part({clip}))
                except ValueError as refusal:
                    raise ValueError("extension_base_rows_changed: clip: %s: the plan refuses it: %s" % (
                        clip, refusal)) from error
            raise

    def check_clips(self, rows):
        """Refuse a clip of the base that the plan now gives otherwise than its rows hold it.

        `rows` are the clips of the base as the current plan cuts them: a positive as the catalog holds it, a negative as
        its excerpt or its trimmed span. Each clip's views (`row_ledger.clip_view`: every member but locations) are compared
        with those of its rows in the ledger, so a clip cut otherwise from its unchanged file (an utterance of a live
        session, a generated positive), a moved target interval, another split, text or occasion are all refused. A cut that
        moves but leaves the clip its rows take as it was gives the same rows and passes, and so does a clip whose file
        moved with its bytes. Every clip of the base is compared, whatever the canary samples; reading the clips is the
        cost. The refusal names the members in which the first clip differs, read from the base's manifest.
        """
        current = defaultdict(dict)
        for row in rows:
            current[catalog_clip(row)][clip_sha256(row)] = row
        changed = sorted(clip for clip, views in self.base.views.items() if set(current.get(clip, {})) != views)
        if changed:
            raise ValueError("extension_base_rows_changed: clip: %s: %d of %d clips differ (%s)" % (
                listed(changed), len(changed), len(self.base.views), self.first_clip_difference(changed[0], current)))

    def first_clip_difference(self, clip, current):
        """`<clip>: <members>`: where the clip as the base's rows took it and as the plan now cuts it differ, the first
        members in sorted order (`plan_identity.differences`)."""
        found = current.get(clip, {})
        if not found:
            return clip + ": the plan cuts no row of it"
        line = next(line for line in self.base.lines if line["clip"] == clip and line["clip_sha256"] not in found)
        recorded = clip_view(row_clip(base_item(self.base, line["id"], self.config["limits"])))
        new = [row for sha256, row in sorted(found.items()) if sha256 not in self.base.views[clip]]
        return "%s: %s" % (clip, listed_in_order(list(differences(recorded, clip_view((new or list(found.values()))[0])))))

    def pool_of(self, catalog, profile):
        return [pool_entry(row) for row in catalog["backgrounds"] if row["background"] in profile["backgrounds"]]

    def check_pool(self, catalog, profile):
        """Refuse a pool that is not the one the base drew from.

        Each background of the base's pool must be there as it was. A base that records its whole pool (a part) has no
        other; the pool of a set rendered whole is known by the backgrounds its rows use, so there a background is new when
        its recording (the source digest) is not one the base used.
        """
        current = {entry["id"]: entry for entry in self.pool_of(catalog, profile)}
        recorded = {entry["id"]: entry for entry in self.base.header["pool"]}
        for identifier, entry in recorded.items():
            require(current.get(identifier) == entry, "extension_pool_changed: " + identifier)
        known = {entry["sha256"] for entry in recorded.values()}
        for identifier, entry in current.items():
            if identifier not in recorded:
                require(not self.base.header["pool_complete"] and entry["sha256"] in known,
                        "extension_pool_changed: %s (not in the base's pool)" % identifier)

    def material_of(self, catalog):
        """The ledger's entries of the material of `catalog` that the configuration's chains name."""
        return material_entries(catalog.get(MATERIAL, []), self.config)

    def check_material(self, catalog):
        """Refuse channel material that is not the base's: every id the chains name must be in the catalog as the base
        recorded it, the digest of its file and of its row less locations. The canary renders only its sample, and the
        channel step reads the material at render, so no plan of a row would see it.

        A ledger derived without the plan report of the base (`material: null`) does not know the material; when the chains
        name any, the base is refused until its ledger is derived with the report.
        """
        named = named_material(self.config)
        recorded = self.base.header["material"]
        require(recorded is not None or not named,
                "extension_material_changed: %s (the base's ledger records no material: derive it with --plan-report)"
                % listed(named))
        current = {entry["id"]: entry for entry in self.material_of(catalog)}
        recorded = {entry["id"]: entry for entry in recorded or ()}
        for identifier in sorted(set(named) | set(recorded)):
            require(current.get(identifier) == recorded.get(identifier), "extension_material_changed: " + identifier)

    def check_new_rows(self, items):
        """Refuse a planned row that the base already holds, by its id or by the clip it is made from."""
        held = {line["id"] for line in self.base.lines}
        for item in items:
            require(item["id"] not in held and catalog_clip(item) not in self.clips,
                    "extension_clip_in_base: " + item["id"])

    # --- the canary --------------------------------------------------------------------------------

    def canary_clips(self):
        """The clips of the base the canary replays: a seeded sample, taken in turn from each (kind, context, channel).

        Every cell of the base's rows gives a clip before any cell gives a second one, so that a rare row type is in the
        sample while the sample is smaller than the number of cells; the order inside a cell is a hash of the seed and the
        clip. `clips: "all"` takes every clip.
        """
        settings = self.settings["canary"]
        if settings["clips"] == "all":
            return sorted(self.clips)
        cells = defaultdict(set)
        for line in self.base.lines:
            if line["clip"] is not None:
                cells[line.get("negative_kind", line["role"]), line["context"] or "", line.get("channel", {}).get("id", "")].add(line["clip"])
        return sample_cells(cells, settings["clips"], settings["seed"])

    def canary_segments(self):
        """The background segments of the base whose rows alone the canary replays: the sample of `canary_clips`, taken in
        turn from each (context, channel, level) of the rows that have no clip. `segments: "all"` takes every segment."""
        settings = self.settings["canary"]
        cells = defaultdict(set)
        for line in self.base.lines:
            if line["clip"] is None:
                cells[line["context"] or "", line.get("channel", {}).get("id", ""), line.get("background_level_dbfs")].add(line["background_id"])
        if settings["segments"] == "all":
            return sorted(set().union(*cells.values()))
        return sample_cells(cells, settings["segments"], settings["seed"])

    def canary_catalog(self, catalog, clips):
        """`catalog` limited to the sampled clips of the base."""
        wanted = set(clips)
        return {**catalog, **{group: [row for row in catalog[group] if row["id"] in wanted]
                              for group in ("positives", "negatives")}}

    def recorded_rows(self, clips, segments):
        """The ledger lines of the rows the canary replays: those of the sampled clips and of the sampled segments alone."""
        clips, segments = set(clips), set(segments)
        return {line["id"]: line for line in self.base.lines
                if (line["clip"] in clips if line["clip"] is not None else line["background_id"] in segments)}

    def compare_canary(self, clips, segments, planned, config, prepare, material):
        """Refuse when the sampled rows of the base are not what the current code plans and renders; return the report.

        The rows planned for the sample (`planned`) are compared with the ledger by the digest of the planned row
        (`row_ledger.decision_view`). Then each is rendered in memory (`render_item`) and the digest of the rendered row
        (`row_ledger.row_view`) and that of its audio are compared with the ledger's: a change of the renderer that alters a
        row's audio or its measured mix is seen here though the plan is the same. Both views leave the locations of the
        files out, so a sampled clip whose file moved with its bytes gives the base's rows. A row the plan no longer gives,
        one it newly gives, one that differs and one that cannot be rendered are all `extension_base_rows_changed`, naming
        what differs (`plan`, `row` for members the renderer adds, `audio`, `rendering`) and the first rows. Only the
        sample is replayed: a change that alters no row of it is not seen (`clips` and `segments` `"all"` replay the whole
        base).
        """
        recorded = self.recorded_rows(clips, segments)
        found = {item["id"]: digest(decision_view(item)) for item in planned}
        differing = [identifier for identifier in recorded.keys() | found.keys()
                     if identifier not in recorded or identifier not in found
                     or recorded[identifier]["decision_sha256"] != found[identifier]]
        self.refuse_rows_changed(["plan"], differing, len(recorded))
        rendered, failed = render_replay(planned, config, prepare, material)
        causes = defaultdict(list)
        for identifier, line in recorded.items():
            if identifier in failed:
                causes["rendering"].append(identifier)
            elif rendered[identifier][1] != line["audio"]["sha256"]:
                causes["audio"].append(identifier)
            elif rendered[identifier][0] != line["row_view_sha256"]:
                causes["row"].append(identifier)
        differing = [identifier for names in causes.values() for identifier in names]
        self.refuse_rows_changed(sorted(causes), differing, len(recorded),
                                 ": " + failed[causes["rendering"][0]] if causes["rendering"] else "")
        return {"clips": len(set(clips)), "segments": len(set(segments)), "rows_compared": len(recorded),
                "audio_compared": len(rendered), "rows_changed": 0}

    @staticmethod
    def refuse_rows_changed(causes, differing, compared, note=""):
        require(not differing, "extension_base_rows_changed: %s: %s: %d of %d rows differ%s" % (
            ", ".join(causes), listed(differing), len(differing), compared, note))


def sample_cells(cells, count, seed):
    """`count` ids, taken in turn from each cell in the order of the cells; the order inside a cell is a hash of the seed and
    the id. Every cell gives an id before any cell gives a second one. Returns them sorted."""
    ordered = {cell: sorted(found, key=lambda name: hashlib.sha256(("%s/%s" % (seed, name)).encode("utf-8")).hexdigest())
               for cell, found in cells.items()}
    chosen, taken = [], set()
    for rank in range(max(map(len, ordered.values()), default=0)):
        for cell in sorted(ordered):
            if rank < len(ordered[cell]) and ordered[cell][rank] not in taken:
                taken.add(ordered[cell][rank])
                chosen.append(ordered[cell][rank])
                if len(chosen) == count:
                    return sorted(chosen)
    return sorted(chosen)


class _Cache:
    """A bounded, least-recently-used memory of what a function returned for a key."""

    def __init__(self, function, size):
        self.function, self.size, self.held = function, size, OrderedDict()

    def __call__(self, key, *arguments):
        if key not in self.held:
            self.held[key] = self.function(*arguments)
            while len(self.held) > self.size:
                self.held.popitem(last=False)
        self.held.move_to_end(key)
        return self.held[key]


def render_replay(items, config, prepare, material):
    """Render the planned rows `items` in memory, one at a time, as the render of a set renders them.

    Returns `({id: (row digest, audio digest)}, {id: reason})`: the digests are those a ledger holds (`row_view_sha256` and
    the audio's `sha256`); a row the renderer refuses is in the second. Nothing is written.
    """
    size = config["limits"]["source_cache_items"]
    sources = _Cache(prepare, size)
    materials = None if material is None else _Cache(material, size)
    rendered, failed = {}, {}
    for row in items:
        try:
            item, _ = render_item(row, config, lambda source: sources(source["id"], source),
                                  None if materials is None else (lambda identifier: materials(identifier, identifier)))
        except ValueError as error:
            failed[row["id"]] = str(error)
        else:
            rendered[row["id"]] = (digest(row_view(item)), item["prepared_object"]["sha256"])
    return rendered, failed
