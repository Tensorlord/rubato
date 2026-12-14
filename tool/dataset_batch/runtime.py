"""Bounded audio materialization and verified, fail-closed resumability."""
from collections import Counter, OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import shutil
import threading

from tool.dataset_batch.custody import canonical, digest, file_identity, holds_bound, safe_path
from tool.personal_wake_word.intake.typed_metadata import CLEAN_BACKGROUND, CLEAN_GAIN_POLICY

from .background_contexts import context_rows, contexts_of, plan_context, require_both_classes
from .background_pairing import RecordingIndex
from .channel_holdout import check_holdout, holdout_of, is_training
from .channel_rows import VOICE_SIMULATION, channels_of, mix_id, recorded_voice_backgrounds, row_channel_plan, voice_simulation
from .channel_step import channel_step, check_material_custody, simulate_voice, simulating_family
from .config import level_token, validate_runtime
from .delivered_signal import mix_zero_run_limit
from .foreground_level import SETTING as FOREGROUND_LEVEL, TARGET as FOREGROUND_TARGET, at_level, drawn_level_dbfs
from .negative_rendering import BACKGROUND_ONLY_KIND
from .row_ledger import LEDGER_FILE
from .render import check_pair, place_with_context, render_clean, render_mix
from .render_timing import RowTiming, timing_report
from .selection import selected_splits, validate_preparation_rows
from .session_custody import check_sessions
from .text_custody import check_texts
from .source_route import BACKGROUND, TRANSFORM, VOICE, route_of
from .storage import atomic_bytes, atomic_json, content_binding, pcm_wav_bytes, read_json, verify_file


def iter_bindings(value):
    """Walk structured custody inputs; deduplication happens at verification."""
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            yield value
        for child in value.values():
            yield from iter_bindings(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_bindings(child)


def verify_inputs(bindings, config):
    seen = {}
    for binding in iter_bindings(bindings):
        path = safe_path(binding["path"])
        expected = binding["sha256"]
        if str(path) in seen:
            if seen[str(path)] != expected:
                raise ValueError("conflicting_source_binding")
            continue
        # A binding with its size is checked once per process while its file stays as it was (`custody.holds_bound`).
        if "bytes" in binding:
            unchanged = holds_bound(binding, config["limits"]["hash_read_bytes"])
        else:
            unchanged = file_identity(path, config["limits"]["hash_read_bytes"])["sha256"] == expected
        if not unchanged:
            raise ValueError("source_or_authority_changed: " + str(path))
        seen[str(path)] = expected


def check_authorities(config):
    verify_inputs(config["live_authorities"], config)

def grid_level_check(config, prepare, excluded, cache_items=64, zero_runs=None, drawn=None, material=None):
    """A `logical_rows` pair check: refuse a (foreground, background, level) that would not render.

    It prepares both sources (a small cache keeps the sources of neighbouring pairs) and asks the
    renderer's own rule (`render.check_pair`: a background pushed off the level grid by the common
    attenuation, a zero run over the limit). Each refused pair is recorded in `excluded` with its row id.
    `zero_runs`, when given, receives `(kind, longest run)` of every checked negative, kind being the foreground's
    `negative_kind` or `background_only`. The longest run allowed is the standing one unless the sources' routes are
    headset-coded (`delivered_signal.mix_zero_run_limit`).

    Under `foreground_level` a foreground is checked at the level its mix draws, as the renderer will place it, and
    `drawn`, when given, receives for each such pair its row id, class, background kind, refusal (None for a pair that
    is kept) and the common attenuation of its mix.

    A foreign voice that a channel of recorded routes simulates (`channel_rows`, "Foreign voices") is checked as the
    renderer mixes it: passed alone through the family its row will record, which needs the `material` the family names
    (`channel_step.catalog_material`). The pair is refused when any channel that takes it would refuse it.
    """
    cache = OrderedDict()
    simulators = [channel for channel in channels_of(config) if channel.voice_families]
    holdout = holdout_of(config)

    def samples(row):
        if row["id"] not in cache:
            cache[row["id"]] = prepare(row).samples
            while len(cache) > cache_items:
                cache.popitem(last=False)
        cache.move_to_end(row["id"])
        return cache[row["id"]]

    def simulated_voices(foreground, background, sound, identifier):
        """The voice as each recorded channel that simulates it will have it; the voice itself where none does."""
        voices = []
        if simulators and foreground is not None and background is not None:
            row = {"id": identifier, "split": foreground["split"], "background": background["background"],
                   "negative_kind": foreground.get("negative_kind")}
            routes = {VOICE: route_of(foreground), BACKGROUND: route_of(background)}
            for channel in simulators:
                family = row_channel_plan(channel, row, routes, holdout)[2]
                if family is not None:
                    voices.append(simulate_voice(voice_simulation(family, identifier), family, sound, config,
                                                 foreground["split"], material)[0])
        return voices or [sound]

    def check(foreground, background, level, placement, negative=False):
        # The id of the row the pair would give.
        identifier = background["id"] if foreground is None else foreground["id"] + "__" + background["id"]
        identifier += "__" + level_token(level)
        sound = None if foreground is None else samples(foreground)
        levelled = foreground is not None and FOREGROUND_LEVEL in config
        if levelled:
            sound, _ = at_level(sound, drawn_level_dbfs(config[FOREGROUND_LEVEL], identifier),
                                config["recipe"]["sample_rate_hz"], identifier)
        scales = []
        reason, zero_run = None, None
        for voice in simulated_voices(foreground, background, sound, identifier):
            found, run = check_pair(voice, samples(background), config["recipe"], placement, level,
                                    whole_zero_run=negative,
                                    zero_run_limit=mix_zero_run_limit(config, foreground, background, negative),
                                    observe=scales.append)
            if zero_run is None:
                zero_run = run
            if reason is None:
                reason = found
        if zero_runs is not None and negative:
            zero_runs.append((BACKGROUND_ONLY_KIND if foreground is None else foreground["negative_kind"], zero_run))
        if levelled and drawn is not None:
            drawn.append({"id": identifier, "class": "negative" if negative else "positive",
                          "background": background["background"], "reason": reason,
                          "common_attenuation_db": 20 * math.log10(scales[0])})
        if reason is None:
            return False
        excluded.append({"id": identifier, "split": (foreground or background)["split"], "reason": reason})
        return True
    return check


def drawn_attenuations(mixes, drawn, config, prepare):
    """`{mix id: common attenuation in dB}` of the planned `mixes` whose foreground drew a level.

    A mix over a background has it from its pair check (`drawn`, see `grid_level_check`); a clean mix, which no check
    asks about, is composed here as the renderer composes it.
    """
    checked = {entry["id"]: entry["common_attenuation_db"] for entry in drawn if entry["reason"] is None}
    result = {}
    for row in mixes:
        if FOREGROUND_TARGET not in row:
            continue
        identifier = mix_id(row)
        if row["background"] == CLEAN_BACKGROUND:
            sound, _ = at_level(prepare(row["foreground_source"]).samples, row[FOREGROUND_TARGET],
                                config["recipe"]["sample_rate_hz"], identifier)
            result[identifier] = render_clean(sound, config["recipe"], row["placement"])["common_attenuation_db"]
        else:
            result[identifier] = checked[identifier]
    return result


def logical_rows(catalog, config, context_frames, profile, level_check=None, split_excluded=None, unpaired=None,
                 whole_set=True, alone_segments=None):
    """Plan every clean train positive, negative and mixed view of a positive over its backgrounds.

    The rows over backgrounds are planned per context (`background_contexts`): the configuration's `contexts`, or the
    one context its top-level `background_levels_dbfs`, `background_pairing` and `negative_rendering` describe. The
    pool of a context is the background kinds it names, which the selection profile must name too. Without
    `background_pairing` every positive is mixed with every pool background at every level; with it, each positive and
    level draws its backgrounds from the positive's own split (`background_pairing.py`). A pool background too short
    to give a positive the context on each side refuses the whole plan. A segment that would render to digital zero
    at a level (`segment_level_exclusions`) is not offered at that level. `level_check(foreground, background, level,
    placement, negative=False)`, when given, is asked for each drawn pair and a true answer leaves the pair out
    (`grid_level_check`).

    A configuration whose recorded-route channels simulate foreign voices limits the backgrounds of a recorded voice to its
    own channel's (`background_contexts`, "Recorded voices"); the voices left out of a context for lack of such a
    background are appended to `unpaired`, when given.

    The supply of every context at every level is checked before any pair is drawn or checked, and a shortfall
    refuses the plan by name (`background_contexts.plan_context`).

    A background backs only rows of its own split: the cross product mixes a positive with the segments of the
    positive's split, and `background_only` turns the segments of the splits the selection profile takes into
    negatives. The segments `background_only` leaves out for their split are appended to `split_excluded`, when given.
    A positive of a held-out split is consumed as it is by the gate and the evaluation, so it gives no row of the
    clip alone: only the mixes (or the clean context) in which the phrase has its lead-in.

    With `negative_rendering` the catalog's `negative_foregrounds` (`negative_rendering.negative_foregrounds`)
    are placed over the same segments and levels, within their own split, and, when it asks for them, the
    segments alone become negatives of kind `background_only`.

    `whole_set` is false for the delta of an extension: the backgrounds alone, which belong to the base, are not planned,
    and a context may lack a class, which is asked of the base and the delta together (`union_checks`). `alone_segments`,
    a set of segment ids, plans the backgrounds alone of those segments in such a plan: the canary of an extension replays a
    sample of the base's.
    """
    rows = [row for row in catalog["positives"] if is_training(row)] + list(catalog["negatives"])
    contexts = contexts_of(config, profile)
    pool = [background for background in catalog["backgrounds"]
            if any(background["background"] in context.backgrounds for context in contexts)]
    placements = {}
    for positive in catalog["positives"]:
        for background in pool:
            try:
                placements[positive["id"], background["id"]] = place_with_context(
                    background["canonical"]["frames"], positive["canonical"]["frames"], context_frames)
            except ValueError as error:
                raise ValueError(str(error) + ": " + positive["id"] + "__" + background["id"]) from error
    foregrounds = catalog.get("negative_foregrounds", [])
    restriction = recorded_voice_backgrounds(config)
    planned = [plan_context(context, catalog, profile, foregrounds, [], restriction) for context in contexts]
    if unpaired is not None:
        unpaired.extend(entry for context in planned for entry in context.unpaired)
    recordings = RecordingIndex()
    splits = selected_splits(profile)
    for context in planned:
        made = context_rows(context, catalog, config, placements, context_frames, level_check, split_excluded,
                            recordings, splits, background_only=whole_set, only_segments=alone_segments)
        if whole_set:
            require_both_classes(context.context, made)
        rows.extend(made)
    return rows


def item_paths(row):
    name = hashlib.sha256(row["id"].encode("utf-8")).hexdigest()
    return "audio/" + row["variant"] + "/" + name + ".wav", "journal/" + name + ".json"


def plan_counts(items):
    counts = Counter(row["variant"] for row in items)
    return {"clean": counts["clean"], "mixed": counts["mixed"], "negative": counts["negative"], "total": len(items)}


def preflight(config, plan, complete=False):
    """Use actual canonical source frames, WAV headers and metadata reserve.

    `complete`: the batch has its completion record, so its audio is on disk and checking it writes no audio; only
    `limits.minimum_free_bytes` is then required. A row a complete batch has lost is rendered again under the per-row
    check of publication. Rows an incomplete batch already holds are not credited: it is asked the whole requirement.
    """
    validate_runtime(config)
    root = safe_path(config["output_root"])
    ancestor = root.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    audio_bytes = sum(row["canonical"]["frames"] * config["recipe"]["channels"] *
                      config["recipe"]["sample_width_bytes"] + 44 for row in plan["items"])
    estimate = math.ceil(audio_bytes * config["limits"]["estimate_multiplier"]) + config["limits"]["metadata_reserve_bytes"]
    available = shutil.disk_usage(ancestor).free
    # One complete manifest pending file plus every in-flight WAV/journal.
    # Metadata reserve must cover the completed manifest and full journal set;
    # row serialization adds a source-based lower bound for those structures.
    metadata_bytes = sum(len(canonical(row)) for row in plan["items"])
    estimate += metadata_bytes * 2
    largest_audio = max((row["canonical"]["frames"] * config["recipe"]["channels"] *
                         config["recipe"]["sample_width_bytes"] + 44 for row in plan["items"]), default=0)
    largest_metadata = max((len(canonical(row)) for row in plan["items"]), default=0)
    temporary = config["limits"]["metadata_reserve_bytes"] + metadata_bytes
    temporary += config["limits"]["inflight"] * (largest_audio + largest_metadata)
    required = config["limits"]["minimum_free_bytes"]
    if not complete:
        required += estimate + temporary
    result = {"complete_batch": complete, "canonical_audio_bytes": audio_bytes, "estimated_additional_bytes": estimate,
              "minimum_free_bytes": config["limits"]["minimum_free_bytes"],
              "temporary_worst_case_bytes": temporary, "source_metadata_bytes": metadata_bytes,
              "required_free_bytes": required, "available_free_bytes": available,
              "counts": plan_counts(plan["items"]), "plan_sha256": plan["identity"]}
    if available < required:
        raise ValueError("insufficient_disk_for_batch_and_floor")
    if config["expected_counts"] is not None and result["counts"] != config["expected_counts"]:
        raise ValueError("full_membership_count_mismatch")
    return result


def render_item(row, config, prepare, material=None, timing=None):
    """Render one planned row to its PCM and its record; a row in a channel meets the channel's chain exactly once.

    The mix (or the prepared source) is built first, then `channel_step.channel_step` passes it through the row's
    chain, when the row is a `transform` row, and measures the result; the bytes hashed and written are the ones the
    channel delivers. `material(material_id)` supplies recorded transform material, see `channel_step`. `timing`
    (`render_timing.RowTiming`) receives the times of this rendering; neither the record nor the bytes hold them.
    """
    timing = timing or RowTiming()

    def prepare_timed(source_row):
        with timing.preparing():
            return prepare(source_row)

    with timing.span() as whole:
        result, content = _rendered_item(row, config, prepare_timed, material, timing)
    if "background_source" in row or row.get("background") == CLEAN_BACKGROUND:
        timing.mix_seconds = whole.seconds - (timing.channel_seconds or 0.0)
    return result, content


def _rendered_item(row, config, prepare, material, timing):
    """The record and the WAV bytes `render_item` gives for one row."""
    result = deepcopy(row)
    clean_context = row.get("background") == CLEAN_BACKGROUND
    voice_receipt = None
    if "background_source" in row or clean_context:
        # A positive over a background, a negative over a background, or a background alone at a level; in the clean
        # context a foreground with no background at all.
        foreground = prepare(row["foreground_source"]) if "foreground_source" in row else None
        sound, level_facts = None if foreground is None else foreground.samples, {}
        if FOREGROUND_TARGET in row:
            sound, level_facts = at_level(sound, row[FOREGROUND_TARGET], config["recipe"]["sample_rate_hz"], row["id"])
        simulation = row.get("channel", {}).get(VOICE_SIMULATION)
        if simulation is not None:
            # The voice alone goes through its family; the background below is mixed in as recorded, never coded.
            with timing.span() as spent:
                sound, voice_receipt = simulate_voice(simulation, simulating_family(row["channel"], config), sound, config,
                                                      row.get("split"), material, timing)
            timing.channel_seconds = spent.seconds
        if clean_context:
            mixed = render_clean(sound, config["recipe"], row["placement"])
            keys = ["common_scale", "common_attenuation_db", "sum_peak_before"]
        else:
            background = prepare(row["background_source"])
            whole_signal = row["role"] == "negative"
            mixed = render_mix(sound, background.samples,
                               config["recipe"], row.get("placement"), row["background_target_dbfs"],
                               whole_zero_run=whole_signal,
                               zero_run_limit=mix_zero_run_limit(config, row.get("foreground_source"),
                                                                 row["background_source"], whole_signal))
            keys = ["common_scale", "common_attenuation_db", "sum_peak_before", "background_native_dbfs",
                    "background_gain_db", "background_level_dbfs", "context_zero_run"]
        pcm = mixed["pcm16"]
        if foreground is not None:
            keys += ["foreground_start_frame", "foreground_end_frame"]
        result["mix"] = {**{key: mixed[key] for key in keys}, **level_facts}
        result["mix"]["component_gain_policy"] = (CLEAN_GAIN_POLICY if clean_context
                                                  else "background_level_then_single_common_attenuation")
        if foreground is not None:
            result["mix"]["foreground_preparation"] = foreground.metadata
        if not clean_context:
            result["mix"]["background_preparation"] = background.metadata
        if row["variant"] == "mixed":
            result["target_mapping"] = {"foreground_target_interval": row["foreground_source"]["target_interval"],
                                        "offset_frames": row["placement"]["leading_frames"],
                                        "sample_rate_hz": config["recipe"]["sample_rate_hz"]}
    else:
        prepared = prepare(row)
        pcm = prepared.pcm16
        result["preparation_result"] = prepared.metadata
    if len(pcm) != row["canonical"]["frames"]:
        raise ValueError("prepared_frame_count_changed")
    if "channel" in row:
        with timing.span() as spent:
            step = channel_step(row, config, pcm, material, timing)
        timing.channel_seconds = (timing.channel_seconds or 0.0) + spent.seconds
        pcm, input_hash, result["channel"] = step.pcm, step.input_sha256, step.member
        if step.receipt is not None:
            result["channel_receipt"] = step.receipt
        elif voice_receipt is not None:
            result["channel_receipt"] = voice_receipt
        pcm_hash = hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest()
    else:
        pcm_hash = input_hash = hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest()
    # The plan's hash of a row prepared as it is names the signal before the channel; the receipt holds that hash.
    if "background_source" not in row and not clean_context and input_hash != row["canonical"]["pcm_sha256"]:
        raise ValueError("source_pcm_changed")
    result["canonical"] = {**result["canonical"], "pcm_sha256": pcm_hash}
    content = pcm_wav_bytes(pcm, config["recipe"])
    relative, _ = item_paths(row)
    result["prepared_object"] = {"path": relative, **content_binding(content), "frames": len(pcm)}
    return result, content


def materialize_plan(config, plan, prepare, material=None, complete=False):
    """Publish exact prepared items or verify an identical resumable plan.

    The returned `timing` holds the times (`render_timing.timing_report`) of the rows this call rendered: under
    `rendered` those it rendered to publish them, under `verified_existing` those it rendered again to check an
    existing journal; a member without rows is left out.

    The callable prepare boundary performs source conversion but has no output
    effects. Every task holds at most one foreground/background/output in memory.
    `material`, when given, supplies the recorded material a channel chain names (`channel_step`). `complete` states
    that the batch has its completion record (`preflight`).
    """
    validate_runtime(config)
    # A plan states the profile it was selected with; one without it holds the selection policy's split alone.
    validate_preparation_rows(plan["items"], selected_splits(plan["profile"]) if "profile" in plan else None)
    check_authorities(config)
    verify_inputs(plan["source_bindings"], config)
    report = preflight(config, plan, complete)
    check_material_custody(plan["items"], config, material)
    check_holdout(plan["items"], config)
    # The planner hands over the sessions its catalogue holds out; the rows' own are always asked.
    check_sessions(plan["items"], plan.get("held_out_sessions"))
    check_texts(plan["items"], plan.get("held_out_texts", ()))
    root = safe_path(config["output_root"])
    receipt = {"identity": plan["identity"], "counts": plan_counts(plan["items"])}
    if root.exists():
        if read_json(root / "plan.json", config["limits"]["metadata_read_bytes"]) != receipt:
            raise ValueError("resume_plan_incompatible")
    else:
        root.mkdir(parents=True, exist_ok=False)
        atomic_json(root / "plan.json", receipt)
        for directory in ("audio/clean", "audio/mixed", "audio/negative", "journal"):
            (root / directory).mkdir(parents=True, exist_ok=False)
    allowed = {"plan.json", "manifest.json", "completion.json"}
    if plan.get("extension") is not None:
        # A part of an extension also holds its row ledger (`row_ledger`).
        allowed.add(LEDGER_FILE)
    for row in plan["items"]:
        allowed.update(item_paths(row))
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if not actual <= allowed:
        raise ValueError("unknown_or_partial_output")
    worker_state = threading.local()

    def prepare_cached(row):
        if not hasattr(worker_state, "cache"):
            worker_state.cache = OrderedDict()
        cache = worker_state.cache
        key = row["id"]
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        prepared = prepare(row)
        cache[key] = prepared
        while len(cache) > config["limits"]["source_cache_items"]:
            cache.popitem(last=False)
        return prepared

    def material_cached(identifier):
        if not hasattr(worker_state, "material"):
            worker_state.material = OrderedDict()
        cache = worker_state.material
        if identifier not in cache:
            cache[identifier] = material(identifier)
            while len(cache) > config["limits"]["source_cache_items"]:
                cache.popitem(last=False)
        cache.move_to_end(identifier)
        return cache[identifier]

    channel_material = None if material is None else material_cached
    ready = {}
    missing = []
    rendered_times, verified_times = [], []
    # Verify all existing outputs before any additional output effect.
    for row in plan["items"]:
        relative, journal = item_paths(row)
        audio_path = root / relative
        journal_path = root / journal
        if audio_path.exists() and not journal_path.exists():
            raise ValueError("orphan_audio_without_journal")
        if journal_path.exists():
            saved = read_json(journal_path, config["limits"]["metadata_read_bytes"])
            if saved["plan_sha256"] != plan["identity"] or saved["item"]["id"] != row["id"]:
                raise ValueError("journal_plan_incompatible")
            for field, expected in row.items():
                if field == "canonical":
                    # The planned hash of a row a chain transforms names the signal before the channel (its
                    # receipt holds it); the row's own hash is that of the delivered signal.
                    changed = row.get("channel", {}).get("rule") == TRANSFORM
                    if any(saved["item"][field].get(key) != value for key, value in expected.items()
                           if not (changed and key == "pcm_sha256")):
                        raise ValueError("journal_item_changed")
                elif field == "channel":
                    # The renderer adds the members of the channel step to the planned ones.
                    if {key: saved["item"].get(field, {}).get(key) for key in expected} != expected:
                        raise ValueError("journal_item_changed")
                elif saved["item"].get(field) != expected:
                    raise ValueError("journal_item_changed")
            # A journal hash proves bytes only against that same untrusted
            # journal. Recompute the entire result from the bound source/recipe
            # before adopting facts or allowing any missing output publication.
            timing = RowTiming()
            expected_item, _ = render_item(row, config, prepare_cached, channel_material, timing)
            verified_times.append(timing)
            expected_record = {"plan_sha256": plan["identity"], "item": expected_item}
            if canonical(saved) != canonical(expected_record):
                raise ValueError("journal_render_result_changed")
            if audio_path.exists():
                verify_file(audio_path, expected_item["prepared_object"], config["limits"]["hash_read_bytes"])
                ready[row["id"]] = expected_item
                continue
        missing.append(row)

    def publish(row):
        check_authorities(config)
        # The full temporary allowance accounts for concurrently publishing
        # workers. It is checked before effects; this is capacity admission,
        # not an OS disk reservation against unrelated external writers.
        if shutil.disk_usage(root).free < report["minimum_free_bytes"] + report["temporary_worst_case_bytes"]:
            raise ValueError("insufficient_disk_during_batch")
        timing = RowTiming()
        item, content = render_item(row, config, prepare_cached, channel_material, timing)
        relative, journal = item_paths(row)
        record = {"plan_sha256": plan["identity"], "item": item}
        journal_path = root / journal
        if journal_path.exists():
            if read_json(journal_path, config["limits"]["metadata_read_bytes"]) != record:
                raise ValueError("prepared_replay_changed")
        else:
            atomic_json(journal_path, record)
        atomic_bytes(root / relative, content)
        return item, timing

    iterator = iter(missing)
    with ThreadPoolExecutor(max_workers=config["limits"]["workers"]) as executor:
        active = set()
        while True:
            while len(active) < config["limits"]["inflight"]:
                row = next(iterator, None)
                if row is None:
                    break
                active.add(executor.submit(publish, row))
            if not active:
                break
            completed, active = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                item, timing = future.result()
                ready[item["id"]] = item
                rendered_times.append(timing)
    check_authorities(config)
    verify_inputs(plan["source_bindings"], config)
    # Existing rows are rendered again one at a time, missing ones by the configured workers.
    passes = (("rendered", rendered_times, config["limits"]["workers"]), ("verified_existing", verified_times, 1))
    return {"items": [ready[row["id"]] for row in plan["items"]],
            "rendered": len(missing), "verified_existing": len(ready) - len(missing), "preflight": report,
            "timing": {name: timing_report(times, workers) for name, times, workers in passes if times}}
