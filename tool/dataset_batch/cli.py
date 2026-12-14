"""Plan, render and verify one immutable local preparation recipe."""
import argparse
from copy import deepcopy
from dataclasses import dataclass
import importlib.metadata
from pathlib import Path
import platform

from tool.dataset_batch.custody import digest, file_identity, parse_json, safe_path
from tool.personal_wake_word.document_kinds import INTAKE_DOCUMENT_SCHEMAS

from .background_contexts import contexts_of, foreground_settings
from .channel_holdout import check_holdout, leave_out_held_out_sources, original_routes
from .channel_rows import (check_channel_rows, check_channel_splits, excluded_by_reason, expand_channel_rows, mixes_of,
                           rendered_channel_statistics)
from .channel_step import catalog_material, check_material_custody
from .cohorts.impulse_responses import CATALOG_MEMBER as IMPULSE_RESPONSES
from .config import configured_levels, context_frames, level_token, load_runtime
from .custody import canonical, require
from .delivered_signal import check_digital_silence, source_zero_run_limit
from tool.personal_wake_word.intake.profile import load_profile
from .negative_rendering import (foreground_capacity, leave_out_without_windows, negative_foregrounds,
                                 trim_unrendered_negatives)
from .background_pairing import RecordingIndex
from .extension import Extension
from .extension_base import content_of, derive_ledger, ledger_header, verify_base
from .plan_identity import part_identity, plan_identity, recorded_code
from .row_ledger import LEDGER_FILE, catalog_clip, ledger_bytes, ledger_lines, same_ledger
from .union_checks import base_rows, check_union_classes, check_union_kinds, union_symmetry_inputs
from .row_attributes import attach_row_attributes, check_row_attributes, rows_per_text_family
from .session_custody import catalog_held_out_sessions, check_sessions, declared_held_out_sessions
from .text_custody import catalog_held_out_texts, check_texts
from .plan_statistics import (background_usage, class_symmetry, counts_by_kind, plain_zero_runs, withheld_backgrounds,
                              zero_run_statistics)
from .runtime import (check_authorities, drawn_attenuations, grid_level_check, logical_rows, materialize_plan,
                      plan_counts, preflight, verify_inputs)
from .source_route import require_source_routes, route_report
from .storage import atomic_bytes, atomic_json, content_binding, read_json, verify_file
from .zero_run_symmetry import check_symmetry


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
# The runtime member that names the set an extension appends to.
EXTENDS = "extends"
# Tests and their fixtures are not renderer code: editing one changes no row.
NOT_RENDERER_CODE = ("__pycache__", "tests")


def source_closure(config, lock, root=REPOSITORY_ROOT):
    files = []
    for module in lock["source_directories"]:
        for path in sorted((root / module).rglob("*")):
            relative = path.relative_to(root / module).parts
            if path.is_file() and path.suffix in (".py", ".json") and not set(relative) & set(NOT_RENDERER_CODE):
                files.append(file_identity(path, config["limits"]["hash_read_bytes"]))
    return files


def verify_runtime_lock():
    lock = parse_json(Path(__file__).with_name("runtime-lock.json").read_bytes())
    if platform.python_version() != lock["python"]:
        raise ValueError("python_runtime_changed")
    for package, expected in lock["packages"].items():
        if importlib.metadata.version(package) != expected:
            raise ValueError("package_runtime_changed: " + package)
    return lock


@dataclass
class CatalogRead:
    """What `read_catalog` hands to the planning of rows: the catalog as the plan will use it, and what was read with it.

    `full_catalog` is the catalog before an extension takes out the clips of its base; for a full build it is `catalog`.
    """
    lock: dict
    selection_document: dict
    profile: dict
    source_config: dict
    catalog: dict
    full_catalog: dict
    originals: dict
    sessions: list
    texts: list
    decided_excluded: list
    holdout_excluded: list
    split_left_out: list
    segment_summary: dict
    limit_of_route: object


def read_catalog(config, lock, selection_document, profile, extension=None):
    """Read the sources and leave out what the configuration and the selection leave out, before any row is planned.

    With an `extension` (`extension.Extension`) the catalog is then cut to the delta: the clips the base lacks, after the
    refusals about the base's clips and pool.
    """
    from .background_segments import prepared_segments
    from .selection import leave_out_unselected_negatives, leave_out_unselected_positives, selected_splits
    from .sources import discover_sources, prepare_source

    catalog = discover_sources(config["source_config"])
    source_config = parse_json(safe_path(config["source_config"]).read_bytes())
    # The catalog reader refuses a source without a route; a catalog handed over by another reader is held to it too.
    require_source_routes(catalog)
    segment_summary = None
    # A source of a headset-coded route may hold zero runs inside its channel's envelope; every other route keeps the standing limit.

    def limit_of_route(route):
        return source_zero_run_limit(config, route)

    if "background_segmentation" in config:
        # The pool becomes segments of whole recordings; the cataloged short clips are not used.
        if not catalog.get("recordings"):
            raise ValueError("background_recordings_required")
        segments, rejected, exclusions = prepared_segments(
            catalog["recordings"], config["background_segmentation"], prepare_source,
            configured_levels(config), limit_of_route)
        catalog = {**catalog, "backgrounds": segments, "rejected_segments": rejected,
                   "segment_level_exclusions": exclusions}
        segment_summary = {
            "segments": len(segments), "rejected": rejected,
            "usable_segments_per_level": {
                level_token(level): sum(level not in exclusions.get(row["id"], ()) for row in segments)
                for level in configured_levels(config)},
            "usable_groups_per_level": {
                level_token(level): len({row["split_group"] for row in segments
                                         if level not in exclusions.get(row["id"], ())})
                for level in configured_levels(config)}}
    # Read before any source is left out: a re-recording is followed to the route of an original that does not render.
    originals = original_routes(catalog)
    # So are the held-out sessions: a source that no row is planned from still holds its session out of training.
    sessions = catalog_held_out_sessions(catalog)
    texts = catalog_held_out_texts(catalog)
    catalog, decided_excluded = leave_out_decided_sources(catalog, config.get("excluded_sources", []))
    # The training sources of a held-out route are left out before anything is sampled or drawn from the catalog.
    catalog, holdout_excluded = leave_out_held_out_sources(catalog, config, originals)
    # A positive of a split the profile does not take is no source of this selection; the plan records it. So is a
    # negative clip of a generated set.
    positives, split_left_out = leave_out_unselected_positives(catalog["positives"], profile)
    negatives, negatives_left_out = leave_out_unselected_negatives(
        catalog["negatives"], catalog.get("negatives_by_split", []), profile)
    split_left_out = [*split_left_out, *negatives_left_out]
    catalog = {**catalog, "positives": positives, "negatives": negatives}
    if "catalog_sample" in config:
        from .catalog_sample import sample_catalog
        catalog = sample_catalog(catalog, config["catalog_sample"])
    full_catalog = catalog
    if extension is not None:
        contexts = contexts_of(config, profile)

        def cut(part):
            cut_catalog = cut_clips(config, profile, contexts, part, limit_of_route, prepare_source, require_clips=False)[0]
            return [*cut_catalog["positives"], *cut_catalog["negatives"], *cut_catalog.get("negative_foregrounds", [])]
        catalog = extension.delta_catalog(catalog, profile, cut)
    return CatalogRead(lock, selection_document, profile, source_config, catalog, full_catalog, originals, sessions,
                       texts, decided_excluded, holdout_excluded, split_left_out, segment_summary, limit_of_route)


def cut_clips(config, profile, contexts, catalog, limit_of_route, prepare, require_clips=True):
    """`catalog` with its negatives cut as the rows take them; returns `(catalog, negative report, unrendered report)`.

    With rendered negative kinds in `contexts` (`foreground_settings`) the negatives of those kinds become foregrounds
    (`negative_foregrounds`: an excerpt of each clip, in `negative_foregrounds`) and the others are trimmed to their voiced
    span (`trim_unrendered_negatives`); without them the catalog is returned as it is and both reports are None. Positives
    are not cut. `require_clips` refuses a rendered kind without a clip (a part of the catalog leaves it to the caller).
    """
    rendered_kinds = foreground_settings(contexts)
    if rendered_kinds is None:
        return catalog, None, None
    # The negatives of the listed kinds become foregrounds over the backgrounds of the pool. Only clean contexts
    # render them without a pool: a clip is then cut to its voiced span and no room limits it.
    pool = [row for row in catalog["backgrounds"] if row["background"] in profile["backgrounds"]]
    capacity = None
    if not all(entry.clean for entry in contexts):
        require(bool(pool), "negative_rendering_without_backgrounds")
        capacity = foreground_capacity(min(row["canonical"]["frames"] for row in pool), context_frames(config))
    plain, foregrounds, negative_report = negative_foregrounds(
        catalog["negatives"], rendered_kinds, capacity, prepare, require_clips=require_clips)
    plain, unrendered_report = trim_unrendered_negatives(plain, prepare, limit_of_route)
    return {**catalog, "negatives": plain, "negative_foregrounds": foregrounds}, negative_report, unrendered_report


def plan_rows(config, read, catalog, whole_set=True, verify_sources=True, alone_segments=None):
    """Plan the rows of `catalog` (a catalog `read_catalog` gave, or a part of it) and check them as far as rows can be.

    A plan of the whole set (`whole_set`) also plans the backgrounds alone and holds the set-wide checks to its rows; the
    plan of a part of the catalog (the delta of an extension, or the clips its canary replays) leaves the set-wide checks to
    the caller, which asks them of the base's rows and these together (`union_checks`). `verify_sources` binds and checks
    the files of the plan (`inputs`, which a replay of a sample does not need). `alone_segments` names the segments whose
    backgrounds alone a part of the catalog is to plan too (`runtime.logical_rows`).
    """
    from .selection import selected_splits, validate_preparation_plan, validate_preparation_rows
    from .sources import prepare_source

    profile, lock = read.profile, read.lock
    splits = selected_splits(profile)
    context = context_frames(config)
    contexts = contexts_of(config, profile)
    catalog, negative_report, unrendered_report = cut_clips(
        config, profile, contexts, catalog, read.limit_of_route, prepare_source, require_clips=whole_set)
    if negative_report is not None:
        validate_preparation_rows(catalog["negative_foregrounds"], splits)
    # The runtime scores no step before its warmup: a negative with no hop after it is left out here, recorded.
    input_profile = load_profile(config["input_profile"]["path"], config["input_profile"]["identity"])
    negatives, window_excluded = leave_out_without_windows(catalog["negatives"], input_profile)
    catalog = {**catalog, "negatives": negatives}
    # A digital silence clip with a zero run the headset floor could hold is refused before anything is planned.
    check_digital_silence(catalog["negatives"], prepare_source, config)
    plain_runs = plain_zero_runs(catalog["negatives"], prepare_source)
    # Check source targets before deriving mapped mix intervals, then check the
    # complete selected logical set with the final-manifest metadata contract.
    validate_preparation_rows(list(catalog["positives"]) + list(catalog["negatives"]), splits)
    inputs = None
    if verify_sources:
        inputs = {"sources": catalog["source_bindings"], "authority": catalog["authority_bindings"],
                  "code": source_closure(config, lock),
                  "source_config": file_identity(config["source_config"], config["limits"]["hash_read_bytes"]),
                  "selection_profile": file_identity(config["selection_profile"], config["limits"]["hash_read_bytes"]),
                  "input_profile": file_identity(config["input_profile"]["path"], config["limits"]["hash_read_bytes"])}
        verify_inputs(inputs, config)
    level_excluded, rendered_runs, split_excluded, drawn_pairs, unpaired = [], [], list(read.split_left_out), [], []
    material = catalog_material(catalog.get(IMPULSE_RESPONSES, []), prepare_source)
    all_items = logical_rows(catalog, config, context, profile,
                             grid_level_check(config, prepare_source, level_excluded, zero_runs=rendered_runs,
                                              drawn=drawn_pairs, material=material),
                             split_excluded, unpaired, whole_set, alone_segments)
    # Channel rows are planned here, after every cap and draw: those count mixes and never see a channel row.
    family_draws = {}
    all_items, channel_excluded = expand_channel_rows(all_items, config, contexts, family_draws)
    # Every rendered row states its attributes, computed once the channel rows exist.
    all_items = attach_row_attributes(all_items, contexts)
    # The backstop of the two exclusions above: no training row through a held-out channel or from a held-out route.
    check_holdout(all_items, config, read.originals)
    check_sessions(all_items, read.sessions)
    check_texts(all_items, read.texts)
    items = validate_preparation_plan(all_items, profile, config["recipe"], catalog["authority_bindings"])
    channel_statistics = check_channel_rows(items, config, contexts)
    check_material_custody(items, config, material)
    check_row_attributes(items, contexts, input_profile)
    return {"catalog": catalog, "input_profile": input_profile, "contexts": contexts, "inputs": inputs,
            "items": items, "all_items": all_items, "level_excluded": level_excluded, "split_excluded": split_excluded,
            "window_excluded": window_excluded, "channel_excluded": channel_excluded,
            "channel_statistics": channel_statistics, "family_draws": family_draws, "drawn_pairs": drawn_pairs,
            "negative_report": negative_report, "unrendered_report": unrendered_report, "plain_runs": plain_runs,
            "rendered_runs": rendered_runs, "unpaired": unpaired, "prepare": prepare_source}


def create_plan(config):
    """Read and validate the complete authority/source closure without writes.

    With the member `extends` the plan is that of an extension: the rows of the clips the base lacks, under the rules the
    base was made under, checked against the base's ledger (`extension`). Without it, the plan of the whole set.
    """
    from .selection import validate_profile

    check_authorities(config)
    lock = verify_runtime_lock()
    selection_document = parse_json(safe_path(config["selection_profile"]).read_bytes())
    profile = validate_profile(selection_document)
    extension = None
    if EXTENDS in config:
        extension = Extension.open(config, lock, selection_document,
                                   load_profile(config["input_profile"]["path"], config["input_profile"]["identity"]))
    read = read_catalog(config, lock, selection_document, profile, extension)
    planned = plan_rows(config, read, read.catalog, whole_set=extension is None)
    items, contexts, inputs = planned["items"], planned["contexts"], planned["inputs"]
    input_profile, prepare_source = planned["input_profile"], planned["prepare"]
    catalog = planned["catalog"]
    if extension is None:
        # Refused here, before anything is rendered: a family whose draws set one class apart; so are drawn foreground
        # levels that set one class apart. The report counts what headroom turned down or left out.
        drawn, family_symmetry, levels, level_symmetry = class_symmetry(
            items, contexts, config, planned["family_draws"],
            lambda: drawn_attenuations(mixes_of(items), planned["drawn_pairs"], config, prepare_source),
            [entry for entry in planned["drawn_pairs"] if entry["reason"] is not None])
        identity = plan_identity(
            config=config, input_profile=input_profile, runtime=lock, inputs=inputs, code_root=REPOSITORY_ROOT,
            source_config=read.source_config, selection_profile=selection_document,
            items=items, source_excluded=catalog["excluded"], level_excluded=planned["level_excluded"],
            split_excluded=planned["split_excluded"], decided_excluded=read.decided_excluded,
            window_excluded=planned["window_excluded"], channel_excluded=planned["channel_excluded"])
        extended = None
    else:
        drawn, family_symmetry, levels, level_symmetry, identity, extended = plan_extension(
            config, extension, read, planned)
    pool = [row for row in catalog["backgrounds"] if row["background"] in profile["backgrounds"]]
    statistics = {"counts_by_kind": counts_by_kind(items, input_profile), "background_usage": background_usage(mixes_of(items), pool),
                  "rows_per_route": route_report(items, read.source_config), "rows_per_channel": planned["channel_statistics"],
                  "rows_per_text_family": rows_per_text_family(items),
                  "family_draws": drawn, "family_symmetry": family_symmetry,
                  "foreground_levels": levels, "foreground_level_symmetry": level_symmetry,
                  "channel_excluded": planned["channel_excluded"],
                  "channel_excluded_by_reason": excluded_by_reason(planned["channel_excluded"]),
                  "voices_without_background_of_their_own": planned["unpaired"],
                  "zero_runs": zero_run_statistics(planned["plain_runs"] + planned["rendered_runs"]),
                  "negative_foregrounds": planned["negative_report"],
                  "unrendered_negatives": planned["unrendered_report"],
                  "withheld_for_same_recording": withheld_backgrounds(catalog.get("negative_foregrounds", []), pool,
                                                                       RecordingIndex())}
    return {"identity": identity, "items": items, "all_items": planned["all_items"], "source_bindings": inputs,
            "input_profile": input_profile,
            "catalog": catalog, "level_excluded": planned["level_excluded"], "split_excluded": planned["split_excluded"],
            "decided_excluded": read.decided_excluded, "window_excluded": planned["window_excluded"],
            "holdout_excluded": read.holdout_excluded, "statistics": statistics, "profile": profile, "runtime": lock,
            "background_segments": read.segment_summary, "held_out_sessions": read.sessions,
            "held_out_texts": read.texts, "extension": extended}


def plan_extension(config, extension, read, planned):
    """The checks and the identity of an extension, once the rows of its delta are planned.

    Asked here, before anything is rendered: that no planned row is the base's, that the plan of a sample of the base's clips
    is what the base holds, planned and rendered (the canary), the checks of the whole set over the base's rows and the delta's, and the sizes of
    the documents the extended set will have. Returns the statistics of the families and levels, the part's identity and the
    record of the extension that the render writes into the manifest, the ledger and the report.
    """
    from .document_sizes import project_memory, project_sizes

    items, contexts, catalog = planned["items"], planned["contexts"], planned["catalog"]
    base = extension.base
    if not items:
        raise ValueError("extension_delta_empty: the catalog holds no clip the base lacks")
    extension.check_new_rows(items)
    clips, segments = extension.canary_clips(), extension.canary_segments()
    replay = plan_rows(config, read, extension.canary_catalog(read.full_catalog, clips), whole_set=False,
                       verify_sources=False, alone_segments=set(segments))
    canary = extension.compare_canary(
        clips, segments, replay["items"], config, replay["prepare"],
        catalog_material(replay["catalog"].get(IMPULSE_RESPONSES, []), replay["prepare"]))
    check_union_classes(contexts, base.lines, items)
    check_union_kinds(contexts, base.lines, planned["negative_report"])
    rows, draws, attenuations = union_symmetry_inputs(
        base.lines, items, planned["family_draws"],
        lambda: drawn_attenuations(mixes_of(items), planned["drawn_pairs"], config, planned["prepare"]))
    drawn, family_symmetry, levels, level_symmetry = class_symmetry(
        rows, contexts, config, draws, attenuations, [entry for entry in planned["drawn_pairs"] if entry["reason"] is not None])
    sizes = project_sizes(len(base.lines), sum(part["manifest"]["bytes"] for part in base.chain), len(items))
    memory = project_memory(len(base.lines) + len(items), config["extends"].get("host_memory_bytes"))
    identity = part_identity(
        rules=extension.rules, inputs=planned["inputs"], items=items, source_excluded=catalog["excluded"],
        level_excluded=planned["level_excluded"], split_excluded=planned["split_excluded"],
        decided_excluded=read.decided_excluded, window_excluded=planned["window_excluded"],
        channel_excluded=planned["channel_excluded"], base_identity=base.identity)
    # What the manifest records of the extension holds nothing an edit of the renderer or a rerun of the plan changes.
    manifest_record = {"base": base.record, "rules_sha256": base.rules_sha256,
                       "delta": {"clips": len({catalog_clip(row) for row in items} - {None}), "rows": len(items)},
                       "reused": {"clips": len(base.clips), "rows": len(base.lines)}}
    report = {**manifest_record, "canary": canary, "sizes": sizes, "memory": memory}
    return drawn, family_symmetry, levels, level_symmetry, identity, {
        "extension": extension, "manifest_record": manifest_record, "report": report,
        "pool": extension.pool_of(read.full_catalog, read.profile), "material": extension.material_of(read.full_catalog)}


def part_ledger(config, plan, extended, envelope, manifest):
    """The bytes of the ledger of the part this plan renders (`row_ledger`), made from the rows of its manifest.

    `envelope` is the manifest document as it is written and `manifest` its selection; the header binds the digest of the
    file the envelope becomes.
    """
    extension = extended["extension"]
    lines = ledger_lines(manifest["items"], config, plan["profile"], plan["input_profile"])
    header = ledger_header(
        identity=plan["identity"], rules=extension.rules, manifest=content_binding(canonical(envelope)),
        code=recorded_code(plan["source_bindings"]["code"], plan["runtime"]["source_directories"]),
        pool=extended["pool"], pool_complete=True, material=extended["material"], lines=lines,
        extends=extension.base.reference_from(safe_path(config["output_root"])))
    return ledger_bytes(header, lines)


def leave_out_decided_sources(catalog, decisions):
    """Drop the catalog sources the configuration excludes by recorded decision; returns the catalog and the record.

    A decision names a source row by id, the reason and who decided it. A name that matches no row of the
    catalog is refused, so a decision cannot silently stop applying.
    """
    rows = {row["id"]: row for group in ("positives", "negatives") for row in catalog[group]}
    missing = sorted(entry["id"] for entry in decisions if entry["id"] not in rows)
    require(not missing, "excluded_source_unknown: " + ", ".join(missing))
    left = {group: [row for row in catalog[group] if row["id"] not in {entry["id"] for entry in decisions}]
            for group in ("positives", "negatives")}
    record = [{**entry, "role": rows[entry["id"]]["role"], "split": rows[entry["id"]]["split"]}
              for entry in sorted(decisions, key=lambda entry: entry["id"])]
    return {**catalog, **left}, record


def execute(config_path, operation, recheck_base_files=False):
    """Plan, render or verify; `recheck_base_files` makes the verification of an extension hash the base's audio too."""
    config = load_runtime(config_path)
    plan = create_plan(config)
    extended = plan["extension"]
    root = safe_path(config["output_root"])
    # A complete batch holds its audio, so verifying it writes none: it needs only the free-space floor. A plan reports
    # what its render needs, whatever the root holds.
    complete_root = operation != "plan" and (root / "completion.json").is_file()
    preflight_report = preflight(config, plan, complete_root)
    if operation == "plan":
        return {"status": "render_ready", "identity": plan["identity"], "preflight": preflight_report,
                "source_bindings": plan["source_bindings"], "catalog": plan["catalog"],
                "level_excluded": plan["level_excluded"], "split_excluded": plan["split_excluded"],
                "decided_excluded": plan["decided_excluded"],
                "window_excluded": plan["window_excluded"], "holdout_excluded": plan["holdout_excluded"],
                "statistics": plan["statistics"], "background_segments": plan["background_segments"],
                "runtime": plan["runtime"], "config": config,
                **({} if extended is None else {"extension": extended["report"]})}
    if operation == "verify" and not complete_root:
        raise ValueError("completed_batch_required")
    # Completed roots must prove metadata as well as every WAV on resume.
    complete = None
    base_verified = None
    if complete_root:
        complete = read_json(root / "completion.json", config["limits"]["metadata_read_bytes"])
        # Asked of the rows the set holds, and first: a set with a training row the holdout or a held-out session
        # forbids, or with a row its channel no longer takes, is refused as that.
        saved = read_json(root / "manifest.json", config["limits"]["metadata_read_bytes"])
        held = saved["selection"]["items"]
        check_holdout(held, config)
        check_sessions(held, plan["held_out_sessions"])
        check_texts(held, plan["held_out_texts"])
        check_channel_splits(held, config)
        if complete["identity"] != plan["identity"]:
            raise ValueError("resume_plan_incompatible")
        if extended is not None:
            # The part was made over a base; it is verified over that base, not over whatever stands at its path now.
            if saved["extension"]["base"] != extended["extension"].base.record:
                raise ValueError("extension_base_changed: the part names the base " + str(saved["extension"]["base"]["identity"]))
            if operation == "verify":
                base_verified = verify_base(extended["extension"].base, config["limits"], config["input_profile"]["path"],
                                            recheck_base_files)
        verify_file(root / "manifest.json", complete["manifest"], config["limits"]["hash_read_bytes"])
        journals = journal_bindings(root, config)
        if digest(journals) != complete["journal_sha256"]:
            raise ValueError("completed_journal_changed")
    from .selection import build_selection_manifest
    from .sources import prepare_source

    material = catalog_material(plan["catalog"].get(IMPULSE_RESPONSES, []), prepare_source)
    result = materialize_plan(config, plan, prepare_source, material, complete_root)
    contexts = contexts_of(config, plan["profile"])
    rendered_per_channel = rendered_channel_statistics(result["items"], contexts)
    # The two classes must carry the same zero-run cues in every (context, channel); the refusal stops before the manifest.
    # An extension is held to it over the rows of its base beside its own.
    zero_run_symmetry = check_symmetry(
        rendered_per_channel if extended is None else
        rendered_channel_statistics([*base_rows(extended["extension"].base.lines), *result["items"]], contexts))
    prepared_by_id = {row["id"]: row for row in result["items"]}
    final_rows = [prepared_by_id.get(row["id"], row) for row in plan["all_items"]]
    manifest = build_selection_manifest(final_rows, plan["profile"],
                                        {"producer": "dataset-runtime-v2", "config": recorded_configuration(config),
                                         "plan_sha256": plan["identity"], "runtime": plan["runtime"],
                                         "source_closure": plan["source_bindings"]["code"]},
                                        plan["catalog"]["authority_bindings"])
    # The selection module owns its hash over its own schema. Producer metadata
    # lives in an envelope so adding source accounting cannot invalidate it.
    envelope = {"schema": INTAKE_DOCUMENT_SCHEMAS["envelope"][0], "selection": manifest,
                "source_excluded": plan["catalog"]["excluded"],
                "source_bindings": plan["source_bindings"], "plan_sha256": plan["identity"],
                "status": "prepared_not_admitted", "train_admitted": False}
    ledger = None
    if extended is not None:
        envelope["extension"] = extended["manifest_record"]
        ledger = part_ledger(config, plan, extended, envelope, manifest)
    if complete is not None:
        saved = read_json(root / "manifest.json", config["limits"]["metadata_read_bytes"])
        # An extension does not compare the code of the renderer: the canary asks whether an edit changed a row.
        if (saved != envelope) if extended is None else (without_code(saved) != without_code(envelope)):
            raise ValueError("resume_metadata_changed")
        if ledger is not None and not same_ledger((root / LEDGER_FILE).read_bytes(), ledger):
            raise ValueError("resume_ledger_changed")
    else:
        atomic_json(root / "manifest.json", envelope)
        completion = {"identity": plan["identity"], "counts": plan_counts(plan["items"]),
                      "manifest": file_identity(root / "manifest.json", config["limits"]["hash_read_bytes"])}
        if ledger is not None:
            atomic_bytes(root / LEDGER_FILE, ledger)
            completion["ledger"] = content_of(file_identity(root / LEDGER_FILE, config["limits"]["hash_read_bytes"]))
        completion["journal_sha256"] = digest(journal_bindings(root, config))
        atomic_json(root / "completion.json", completion)
    return {"status": "verified_resume" if result["rendered"] == 0 else "rendered",
            "identity": plan["identity"], "counts": plan_counts(result["items"]),
            "rendered": result["rendered"], "verified_existing": result["verified_existing"],
            "output_root": str(root), "preflight": result["preflight"],
            "rendered_per_channel": rendered_per_channel, "zero_run_symmetry": zero_run_symmetry,
            "rendered_per_text_family": rows_per_text_family(result["items"]), "timing": result["timing"],
            **({} if extended is None else {"extension": {**extended["report"], **({"base_verified": base_verified}
                                                                                 if base_verified else {})}})}


def recorded_configuration(config):
    """The configuration a manifest records as the recipe of its rows: all of it but `extends`.

    `extends` says where the base is and how the canary samples it. Neither decides a row, so a part recorded with them could
    not be verified after the base moved or the canary was tuned; the base is named by its identity and digests in the
    manifest's `extension` record.
    """
    return {member: value for member, value in config.items() if member != EXTENDS}


def without_code(envelope):
    """The manifest document of a part less what an edit of the renderer changes: its code closure and the digests over it."""
    copy = deepcopy(envelope)
    selection = copy["selection"]
    selection["recipe"].pop("source_closure")
    for member in ("recipe_sha256", "manifest_sha256"):
        selection.pop(member)
    copy["source_bindings"].pop("code")
    return copy


def journal_bindings(root, config):
    rows = []
    for path in sorted((root / "journal").glob("*.json")):
        binding = file_identity(path, config["limits"]["hash_read_bytes"])
        rows.append({**binding, "path": path.relative_to(root).as_posix()})
    return rows


def create_profile_view(config_path, profile_path):
    """Select existing references without decoding or rewriting audio."""
    from .selection import build_selection_manifest, validate_profile

    config = load_runtime(config_path)
    check_authorities(config)
    profile = validate_profile(read_json(profile_path, config["limits"]["metadata_read_bytes"]))
    root = safe_path(config["output_root"])
    complete = read_json(root / "completion.json", config["limits"]["metadata_read_bytes"])
    binding = verify_file(root / "manifest.json", complete["manifest"], config["limits"]["hash_read_bytes"])
    prepared = read_json(root / "manifest.json", config["limits"]["metadata_read_bytes"])
    if prepared["plan_sha256"] != complete["identity"]:
        raise ValueError("view_dataset_identity_changed")
    verify_inputs(prepared["source_bindings"], config)
    check_holdout(prepared["selection"]["items"], config)
    check_sessions(prepared["selection"]["items"], declared_held_out_sessions(config))
    check_texts(prepared["selection"]["items"])
    check_channel_splits(prepared["selection"]["items"], config)
    selection = build_selection_manifest(prepared["selection"]["items"], profile,
                                         {"prepared_dataset_manifest": binding,
                                          "producer_recipe": prepared["selection"]["recipe"]},
                                         prepared["selection"]["authority_bindings"])
    check_authorities(config)
    return {"schema": "dataset-profile-view-v1", "status": "prepared_not_admitted", "train_admitted": False,
            "prepared_root": str(root), "prepared_dataset_manifest": binding,
            "selection": selection, "source_excluded": prepared["source_excluded"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("plan", "render", "verify", "view", "prepare", "ledger"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--settings")
    parser.add_argument("--destination")
    parser.add_argument("--recheck-base-files", action="store_true")
    parser.add_argument("--plan-report", help="ledger: the report of the plan the set was rendered under (its whole pool)")
    arguments = parser.parse_args()
    if (arguments.profile is not None) != (arguments.operation == "view"):
        parser.error("--profile goes with view, and only with view")
    prepare_arguments = (arguments.settings, arguments.destination)
    if arguments.operation == "prepare" and None in prepare_arguments:
        parser.error("prepare requires --settings and --destination")
    if arguments.operation == "ledger" and arguments.destination is None:
        parser.error("ledger requires --destination")
    if arguments.operation not in ("prepare", "ledger") and any(value is not None for value in prepare_arguments):
        parser.error("--settings and --destination are only valid for prepare, and --destination for ledger")
    if arguments.operation == "ledger" and arguments.settings is not None:
        parser.error("--settings is only valid for prepare")
    if arguments.plan_report is not None and arguments.operation != "ledger":
        parser.error("--plan-report goes with ledger")
    if arguments.recheck_base_files and arguments.operation != "verify":
        parser.error("--recheck-base-files goes with verify")
    if arguments.operation == "view":
        result = create_profile_view(arguments.config, arguments.profile)
    elif arguments.operation == "ledger":
        result = {"status": "ledger_written", **derive_ledger(
            load_runtime(arguments.config), arguments.destination, arguments.plan_report)}
    elif arguments.operation == "prepare":
        from .preparation_documents import write_preparation_documents
        result = {"status": "documents_written", **write_preparation_documents(
            arguments.config, arguments.settings, arguments.destination)}
    else:
        result = execute(arguments.config, arguments.operation, arguments.recheck_base_files)
    atomic_json(safe_path(arguments.report), result)
    print(result["status"])


if __name__ == "__main__":
    main()
