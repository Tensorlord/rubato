"""The identity of a preparation plan: what decides its rows, not where or how fast it is rendered.

Two plans with the same identity render the same rows, so a render root made for one resumes for the other.
The configuration members that only say where files are or how much memory and time a run may use stay out;
every other member is bound, so a member added to the configuration schema decides rows until it is listed here.
"""
from dataclasses import fields
from pathlib import Path

from .custody import digest

# Where the output and the inputs live, how large a run may be, and a count the plan is checked against.
# The source configuration and the selection profile are bound by content, not by the path that names them; the LC3
# library by the hash the renderer code pins (`lc3_codec`), which the bound code holds. `extends` names the base of an
# extension: the base is bound by the identity of the part (`part_identity`), the canary settings decide no row.
NOT_ROW_DECIDING = frozenset({"output_root", "source_config", "selection_profile", "limits", "expected_counts",
                              "lc3_library", "extends"})
# The intake profile object carries its whole document next to the values the renderer reads from it.
PROFILE_DOCUMENT_FIELD = "document_json"


def profile_values(profile):
    """The values of the input profile the renderer reads: hop, histories, padding, representation and the rest."""
    return {field.name: getattr(profile, field.name) for field in fields(profile) if field.name != PROFILE_DOCUMENT_FIELD}


def row_deciding_configuration(config, input_profile):
    """The configuration members that decide rows, with the notes an operator may reword left out.

    An exclusion is decided by its source id; the reason and the authority are the record of the decision.
    A live authority is bound by the hash of its content, not by where the file is.
    """
    bound = {name: value for name, value in config.items() if name not in NOT_ROW_DECIDING}
    bound["input_profile"] = profile_values(input_profile)
    bound["live_authorities"] = sorted(binding["sha256"] for binding in config["live_authorities"])
    if "excluded_sources" in bound:
        bound["excluded_sources"] = sorted(entry["id"] for entry in bound["excluded_sources"])
    return bound


def bound_code(code, root):
    """The code closure by path relative to the checkout and content: moving the checkout changes nothing."""
    return [{"path": Path(entry["path"]).relative_to(root).as_posix(), "sha256": entry["sha256"]} for entry in code]


def recorded_code(code, directories):
    """The code closure of a recipe by path from the source directory that holds it (`tool/dataset_batch/render.py`), so a
    closure recorded by another checkout compares with the current one (`bound_code`)."""
    result = []
    for entry in code:
        path = Path(entry["path"]).as_posix()
        starts = [path.index(directory + "/") for directory in directories if directory + "/" in path]
        result.append({"path": path[min(starts):] if starts else path, "sha256": entry["sha256"]})
    return result


def _planned_rows_evidence(*, items, source_excluded, level_excluded, split_excluded, decided_excluded, window_excluded):
    """What a plan and a part both bind about their rows: the rows and what was left out of them."""
    return {"items": items, "source_excluded": source_excluded, "level_excluded": level_excluded,
            "split_excluded": split_excluded,
            "decided_excluded": [{key: entry[key] for key in ("id", "role", "split")} for entry in decided_excluded],
            "window_excluded": window_excluded}


def plan_identity(*, config, input_profile, runtime, inputs, code_root, source_config, selection_profile, items,
                  source_excluded, level_excluded, split_excluded, decided_excluded, window_excluded,
                  channel_excluded=None):
    """Digest of the rows and of every input that decides them.

    `source_config` and `selection_profile` are the parsed documents; `inputs` are the custody bindings of the plan,
    of which the sources and authorities are bound as they are (their paths are part of the rows) and the code by
    relative path. `channel_excluded` is the channel rows' exclusions (`channel_rows`); a plan without channels has none
    and its identity is what it was before channels existed.
    """
    bound = {"channel_excluded": channel_excluded} if channel_excluded is not None else {}
    return digest({**bound, "config": row_deciding_configuration(config, input_profile), "runtime": runtime,
                   "inputs": {"sources": inputs["sources"], "authority": inputs["authority"],
                              "code": bound_code(inputs["code"], code_root)},
                   "source_config": digest(source_config), "selection_profile": digest(selection_profile),
                   **_planned_rows_evidence(items=items, source_excluded=source_excluded,
                                            level_excluded=level_excluded, split_excluded=split_excluded,
                                            decided_excluded=decided_excluded, window_excluded=window_excluded)})


# --- extension: the rules of a set, and the identity of a part -----------------------------------

# Members of the rules besides the row-deciding configuration: the runtime lock and the selection profile document.
RUNTIME_LOCK = "runtime_lock"
SELECTION_PROFILE = "selection_profile"


def rules_document(config, input_profile, runtime, selection_profile):
    """What decides a row apart from the clip it is made from: the row-deciding configuration, the runtime lock and the
    selection profile. The source entries and the code are left out, so a set that holds more clips, or was rendered by
    an edited renderer, has the rules it had. Members are flat, so a refusal names one by its path in the configuration.
    """
    return {**row_deciding_configuration(config, input_profile), RUNTIME_LOCK: runtime,
            SELECTION_PROFILE: selection_profile}


def rules_sha256(rules):
    return digest(rules)


def first_difference(base, current, path=""):
    """The path of the first member (in sorted order) at which two documents differ, as `contexts[1].levels_dbfs`;
    None for equal ones. A list of another length differs at the list, a member only one side has at that member."""
    return next(differences(base, current, path), None)


def differences(base, current, path=""):
    """The paths of every member at which two documents differ, in the order of `first_difference`."""
    if isinstance(base, dict) and isinstance(current, dict):
        for key in sorted(set(base) | set(current)):
            member = path + "." + key if path else key
            if key not in base or key not in current:
                yield member
            else:
                yield from differences(base[key], current[key], member)
    elif isinstance(base, list) and isinstance(current, list) and len(base) == len(current):
        for index, (first, second) in enumerate(zip(base, current)):
            yield from differences(first, second, "%s[%d]" % (path, index))
    elif not canonical_equal(base, current):
        yield path


def canonical_equal(first, second):
    return digest(first) == digest(second)


def part_identity(*, rules, inputs, items, source_excluded, level_excluded, split_excluded, decided_excluded,
                  window_excluded, channel_excluded=None, base_identity):
    """Digest of one part of an extended set: the rules, the delta rows and the sources they are made from, and the
    identity of the part it extends, which makes the chain. The code of the renderer is recorded in the manifest but is
    not bound: the canary (`extension_canary`) compares the rows an edited renderer plans with those of the base.
    """
    bound = {"channel_excluded": channel_excluded} if channel_excluded is not None else {}
    return digest({**bound, "extends": base_identity, "rules": rules_sha256(rules),
                   "inputs": {"sources": inputs["sources"], "authority": inputs["authority"]},
                   **_planned_rows_evidence(items=items, source_excluded=source_excluded,
                                            level_excluded=level_excluded, split_excluded=split_excluded,
                                            decided_excluded=decided_excluded, window_excluded=window_excluded)})
