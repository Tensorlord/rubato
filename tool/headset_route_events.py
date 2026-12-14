"""Align a headset route probe result with the audioservice event logs (read-only, metadata only).

Usage:
  python -I tool/headset_route_events.py <dumpsys-audio.txt> <probe-result.json> <out-dir>

<dumpsys-audio.txt> is the output of `adb shell dumpsys audio` captured right after the probe run
(its event logs are ring buffers). <probe-result.json> is the probe's result, schema
voice-audio-routing-probe-result-v3. The program writes into <out-dir>:

  audioservice-events.txt  every line of the route-relevant event logs from shortly before the first
                           trial origin to shortly after the last observation window, untruncated,
                           with hardware addresses redacted;
  trial-events.md          one row per probe trial: platform events against both request anchors;
  trial-events.json        the same rows as JSON.

Request anchors: "set" is the standalone `setCommunicationDevice() from u/pid:<uid>/` line, "api" the
`setCommunicationRouteForClient for uid: <uid> ... from API: setCommunicationDevice()` line. Each
platform time is reported from both, as "set / api". SCO on and off are the
`updateCommunicationRoute ... state: 12` and `state: 10` lines. Settling is the time from the clear
call to the last communication-device callback (probe log) or platform SCO state change within the
trial's post-clear window, 0 if none; a late connect followed by a drop counts as the drop. Times are
device-local within one year (a run across New Year is not supported).
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

RESULT_SCHEMA = "voice-audio-routing-probe-result-v3"
EVENTS_FILE = "audioservice-events.txt"
TABLE_FILE = "trial-events.md"
ROWS_FILE = "trial-events.json"
# Sections of `dumpsys audio` that carry recorder, route and focus events.
SECTION_PREFIX = "Events log:"
WANTED_SECTIONS = (
    "playback activity", "recording activity", "phone state", "wired/A2DP", "force use",
    "dynamic policy", "focus commands", "mute commands",
)
# The probe takes its wall-clock origin just before the platform call; allow for clock reads.
ALIGNMENT_TOLERANCE_MS = 100
# Lines kept around the run in the full-line extract.
CONTEXT_MS = 5000
# Reference leap year for month-day timestamps that carry no year.
REFERENCE_YEAR = 2000

TIMESTAMP = re.compile(r"^\s*(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d):(\d\d\d) (.*)$")
HARDWARE_ADDRESS = re.compile(r"(?i)\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b")
SCO_STATE = re.compile(r"state: (\d+)$")


def local_ms(month, day, hour, minute, second, millis):
    moment = datetime(REFERENCE_YEAR, int(month), int(day), int(hour), int(minute), int(second))
    return int((moment - datetime(REFERENCE_YEAR, 1, 1)).total_seconds()) * 1000 + int(millis)


def parse_local_time(text):
    match = TIMESTAMP.match(text + " ")
    if not match:
        raise ValueError(f"not an audioservice time: {text!r}")
    return local_ms(*match.groups()[:6])


def read_sections(lines):
    """Yield (section, time_ms, full_line) for timestamped lines of the wanted event logs."""
    section = None
    for raw in lines:
        line = raw.rstrip("\r\n")
        stripped = line.strip()
        if stripped.startswith(SECTION_PREFIX):
            title = stripped[len(SECTION_PREFIX):].strip()
            section = title if any(wanted in title for wanted in WANTED_SECTIONS) else None
            continue
        match = TIMESTAMP.match(line)
        if section is None or not match:
            continue
        yield section, local_ms(*match.groups()[:6]), HARDWARE_ADDRESS.sub("XX:XX", line.strip())


def classify(body, uid):
    """Name the route event a log body records for the app uid, or None."""
    if body.startswith(f"setCommunicationDevice() from u/pid:{uid}/"):
        return "set"
    if body.startswith(f"clearCommunicationDevice() from u/pid:{uid}/"):
        return "clear"
    if body.startswith(f"setCommunicationRouteForClient for uid: {uid} "):
        if "from API: setCommunicationDevice()" in body:
            return "apiSet"
        if "from API: clearCommunicationDevice()" in body:
            return "apiClear"
        return None
    if body.startswith("updateCommunicationRoute"):
        state = SCO_STATE.search(body)
        if state and state.group(1) == "12":
            return "scoOn"
        if state and state.group(1) == "10":
            return "scoOff"
        return None
    tokens = body.split()
    if f"uid:{uid}" in tokens and body.startswith("rec update "):
        return "recorderActive"
    if f"uid:{uid}" in tokens and body.startswith("rec stop "):
        return "recorderStop"
    return None


def route_events(entries, uid):
    events = []
    for _, at, line in entries:
        body = TIMESTAMP.match(line).group(7)
        kind = classify(body, uid)
        if kind:
            events.append((at, kind))
    return sorted(events)


def first(events, kind, start, end=None):
    for at, name in events:
        if name == kind and at >= start and (end is None or at < end):
            return at
    return None


def between(events, kinds, start, end):
    return [(at, name) for at, name in events if name in kinds and start <= at <= end]


def pair(value, anchors):
    """Offsets of a platform time from the set and api anchors."""
    if value is None:
        return {"set": None, "api": None}
    return {name: (None if anchor is None else value - anchor) for name, anchor in anchors.items()}


def trial_row(trial, origin_ms, next_origin_ms, events, observation_ms):
    edges = trial.get("edges") or {}
    post_clear = trial.get("postClear") or {}
    row = {
        "trial": trial["id"],
        "route": trial["requestedRoute"],
        "start": (trial.get("start") or {}).get("status"),
        "forcedDeadlineMs": (trial.get("forcedExpiry") or {}).get("deadlineMs"),
        "probeConnectEdgeMs": edges.get("connectEdgeMs"),
        "probeReleaseEdgeAfterClearMs": post_clear.get("releaseEdgeAfterClearMs"),
    }
    if origin_ms is None:
        return {**row, "status": "noOrigin"}
    # The trial's own lines come after its origin and before the next trial's origin.
    window_start = origin_ms - ALIGNMENT_TOLERANCE_MS
    window_end = next_origin_ms
    if trial["requestedRoute"] == "builtIn":
        active = first(events, "recorderActive", window_start, window_end)
        stop = first(events, "recorderStop", active, window_end) if active is not None else None
        changes = between(events, {"scoOn", "scoOff"}, origin_ms, stop if stop is not None else origin_ms)
        return {
            **row,
            "status": "aligned" if active is not None else "noRecorderEvent",
            "recorderActiveMs": None if active is None else active - origin_ms,
            "recorderStopMs": None if stop is None else stop - origin_ms,
            "scoChangesWhileRecording": [f"{name}@{at - origin_ms}" for at, name in changes],
        }
    anchors = {
        "set": first(events, "set", window_start, window_end),
        "api": first(events, "apiSet", window_start, window_end),
    }
    present = [value for value in anchors.values() if value is not None]
    if not present:
        return {**row, "status": "noRequestLine"}
    request = min(present)
    active = first(events, "recorderActive", request, window_end)
    stop = first(events, "recorderStop", request, window_end)
    clear = first(events, "clear", request, window_end)
    api_clear = first(events, "apiClear", request, window_end)
    clear_anchor = clear if clear is not None else api_clear
    sco_on = first(events, "scoOn", request, clear_anchor)
    result = {
        **row,
        "status": "aligned",
        "anchors": {"set": anchors["set"], "api": anchors["api"]},
        "apiToSetMs": None if None in anchors.values() else anchors["set"] - anchors["api"],
        "recorderActive": pair(active, anchors),
        "scoOn": pair(sco_on, anchors),
        "recorderStop": pair(stop, anchors),
        "clear": pair(clear, anchors),
        "apiClearToClearMs": None if None in (clear, api_clear) else clear - api_clear,
    }
    if clear_anchor is None:
        return {**result, "status": "noClearLine"}
    # A later trial's request ends the attribution of platform changes to this clear.
    window_close = clear_anchor + observation_ms
    cut = next_origin_ms is not None and next_origin_ms <= window_close
    window = between(events, {"scoOn", "scoOff"}, clear_anchor, next_origin_ms - 1 if cut else window_close)
    sco_off = next((at for at, name in window if name == "scoOff"), None)
    late = next((at for at, name in window if name == "scoOn"), None)
    drop = None if late is None else next((at for at, name in window if name == "scoOff" and at >= late), None)
    platform_settling = (window[-1][0] - clear_anchor) if window else 0
    app_settling = post_clear.get("lastCallbackAfterClearMs") or 0
    return {
        **result,
        "windowCutByNextTrialMs": (next_origin_ms - clear_anchor) if cut else None,
        "clearToScoOffMs": None if sco_off is None else sco_off - clear_anchor,
        "lateConnectAfterClearMs": None if late is None else late - clear_anchor,
        "dropAfterLateConnectMs": None if drop is None else drop - clear_anchor,
        "settlingPlatformMs": platform_settling,
        "settlingAppMs": app_settling,
        "settlingMs": max(platform_settling, app_settling),
    }


def build_rows(result, events):
    if result.get("schema") != RESULT_SCHEMA:
        raise ValueError(f"probe result schema must be {RESULT_SCHEMA}")
    observation_ms = result["postClearObservationMs"]
    trials = result["trials"]
    origins = []
    for trial in trials:
        local = (trial.get("origin") or {}).get("localTime")
        origins.append(None if local is None else parse_local_time(local))
    rows = []
    for index, trial in enumerate(trials):
        later = [value for value in origins[index + 1:] if value is not None]
        rows.append(trial_row(trial, origins[index], later[0] if later else None, events, observation_ms))
    return rows


def run_range(result):
    """First trial origin and last observation window end, in local milliseconds."""
    starts, ends = [], []
    for trial in result["trials"]:
        origin = trial.get("origin") or {}
        if origin.get("localTime") is None:
            continue
        at = parse_local_time(origin["localTime"])
        starts.append(at)
        window_end = (trial.get("postClear") or {}).get("windowEndMs")
        ends.append(at + (window_end or 0))
    if not starts:
        raise ValueError("the probe result has no trial with an origin")
    return min(starts), max(ends)


def cell(value):
    if isinstance(value, dict):
        return " / ".join("-" if value[key] is None else str(value[key]) for key in ("set", "api"))
    if isinstance(value, list):
        return ", ".join(value) or "-"
    return "-" if value is None else str(value)


TABLE_COLUMNS = (
    ("trial", "trial"), ("route", "route"), ("start", "start"), ("status", "alignment"),
    ("forcedDeadlineMs", "forced deadline"), ("apiToSetMs", "api to set"),
    ("recorderActive", "recorder active (set / api)"), ("scoOn", "SCO on (set / api)"),
    ("recorderStop", "recorder stop (set / api)"), ("clear", "clear (set / api)"),
    ("windowCutByNextTrialMs", "window cut by next trial"),
    ("clearToScoOffMs", "clear to SCO off"), ("lateConnectAfterClearMs", "late connect after clear"),
    ("dropAfterLateConnectMs", "drop after clear"), ("settlingPlatformMs", "settling platform"),
    ("settlingAppMs", "settling app"), ("settlingMs", "settling (longer of platform and app)"),
    ("probeConnectEdgeMs", "probe connect edge"), ("probeReleaseEdgeAfterClearMs", "probe release edge after clear"),
    ("recorderActiveMs", "built-in recorder active"), ("scoChangesWhileRecording", "SCO changes while built-in records"),
)


def table(rows):
    header = "| " + " | ".join(title for _, title in TABLE_COLUMNS) + " |"
    rule = "|" + "---|" * len(TABLE_COLUMNS)
    body = ["| " + " | ".join(cell(row.get(key)) for key, _ in TABLE_COLUMNS) + " |" for row in rows]
    return "\n".join([header, rule, *body]) + "\n"


def extract(dumpsys_path, result_path, out_dir):
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    uid = result.get("appUid")
    if not isinstance(uid, int):
        raise ValueError("the probe result carries no appUid")
    with open(dumpsys_path, encoding="utf-8", errors="replace") as source:
        entries = list(read_sections(source))
    first_origin, last_end = run_range(result)
    kept = [entry for entry in entries if first_origin - CONTEXT_MS <= entry[1] <= last_end + CONTEXT_MS]
    rows = build_rows(result, route_events(kept, uid))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines, section = [], None
    for name, _, line in kept:
        if name != section:
            lines.append(f"## {name}")
            section = name
        lines.append(line)
    (out / EVENTS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / TABLE_FILE).write_text(table(rows), encoding="utf-8")
    (out / ROWS_FILE).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    extract(*sys.argv[1:])
