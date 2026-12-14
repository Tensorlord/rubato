"""Tests of the headset route event extractor. Run: python -B tool/test_headset_route_events.py"""
import json
import tempfile
import unittest
from pathlib import Path

import headset_route_events as extractor

UID = 10274
OTHER_UID = 10999
DAY = "11-12"
ROUTE_SECTION = "wired/A2DP/hearing aid device connection"
RECORDING_SECTION = "recording activity received by AudioService"
LONG_PROFILES = "profiles:[" + ", ".join(f"{{ENCODING_PCM_16BIT, sampling rates=[8000, 16000], index={i}}}" for i in range(6)) + "]"


def at(clock):
    return f"{DAY} {clock}"


def api_set(clock, uid=UID):
    return (f"{at(clock)} setCommunicationRouteForClient for uid: {uid} device: AudioDeviceAttributes: role:output "
            f"type:bt_sco_hs addr:AA:BB:CC:DD:EE:FF name:Buds {LONG_PROFILES} isPrivileged: false "
            f"from API: setCommunicationDevice() from u/pid:{uid}/30195")


def set_line(clock, uid=UID):
    return f"{at(clock)} setCommunicationDevice() from u/pid:{uid}/30195"


def api_clear(clock):
    return (f"{at(clock)} setCommunicationRouteForClient for uid: {UID} device: null isPrivileged: false "
            f"from API: clearCommunicationDevice() from u/pid:{UID}/30195")


def clear_line(clock):
    return f"{at(clock)} clearCommunicationDevice() from u/pid:{UID}/30195"


def sco(clock, state):
    return (f"{at(clock)} updateCommunicationRoute, preferredCommunicationDevice: null "
            f"eventSource: BtHelper.onScoAudioStateChanged, state: {state}")


def rec(clock, kind, uid=UID):
    return f"{at(clock)} rec {kind} riid:1 uid:{uid} session:1 src:MIC not silenced pack:app"


def dumpsys(route_lines, recording_lines):
    return "\n".join([
        "Some header",
        f"Events log: {RECORDING_SECTION}",
        *recording_lines,
        "Events log: volume changes (logged when command received by AudioService)",
        f"{at('10:00:01:500')} setStreamVolume(stream:3, index:5) from io.github.tensorlord.rubato",
        f"Events log: {ROUTE_SECTION}",
        *route_lines,
        "",
    ])


def probe_trial(trial_id, route, clock, edges=None, post_clear=None, start="releaseEdge", forced=None):
    return {
        "id": trial_id,
        "requestedRoute": route,
        "start": {"status": start},
        "origin": {"event": "request" if route == "bluetoothSco" else "recorderStart", "localTime": at(clock)},
        "edges": edges or {},
        "postClear": post_clear or {"status": "notCleared"},
        "forcedExpiry": None if forced is None else {"deadlineMs": forced},
    }


def probe_result(*trials):
    return {
        "schema": "voice-audio-routing-probe-result-v3",
        "appUid": UID,
        "postClearObservationMs": 2000,
        "trials": list(trials),
    }


def cold_trial_lines():
    """A request at 01:000 (origin), connected, cleared at 02:008, SCO off 92 ms later."""
    route = [
        set_line("10:00:01:001", uid=OTHER_UID),
        api_set("10:00:01:002"),
        set_line("10:00:01:010"),
        sco("10:00:01:400", 12),
        api_clear("10:00:02:005"),
        clear_line("10:00:02:008"),
        sco("10:00:02:100", 10),
    ]
    recording = [rec("10:00:01:150", "update"), rec("10:00:02:000", "stop")]
    return route, recording


def cold_probe_trial():
    return probe_trial(
        "cold", "bluetoothSco", "10:00:01:000",
        edges={"connectEdgeMs": 420},
        post_clear={"status": "releaseEdge", "releaseEdgeAfterClearMs": 95, "lastCallbackAfterClearMs": 95,
                    "windowEndMs": 3008},
    )


class ExtractorTest(unittest.TestCase):
    def extract(self, text, result):
        with tempfile.TemporaryDirectory() as work:
            dump = Path(work, "dumpsys.txt")
            dump.write_text(text, encoding="utf-8")
            probe = Path(work, "result.json")
            probe.write_text(json.dumps(result), encoding="utf-8")
            out = Path(work, "out")
            rows = extractor.extract(dump, probe, out)
            files = {name: (out / name).read_text(encoding="utf-8")
                     for name in (extractor.EVENTS_FILE, extractor.TABLE_FILE, extractor.ROWS_FILE)}
        return rows, files

    def test_sco_trial_offsets_from_both_request_anchors(self):
        route, recording = cold_trial_lines()
        rows, _ = self.extract(dumpsys(route, recording), probe_result(cold_probe_trial()))
        row = rows[0]
        self.assertEqual("aligned", row["status"])
        self.assertEqual(8, row["apiToSetMs"])
        self.assertEqual({"set": 140, "api": 148}, row["recorderActive"])
        self.assertEqual({"set": 390, "api": 398}, row["scoOn"])
        self.assertEqual({"set": 990, "api": 998}, row["recorderStop"])
        self.assertEqual({"set": 998, "api": 1006}, row["clear"])
        self.assertEqual(3, row["apiClearToClearMs"])
        self.assertEqual(92, row["clearToScoOffMs"])
        self.assertIsNone(row["lateConnectAfterClearMs"])
        self.assertEqual(92, row["settlingPlatformMs"])
        self.assertEqual(95, row["settlingAppMs"])
        self.assertEqual(95, row["settlingMs"])
        self.assertEqual(420, row["probeConnectEdgeMs"])

    def test_forced_expiry_reports_late_connect_drop_and_settling(self):
        route, recording = cold_trial_lines()
        route += [
            api_set("10:00:05:001"), set_line("10:00:05:003"),
            api_clear("10:00:05:155"), clear_line("10:00:05:156"),
            sco("10:00:05:400", 12), sco("10:00:05:470", 10),
        ]
        recording += [rec("10:00:05:080", "update"), rec("10:00:05:153", "stop")]
        forced = probe_trial(
            "forced", "bluetoothSco", "10:00:05:000", forced=150,
            post_clear={"status": "releaseEdge", "lastCallbackAfterClearMs": 300, "windowEndMs": 2156},
        )
        rows, _ = self.extract(dumpsys(route, recording), probe_result(cold_probe_trial(), forced))
        row = rows[1]
        self.assertEqual(150, row["forcedDeadlineMs"])
        self.assertEqual({"set": None, "api": None}, row["scoOn"])
        self.assertEqual(244, row["lateConnectAfterClearMs"])
        self.assertEqual(314, row["dropAfterLateConnectMs"])
        self.assertEqual(314, row["settlingPlatformMs"])
        self.assertEqual(314, row["settlingMs"])

    def test_forced_expiry_without_platform_change_settles_at_the_app_callbacks(self):
        route = [api_set("10:00:05:001"), set_line("10:00:05:003"), clear_line("10:00:05:156")]
        recording = [rec("10:00:05:080", "update"), rec("10:00:05:153", "stop")]
        forced = probe_trial("forced", "bluetoothSco", "10:00:05:000", forced=50,
                             post_clear={"status": "noEdge", "lastCallbackAfterClearMs": None, "windowEndMs": 2156})
        row = self.extract(dumpsys(route, recording), probe_result(forced))[0][0]
        self.assertEqual(0, row["settlingPlatformMs"])
        self.assertEqual(0, row["settlingMs"])
        self.assertIsNone(row["clearToScoOffMs"])

    def test_next_request_cuts_the_post_clear_window(self):
        route, recording = cold_trial_lines()
        route[-1] = sco("10:00:02:108", 10)
        route += [api_set("10:00:02:060"), set_line("10:00:02:061")]
        following = probe_trial("next", "bluetoothSco", "10:00:02:058", start="offsetElapsed")
        rows, _ = self.extract(dumpsys(route, recording), probe_result(cold_probe_trial(), following))
        self.assertEqual(50, rows[0]["windowCutByNextTrialMs"])
        self.assertIsNone(rows[0]["clearToScoOffMs"])
        self.assertEqual(0, rows[0]["settlingPlatformMs"])
        # The cold trial's own clear still belongs to it; the next request anchors the next row.
        self.assertEqual({"set": 998, "api": 1006}, rows[0]["clear"])
        self.assertEqual(1, rows[1]["apiToSetMs"])

    def test_built_in_trial_reports_its_recorder_and_sco_changes(self):
        route, recording = cold_trial_lines()
        route.append(sco("10:00:02:090", 10))
        recording += [rec("10:00:02:020", "update"), rec("10:00:03:000", "stop")]
        wake = probe_trial("wake", "builtIn", "10:00:02:015", start="offsetElapsed")
        rows, _ = self.extract(dumpsys(route, recording), probe_result(cold_probe_trial(), wake))
        self.assertEqual(5, rows[1]["recorderActiveMs"])
        self.assertEqual(985, rows[1]["recorderStopMs"])
        self.assertEqual(["scoOff@75", "scoOff@85"], rows[1]["scoChangesWhileRecording"])

    def test_full_lines_are_untruncated_redacted_and_limited_to_the_run(self):
        route, recording = cold_trial_lines()
        recording.insert(0, rec("09:50:00:000", "update"))
        _, files = self.extract(dumpsys(route, recording), probe_result(cold_probe_trial()))
        lines = files[extractor.EVENTS_FILE].splitlines()
        api_lines = [line for line in lines if "from API: setCommunicationDevice()" in line and f"uid: {UID} " in line]
        self.assertEqual(1, len(api_lines))
        self.assertGreater(len(api_lines[0]), 400)
        self.assertTrue(api_lines[0].endswith(f"from u/pid:{UID}/30195"))
        self.assertNotIn("AA:BB:CC:DD:EE:FF", files[extractor.EVENTS_FILE])
        self.assertIn("addr:XX:XX", api_lines[0])
        self.assertNotIn(at("09:50:00:000"), files[extractor.EVENTS_FILE])
        self.assertNotIn("setStreamVolume", files[extractor.EVENTS_FILE])
        self.assertIn(f"## {ROUTE_SECTION}", lines)
        self.assertIn(f"## {RECORDING_SECTION}", lines)
        self.assertIn("| cold | bluetoothSco |", files[extractor.TABLE_FILE])
        self.assertEqual("cold", json.loads(files[extractor.ROWS_FILE])[0]["trial"])

    def test_result_of_another_schema_is_refused(self):
        route, recording = cold_trial_lines()
        result = probe_result(cold_probe_trial())
        result["schema"] = "voice-audio-routing-probe-result-v2"
        with self.assertRaises(ValueError):
            self.extract(dumpsys(route, recording), result)


if __name__ == "__main__":
    unittest.main()
