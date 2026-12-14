"""A foreign voice simulated for a channel of recorded routes, through a whole run: plan, render and verify.

Expectations come from the voice simulation rules:

- a synthetic voice over a background native to a recorded-route channel gives one row in that channel, whose voice passed
  the configured family and whose background samples are those of the source;
- an owner voice is never paired with a background that is not native to its channel, and is reported when it has none;
- the control holdout of the recorded channels removes every such row from the train split, and both classes remain.

The sources are those of the plan-contract fixture (a headset positive, a synthetic positive, a phone background and a phone
negative) and a background and a negative of a public corpus.
"""
import io
import json
from pathlib import Path
import wave

import numpy as np

from tool.dataset_batch.source_route import PC_BUDS, PHONE_HEADSET, PHONE_MICROPHONE, PUBLIC_CORPUS, SYNTHETIC
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.test_channel_holdout import (BUDS_POSITIVE, PHONE_BACKGROUND, PUBLIC_BACKGROUND,
                                                           SIMULATED, HoldoutSetTestCase, holdout, sources_of)
from tool.dataset_batch.tests.test_channel_rows import channel_definition
from tool.dataset_batch.tests.test_family_rows import family_chain
from tool.dataset_batch.tests.test_voice_pairing import RECORDED, recorded_channel

SYNTHETIC_POSITIVE = "sanitized-tts"
HEADSET_CHANNEL, PHONE_CHANNEL = "headset", "phone"


def definitions(simulate=True):
    families = [SIMULATED] if simulate else []
    family = channel_definition(SIMULATED, [], RECORDED, chain=family_chain(), seed=4,
                                envelope={"longest_run_samples": 128, "runs_per_second": 48})
    return [recorded_channel(HEADSET_CHANNEL, [PHONE_HEADSET, PC_BUDS], families),
            recorded_channel(PHONE_CHANNEL, [PHONE_MICROPHONE], families, seed=2), family]


def simulated(rows):
    return [row for row in rows if "voice_simulation" in row.get("channel", {})]


class VoiceSimulationRunTests(HoldoutSetTestCase):
    def setUp(self):
        super().setUp()
        self.add_public_sources()

    def test_the_synthetic_voice_over_the_phone_background_is_a_row_of_the_phone_channel_at_each_level(self):
        self.configure(definitions())
        plan = self.planned()
        rows = simulated(plan["items"])
        # The fixture's grid has two levels: one mix, and so one row, at each.
        assert [(row["foreground_source"]["id"], row["background_source"]["id"], row["channel"]["id"])
                for row in rows] == [(SYNTHETIC_POSITIVE, PHONE_BACKGROUND, PHONE_CHANNEL)] * 2
        assert len({row["id"] for row in rows}) == 2
        for row in rows:
            assert row["channel"]["rule"] == "as_is" and row["channel"]["voice_simulation"]["id"] == SIMULATED
            assert row["attributes"]["voice_family"] == SIMULATED and row["attributes"]["channel"] == PHONE_CHANNEL
            # The mix over the phone background is in no other channel: the family excludes recorded backgrounds.
            mix = row["id"].rpartition("__")[0]
            assert [item["channel"]["id"] for item in plan["items"] if item["id"].startswith(mix + "__")] == [PHONE_CHANNEL]
        attributed = [item["attributes"] for item in plan["items"] if "attributes" in item]
        assert sum("voice_family" in attributes for attributes in attributed) == 2
        assert plan["statistics"]["rows_per_channel"]["voice_simulation"] == [
            {"class": "positive", "context": "top_level", "channel": PHONE_CHANNEL, "family": SIMULATED, "rows": 2}]

    def test_the_headset_voice_is_not_paired_with_a_background_that_is_not_the_headsets(self):
        self.configure(definitions())
        plan = self.planned()
        buds = [row for row in plan["all_items"] if BUDS_POSITIVE in [source["id"] for source in sources_of(row)]
                and "background_source" in row]
        assert buds == []
        assert [entry["id"] for entry in plan["statistics"]["voices_without_background_of_their_own"]] == [BUDS_POSITIVE]
        # Without the setting the headset voice is mixed over the phone background, and the row is left out of every channel.
        self.configure(definitions(simulate=False))
        plain = self.planned()
        assert plain["statistics"]["voices_without_background_of_their_own"] == []
        assert simulated(plain["all_items"]) == []
        assert not any("background_source" in row and SYNTHETIC_POSITIVE in [source["id"] for source in sources_of(row)]
                       and row["channel"]["id"] in (HEADSET_CHANNEL, PHONE_CHANNEL) for row in plain["all_items"])

    def test_the_rendered_row_keeps_the_background_of_its_source_and_verifies(self):
        self.configure(definitions())
        self.run_command("render")
        root = Path(self.config["output_root"])
        rows = simulated(json.loads((root / "manifest.json").read_bytes())["selection"]["items"])
        assert len(rows) == 2
        for row in rows:
            receipt = row["channel_receipt"]
            assert [entry["kind"] for entry in receipt["transforms"]] == row["channel"]["voice_simulation"]["chain"]
            with wave.open(io.BytesIO((root / row["prepared_object"]["path"]).read_bytes()), "rb") as stream:
                delivered = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float64)
            background = prepare_source(row["background_source"]).samples
            leading = row["placement"]["leading_frames"]
            scale = row["mix"]["common_scale"] * 10 ** (row["mix"]["background_gain_db"] / 20)
            # Before the voice the delivered signal is the source background at its level, to the rounding of the PCM.
            assert np.max(np.abs(delivered[:leading] - np.rint(background[:leading] * scale * 32768))) <= 1
        self.run_command("verify")

    def test_the_control_holdout_of_the_recorded_channels_removes_every_such_row_from_train(self):
        self.configure(definitions(), holdout([HEADSET_CHANNEL, PHONE_CHANNEL]))
        plan = self.planned()
        rows = plan["all_items"]
        assert simulated(rows) == []
        assert {row["split"] for row in rows} == {"train"} and {row["channel"]["id"] for row in rows} == {SIMULATED}
        assert {row["role"] for row in rows} == {"positive", "negative"}
        assert {source["original"]["route"] for row in rows for source in sources_of(row)} <= {SYNTHETIC, PUBLIC_CORPUS}
        assert PUBLIC_BACKGROUND in {source["id"] for row in rows for source in sources_of(row)}
