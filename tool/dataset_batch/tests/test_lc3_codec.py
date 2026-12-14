"""The LC3 round trip (`lc3_round_trip`).

Expectations come from the transform's definition (an LC3 encode and decode at 16 kHz with `frame_ms` 7.5 or 10 and `bitrate_bps`;
the codec delay removed; the same input gives the same bytes; an absent codec is refused by name at configuration
time, wherever a family's chain can produce the transform) and from LC3 itself: a frame holds a whole number of bytes, `bitrate_bps * frame_ms / 8000`, from 20 to 400.

The codec is a library outside the repository, pinned by its hash. Refusals run without it. The tests that encode and
decode need its path in `LC3_LIBRARY` and are skipped without it.
"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tool.dataset_batch import cli, lc3_codec
from tool.dataset_batch.channel_rows import validate_channel_configuration
from tool.dataset_batch.config import validate_runtime
from tool.dataset_batch.microphone_channel import apply_chain, validate_chain
from tool.dataset_batch.tests import test_channel_rows, test_plan_contract, test_preparation_documents
from tool.dataset_batch.tests.support import absolute_paths
from tool.personal_wake_word.training_config import load_start_plan

RATE = 16000
LIBRARY = os.environ.get("LC3_LIBRARY")
NEEDS_LIBRARY = "the pinned LC3 library is named by LC3_LIBRARY"
ABSENT = "^channel_codec_unavailable: lc3_round_trip"
NOT_PINNED = "^channel_codec_not_pinned: lc3_round_trip"


def lc3(**changes):
    return {"kind": "lc3_round_trip", "parameters": {"frame_ms": 10, "bitrate_bps": 32000, **changes}}


def identity():
    return {"kind": "identity", "parameters": {}}


def sampled_lc3():
    # Every combination is a whole number of bytes per frame: 30 and 45 in 7.5 ms, 40 and 60 in 10 ms.
    return lc3(frame_ms={"choice": [7.5, 10]}, bitrate_bps={"choice": [32000, 48000]})


def branch(weight, *chain):
    return {"weight": weight, "chain": list(chain)}


def families_with_lc3():
    """`{name: (chain, a drawn value is needed to reach LC3)}`: every place of a family chain that can hold LC3."""
    return {
        "an entry applied with a probability": ([identity(), {**lc3(), "probability": 0.001}], False),
        "a branch of a one_of that is not the first": (
            [{"one_of": [branch(99, identity()), branch(1, lc3())]}], False),
        "an optional entry in a branch of an optional one_of": (
            [identity(), {"one_of": [branch(1, identity(), {**lc3(), "probability": 0.5})], "probability": 0.5}], False),
        "sampled parameters": ([sampled_lc3()], True),
        "sampled parameters in a branch": ([{"one_of": [branch(1, identity()), branch(1, sampled_lc3())]}], True),
    }


def noise_pcm(frames, seed=1):
    return np.rint(np.random.default_rng(seed).standard_normal(frames) * 3000).astype("<i2")


def channel_configuration(chain, **members):
    """The members `validate_channel_configuration` reads: one channel with `chain`, the policies and the sample rate."""
    return {"recipe": {"sample_rate_hz": RATE},
            "channels": {"plain_rows_policy": {"kind": "all"},
                         "definitions": [test_channel_rows.phone(chain=chain)]},
            "channel_policy": {"kind": "all"}, **members}


def runtime_configuration(directory, **members):
    """A complete runtime configuration with one LC3 channel, its paths under `directory`."""
    fixture = json.loads((Path(__file__).with_name("fixtures") / "runtime.json").read_bytes())["config"]
    config = absolute_paths(fixture, directory)
    channels = channel_configuration([lc3()])
    return {**config, "channels": channels["channels"], "channel_policy": channels["channel_policy"], **members}


class CodecTestCase(unittest.TestCase):
    """Every test starts and ends with no library bound, whatever a configuration before it named."""

    def setUp(self):
        lc3_codec.use_library(None)
        self.addCleanup(lc3_codec.use_library, None)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def another_file(self):
        path = self.directory / "lc3.dll"
        path.write_bytes(b"not the pinned library")
        return str(path)


class ParameterTests(CodecTestCase):
    def test_a_frame_duration_or_bit_rate_the_codec_cannot_use_is_refused(self):
        # 24,000 bit/s in 7.5 ms is 22.5 bytes; 15,200 in 10 ms is 19 bytes and 320,800 is 401.
        cases = {"frame_ms: 5 ms": ("frame_ms", {"frame_ms": 5}),
                 "frame_ms: 20 ms": ("frame_ms", {"frame_ms": 20}),
                 "frame_ms: text": ("frame_ms", {"frame_ms": "10"}),
                 "bit rate: half a byte": ("bitrate_bps", {"frame_ms": 7.5, "bitrate_bps": 24000}),
                 "bit rate: part of a byte": ("bitrate_bps", {"bitrate_bps": 32001}),
                 "bit rate: under 20 bytes": ("bitrate_bps", {"bitrate_bps": 15200}),
                 "bit rate: over 400 bytes": ("bitrate_bps", {"bitrate_bps": 320800}),
                 "bit rate: a float": ("bitrate_bps", {"bitrate_bps": 32000.0}),
                 "bit rate: zero": ("bitrate_bps", {"bitrate_bps": 0})}
        for name, (parameter, changes) in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "^channel_parameter_invalid: lc3_round_trip." + parameter):
                    validate_chain([lc3(**changes)], RATE)

    def test_both_parameters_are_required_and_no_other_is_taken(self):
        without = lc3()
        del without["parameters"]["bitrate_bps"]
        for name, entry in {"missing": without, "extra": lc3(frame_bytes=40)}.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "^channel_parameters_not_closed: lc3_round_trip"):
                    validate_chain([entry], RATE)

    def test_only_sixteen_kilohertz_is_supported(self):
        with self.assertRaisesRegex(ValueError, "^channel_sample_rate_unsupported: lc3_round_trip"):
            validate_chain([lc3()], 8000)


class AbsentCodecTests(CodecTestCase):
    def test_usable_parameters_without_a_library_are_refused_by_name(self):
        # 20 and 400 bytes are the ends of the range; 24,000 bit/s is whole at 10 ms (30 bytes).
        for changes in ({}, {"frame_ms": 7.5}, {"frame_ms": 10.0, "bitrate_bps": 24000}, {"bitrate_bps": 16000},
                        {"bitrate_bps": 320000}):
            with self.subTest(changes), self.assertRaisesRegex(ValueError, ABSENT):
                validate_chain([lc3(**changes)], RATE)

    def test_a_configuration_that_names_no_library_is_refused(self):
        with self.assertRaisesRegex(ValueError, ABSENT):
            validate_channel_configuration(channel_configuration([lc3()]))

    def test_a_configuration_that_names_a_missing_file_is_refused(self):
        config = channel_configuration([lc3()], lc3_library=str(self.directory / "lc3.dll"))
        with self.assertRaisesRegex(ValueError, ABSENT):
            validate_channel_configuration(config)

    def test_a_configuration_that_names_another_file_is_refused(self):
        with self.assertRaisesRegex(ValueError, NOT_PINNED):
            validate_channel_configuration(channel_configuration([lc3()], lc3_library=self.another_file()))

    def test_a_named_library_is_checked_even_when_no_chain_uses_it(self):
        identity = [{"kind": "identity", "parameters": {}}]
        with self.assertRaisesRegex(ValueError, NOT_PINNED):
            validate_channel_configuration(channel_configuration(identity, lc3_library=self.another_file()))
        validate_channel_configuration(channel_configuration(identity))

    def test_a_family_that_can_produce_lc3_is_refused_at_configuration_time(self):
        for name, (chain, drawn) in families_with_lc3().items():
            # A refusal that comes from a distribution's values names the family before the codec's own refusal.
            refusal = "^family_value_invalid: phone: " + ABSENT[1:] if drawn else ABSENT
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, refusal):
                    validate_channel_configuration(channel_configuration(chain))
                config = runtime_configuration(self.directory, channels=channel_configuration(chain)["channels"])
                with self.assertRaisesRegex(ValueError, refusal):
                    validate_runtime(config)

    def test_the_runtime_configuration_is_refused_for_the_codec(self):
        # The refusal is the codec's, so the schema admits the chain and the `lc3_library` member.
        with self.assertRaisesRegex(ValueError, ABSENT):
            validate_runtime(runtime_configuration(self.directory))
        with self.assertRaisesRegex(ValueError, NOT_PINNED):
            validate_runtime(runtime_configuration(self.directory, lc3_library=self.another_file()))

    def test_the_library_member_is_a_path(self):
        for value in ("", None, 3):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "^invalid_runtime_config"):
                validate_runtime(runtime_configuration(self.directory, lc3_library=value))


class PlanWithoutCodecTests(unittest.TestCase):
    """The plan command stops while it reads the configuration: no source is read and nothing is written."""

    setUp = test_plan_contract.PlanContractTests.setUp

    def test_the_plan_and_the_render_are_refused_before_any_source_is_read(self):
        self.config.update(channels=channel_configuration([lc3()])["channels"], channel_policy={"kind": "all"},
                           expected_counts=None)
        self.config_path.write_text(json.dumps(self.config))
        for operation in ("plan", "render"):
            with self.subTest(operation):
                with patch("tool.dataset_batch.sources.discover_sources",
                           side_effect=AssertionError("sources read")):
                    with self.assertRaisesRegex(ValueError, ABSENT):
                        cli.execute(self.config_path, operation)
        self.assertFalse(Path(self.config["output_root"]).exists())


@unittest.skipUnless(LIBRARY, NEEDS_LIBRARY)
class RoundTripTests(CodecTestCase):
    FRAMES = (7.5, 10)

    def setUp(self):
        super().setUp()
        lc3_codec.use_library(LIBRARY)

    def round_trip(self, pcm, seed=0, **changes):
        return apply_chain([lc3(**changes)], pcm, RATE, seed)[0]

    def test_the_codec_delay_is_removed_so_an_impulse_comes_out_at_the_same_sample(self):
        # Places away from the first frame: on and off the frame grid of both durations, and the very last sample.
        for frame_ms in self.FRAMES:
            for place in (1000, 1603, 5000, 7999):
                with self.subTest(frame_ms=frame_ms, place=place):
                    pcm = np.zeros(8000, dtype="<i2")
                    pcm[place] = 16000
                    output = self.round_trip(pcm, frame_ms=frame_ms)
                    self.assertEqual(len(output), len(pcm))
                    self.assertEqual(int(np.argmax(np.abs(output.astype(np.int32)))), place)

    def test_signals_of_any_length_keep_their_length_and_alignment(self):
        for frame_ms in self.FRAMES:
            for frames, seed in ((16000, 1), (9001, 2), (4801, 3)):
                with self.subTest(frame_ms=frame_ms, frames=frames):
                    pcm = noise_pcm(frames, seed)
                    output = self.round_trip(pcm, frame_ms=frame_ms).astype(np.float64)
                    self.assertEqual(len(output), frames)
                    correlation = np.correlate(output, pcm.astype(np.float64), mode="full")
                    self.assertEqual(int(np.argmax(correlation)) - (frames - 1), 0)

    def test_a_signal_shorter_than_a_frame_keeps_its_length(self):
        for frame_ms in self.FRAMES:
            with self.subTest(frame_ms=frame_ms):
                self.assertEqual(len(self.round_trip(noise_pcm(1), frame_ms=frame_ms)), 1)

    def test_the_same_input_gives_the_same_bytes_twice(self):
        pcm = noise_pcm(12000)
        for frame_ms in self.FRAMES:
            with self.subTest(frame_ms=frame_ms):
                first = self.round_trip(pcm, frame_ms=frame_ms)
                # Another signal in between, and another seed: no state is carried and the codec draws nothing.
                self.round_trip(noise_pcm(7000, seed=9), frame_ms=frame_ms)
                self.assertEqual(self.round_trip(pcm, seed=5, frame_ms=frame_ms).tobytes(), first.tobytes())

    def test_the_signal_is_coded_with_the_frame_duration_and_bit_rate_stated(self):
        pcm = noise_pcm(12000)
        outputs = [self.round_trip(pcm, frame_ms=frame_ms, bitrate_bps=bitrate)
                   for frame_ms in self.FRAMES for bitrate in (32000, 48000)]
        self.assertEqual(len({output.tobytes() for output in outputs} | {pcm.tobytes()}), 5)

        def error(output):
            return float(np.mean(np.square(output.astype(np.float64) - pcm)))

        # More bytes per frame leave less coding error, at both durations.
        self.assertLess(error(outputs[1]), error(outputs[0]))
        self.assertLess(error(outputs[3]), error(outputs[2]))

    def test_a_family_that_can_produce_lc3_passes_the_configuration_check_with_the_library(self):
        for name, (chain, _) in families_with_lc3().items():
            with self.subTest(name):
                validate_runtime(runtime_configuration(
                    self.directory, channels=channel_configuration(chain)["channels"], lc3_library=LIBRARY))

    def test_a_configuration_that_names_no_library_is_refused_after_one_that_named_it(self):
        validate_channel_configuration(channel_configuration([lc3()], lc3_library=LIBRARY))
        with self.assertRaisesRegex(ValueError, ABSENT):
            validate_channel_configuration(channel_configuration([lc3()]))


@unittest.skipUnless(LIBRARY, NEEDS_LIBRARY)
class RenderedLc3SetTests(test_preparation_documents.RenderedSetTestCase):
    """A set rendered through an LC3 channel with the public commands is admitted by the documents written for it."""

    def test_rows_rendered_through_lc3_are_admitted_with_their_receipts(self):
        self.addCleanup(lc3_codec.use_library, None)
        self.config.update(channels=channel_configuration([lc3()])["channels"], channel_policy={"kind": "all"},
                           expected_counts=None, lc3_library=LIBRARY)
        self.config_path.write_text(json.dumps(self.config))
        self.prepare()
        path = self.root / "prepared" / "start.json"
        start = json.loads(path.read_bytes())
        rows = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())["selection"]["items"]
        transformed = [row for row in rows if row["channel"]["rule"] == "transform"]
        self.assertTrue(transformed)
        for row in transformed:
            self.assertEqual([entry["kind"] for entry in row["channel_receipt"]["transforms"]], ["lc3_round_trip"])
            self.assertNotEqual(row["channel_receipt"]["input_sha256"], row["canonical"]["pcm_sha256"])
        start["selected_ids"] = [row["id"] for row in rows if row["variant"] == "mixed"]
        path.write_text(json.dumps(start), encoding="utf-8")
        self.assertEqual(load_start_plan(path).config["selected_ids"], start["selected_ids"])


if __name__ == "__main__":
    unittest.main()
