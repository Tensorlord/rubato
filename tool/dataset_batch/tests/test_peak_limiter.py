"""`peak_limiter`: a chain's own guard of headroom, which leaves a signal under its ceiling as it is.

Expectations come from hand arithmetic:

- the gain a sample over the ceiling needs is what brings it to the ceiling; ahead of it the gain falls by at most
  `attack_db_per_ms`, and after it the gain returns by at most `release_db_per_ms`;
- no sample leaves the limiter above the ceiling, none is made louder, and a signal that never exceeds the ceiling
  keeps its bytes;
- a chain with the limiter delivers, for such a signal, the bytes of the chain without it;
- a chain without a limiter refuses a signal without headroom (`pcm_headroom_required`).
"""
import math

import numpy as np
import pytest

from tool.dataset_batch.channel_family import sample_chain
from tool.dataset_batch.microphone_channel import apply_chain, validate_chain
from tool.dataset_batch.tests.test_channel_family import FAMILY, entry, noise, optional, seeds
from tool.dataset_batch.tests.test_channel_step import configuration, definition, plain_row, render_plain
from tool.personal_wake_word.intake.boundary import validate_document
from tool.personal_wake_word.intake.tests.test_channel_row_member import channel_row

RATE = 16000
KIND = "peak_limiter"
SAMPLES_PER_MS = RATE // 1000
# 6.0206 dB: a sample at twice the ceiling needs this much.
TWICE_DB = 20 * math.log10(2)
# A quarter of full scale, 8192 in PCM16.
QUARTER_DBFS = 20 * math.log10(0.25)


def limiter(**changes):
    return entry(KIND, **{"ceiling_dbfs": -1.0, "attack_db_per_ms": 2.0, "release_db_per_ms": 0.2, **changes})


def level_curve_to(speech_level_dbfs):
    """A level step that gains nothing by block and `speech_level_dbfs` + 25 dB on every sample."""
    return entry("speech_level_curve", slope=1.0, pivot_dbfs=-25.0, gain_cap_db=0.0, attack_ms=10.0, release_ms=150.0,
                 speech_level_dbfs=speech_level_dbfs)


def loss():
    return entry("packet_loss", frame_samples=120, loss_rate=0.2, mean_burst_frames=2.0, concealment="repeat")


def msbc():
    return entry("msbc_round_trip")


def cvsd():
    return entry("cvsd_round_trip", resampler="aosp_dyn_med")


def telephone_band():
    return entry("band_pass", low_hz=300.0, high_hz=3400.0, order=4)


def peaked_speech(frames=16000, seed=3):
    """Noise at about -30 dBFS with a few single samples far above it: a level step to -12 dBFS (13 dB) puts those over
    full scale."""
    pcm = np.rint(np.random.default_rng(seed).standard_normal(frames) * 1000).astype("<i2")
    pcm[[2000, 7000, 7003, 12000]] = (20000, -26000, 15000, 22000)
    return pcm


def facts(receipt, index=0):
    found = receipt["transforms"][index]
    return found["limited_samples"], found["largest_reduction_db"]


# --- under the ceiling ---------------------------------------------------------------------------

@pytest.mark.parametrize("peak", [0, 4000, 8192, -8192])
def test_a_signal_that_never_exceeds_the_ceiling_keeps_its_bytes(peak):
    pcm = np.rint(np.random.default_rng(1).uniform(-4000, 4000, 500)).astype("<i2")
    pcm[250] = peak
    output, receipt = apply_chain([limiter(ceiling_dbfs=QUARTER_DBFS)], pcm, RATE, 0)
    assert output.tobytes() == pcm.tobytes()
    assert facts(receipt) == (0, 0.0)


# --- the gain around a peak, by hand --------------------------------------------------------------

@pytest.mark.parametrize("sign", [1, -1])
def test_the_gain_around_one_peak_by_hand(sign):
    # Ceiling 8192. One sample of twice that in a constant 4096: it needs 6.0206 dB, a gain of 1/2. The slopes take
    # 6.0206 dB over 7.5 samples ahead of the peak and over 15.5 samples after it, so the gain k samples ahead is
    # 2 ** -(1 - k / 7.5) and k samples after 2 ** -(1 - k / 15.5), and 1 beyond.
    pcm = np.full(200, 4096, dtype="<i2")
    pcm[100] = sign * 16384
    chain = [limiter(ceiling_dbfs=QUARTER_DBFS, attack_db_per_ms=TWICE_DB / 7.5 * SAMPLES_PER_MS,
                     release_db_per_ms=TWICE_DB / 15.5 * SAMPLES_PER_MS)]
    expected = np.full(200, 4096, dtype="<i2")
    for k in range(1, 8):
        expected[100 - k] = round(4096 * 2 ** -(1 - k / 7.5))
    for k in range(1, 16):
        expected[100 + k] = round(4096 * 2 ** -(1 - k / 15.5))
    expected[100] = sign * 8192
    assert (expected[93], expected[99], expected[101], expected[108]) == (3911, 2246, 2142, 2929)
    output, receipt = apply_chain(chain, pcm, RATE, 0)
    np.testing.assert_array_equal(output, expected)
    count, reduction = facts(receipt)
    assert count == 7 + 1 + 15
    assert reduction == pytest.approx(TWICE_DB, abs=1e-9)


def test_a_peak_inside_the_ramp_of_a_larger_one_gets_the_larger_reduction():
    # A peak that needs 6.02 dB at sample 100 and one that needs 2.50 dB at 104, where the first still takes
    # 6.02 x (1 - 4 / 15.5) = 4.47 dB: the second comes out under the ceiling, at 10923 x 2 ** -(1 - 4 / 15.5).
    pcm = np.full(200, 4096, dtype="<i2")
    pcm[100], pcm[104] = 16384, 10923
    chain = [limiter(ceiling_dbfs=QUARTER_DBFS, attack_db_per_ms=TWICE_DB / 7.5 * SAMPLES_PER_MS,
                     release_db_per_ms=TWICE_DB / 15.5 * SAMPLES_PER_MS)]
    output, _ = apply_chain(chain, pcm, RATE, 0)
    assert (output[100], output[104]) == (8192, 6531)


@pytest.mark.parametrize("ceiling_dbfs, attack, release", [(-1.0, 2.0, 0.2), (-6.0, 20.0, 20.0), (-3.0, 0.1, 0.05)])
def test_a_loud_signal_stays_under_the_ceiling_and_the_gain_moves_at_the_stated_rates(ceiling_dbfs, attack, release):
    pcm = np.rint(np.random.default_rng(5).uniform(-32768, 32767, 4000)).astype("<i2")
    chain = [limiter(ceiling_dbfs=ceiling_dbfs, attack_db_per_ms=attack, release_db_per_ms=release)]
    output, receipt = apply_chain(chain, pcm, RATE, 0)
    ceiling = 32768 * 10 ** (ceiling_dbfs / 20)
    assert np.abs(output.astype(int)).max() <= round(ceiling)
    assert np.all(np.abs(output.astype(int)) <= np.abs(pcm.astype(int)))
    # The gain of the samples loud enough to tell it from rounding: its change per sample stays within the slopes.
    loud = np.abs(pcm.astype(int)) > 8000
    pairs = loud[1:] & loud[:-1]
    gain_db = 20 * np.log10(np.maximum(np.abs(output.astype(float)), 1) / np.maximum(np.abs(pcm.astype(float)), 1))
    steps = np.diff(gain_db)[pairs]
    tolerance = 0.01
    assert steps.min() >= -attack / SAMPLES_PER_MS - tolerance
    assert steps.max() <= release / SAMPLES_PER_MS + tolerance
    assert facts(receipt)[1] == pytest.approx(
        20 * math.log10(np.abs(pcm.astype(int)).max() / ceiling), abs=1e-9)


def test_the_highest_ceiling_leaves_the_largest_sample_of_pcm16():
    # A signal that a level step puts over full scale, limited to the highest ceiling a chain may state.
    highest = 20 * math.log10(32767 / 32768)
    output, _ = apply_chain([level_curve_to(-6.0), limiter(ceiling_dbfs=highest)], peaked_speech(), RATE, 0)
    assert np.abs(output.astype(int)).max() == 32767


# --- headroom -------------------------------------------------------------------------------------

STEPS_AFTER = {
    "chain end": [],
    "codec": [msbc()],
    "narrowband codec": [cvsd()],
    "band-limited narrowband codec": [telephone_band(), cvsd()],
    "noise floor at the end": [noise(level_dbfs=-60.0)],
    "concealment": [entry("packet_loss", frame_samples=120, loss_rate=0.1, mean_burst_frames=1.0, concealment="plc")],
}


@pytest.mark.parametrize("name", STEPS_AFTER)
def test_a_chain_without_a_limiter_refuses_a_signal_without_headroom(name):
    with pytest.raises(ValueError, match="pcm_headroom_required"):
        apply_chain([level_curve_to(-12.0), *STEPS_AFTER[name]], peaked_speech(), RATE, 0)


@pytest.mark.parametrize("name", ["chain end", "codec", "narrowband codec", "band-limited narrowband codec",
                                  "concealment"])
def test_a_limiter_before_the_step_that_quantizes_lets_the_row_render(name):
    output, receipt = apply_chain([level_curve_to(-12.0), limiter(), *STEPS_AFTER[name]], peaked_speech(), RATE, 0)
    assert len(output) == len(peaked_speech())
    count, reduction = facts(receipt, 1)
    assert count > 0 and reduction > 1.0


def test_a_limiter_at_the_end_guards_the_noise_added_before_it():
    # Full-scale noise floor on top: only a limiter after it holds the sum under the ceiling.
    chain = [level_curve_to(-12.0), noise(level_dbfs=-12.0), limiter()]
    output, _ = apply_chain(chain, peaked_speech(), RATE, 0)
    assert np.abs(output.astype(int)).max() <= round(32768 * 10 ** (-1.0 / 20))


# --- rows that never exceed the ceiling -------------------------------------------------------------

@pytest.mark.parametrize("position", range(4))
def test_a_limiter_that_does_not_act_changes_no_byte_of_the_chain(position):
    # Noise and packet loss draw from generators seeded by their place among the transforms: the limiter takes none.
    plain = [level_curve_to(-30.0), noise(level_dbfs=-50.0), loss()]
    limited = [*plain[:position], limiter(), *plain[position:]]
    pcm = peaked_speech()
    expected, expected_receipt = apply_chain(plain, pcm, RATE, 11)
    output, receipt = apply_chain(limited, pcm, RATE, 11)
    assert facts(receipt, position) == (0, 0.0)
    assert output.tobytes() == expected.tobytes()
    others = [item for item in receipt["transforms"] if item["kind"] != KIND]
    assert others == expected_receipt["transforms"]


def test_the_same_input_and_parameters_give_the_same_bytes_and_receipt():
    chain = [level_curve_to(-12.0), limiter(), msbc()]
    first, receipt = apply_chain(chain, peaked_speech(), RATE, 1)
    second, again = apply_chain(chain, peaked_speech(), RATE, 1)
    assert second.tobytes() == first.tobytes() and again == receipt
    assert set(receipt["transforms"][1]) == {"kind", "seed", "limited_samples", "largest_reduction_db"}


def test_a_family_with_a_plain_limiter_draws_for_every_row_what_it_drew_without_it():
    plain = [optional(noise(level_dbfs={"uniform": [-80.0, -60.0]})),
             entry("packet_loss", frame_samples=120, loss_rate={"log_uniform": [0.01, 0.1]}, mean_burst_frames=2.0,
                   concealment={"choice": ["zero", "repeat"]})]
    limited = [plain[0], limiter(), plain[1]]
    for seed in seeds(50):
        drawn = sample_chain(limited, FAMILY, seed)
        assert [step for step in drawn if step["kind"] != KIND] == sample_chain(plain, FAMILY, seed)
        assert limiter() in drawn


# --- the rendered row -------------------------------------------------------------------------------

def render(chain):
    config = configuration(definition("headset", chain))
    pcm = peaked_speech()
    return render_plain(plain_row(config, pcm, "headset"), config, pcm)


def test_a_row_refused_at_render_renders_with_the_limiter_and_its_receipt_passes_intake():
    with pytest.raises(ValueError, match="pcm_headroom_required"):
        render([level_curve_to(-12.0), msbc()])
    item, content = render([level_curve_to(-12.0), limiter(), msbc()])
    assert render([level_curve_to(-12.0), limiter(), msbc()])[1] == content
    turned_down = item["channel_receipt"]["transforms"][1]
    assert turned_down["limited_samples"] > 0 and turned_down["largest_reduction_db"] > 0
    row = channel_row()
    row["channel"]["chain"] = item["channel"]["chain"]
    row["channel_receipt"] = item["channel_receipt"]
    validate_document(row, "row")


# --- configuration ----------------------------------------------------------------------------------

def test_the_bounds_of_the_parameters_are_accepted():
    for chain in ([limiter(ceiling_dbfs=-120.0)], [limiter(ceiling_dbfs=20 * math.log10(32767 / 32768))],
                  [limiter(attack_db_per_ms=20.0, release_db_per_ms=20.0)],
                  [limiter(attack_db_per_ms=0.001, release_db_per_ms=0.001)]):
        assert validate_chain(chain, RATE) == chain


@pytest.mark.parametrize("name, value", [
    ("ceiling_dbfs", 0.0),            # full scale is not a PCM16 sample
    ("ceiling_dbfs", 1.0),
    ("ceiling_dbfs", -121.0),
    ("ceiling_dbfs", float("nan")),
    ("ceiling_dbfs", "-1"),
    ("attack_db_per_ms", 0.0),
    ("attack_db_per_ms", -1.0),
    ("attack_db_per_ms", 20.5),
    ("attack_db_per_ms", float("inf")),
    ("release_db_per_ms", 0.0),
    ("release_db_per_ms", 20.5),
    ("release_db_per_ms", None),
])
def test_a_parameter_out_of_range_is_refused(name, value):
    with pytest.raises(ValueError, match="channel_parameter_invalid: peak_limiter." + name):
        validate_chain([limiter(**{name: value})], RATE)


@pytest.mark.parametrize("name", ["ceiling_dbfs", "attack_db_per_ms", "release_db_per_ms"])
def test_a_parameter_has_no_default(name):
    step = limiter()
    del step["parameters"][name]
    with pytest.raises(ValueError, match="channel_parameters_not_closed: peak_limiter"):
        validate_chain([step], RATE)
