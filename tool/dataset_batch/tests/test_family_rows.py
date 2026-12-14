"""Family rows in rendering: planned with one draw each, rendered through the chain they record, and compared per class.

Expectations come from the channel family rules (the zero-run envelope per family and the class symmetry of sampled
parameters):

- a family row's `channel` member gains `family_digest` (the digest of the family definition) and `concrete_chain` (the
  kinds and parameters applied, in order); `parameter_digest` is the digest of the concrete chain; changing a family
  re-keys only that family's rows;
- a fixed channel keeps the bytes and identity of its rows;
- a family renders the same bytes for the same row and seed;
- the zero-run envelope is a family's own;
- the plan reports, per (class, context, family), the share of each `one_of` branch and optional entry and a histogram of
  each sampled numeric parameter, and refuses a plan whose two classes differ beyond the tolerance.

Digests are computed here from their definition (SHA-256 of canonical JSON), not by the code under test. The families
are builders.

Golden values of `test_fixed_channels_render_byte_identical` come from the code of the channel-aware dataset as it was
before families existed (an earlier revision that is not part of the published history), run over the same builders.
The test digests the expanded rows of the two configurations and `{row id: [WAV SHA-256, channel member]}` of the
render. The values cannot be regenerated from this repository.

The expanded rows apply one later rule to that code's logical rows before its channel expansion: a positive of the
development or final split gives no row of the clip alone (variant `clean`), only mixes (held-out positive rows are
rendered self-contained with a lead-in). The builders' catalogue holds development positives, so their clean rows leave
both configurations, and under policy `one` the remaining mixes of those clips are balanced again among themselves;
train rows are unchanged. The render's configuration selects train rows only, so its value is that code's as it was.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tool.dataset_batch import channel_rows
from tool.dataset_batch.background_contexts import contexts_of
from tool.dataset_batch.channel_rows import (channels_of, check_channel_rows, expand_channel_rows,
                                             validate_channel_member)
from tool.dataset_batch.cli import execute
from tool.dataset_batch.custody import digest
from tool.dataset_batch.microphone_channel import apply_chain, validate_chain
from tool.dataset_batch.plan_statistics import check_family_symmetry, family_draw_statistics
from tool.dataset_batch.source_route import AS_IS, SYNTHETIC, TRANSFORM
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.support import noise_pcm
from tool.dataset_batch.tests.test_background_contexts import PROFILE
from tool.dataset_batch.tests.test_channel_rows import (ALL, HEADSET_ENVELOPE, channel_definition, contexts_config,
                                                        expand, headset, phone)
from tool.dataset_batch.tests.test_channel_step import configuration, definition, plain_row, render_plain
from tool.dataset_batch.tests.test_preparation_documents import RenderedSetTestCase
from tool.personal_wake_word.training_config import load_start_plan

RATE = 16000


def entry(kind, **parameters):
    return {"kind": kind, "parameters": parameters}


def gate(**changes):
    # A floor value of 1 leaves no exact zero.
    return entry("gate_floor", **{"threshold_dbfs": {"uniform": [-80.0, -60.0]}, "floor_value": 1, "attack_ms": 1.0,
                                  "release_ms": {"log_uniform": [5.0, 50.0]}, "detector_window_ms": 5.0, **changes})


def noise(level=None):
    return entry("noise_floor", level_dbfs=level or {"uniform": [-80.0, -60.0]}, material_id=None)


def equalizer():
    # Gains of at most 0 dB: no row runs out of headroom.
    return entry("equalizer", gains_db={"choice": [[0.0, 0.0], [-3.0, -6.0]]}, low_hz=100.0, high_hz=7000.0,
                 taps={"integer_uniform": [32, 35]})


def family_chain():
    """An entry on every row, an optional one (chain[1]) and a weighted choice of two branches (chain[2])."""
    return [gate(),
            {**entry("soft_clip", drive_db={"uniform": [0.0, 6.0]}), "probability": 0.5},
            {"one_of": [{"weight": 3, "chain": [noise()]}, {"weight": 1, "chain": [equalizer()]}]}]


def family(identifier="headset", chain=None, seed=2, **changes):
    return {**headset(seed=seed), "id": identifier, "chain": chain or family_chain(), **changes}


# --- fixed channels -----------------------------------------------------------------------------

# From the earlier revision named in the module docstring, with the held-out positive rule applied.
ALL_POLICY_ROWS = "5acfc547ec25699546ee10dfbb91f7ec71eb3ae2a34e6e3ddc278f0134d54cfd"
ONE_POLICY_ROWS = "2f04e7d9dbb18b40230b2b38051d5a02366eee41d8b6f83fd62f98d1f04e9e50"
RENDERED_ROWS = "e3a2e77cc40fb16ad2dafa777591aea1b533205689a180b1f2e9379059688a6a"


class FixedChannelTests(test_plan_contract.PlanContractTests.__base__):
    setUp = test_plan_contract.PlanContractTests.setUp

    def test_fixed_channels_render_byte_identical(self):
        one = contexts_config({"kind": "one", "seed": 11}, {"kind": "one", "seed": 12},
                              plain={"kind": "one", "seed": 5},
                              channels=[phone(), headset(), channel_definition("wired", [], seed=3)])
        for expected, config in ((ALL_POLICY_ROWS, contexts_config(ALL, ALL)), (ONE_POLICY_ROWS, one)):
            self.assertEqual(digest(expand(config)[1]), expected)
        self.config.update(channels={"plain_rows_policy": ALL, "definitions": [phone(), headset()]},
                           channel_policy=ALL, expected_counts=None)
        self.config_path.write_text(json.dumps(self.config))
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            report = execute(self.config_path, "plan")
            execute(self.config_path, "render")
        root = Path(self.config["output_root"])
        items = json.loads((root / "manifest.json").read_bytes())["selection"]["items"]
        written = {row["id"]: [hashlib.sha256((root / row["prepared_object"]["path"]).read_bytes()).hexdigest(),
                               row["channel"]] for row in items}
        self.assertEqual(len(written), 14)
        self.assertEqual(digest(written), RENDERED_ROWS)
        # A configuration of fixed channels has no family to report.
        self.assertIsNone(report["statistics"]["family_draws"])
        self.assertIsNone(report["statistics"]["family_symmetry"])


# --- rendering ----------------------------------------------------------------------------------

class FamilyRenderTests(test_plan_contract.PlanContractTests.__base__):
    setUp = test_plan_contract.PlanContractTests.setUp

    def configure(self, definitions, output="family-output"):
        self.config.update(output_root=str(self.root / output), expected_counts=None)
        if definitions is not None:
            self.config.update(channel_policy=ALL, channels={"plain_rows_policy": ALL, "definitions": definitions})
        self.config_path.write_text(json.dumps(self.config))

    def run_command(self, operation):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            return execute(self.config_path, operation)

    def rendered(self, definitions, output):
        """`{row id: (row, PCM)}` of a render into the output directory `output`."""
        self.configure(definitions, output)
        self.run_command("render")
        root = Path(self.config["output_root"])
        items = json.loads((root / "manifest.json").read_bytes())["selection"]["items"]
        return {row["id"]: (row, np.frombuffer((root / row["prepared_object"]["path"]).read_bytes()[44:], dtype="<i2"))
                for row in items}

    def test_family_rows_rerender_identically(self):
        definitions = [phone(), family()]
        first = self.rendered(definitions, "first")
        second = self.rendered(definitions, "second")
        self.assertEqual({identifier: row for identifier, (row, _) in first.items()},
                         {identifier: row for identifier, (row, _) in second.items()})
        for identifier, (_, pcm) in first.items():
            np.testing.assert_array_equal(pcm, second[identifier][1], identifier)
        self.assertEqual(self.run_command("verify")["status"], "verified_resume")

    def test_a_family_row_records_and_applies_its_concrete_chain(self):
        definitions = [phone(), family()]
        # The mixes the channel gets: the same configuration without channels.
        mixes = self.rendered(None, "mixes")
        rows = {identifier: found for identifier, found in self.rendered(definitions, "family").items()
                if identifier.endswith("__headset")}
        self.assertEqual(len(rows), 7)
        chains = set()
        for identifier, (row, pcm) in rows.items():
            member, mix = row["channel"], identifier[:-len("__headset")]
            chain = member["concrete_chain"]
            validate_chain(chain, RATE)
            validate_channel_member(row)
            self.assertEqual(member["rule"], TRANSFORM)
            self.assertEqual(member["family_digest"], digest(definitions[1]))
            self.assertEqual(member["parameter_digest"], digest(chain))
            self.assertEqual(member["chain"], [step["kind"] for step in chain])
            self.assertEqual([step["kind"] for step in row["channel_receipt"]["transforms"]], member["chain"])
            seed = int.from_bytes(hashlib.sha256(json.dumps([2, mix], separators=(",", ":")).encode()).digest()[:6], "big")
            self.assertEqual(member["seed"], seed)
            np.testing.assert_array_equal(pcm, apply_chain(chain, mixes[mix][1], RATE, seed)[0], identifier)
            chains.add(digest(chain))
        # Each row has a chain of its own.
        self.assertEqual(len(chains), len(rows))

    def test_a_fixed_channel_beside_a_family_keeps_its_rows(self):
        alone = self.rendered([phone()], "alone")
        beside = self.rendered([phone(), family()], "beside")
        for identifier, (row, pcm) in alone.items():
            self.assertEqual(beside[identifier][0], row, identifier)
            np.testing.assert_array_equal(beside[identifier][1], pcm, identifier)

    def test_the_plan_reports_the_draws_per_class_context_and_family(self):
        self.configure([phone(), family()])
        statistics = self.run_command("plan")["statistics"]
        cells = {(cell["class"], cell["context"], cell["channel"]): cell["rows"] for cell in statistics["family_draws"]}
        # The headset family's rows of the fixture's seven mixes; the fixed phone channel draws nothing.
        self.assertEqual(cells, {("positive", None, "headset"): 2, ("positive", "top_level", "headset"): 4,
                                 ("negative", "top_level", "headset"): 1})
        symmetry = statistics["family_symmetry"]
        self.assertEqual({(cell["context"], cell["channel"]): cell["status"] for cell in symmetry["cells"]},
                         {(None, "headset"): "single_class", ("top_level", "headset"): "few_rows"})

    def test_a_plan_whose_classes_differ_is_refused_before_any_output(self):
        # The wiring, not the statistic: with one row a class enough to compare and a tolerance below any difference,
        # every tested cell is an asymmetry.
        self.configure([family()])
        with patch("tool.dataset_batch.plan_statistics.FAMILY_MINIMUM_ROWS_PER_CLASS", 1), \
                patch("tool.dataset_batch.plan_statistics.FAMILY_SYMMETRY_TOLERANCE", -1.0):
            for operation in ("plan", "render"):
                with self.assertRaisesRegex(ValueError, r"^family_asymmetry: top_level/headset: chain\[1\]"):
                    self.run_command(operation)
        self.assertFalse(Path(self.config["output_root"]).exists())


class FamilyDocumentsTests(RenderedSetTestCase):
    """A set rendered through a family is admitted by the documents written for it and the extraction's start plan."""

    def test_family_rows_are_admitted_with_their_concrete_chains(self):
        weights = {"kind": "one", "seed": 3, "weights": {"headset": 1000000, "phone": 1}}
        self.config["channels"] = {"plain_rows_policy": ALL, "definitions": [phone(), family()]}
        self.config["channel_policy"] = weights
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))
        self.prepare()
        manifest = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())["selection"]
        family_rows = [row for row in manifest["items"] if "concrete_chain" in row["channel"]]
        # Plain rows are in both channels; a family row prepared as it is repeats its member in its preparation result.
        self.assertTrue(any("preparation_result" in row for row in family_rows))
        self.assertTrue(any(row["variant"] == "mixed" for row in family_rows))
        path = self.root / "prepared" / "start.json"
        start = json.loads(path.read_bytes())
        start["selected_ids"] = [row["id"] for row in manifest["items"] if row["variant"] == "mixed"]
        path.write_text(json.dumps(start), encoding="utf-8")
        self.assertEqual(load_start_plan(path).config["selected_ids"], start["selected_ids"])


# --- planning -----------------------------------------------------------------------------------

def families_config(first=None, second=None):
    """The two contexts of the channel tests in a fixed phone channel and two families."""
    return contexts_config(ALL, ALL, channels=[phone(), first or family(),
                                               second or family("wired", seed=3, native_routes=[],
                                                                rules=channel_definition("wired", [])["rules"])])


class OneDrawTests(test_plan_contract.PlanContractTests.__base__):
    def test_each_family_row_is_drawn_once_and_the_render_applies_the_recorded_chain(self):
        config = configuration(definition("headset", family_chain()), definition("phone", [entry("identity")]))
        row = {"id": "plain-negative", "variant": "negative", "role": "negative", "background": None,
               "original": {"route": SYNTHETIC},
               "canonical": {"frames": 3200, "pcm_sha256": hashlib.sha256(
                   noise_pcm(3200, -30.0).tobytes()).hexdigest()}}
        real, calls = channel_rows.sample_chain_with_draw, []

        def counting(chain, family_id, seed):
            calls.append(family_id)
            return real(chain, family_id, seed)
        with patch.object(channel_rows, "sample_chain_with_draw", counting):
            expanded, _ = expand_channel_rows([row], config, ())
        self.assertEqual(calls, ["headset"])
        planned = next(item for item in expanded if item["channel"]["id"] == "headset")
        refuse = AssertionError("drawn again")
        with patch.object(channel_rows, "sample_chain_with_draw", side_effect=refuse), \
                patch("tool.dataset_batch.channel_family.sample_chain_with_draw", side_effect=refuse):
            item, _ = render_plain(planned, config, noise_pcm(3200, -30.0))
        self.assertEqual(item["channel"]["concrete_chain"], planned["channel"]["concrete_chain"])
        self.assertEqual([step["kind"] for step in item["channel_receipt"]["transforms"]], planned["channel"]["chain"])

    def test_a_row_used_as_it_is_in_a_family_draws_nothing(self):
        _, expanded, _ = expand(families_config())
        as_is = [row for row in expanded if row["channel"]["id"] == "headset" and row["channel"]["rule"] == AS_IS]
        self.assertTrue(as_is)
        for row in as_is:
            self.assertEqual((row["channel"]["chain"], row["channel"]["parameter_digest"]), ([], digest([])))
            self.assertNotIn("concrete_chain", row["channel"])
            self.assertNotIn("family_digest", row["channel"])


class FamilyMemberTests(test_plan_contract.PlanContractTests.__base__):
    def setUp(self):
        self.config = families_config()
        self.contexts = contexts_of(self.config, PROFILE)
        self.rows = expand(self.config)[1]
        self.drawn = next(index for index, row in enumerate(self.rows) if "concrete_chain" in row["channel"])

    def damaged(self, damage):
        rows = deepcopy(self.rows)
        damage(rows[self.drawn]["channel"])
        return rows

    def test_the_rows_the_expansion_made_are_valid(self):
        check_channel_rows(self.rows, self.config, self.contexts)

    def test_the_family_member_is_closed_and_consistent(self):
        other = [entry("identity")]
        cases = {
            "no family digest": lambda member: member.pop("family_digest"),
            "no concrete chain": lambda member: member.pop("concrete_chain"),
            "family digest not a digest": lambda member: member.update(family_digest="abc"),
            "empty concrete chain": lambda member: member.update(concrete_chain=[], chain=[], parameter_digest=digest([])),
            "entry not closed": lambda member: member["concrete_chain"][0].update(probability=1),
            "kinds differ": lambda member: member.update(chain=["identity"]),
            "digest of another chain": lambda member: member.update(parameter_digest=digest(other)),
            "chain without its digest": lambda member: member.update(concrete_chain=other, chain=["identity"]),
        }
        for name, damage in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^channel_member"):
                validate_channel_member(self.damaged(damage)[self.drawn])

    def test_a_concrete_chain_the_family_did_not_draw_is_refused(self):
        other = [entry("identity")]
        rows = self.damaged(lambda member: member.update(concrete_chain=other, chain=["identity"],
                                                         parameter_digest=digest(other)))
        with self.assertRaisesRegex(ValueError, "^channel_row_changed"):
            check_channel_rows(rows, self.config, self.contexts)

    def test_a_family_member_on_a_row_of_a_fixed_channel_is_refused(self):
        rows = deepcopy(self.rows)
        fixed = next(row for row in rows if row["channel"]["id"] == "phone" and row["channel"]["rule"] == TRANSFORM)
        chain = [entry("identity")]
        fixed["channel"].update(family_digest="0" * 64, concrete_chain=chain)
        with self.assertRaisesRegex(ValueError, "^channel_row_changed"):
            check_channel_rows(rows, self.config, self.contexts)

    def test_a_family_changed_since_the_plan_is_refused_by_the_render(self):
        config = configuration(definition("headset", family_chain()))
        signal = noise_pcm(3200, -30.0)
        row = plain_row(config, signal)
        row.update(original={"route": SYNTHETIC})
        planned = expand_channel_rows([row], config, ())[0][0]
        render_plain(planned, config, signal)
        wider = family_chain()
        wider[1]["probability"] = 0.9
        for changed in (definition("headset", wider), definition("headset", [entry("identity")])):
            with self.assertRaisesRegex(ValueError, "^channel_chain_changed: "):
                render_plain(planned, configuration(changed), signal)


def _bound(definition_):
    definition_["chain"][0]["parameters"]["threshold_dbfs"] = {"uniform": [-75.0, -60.0]}


def _probability(definition_):
    definition_["chain"][1]["probability"] = 0.9


def _weight(definition_):
    definition_["chain"][2]["one_of"][0]["weight"] = 4


def _envelope(definition_):
    definition_["zero_run_envelope"] = {**HEADSET_ENVELOPE, "runs_per_second": 47}


def _seed(definition_):
    definition_["seed"] = 99


@pytest.mark.parametrize("change", [_bound, _probability, _weight, _envelope, _seed])
def test_family_change_rekeys_only_its_rows(change):
    config = families_config()
    before = expand(config)[1]
    changed = deepcopy(config)
    change(changed["channels"]["definitions"][1])
    after = expand(changed)[1]
    assert [row["id"] for row in after] == [row["id"] for row in before]
    moved = 0
    for old, new in zip(before, after):
        if old["channel"]["id"] != "headset":
            # Rows of the fixed channel and of the other family do not change at all.
            assert json.dumps(old, sort_keys=True) == json.dumps(new, sort_keys=True), old["id"]
            continue
        assert {**old, "channel": None} == {**new, "channel": None}, old["id"]
        if old["channel"]["rule"] == TRANSFORM:
            moved += 1
            assert new["channel"]["family_digest"] == digest(changed["channels"]["definitions"][1]), old["id"]
            assert new["channel"]["family_digest"] != old["channel"]["family_digest"], old["id"]
        else:
            # A row used as it is passes through nothing: only its seed follows the channel's.
            assert {**old["channel"], "seed": None} == {**new["channel"], "seed": None}, old["id"]
            assert (old["channel"] == new["channel"]) == (change is not _seed), old["id"]
    assert moved > 100


# --- zero-run envelope --------------------------------------------------------------------------

def concealing_family(envelope):
    """A family that loses 10 ms frames and conceals them with zeros: one lost frame is a run of 160 samples."""
    loss = entry("packet_loss", frame_samples={"choice": [160]}, loss_rate={"uniform": [0.2, 0.3]},
                 mean_burst_frames={"uniform": [1.0, 2.0]}, concealment="zero")
    return {**definition("headset", [loss]), "zero_run_envelope": envelope}


def render_concealed(envelope):
    config = configuration(concealing_family(envelope))
    signal = noise_pcm(16000, -30.0)
    row = plain_row(config, signal)
    row.update(original={"route": SYNTHETIC})
    planned = expand_channel_rows([row], config, ())[0][0]
    return render_plain(planned, config, signal)[0]


def test_family_envelope_refuses_long_concealment_runs():
    with pytest.raises(ValueError, match="^zero_run_envelope_longest: plain-negative__headset: a zero run of "
                                         "[0-9]+ samples, limit 128$"):
        render_concealed(HEADSET_ENVELOPE)
    # The same losses inside a family that declares a wider envelope.
    wide = render_concealed({"longest_run_samples": 16000, "runs_per_second": 100})
    assert wide["channel"]["delivered"]["longest_zero_run"] >= 160


# --- material custody ---------------------------------------------------------------------------

def test_a_family_row_is_held_to_custody_over_every_response_the_family_lists():
    chain = [entry("impulse_response", material_ids={"choice": [["ir-a"], ["ir-b"]]}, wet_share=1.0)]
    config = configuration(definition("headset", chain))
    signal = noise_pcm(3200, -30.0)
    row = {**plain_row(config, signal), "original": {"route": SYNTHETIC}, "split": "train"}
    planned = expand_channel_rows([row], config, ())[0][0]
    drawn, = planned["channel"]["concrete_chain"][0]["parameters"]["material_ids"]
    other, = {"ir-a", "ir-b"} - {drawn}
    splits = {drawn: "train", other: "train"}

    def material(identifier):
        return SimpleNamespace(samples=np.array([1.0]), metadata={"id": identifier, "split": splits[identifier]})

    item, _ = render_plain(planned, config, signal, material=material)
    assert item["channel_receipt"]["transforms"][0]["material_id"] == drawn
    # The response this row did not draw is held back: the family may still not meet a train row.
    splits[other] = "final"
    with pytest.raises(ValueError, match="^channel_material_split: %s: final$" % other):
        render_plain(planned, config, signal, material=material)


# --- class symmetry -----------------------------------------------------------------------------

POSITIVES, NEGATIVES = 900, 1100


def plain_rows():
    """Rows over no background, of both classes, more than the comparison needs."""
    return [{"id": "%s-%d" % (role, number), "role": role, "variant": variant, "background": None,
             "original": {"route": SYNTHETIC}}
            for role, variant, count in (("positive", "clean", POSITIVES), ("negative", "negative", NEGATIVES))
            for number in range(count)]


def drawn(chain=None):
    """`(rows, draws, channels)` of the plain rows in one family."""
    config = configuration(definition("headset", chain or family_chain()))
    draws = {}
    rows, _ = expand_channel_rows(plain_rows(), config, (), draws)
    return rows, draws, channels_of(config)


@pytest.fixture(scope="module")
def sample():
    return drawn()


def test_sampled_parameters_symmetric_across_classes(sample):
    rows, draws, channels = sample
    report = check_family_symmetry(family_draw_statistics(rows, (), channels, draws))
    cell, = report["cells"]
    assert (cell["context"], cell["channel"], cell["status"]) == (None, "headset", "tested")
    assert cell["rows"] == {"positive": POSITIVES, "negative": NEGATIVES}
    assert cell["refused"] == [] and cell["untested"] == []
    compared = {(found["entry"], found.get("parameter")) for found in cell["differences"]}
    # Every optional entry, every branch and every sampled numeric parameter; the choice of gain lists is no number.
    assert compared == {
        ("chain[1]", None), ("chain[2].one_of[0]", None), ("chain[2].one_of[1]", None),
        ("chain[0]", "release_ms"), ("chain[0]", "threshold_dbfs"), ("chain[1]", "drive_db"),
        ("chain[2].one_of[0].chain[0]", "level_dbfs"), ("chain[2].one_of[1].chain[0]", "taps")}
    assert all(0 <= found["difference"] <= report["tolerance"] for found in cell["differences"])


def test_the_draw_statistics_count_the_recorded_chains(sample):
    rows, draws, channels = sample
    statistics = family_draw_statistics(rows, (), channels, draws)
    assert [(cell["class"], cell["rows"]) for cell in statistics] == [("negative", NEGATIVES), ("positive", POSITIVES)]
    for cell in statistics:
        chains = [row["channel"]["concrete_chain"] for row in rows if row["role"] == cell["class"]]
        steps = {}
        for chain in chains:
            for step in chain:
                steps.setdefault(step["kind"], []).append(step["parameters"])
        shares = {found["entry"]: (found["rows"], found["share"]) for found in cell["shares"]}
        for place, kind in (("chain[1]", "soft_clip"), ("chain[2].one_of[0]", "noise_floor"),
                            ("chain[2].one_of[1]", "equalizer")):
            assert shares[place] == (len(steps[kind]), len(steps[kind]) / len(chains)), place
        # The configured probability and weights hold: four standard errors of a share of at least 900 rows are under 0.08.
        assert shares["chain[1]"][1] == pytest.approx(0.5, abs=0.08)
        assert shares["chain[2].one_of[0]"][1] == pytest.approx(0.75, abs=0.08)
        histograms = {(found["entry"], found["parameter"]): found for found in cell["histograms"]}
        drive = histograms["chain[1]", "drive_db"]
        values = [parameters["drive_db"] for parameters in steps["soft_clip"]]
        assert drive["edges"] == pytest.approx([0.0, 0.6, 1.2, 1.8, 2.4, 3.0, 3.6, 4.2, 4.8, 5.4, 6.0])
        assert drive["rows"] == len(values)
        assert drive["counts"] == np.histogram(values, bins=10, range=(0.0, 6.0))[0].tolist()
        taps = histograms["chain[2].one_of[1].chain[0]", "taps"]
        counted = Counter(parameters["taps"] for parameters in steps["equalizer"])
        assert (taps["values"], taps["counts"]) == ([32, 33, 34, 35], [counted[value] for value in (32, 33, 34, 35)])
        release = histograms["chain[0]", "release_ms"]
        # A log-uniform parameter has bins of equal width in the logarithm.
        edges = [5.0 * 10 ** (step / 10) for step in range(11)]
        assert release["edges"] == pytest.approx(edges)
        values = [parameters["release_ms"] for parameters in steps["gate_floor"]]
        assert release["counts"] == np.histogram(values, bins=edges[:-1] + [50.0])[0].tolist()
        assert ("chain[2].one_of[1].chain[0]", "gains_db") not in histograms


def test_a_numeric_choice_has_a_bin_per_value():
    chain = [gate(floor_value={"choice": [3, 1, 2, 1]}, release_ms=10.0, threshold_dbfs=-70.0)]
    rows, draws, channels = drawn(chain)
    positive = next(cell for cell in family_draw_statistics(rows, (), channels, draws) if cell["class"] == "positive")
    histogram, = positive["histograms"]
    chosen = Counter(row["channel"]["concrete_chain"][0]["parameters"]["floor_value"]
                     for row in rows if row["role"] == "positive")
    assert (histogram["values"], histogram["counts"]) == ([1, 2, 3], [chosen[1], chosen[2], chosen[3]])


def test_the_rows_of_a_context_are_compared_apart():
    config = families_config()
    draws = {}
    rows = expand(config)[0]
    expanded, _ = expand_channel_rows(rows, config, contexts_of(config, PROFILE), draws)
    statistics = family_draw_statistics(expanded, contexts_of(config, PROFILE), channels_of(config), draws)
    # Each context's cells, and those of the clean positives, which are over no background.
    assert {(cell["class"], cell["context"], cell["channel"]) for cell in statistics} == {
        (kind, context, channel) for channel in ("headset", "wired")
        for kind, context in [("positive", None), ("positive", "loud"), ("positive", "room"),
                              ("negative", "loud"), ("negative", "room")]}


def always_taken(draw):
    """Every positive gets the optional entry."""
    if "chain[1]" not in draw.taken:
        draw.taken.append("chain[1]")


def always_second_branch(draw):
    draw.taken[:] = [place for place in draw.taken if not place.startswith("chain[2]")] + ["chain[2].one_of[1]"]


def lower_half(draw):
    value = draw.values["chain[0]", "threshold_dbfs"]
    draw.values["chain[0]", "threshold_dbfs"] = -80.0 + (value + 80.0) / 2


@pytest.mark.parametrize("plant, refused", [
    (always_taken, r"chain\[1\] differs"),
    (always_second_branch, r"chain\[2\]\.one_of\[0\] differs"),
    (lower_half, r"chain\[0\]\.threshold_dbfs differs"),
], ids=["optional_entry", "branch", "parameter"])
def test_a_planted_asymmetry_is_refused(sample, plant, refused):
    rows, draws, channels = sample
    planted = deepcopy(draws)
    for row in rows:
        if row["role"] == "positive":
            plant(planted[row["id"]])
    with pytest.raises(ValueError, match="^family_asymmetry: None/headset: " + refused):
        check_family_symmetry(family_draw_statistics(rows, (), channels, planted))


def test_a_cell_with_few_rows_or_one_class_is_reported_and_not_refused(sample):
    rows, draws, channels = sample
    positives = [row for row in rows if row["role"] == "positive"]
    negatives = [row for row in rows if row["role"] == "negative"]
    for chosen, status in ((positives, "single_class"), (positives[:199] + negatives, "few_rows"),
                           (positives[:200] + negatives, "tested")):
        planted = deepcopy(draws)
        if status != "tested":
            for row in positives:
                always_taken(planted[row["id"]])
        cell, = check_family_symmetry(family_draw_statistics(chosen, (), channels, planted))["cells"]
        assert cell["status"] == status


def test_a_parameter_that_few_rows_drew_is_left_untested():
    # 900 positives are enough for the shares; about 90 of them draw the rare entry's parameter.
    chain = [entry("identity"), {**entry("soft_clip", drive_db={"uniform": [0.0, 6.0]}), "probability": 0.1}]
    rows, draws, channels = drawn(chain)
    cell, = check_family_symmetry(family_draw_statistics(rows, (), channels, draws))["cells"]
    assert cell["untested"] == [{"entry": "chain[1]", "parameter": "drive_db"}]
    assert [found["entry"] for found in cell["differences"]] == ["chain[1]"]
