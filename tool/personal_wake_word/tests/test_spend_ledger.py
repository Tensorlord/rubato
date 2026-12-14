"""The spend ledger of paid speech synthesis: estimates, the running total, and the refusal before the budget is passed.

Expected behaviour: a call costs the characters sent times the configured price, the total of
every attempt persists between runs, and a call that would pass the configured budget is refused by name before it
is made. The amounts below are worked out by hand from the price per 1000 characters.
"""

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest

from ..negative_sources.refusal import GenerationRefused
from ..negative_sources.spend_ledger import PaidCall, SpendLedger

# 11 characters at 0.10 USD per 1000 characters cost 0.0011 USD.
PRICE = 0.10
CHARACTERS = 11
CALL_USD = 0.0011
THREE_CALLS_USD = 0.0033


def call(clip_id="positive-a-train-0", characters=CHARACTERS, price=PRICE, provider="elevenlabs"):
    return PaidCall(clip_id=clip_id, provider=provider, model="model-a", voice_id="voice-a", take_key="take-" + clip_id,
                    characters=characters, usd_per_1000_characters=price)


class LedgerCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "store" / "spend.sqlite3"

    def ledger(self):
        return SpendLedger.create(self.path)

    def total(self):
        return SpendLedger.open(self.path).summary()["estimated_usd"]

    def refusal(self, action):
        with self.assertRaises(GenerationRefused) as raised:
            action()
        return raised.exception


class EstimateTest(LedgerCase):
    def test_a_call_is_entered_at_its_characters_times_the_price(self):
        for characters, price, expected in ((11, 0.10, 0.0011), (7, 0.015, 0.000105), (1000, 0.05, 0.05)):
            with self.subTest(characters=characters, price=price):
                ledger = SpendLedger.create(self.path.with_name(f"{characters}.sqlite3"))
                ledger.reserve(call(characters=characters, price=price), budget_usd=1.0)
                self.assertEqual(ledger.summary()["estimated_usd"], expected)

    def test_a_fraction_of_the_smallest_unit_is_rounded_up(self):
        # 1 character at 0.0015 USD per 1000 is 1.5 millionths of a dollar: entered as 2, never as 1.
        ledger = self.ledger()
        ledger.reserve(call(characters=1, price=0.0015), budget_usd=1.0)
        self.assertEqual(ledger.summary()["estimated_usd"], 0.000002)


class BudgetTest(LedgerCase):
    def test_calls_up_to_exactly_the_budget_are_accepted(self):
        ledger = self.ledger()
        for number in range(3):
            ledger.reserve(call(f"clip-{number}"), budget_usd=THREE_CALLS_USD)
        self.assertEqual(ledger.summary()["estimated_usd"], THREE_CALLS_USD)

    def test_a_call_that_would_pass_the_budget_is_refused_by_name_and_enters_nothing(self):
        ledger = self.ledger()
        for number in range(3):
            ledger.reserve(call(f"clip-{number}"), budget_usd=THREE_CALLS_USD)
        refused = self.refusal(lambda: ledger.reserve(call("the-fourth-clip"), budget_usd=THREE_CALLS_USD))
        self.assertEqual(refused.reason, "spend_budget_exceeded")
        self.assertIn("the-fourth-clip", str(refused))
        self.assertEqual((ledger.summary()["entries"], ledger.summary()["estimated_usd"]), (3, THREE_CALLS_USD))

    def test_a_single_call_dearer_than_the_budget_is_refused(self):
        ledger = self.ledger()
        refused = self.refusal(lambda: ledger.reserve(call(), budget_usd=CALL_USD - 0.000001))
        self.assertEqual(refused.reason, "spend_budget_exceeded")
        self.assertEqual(ledger.summary()["entries"], 0)

    def test_the_total_of_an_earlier_run_counts_against_the_budget_of_a_later_one(self):
        first = self.ledger()
        for number in range(3):
            first.reserve(call(f"clip-{number}"), budget_usd=1.0)
        resumed = SpendLedger.open(self.path)
        self.assertEqual(resumed.summary()["estimated_usd"], THREE_CALLS_USD)
        refused = self.refusal(lambda: resumed.reserve(call("after-resume"), budget_usd=THREE_CALLS_USD))
        self.assertEqual(refused.reason, "spend_budget_exceeded")

    def test_a_raised_budget_allows_further_calls_on_top_of_the_earlier_total(self):
        first = self.ledger()
        first.reserve(call("clip-0"), budget_usd=CALL_USD)
        resumed = SpendLedger.open(self.path)
        resumed.reserve(call("clip-1"), budget_usd=2 * CALL_USD)
        self.assertEqual(self.refusal(lambda: resumed.reserve(call("clip-2"), budget_usd=2 * CALL_USD)).reason,
                         "spend_budget_exceeded")

    def test_runs_at_the_same_time_never_pass_the_budget_together(self):
        self.ledger()
        runs, attempts, affordable = 8, 5, 10
        start = threading.Barrier(runs)
        accepted, refused = [], []

        def run(number):
            ledger = SpendLedger.open(self.path)
            start.wait()
            for attempt in range(attempts):
                try:
                    accepted.append(ledger.reserve(call(f"run-{number}-{attempt}"),
                                                   budget_usd=affordable * CALL_USD))
                except GenerationRefused as error:
                    refused.append(error.reason)

        threads = [threading.Thread(target=run, args=(number,)) for number in range(runs)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual((len(accepted), len(refused)), (affordable, runs * attempts - affordable))
        self.assertEqual(set(refused), {"spend_budget_exceeded"})
        self.assertEqual(self.total(), 0.011)


class OutcomeTest(LedgerCase):
    def test_a_failed_attempt_stays_at_exactly_its_estimate(self):
        ledger = self.ledger()
        entry = ledger.reserve(call(), budget_usd=1.0)
        ledger.fail(entry, "http_401")
        self.assertEqual(self.total(), CALL_USD)
        self.assertEqual([(item["status"], item["failure"]) for item in ledger.entries()], [("failed", "http_401")])

    def test_a_completed_call_stays_at_its_estimate_and_records_the_provider_facts(self):
        ledger = self.ledger()
        entry = ledger.reserve(call(), budget_usd=1.0)
        ledger.complete(entry, request_id="request-1", provider_character_cost="11")
        self.assertEqual(self.total(), CALL_USD)
        [item] = ledger.entries()
        self.assertEqual((item["status"], item["request_id"], item["provider_character_cost"], item["clip_id"],
                          item["provider"], item["model"], item["voice_id"], item["characters"]),
                         ("completed", "request-1", "11", "positive-a-train-0", "elevenlabs", "model-a", "voice-a", 11))

    def test_an_attempt_with_no_outcome_still_counts(self):
        # A run stopped during the call: the provider may have billed it.
        self.ledger().reserve(call(), budget_usd=1.0)
        self.assertEqual(self.total(), CALL_USD)
        self.assertEqual([item["status"] for item in SpendLedger.open(self.path).entries()], ["reserved"])

    def test_the_summary_counts_calls_characters_and_outcomes_per_provider(self):
        ledger = self.ledger()
        ledger.complete(ledger.reserve(call("clip-0"), budget_usd=1.0))
        ledger.complete(ledger.reserve(call("clip-1"), budget_usd=1.0))
        ledger.fail(ledger.reserve(call("clip-2", provider="openai"), budget_usd=1.0), "http_500")
        self.assertEqual(ledger.summary(), {
            "entries": 3, "estimated_usd": THREE_CALLS_USD, "providers": {
                "elevenlabs": {"calls": 2, "characters": 22, "estimated_usd": 0.0022, "completed": 2, "failed": 0,
                               "reserved": 0},
                "openai": {"calls": 1, "characters": 11, "estimated_usd": CALL_USD, "completed": 0, "failed": 1,
                           "reserved": 0}}})


class LedgerFileTest(LedgerCase):
    def test_a_missing_ledger_is_not_created_by_opening_it(self):
        refused = self.refusal(lambda: SpendLedger.open(self.path))
        self.assertEqual(refused.reason, "spend_ledger_missing")
        self.assertFalse(self.path.exists())

    def test_an_existing_ledger_is_not_started_again(self):
        self.ledger().reserve(call(), budget_usd=1.0)
        refused = self.refusal(lambda: SpendLedger.create(self.path))
        self.assertEqual(refused.reason, "spend_ledger_exists")
        self.assertEqual(self.total(), CALL_USD)

    def test_a_file_that_is_not_a_ledger_is_refused(self):
        self.path.parent.mkdir(parents=True)
        for name, write in (("text", lambda: self.path.write_text("not a ledger", encoding="utf-8")),
                            ("empty", lambda: self.path.write_bytes(b"")),
                            ("other database", self._other_database)):
            with self.subTest(name):
                self.path.unlink(missing_ok=True)
                write()
                self.assertEqual(self.refusal(lambda: SpendLedger.open(self.path)).reason, "spend_ledger_invalid")

    def _other_database(self):
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute("CREATE TABLE other (value TEXT)")

    def test_a_ledger_removed_during_a_run_refuses_the_next_call(self):
        ledger = self.ledger()
        self.path.unlink()
        refused = self.refusal(lambda: ledger.reserve(call(), budget_usd=1.0))
        self.assertEqual(refused.reason, "spend_ledger_missing")
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
