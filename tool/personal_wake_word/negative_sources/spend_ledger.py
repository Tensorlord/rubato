"""The spend ledger of paid speech synthesis: every attempted call, its estimated cost, the total against the budget.

An entry is made before a call: the characters sent times the configured price per 1000 characters, rounded up to a
millionth of a dollar. :meth:`SpendLedger.reserve` adds it only when the total of all entries stays within the budget,
and checks and inserts in one write transaction, so runs at the same time cannot pass the budget together. Every
entry counts, whatever became of its call: a failed or interrupted call may have been billed. The ledger is one SQLite
file that is created once, on request (:meth:`SpendLedger.create`); opening it never creates it, so a mistyped path
cannot start a new total.
"""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
import sqlite3

from .refusal import GenerationRefused, require

LEDGER_FILE = "spend-ledger.sqlite3"
# Stored in the file's header: the file is a spend ledger of this format.
APPLICATION_ID = 0x53504E44
LEDGER_VERSION = 1
# Amounts are whole millionths of a dollar, so a total is exact.
MICROUSD_PER_USD = 1_000_000
CHARACTERS_PER_PRICE = 1000
# How long a run waits for another run's write transaction.
BUSY_TIMEOUT_SECONDS = 30
RESERVED, COMPLETED, FAILED = "reserved", "completed", "failed"
STATUSES = (COMPLETED, FAILED, RESERVED)
_TABLE = """CREATE TABLE entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, clip_id TEXT NOT NULL, provider TEXT NOT NULL,
    model TEXT NOT NULL, voice_id TEXT NOT NULL, take_key TEXT NOT NULL, characters INTEGER NOT NULL,
    usd_per_1000_characters TEXT NOT NULL, estimate_microusd INTEGER NOT NULL, status TEXT NOT NULL,
    request_id TEXT, provider_character_cost TEXT, failure TEXT)"""


@dataclass(frozen=True)
class PaidCall:
    """One call about to be made: what is sent, to whom, and at which price."""

    clip_id: str
    provider: str
    model: str
    voice_id: str
    take_key: str
    characters: int
    usd_per_1000_characters: float


def estimate_microusd(characters, usd_per_1000_characters):
    """The cost of ``characters`` at the configured price, rounded up to a millionth of a dollar."""
    exact = Decimal(characters) * Decimal(str(usd_per_1000_characters)) * MICROUSD_PER_USD / CHARACTERS_PER_PRICE
    return int(exact.to_integral_value(rounding=ROUND_CEILING))


def budget_microusd(budget_usd):
    """The budget in millionths of a dollar, rounded down."""
    return int((Decimal(str(budget_usd)) * MICROUSD_PER_USD).to_integral_value(rounding=ROUND_FLOOR))


def _usd(microusd):
    return microusd / MICROUSD_PER_USD


class SpendLedger:
    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def create(cls, path):
        """Start a ledger at ``path``; an existing file is never started again."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.open("xb").close()
        except FileExistsError:
            raise GenerationRefused("spend_ledger_exists", str(path)) from None
        ledger = cls(path)
        with closing(ledger._connect()) as database:
            database.execute("BEGIN IMMEDIATE")
            database.execute(_TABLE)
            database.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            database.execute(f"PRAGMA user_version = {LEDGER_VERSION}")
            database.execute("COMMIT")
        return ledger

    @classmethod
    def open(cls, path):
        """The existing ledger at ``path``."""
        ledger = cls(path)
        with closing(ledger._database()):
            return ledger

    def _connect(self):
        # ``mode=rw`` opens an existing file only.
        return sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=rw", uri=True, timeout=BUSY_TIMEOUT_SECONDS,
                               isolation_level=None)

    def _database(self):
        """A connection to the file after it is shown to be a ledger."""
        require(self.path.is_file(), "spend_ledger_missing", str(self.path))
        database = self._connect()
        try:
            found = (database.execute("PRAGMA application_id").fetchone()[0],
                     database.execute("PRAGMA user_version").fetchone()[0])
        except sqlite3.DatabaseError:
            found = None
        if found != (APPLICATION_ID, LEDGER_VERSION):
            database.close()
            raise GenerationRefused("spend_ledger_invalid", str(self.path))
        return database

    def reserve(self, call, budget_usd):
        """Enter the estimate of a call that is about to be made and return the entry id.

        Refuses ``spend_budget_exceeded``, entering nothing, when the call would take the total past the budget.
        """
        estimate = estimate_microusd(call.characters, call.usd_per_1000_characters)
        with closing(self._database()) as database:
            # The write lock is taken before the total is read: no other run adds an entry until this one is in.
            database.execute("BEGIN IMMEDIATE")
            total = database.execute("SELECT COALESCE(SUM(estimate_microusd), 0) FROM entries").fetchone()[0]
            if total + estimate > budget_microusd(budget_usd):
                database.execute("ROLLBACK")
                raise GenerationRefused(
                    "spend_budget_exceeded",
                    f"{call.clip_id}: {_usd(total)} USD spent, this call {_usd(estimate)} USD, budget {budget_usd} USD")
            cursor = database.execute(
                "INSERT INTO entries (at, clip_id, provider, model, voice_id, take_key, characters,"
                " usd_per_1000_characters, estimate_microusd, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), call.clip_id, call.provider, call.model, call.voice_id,
                 call.take_key, call.characters, str(call.usd_per_1000_characters), estimate, RESERVED))
            database.execute("COMMIT")
            return cursor.lastrowid

    def complete(self, entry_id, request_id=None, provider_character_cost=None):
        """The call of an entry returned audio; the entry keeps its estimate."""
        self._settle(entry_id, COMPLETED, request_id, provider_character_cost, None)

    def fail(self, entry_id, failure, request_id=None):
        """The call of an entry was refused or failed; the entry keeps its estimate."""
        self._settle(entry_id, FAILED, request_id, None, failure)

    def _settle(self, entry_id, status, request_id, provider_character_cost, failure):
        with closing(self._database()) as database:
            cursor = database.execute(
                "UPDATE entries SET status = ?, request_id = ?, provider_character_cost = ?, failure = ?"
                " WHERE id = ? AND status = ?",
                (status, request_id, provider_character_cost, failure, entry_id, RESERVED))
            require(cursor.rowcount == 1, "spend_ledger_entry", str(entry_id))

    def entries(self):
        """Every entry, in the order it was made."""
        with closing(self._database()) as database:
            database.row_factory = sqlite3.Row
            return [dict(row) for row in database.execute("SELECT * FROM entries ORDER BY id")]

    def summary(self):
        """The number of calls and the estimated total, and per provider the calls, characters and outcomes."""
        entries = self.entries()
        providers = {}
        for provider in sorted({entry["provider"] for entry in entries}):
            own = [entry for entry in entries if entry["provider"] == provider]
            providers[provider] = {
                "calls": len(own), "characters": sum(entry["characters"] for entry in own),
                "estimated_usd": _usd(sum(entry["estimate_microusd"] for entry in own)),
                **{status: sum(entry["status"] == status for entry in own) for status in STATUSES}}
        return {"entries": len(entries),
                "estimated_usd": _usd(sum(entry["estimate_microusd"] for entry in entries)), "providers": providers}
