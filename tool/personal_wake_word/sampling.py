"""Fixed original-source optimizer slots shared by clean and augmented arms."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import random

from contract import ContractError
from dataset import admissible_history_mask
from prepared_runtime.document_schema import schema_fields
from evaluation import full_phrase_mask

SAMPLER_POLICY = {
    **schema_fields("spc-original-attempt-slots"),
    "batch_size": 64,
    "clean_probability": 0.5,
    "positive_mass": "equal_session_then_attempt_then_original_window",
    "negative_mass": "equal_stratum_then_session_then_all_original_hops",
    "class_mass": "equal",
}


def stable_seed(seed: int, purpose: str, epoch: int) -> int:
    value = json.dumps([seed, purpose, epoch], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")


def negative_stratum(record: dict) -> str:
    if record["role"] == "ambient_negative":
        return "ambient"
    if record["role"] == "speech_negative":
        if record["source_kind"] == "external_licensed":
            return "licensed_speech"
        if record["source_kind"] in {"owner_recorded", "synthetic_fixture"}:
            return "owner_speech"
    raise ContractError("negative source has no declared sampling stratum")


def eligible_windows(record: dict, interval) -> list[int]:
    mask = admissible_history_mask(record["ends"], record.get("excluded_intervals", []))
    return [i for i, keep in enumerate(full_phrase_mask(record["ends"], [interval])) if keep and mask[i]]


@dataclass(frozen=True)
class Slot:
    record: int
    window: int
    positive: bool
    weight: float
    attempt: tuple[str, str] | None = None


class TrainingSlots:
    """Build once from originals; derivatives change features, never optimizer budget."""

    def __init__(self, records: list[dict]) -> None:
        self.records = records
        originals = [(i, r) for i, r in enumerate(records) if not r.get("derived", False)]
        positive = [(i, r) for i, r in originals if r["intervals"]]
        negative = [(i, r) for i, r in originals if not r["intervals"]]
        if not positive or not negative:
            raise ContractError("training requires original positive and negative sources")
        sessions = {r["source_session"] for _, r in positive}
        attempt_counts = Counter()
        seen_attempts = set()
        for _, record in positive:
            for attempt in record["attempt_ids"]:
                identity = (record["original_sha256"], attempt)
                if identity in seen_attempts:
                    raise ContractError("duplicate original attempt identity")
                seen_attempts.add(identity)
                attempt_counts[record["source_session"]] += 1
        raw = []
        for index, record in positive:
            for attempt, interval in zip(record["attempt_ids"], record["intervals"]):
                eligible = eligible_windows(record, interval)
                if not eligible:
                    raise ContractError("original attempt has no complete feature window")
                mass = 1 / len(sessions) / attempt_counts[record["source_session"]] / len(eligible)
                raw.extend(Slot(index, window, True, mass, (record["original_sha256"], attempt)) for window in eligible)
        stratum_sessions = defaultdict(set)
        session_windows = Counter()
        for _, record in negative:
            stratum = negative_stratum(record)
            stratum_sessions[stratum].add(record["source_session"])
            session_windows[(stratum, record["source_session"])] += len(record["ends"])
        for index, record in negative:
            stratum = negative_stratum(record)
            mass = (
                1
                / len(stratum_sessions)
                / len(stratum_sessions[stratum])
                / session_windows[(stratum, record["source_session"])]
            )
            raw.extend(Slot(index, window, False, mass) for window in range(len(record["ends"])))
        scale = len(raw) / 2
        self.slots = [Slot(s.record, s.window, s.positive, s.weight * scale, s.attempt) for s in raw]
        self.views = defaultdict(list)
        for index, record in enumerate(records):
            if not record.get("derived", False):
                continue
            if not record["intervals"] or record.get("split") != "train":
                raise ContractError("derived optimizer views must be training positives")
            for attempt, interval in zip(record["attempt_ids"], record["intervals"]):
                identity = (record["original_sha256"], attempt)
                if identity not in seen_attempts:
                    raise ContractError("derived view has no original attempt slot")
                eligible = eligible_windows(record, interval)
                if not eligible:
                    raise ContractError("derived attempt has no complete feature window")
                self.views[identity].append((index, eligible))
        self.summary = {
            "original_slots": len(self.slots),
            "positive_slots": sum(s.positive for s in self.slots),
            "negative_slots": sum(not s.positive for s in self.slots),
            "original_attempts": len(seen_attempts),
            "positive_sessions": len(sessions),
            "baseline_representations": dict(
                Counter(r.get("optimizer_baseline_representation", "continuous_source") for _, r in positive)
            ),
            "negative_strata": {
                key: {
                    "sessions": len(value),
                    "windows": sum(count for (kind, _), count in session_windows.items() if kind == key),
                }
                for key, value in sorted(stratum_sessions.items())
            },
        }
        signature = [
            [r["original_sha256"], s.window, s.positive, s.weight, s.attempt]
            for s in self.slots
            for r in [records[s.record]]
        ]
        self.identity = hashlib.sha256(json.dumps(signature, separators=(",", ":")).encode()).hexdigest()

    def epoch(self, seed: int, epoch: int, *, augmented: bool):
        """Yield (slot, chosen-record, chosen-window) using independent RNG streams."""
        order = list(range(len(self.slots)))
        random.Random(stable_seed(seed, "minibatch_order", epoch)).shuffle(order)
        views = random.Random(stable_seed(seed, "view_choice", epoch))
        for index in order:
            slot = self.slots[index]
            chosen_record, chosen_window = slot.record, slot.window
            candidates = self.views.get(slot.attempt, [])
            if augmented and slot.positive and candidates and views.random() >= SAMPLER_POLICY["clean_probability"]:
                chosen_record, eligible = views.choice(candidates)
                chosen_window = views.choice(eligible)
            yield slot, chosen_record, chosen_window
