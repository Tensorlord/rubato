"""Wall-clock time of rendering: the mix of each row and each transform of its channel chain.

The times measure one run. They go into the render report only: no row record, identity or file whose bytes are
compared holds them.

A row's mix time is what `runtime.render_item` takes for a row over a background or in the clean context, without the
channel step and without preparing sources; a row prepared as it is has no mix. A transform's time is its own call. No
time includes source or material preparation, which depends on what a worker still holds in its cache.
"""
from collections import defaultdict
from contextlib import contextmanager
from statistics import mean
import time
from types import SimpleNamespace

# The fact by which a transform says how many samples it changed; one that changed none did no work on the row.
ACTING_FACT = "limited_samples"


class RowTiming:
    """The times one rendering of one row takes, filled in while it renders."""

    def __init__(self):
        self.preparation_seconds = 0.0
        self.mix_seconds = None
        self.channel_seconds = None
        # `(kind, seconds, facts)` of every transform that ran, in chain order.
        self.transforms = []

    @contextmanager
    def preparing(self):
        """Count the block as source preparation."""
        begun = time.perf_counter()
        try:
            yield
        finally:
            self.preparation_seconds += time.perf_counter() - begun

    @contextmanager
    def span(self):
        """Yield an object that holds, after the block, its `seconds` without the source preparation inside it."""
        measured = SimpleNamespace(seconds=None)
        prepared, begun = self.preparation_seconds, time.perf_counter()
        yield measured
        measured.seconds = time.perf_counter() - begun - (self.preparation_seconds - prepared)


def _milliseconds(seconds):
    return round(1000 * seconds, 3)


def _spread(seconds):
    return {"rows": len(seconds), "mean_ms": _milliseconds(mean(seconds)) if seconds else None,
            "max_ms": _milliseconds(max(seconds)) if seconds else None}


def _against_mix(entries, mix_mean):
    """The time of one kind over `(seconds, mix seconds or None)` of some rows, set against the mix both ways: the mean
    over the mean mix of a row, and the rows on which the kind took longer than that row's own mix."""
    spread = _spread([seconds for seconds, _ in entries])
    with_mix = [(seconds, mix) for seconds, mix in entries if mix is not None]
    spread["mean_over_mix_mean"] = (round(mean(seconds for seconds, _ in entries) / mix_mean, 3)
                                    if entries and mix_mean else None)
    spread["rows_with_a_mix"] = len(with_mix)
    spread["rows_over_their_own_mix"] = sum(seconds > mix for seconds, mix in with_mix)
    return spread


def timing_report(rows, workers):
    """The times of the `RowTiming`s of `rows`, rendered by `workers` threads.

    With more than one worker a time includes waiting for the others, so times are compared between kinds, and with
    the mix, in a pass of one worker.

    Per transform kind: `per_applying_row` counts the rows whose chain ran the kind (a row that runs it twice counts
    its sum); `per_transform_row` spreads the kind's whole time over every row that went through a chain; and
    `per_acting_row`, for a kind that states how many samples it changed, counts only the rows where it changed some.
    """
    mixes = [row.mix_seconds for row in rows if row.mix_seconds is not None]
    mix_mean = mean(mixes) if mixes else None
    transform_rows = [row for row in rows if row.transforms]
    applying, acting, reporting = defaultdict(list), defaultdict(list), set()
    for row in transform_rows:
        spent, acted = defaultdict(float), set()
        for kind, seconds, facts in row.transforms:
            spent[kind] += seconds
            if ACTING_FACT in facts:
                reporting.add(kind)
                if facts[ACTING_FACT]:
                    acted.add(kind)
        for kind, seconds in spent.items():
            applying[kind].append((seconds, row.mix_seconds))
            if kind in acted:
                acting[kind].append((seconds, row.mix_seconds))
    kinds = {}
    for kind, entries in sorted(applying.items()):
        average = sum(seconds for seconds, _ in entries) / len(transform_rows)
        kinds[kind] = {"per_applying_row": _against_mix(entries, mix_mean),
                       "per_transform_row": {"rows": len(transform_rows), "mean_ms": _milliseconds(average),
                                             "mean_over_mix_mean": round(average / mix_mean, 3) if mix_mean else None}}
        if kind in reporting:
            kinds[kind]["per_acting_row"] = _against_mix(acting[kind], mix_mean)
    return {"workers": workers, "rows": len(rows), "mix_per_row": _spread(mixes),
            "source_preparation_per_row": _spread([row.preparation_seconds for row in rows]),
            "channel_step_per_row": _spread([row.channel_seconds for row in rows if row.channel_seconds is not None]),
            "transform_kinds": kinds}
