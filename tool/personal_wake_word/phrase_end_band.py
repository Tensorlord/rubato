"""The phrase-end band of the personal sampler and the phrase spans it is drawn from.

A positive row's windows count only from its phrase end to the profile's positive-window cap after it
(`positive_window_cap_samples`). A negative row that speaks a phrase, such as a near-miss
text, has its most confusable windows in the same band of its own phrase: `end <= t <= end + cap` for a window
ending at sample `t`. Without the option the sampler draws a window uniformly over all of a record's stored
windows. With `phrase_end_band_shares` in the sampler (negative kind to share), a draw that lands on a record of
a listed kind takes a window of that band with the kind's share as probability, and otherwise one of the
record's other windows, each uniformly. The rule of the category and record choices, and of the window of an
unlisted kind, is unchanged, and a sampler without the option draws exactly as before. A band row's draw takes one
more number from the epoch's single stream, so from the first such draw on every later draw of the same seed, of any
kind, differs from the draw without the option: the option changes the distribution of the draws, and a run with it
is not paired draw for draw with a run without it.

The phrase span of a row is a row attribute of the render manifest (`attributes.foreground_span`, the
`[first, end)` sample of the phrase in the rendered file); the issued index does not carry it. `spans` writes
a phrase spans document from the producer manifest and the issued index, bound to the manifest by the sha256
of its bytes, which the index and the run configuration state as the producer manifest. The run configuration
binds the document by path and sha256 (`phrase_spans`); the route then states each band row's band as a
half-open range of positions in its stored windows (`phrase_end_band` of the row plan).

    python -B -m tool.personal_wake_word.phrase_end_band spans --manifest MANIFEST --index INDEX --output FILE
"""

import argparse
from bisect import bisect_left, bisect_right
import hashlib
import json
import math
from pathlib import Path
import sys

from .document_kinds import PHRASE_SPANS, has_kind, write_kind
from .intake.profile import IntakeError, parse_metadata, require

SHARES_MEMBER = "phrase_end_band_shares"
# The run configuration's `draw.window_choice` under the setting (`uniform_eligible` without it).
WINDOW_CHOICE = "phrase_end_band_share_then_uniform"
ROW_MEMBER = "phrase_end_band"
CONFIG_MEMBER = "phrase_spans"
DOCUMENT_MEMBERS = {"kind", "version", "producer_manifest_sha256", "spans"}
DOCUMENT_REASON = "phrase_spans_document"
MANIFEST_BINDING_REASON = "phrase_spans_manifest_binding"
UNKNOWN_ROW_REASON = "phrase_spans_row_unknown"
MISSING_SPAN_REASON = "sampler_phrase_span_missing"
EMPTY_BAND_REASON = "sampler_phrase_end_band_empty"
PROFILE_REASON = "sampler_phrase_end_band_profile"
ROWS_REASON = "sampler_phrase_end_band_rows"
NEGATIVE_LABEL = 0
EXIT_REFUSED = 2


def _hash(value):
    return type(value) is str and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def validate_band_shares(sampler, reason):
    """The optional shares: listed categories of the sampler, each a number strictly between 0 and 1.

    A share of 1 would never draw the rest of a record's windows, a share of 0 is the option absent.
    """
    shares = sampler.get(SHARES_MEMBER)
    if shares is None:
        return None
    categories = sampler.get("negative_category_masses")
    # A run configuration is read through read-only dict views, which are not `dict` itself.
    require(isinstance(shares, dict) and bool(shares) and isinstance(categories, dict)
            and set(shares) <= set(categories)
            and all(type(value) in (int, float) and math.isfinite(value) and 0 < value < 1
                    for value in shares.values()), reason)
    return shares


def band_probabilities(sampler):
    """Per listed kind, the band's share of that category's draws and of all draws."""
    shares = sampler.get(SHARES_MEMBER)
    if shares is None:
        return {}
    total = sampler["positive_mass"] + sampler["negative_mass"]
    masses = sampler["negative_category_masses"]
    return {"phrase_end_band_probabilities": {
        kind: {"of_category": share, "of_all_draws": share * masses[kind] / total} for kind, share in shares.items()}}


def validate_phrase_spans(document):
    """Closed members, the registered kind and version, the manifest hash and `[start, end)` spans; returns it."""
    require(type(document) is dict and set(document) == DOCUMENT_MEMBERS and has_kind(document, PHRASE_SPANS)
            and _hash(document["producer_manifest_sha256"]) and isinstance(document["spans"], dict),
            DOCUMENT_REASON)
    for row_id, span in document["spans"].items():
        require(type(row_id) is str and bool(row_id.strip()) and type(span) is list and len(span) == 2
                and all(type(value) is int for value in span) and 0 <= span[0] < span[1], DOCUMENT_REASON)
    return document


def phrase_spans_document(manifest, manifest_sha256, index):
    """The span of every negative row of the index whose manifest item states one.

    A negative without a span (a background alone, a row planned before row attributes existed) is left out;
    the sampler refuses it only if its kind draws from the band.
    """
    require(type(index) is dict and type(index.get("admission")) is dict
            and index["admission"].get("manifest_sha256") == manifest_sha256, MANIFEST_BINDING_REASON)
    require(type(manifest) is dict and type(manifest.get("selection")) is dict
            and type(manifest["selection"].get("items")) is list, DOCUMENT_REASON)
    items = {item["id"]: item for item in manifest["selection"]["items"]}
    spans = {}
    for row in index["rows"]:
        if row["label"] != NEGATIVE_LABEL:
            continue
        item = items.get(row["id"])
        require(item is not None, UNKNOWN_ROW_REASON)
        span = (item.get("attributes") or {}).get("foreground_span")
        if span is not None:
            spans[row["id"]] = list(span)
    return validate_phrase_spans(write_kind({"producer_manifest_sha256": manifest_sha256, "spans": spans},
                                            PHRASE_SPANS))


def band_range(eligible_ends, span, cap):
    """Half-open positions `[first, stop)` of the stored windows that end in `end .. end + cap` (both included)."""
    end = span[1]
    return bisect_left(eligible_ends, end), bisect_right(eligible_ends, end + cap)


def apply_phrase_end_band(row_plans, sampler, spans, profile, reason):
    """Give every row plan of a listed kind its band; `spans` maps row ids to `[start, end)`.

    Fails closed: a listed-kind row without a span, a band with no window or with every window of the row, and a
    profile without a positive-window cap (the band's width) are refused. Returns the row plans.
    """
    shares = validate_band_shares(sampler, reason)
    if shares is None:
        return row_plans
    cap = profile.positive_window_cap
    require(cap is not None, PROFILE_REASON)
    for plan in row_plans:
        if plan["label"] != NEGATIVE_LABEL or plan["group"].get("negative_kind") not in shares:
            continue
        span = spans.get(plan["id"])
        require(span is not None, MISSING_SPAN_REASON)
        ends = plan["eligible_ends"]
        require(all(earlier < later for earlier, later in zip(ends, ends[1:])), EMPTY_BAND_REASON)
        first, stop = band_range(ends, span, cap)
        require(0 < stop - first < len(ends), EMPTY_BAND_REASON)
        plan[ROW_MEMBER] = [first, stop]
    return row_plans


def require_band_rows(sampler, row_plans):
    """Exactly the negatives of a listed kind state a band: what `choose_window` needs, checked before drawing.

    A row plan's `group` is read only when the sampler lists kinds (which needs categories): the draws without the
    option, as of an uncategorised sampler, need no `group` (`class_balance.draw_strata`).
    """
    shares = sampler.get(SHARES_MEMBER) or {}
    for plan in row_plans:
        listed = (bool(shares) and plan["label"] == NEGATIVE_LABEL
                  and plan["group"].get("negative_kind") in shares)
        require(listed == (ROW_MEMBER in plan), ROWS_REASON)


def choose_window(generator, row, shares):
    """Position of the drawn window among the row's stored windows.

    A row without a band takes one uniform integer, the draw of the sampler without the option. A band row takes
    one uniform number against its kind's share, then a uniform position inside the band or among the others.
    """
    band = row.get(ROW_MEMBER)
    if band is None:
        return int(generator.integers(len(row["eligible_ends"])))
    first, stop = band
    width = stop - first
    if generator.random() < shares[row["group"]["negative_kind"]]:
        return first + int(generator.integers(width))
    position = int(generator.integers(len(row["eligible_ends"]) - width))
    return position if position < first else position + width


def _read_bounded(path, limit):
    resolved = Path(path)
    require(resolved.is_file() and resolved.stat().st_size <= limit, DOCUMENT_REASON)
    data = resolved.read_bytes()
    return parse_metadata(data, limit), hashlib.sha256(data).hexdigest()


def write_phrase_spans(manifest_path, index_path, output):
    """Write the document for this manifest and index into a new file; returns a summary."""
    # The route's bounds; imported here because the training route imports this module.
    from .training_sample import MAXIMUM_PRODUCER_MANIFEST_BYTES, SAMPLE_MAXIMUM_METADATA_BYTES

    manifest, manifest_sha256 = _read_bounded(manifest_path, MAXIMUM_PRODUCER_MANIFEST_BYTES)
    index, _ = _read_bounded(index_path, SAMPLE_MAXIMUM_METADATA_BYTES)
    document = phrase_spans_document(manifest, manifest_sha256, index)
    del manifest
    data = (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    with Path(output).open("xb") as stream:
        stream.write(data)
    return {"output": str(output), "sha256": hashlib.sha256(data).hexdigest(), "rows": len(document["spans"]),
            "producer_manifest_sha256": manifest_sha256}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="phrase_end_band", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    spans = commands.add_parser("spans", help="write the phrase spans document of an issued index")
    spans.add_argument("--manifest", type=Path, required=True, help="the producer (render) manifest of the index")
    spans.add_argument("--index", type=Path, required=True, help="the issued index (index.json of the dataset)")
    spans.add_argument("--output", type=Path, required=True, help="new file")
    arguments = parser.parse_args(argv)
    try:
        result = write_phrase_spans(arguments.manifest, arguments.index, arguments.output)
    except (IntakeError, OSError) as error:
        print(f"phrase spans refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
