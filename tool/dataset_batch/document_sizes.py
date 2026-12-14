"""The size of the documents of a composed set, projected before anything is rendered.

A set that grows by extension passes the bounds of the documents that describe it (the producer manifest, the index, the
registry, the extraction handoff, the identity records, the records of the issued reader) at some number of rows. The plan
projects each document at the rows the extended set will have and refuses, before a row is rendered, one that would pass
its bound (`extension_size_bound: <document> <size> > <bound>`). The bounds are the readers' own constants, imported from the
modules that enforce them; the bytes a row adds to each document are measured on a set of 28,649 rows and are estimates, so
a projection within a few per cent of its bound is a warning to read the report, not a measurement.

The projection of the manifest starts from the size of the base's manifest, which is known; the other documents do not
exist for the base at this stage and start from the rows.

The host's memory is projected too (`project_memory`): `prepare` parses the composed manifest and runs the registry twice, the
extraction parses it beside the frontend's runtime. At the bound of a gibibyte (about 65,000 rows) the extraction needs about
9 GB, which a host with 5 GB free pages or fails on after the render. The configured margin (`extends.host_memory_bytes`, the
memory the host can give one stage) refuses early; without it the report only states the projection.
"""
from .custody import require

# Bytes one row adds to a document, measured on the 28,649 rows of the first channel dataset and on the rows an extension adds
# (a new row's manifest entry is larger: more members are recorded on it). Features are the mapped bytes of the arrays.
MANIFEST_BYTES_PER_NEW_ROW = 15_283
INDEX_BYTES_PER_ROW = 2_784
REGISTRY_BYTES_PER_ROW = 1_673
HANDOFF_BYTES_PER_ROW = 2_880
IDENTITY_BYTES_PER_ROW = 699
FEATURE_BYTES_PER_ROW = 40_000
# Peak host memory of a stage a row of the composed set adds, measured before an extension run: `prepare` about
# 3 GB at 35,594 rows (the parsed base manifest is 37 kB a row, held beside the part's, a deep copy and the canonical bytes);
# the extraction 3.9 GB at 28,649 rows and 4.5 to 5 GB at 35,594 beside the TensorFlow runtime. Upper figures, rounded up.
MEMORY_BYTES_PER_ROW = {"prepare": 85_000, "extraction": 140_000}


def document_bounds():
    """`{document: (bytes a row adds or None for the manifest, bound)}` with the bounds of the readers; `records` counts rows."""
    from tool.personal_wake_word import issued_training, training_sample
    metadata = training_sample.SAMPLE_MAXIMUM_METADATA_BYTES
    return {"manifest": (None, training_sample.MAXIMUM_PRODUCER_MANIFEST_BYTES),
            "index": (INDEX_BYTES_PER_ROW, metadata), "registry": (REGISTRY_BYTES_PER_ROW, metadata),
            "handoff": (HANDOFF_BYTES_PER_ROW, metadata),
            "identities": (IDENTITY_BYTES_PER_ROW, issued_training.MAXIMUM_IDENTITY_BYTES),
            "features": (FEATURE_BYTES_PER_ROW, issued_training.MAXIMUM_MAPPED_BYTES),
            "records": (1, issued_training.MAXIMUM_IDENTITY_RECORDS)}


def project_sizes(base_rows, base_manifest_bytes, delta_rows):
    """The projected documents of the extended set: `[{document, rows, bytes, bound, headroom_rows}]`; refuses one over its bound.

    `base_manifest_bytes` is the size of the base's manifest (its parts' together); `headroom_rows` is how many more rows
    the document takes before its bound, at the bytes a row adds.
    """
    rows = base_rows + delta_rows
    report = []
    for name, (per_row, bound) in document_bounds().items():
        size = base_manifest_bytes + delta_rows * MANIFEST_BYTES_PER_NEW_ROW if per_row is None else rows * per_row
        per_row = MANIFEST_BYTES_PER_NEW_ROW if per_row is None else per_row
        report.append({"document": name, "rows": rows, "bytes": size, "bound": bound,
                       "headroom_rows": max(0, (bound - size) // per_row)})
    for entry in report:
        require(entry["bytes"] <= entry["bound"],
                "extension_size_bound: %s %d > %d" % (entry["document"], entry["bytes"], entry["bound"]))
    return report


def project_memory(rows, host_memory_bytes=None):
    """The projected peak host memory of each stage that holds the composed set: `{rows, limit, stages: [{stage, bytes}]}`.

    With `host_memory_bytes` (the member `extends.host_memory_bytes`) a stage over it is refused, before anything is rendered,
    as `extension_size_bound: host_memory.<stage> <bytes> > <margin>`; without it the projection is only reported.
    """
    stages = [{"stage": stage, "bytes": rows * per_row} for stage, per_row in MEMORY_BYTES_PER_ROW.items()]
    if host_memory_bytes is not None:
        for entry in stages:
            require(entry["bytes"] <= host_memory_bytes,
                    "extension_size_bound: host_memory.%s %d > %d" % (entry["stage"], entry["bytes"], host_memory_bytes))
    return {"rows": rows, "limit": host_memory_bytes, "stages": stages}
