"""Extract the stored windows of development-gate streams with a GPU frontend session.

The TRAIN store route (`store_producer.py`) admits TRAIN rows only: the intake refuses any other split
(`row_train_preparation_only`, `occasion_reserved_split`), and that refusal is not loosened for this route.
The development gate does not need receipts or an issued index. It needs the windows of each development
stream, from a fresh frontend, at the steps the phone scores, in the grammar `development_gate` reads
(`float32[n, frames, dimensions]` `.npy`). This module writes exactly those, one array per planned stream,
through the same frontend session and under the same qualification as the TRAIN store: it refuses a session
whose kind is not a declared GPU kind, and a qualification result for another profile, models or runtime or
above the profile's budget. The arrays carry no TRAIN receipt, so no issued route can take them.

The plan is the `development-gate-material` document written by
`python -m tool.personal_wake_word.development_gate_material plan`.
"""

from pathlib import Path
import shutil
import time

import numpy as np

from ..development_gate_material import stream_pcm, stream_step_indices
from ..intake.profile import require
from .gpu_embedding import require_declarable_kind
from .qualification import validate_result
from .store_producer import refuse_publishable_destination

# Progress is reported for the first stream, then every this many (cadence of a log, not a policy).
PROGRESS_EVERY_STREAMS = 8


def extract_development_store(material, profile, gpu, qualification_result, *, store, observer=None):
    """Write one array per stream of `material` into the new directory `store`; returns a summary.

    `qualification_result` is the parsed result document of `feature_extraction qualify`. A failed
    extraction removes the directory it created, so a store is either complete or absent.
    """
    kind = require_declarable_kind(profile, gpu.kind)
    qualification = validate_result(qualification_result, profile, gpu.runtime_identity)
    require(qualification["backend_kind"] == kind, "gpu_qualification_kind")
    store = Path(store)
    refuse_publishable_destination(store)
    require(not store.exists(), "development_store_not_fresh")
    streams = [stream for entry in material["sets"] for stream in entry["streams"]]
    store.mkdir(parents=True)
    windows_written = hops = 0
    started = time.perf_counter()
    try:
        for position, stream in enumerate(streams, start=1):
            samples = stream_pcm(stream)
            received = gpu.new_stream().consume([samples])
            indices = stream_step_indices(stream, profile)
            require(received.complete_hops == len(samples) // profile.hop and len(indices) == stream["windows"],
                    "development_store_hops")
            features = received.windows[indices]
            require(features.dtype == np.float32 and bool(np.isfinite(features).all()), "development_store_features")
            with (store / stream["array"]).open("xb") as target:
                np.save(target, features, allow_pickle=False)
            windows_written += len(indices)
            hops += received.complete_hops
            if observer is not None and (position == 1 or position % PROGRESS_EVERY_STREAMS == 0
                                         or position == len(streams)):
                observer({"streams": position, "total": len(streams), "hops": hops,
                          "elapsed_seconds": time.perf_counter() - started})
    except BaseException:
        shutil.rmtree(store, ignore_errors=True)
        raise
    seconds = time.perf_counter() - started
    return {"backend_kind": kind, "streams": len(streams), "windows": windows_written, "frontend_hops": hops,
            "seconds": seconds, "seconds_per_hop": seconds / hops if hops else None, "store": str(store)}
