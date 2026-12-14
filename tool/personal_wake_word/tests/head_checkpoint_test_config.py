"""Checkpoint member-byte boundaries derived from the independent head fixture."""

from io import BytesIO
import json
from math import prod

import numpy as np

from .head_profile_test_config import DTYPE, INPUT_SHAPE, OUTPUT_SHAPE, SHARED_MEMBERS, WEIGHT_SHAPES


def _npy_header_bytes(dtype, shape):
    stream = BytesIO()
    np.lib.format.write_array_header_1_0(stream, {"descr": np.dtype(dtype).str,
                                                 "fortran_order": False, "shape": tuple(shape)})
    return len(stream.getvalue())


def _declared_checkpoint_bytes():
    document = SHARED_MEMBERS
    identity = {"schema": document["cache_schema"], "classifier_profile_sha256": "a" * 64,
                "feature_cache_key": "b" * 64, "input_shape": INPUT_SHAPE,
                "output_shape": OUTPUT_SHAPE, "dtype": DTYPE}
    metadata = json.dumps({"schema": document["checkpoint_schema"], "identity": identity,
                           "purpose": document["artifact_purpose"]}, sort_keys=True)
    metadata_dtype = np.dtype(f"<U{len(metadata)}")
    metadata_bytes = _npy_header_bytes(metadata_dtype, ()) + metadata_dtype.itemsize
    return metadata_bytes + sum(_npy_header_bytes(DTYPE, shape) + prod(shape) * np.dtype(DTYPE).itemsize
                                for shape in WEIGHT_SHAPES)


DECLARED_BYTES = _declared_checkpoint_bytes()
EXTRA_MEMBER = {"name": "unconsumed.bin", "value": "A", "count": 65536}
CHECKPOINT_SIZE_CASES = (
    {"name": "below-cap.npz", "cap": DECLARED_BYTES + 1, "expected_declared_bytes": DECLARED_BYTES,
     "accepted": True, "include_extra_member": False},
    {"name": "exact-cap.npz", "cap": DECLARED_BYTES, "expected_declared_bytes": DECLARED_BYTES,
     "accepted": True, "include_extra_member": False},
    {"name": "over-cap.npz", "cap": DECLARED_BYTES - 1, "expected_declared_bytes": DECLARED_BYTES,
     "accepted": False, "include_extra_member": False},
    {"name": "extra-compressed-member.npz", "cap": DECLARED_BYTES,
     "expected_declared_bytes": DECLARED_BYTES + EXTRA_MEMBER["count"], "accepted": False,
     "include_extra_member": True},
)
