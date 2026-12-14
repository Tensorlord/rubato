"""Layout of the per-hop feature store: which hop vectors a row stores.

A row's array holds the 96-value embedding of each native hop (step), float32, in step order, one
vector per step and nothing else. The window that ends at step `i` is the vectors of steps
`i - frames + 1 .. i`, with zero rows for steps before the first one (the frontend's history starts
as zeros). A row stores the contiguous steps from the earliest vector any of its eligible windows
needs to the last eligible step, so no vector is stored twice and no window is stored at all.
"""

import io

import numpy as np

from .feature_identity import HOP_STORAGE_PROJECTION, STORAGE_PROJECTION
from .intake.profile import IntakeError, require

HOP_DTYPE = np.dtype(np.float32)
# Longest `.npy` header read when an array's layout is checked; a header of a two-dimensional float32 array is 128 bytes.
MAXIMUM_HEADER_BYTES = 1024
LAYOUT_MEMBERS = frozenset({"projection", "dtype", "hop_dimensions", "window_hops"})


def stored_hop_range(indices, frames):
    """The stored steps of a row as `(first, stop)`: `array[j]` is the vector of step `first + j`.

    `indices` are the steps at which the row's eligible windows end (the row plan's `indices`).
    """
    require(len(indices) > 0 and frames > 0, "hop_layout_row")
    return max(0, min(indices) - (frames - 1)), max(indices) + 1


def stored_hop_bytes(indices, frames, dimensions):
    """Payload bytes of a row's array (without the `.npy` header)."""
    first, stop = stored_hop_range(indices, frames)
    return (stop - first) * dimensions * HOP_DTYPE.itemsize


def row_hops(prepared_windows, indices, frames):
    """The per-hop vectors a row stores, from the frontend's windows of the whole row.

    Window `k` of the frontend ends with the vector of step `k`, so its last row is that vector.
    """
    first, stop = stored_hop_range(indices, frames)
    require(stop <= len(prepared_windows), "hop_layout_row")
    return np.ascontiguousarray(prepared_windows[first:stop, -1, :], dtype=HOP_DTYPE)


def store_layout(profile):
    """The layout description the extraction handoff carries for the store."""
    return {"projection": HOP_STORAGE_PROJECTION, "dtype": HOP_DTYPE.name,
            "hop_dimensions": profile.dimensions, "window_hops": profile.frames}


def stored_hop_shape(indices, frames, dimensions):
    """Shape of a row's array: one vector per stored step."""
    first, stop = stored_hop_range(indices, frames)
    return stop - first, dimensions


def assemble_window(hops, indices, frames, position, destination):
    """Write the window of the row's `position`-th eligible window into `destination` (`frames` x dimensions).

    `hops` is that row's own array, so no step of another row can enter the window: the steps read are
    `step - frames + 1 .. step` of the row, and a step outside the stored range is refused. The steps before
    the row's first step are the frontend's zero history. Only the one window is copied; nothing larger than
    a window is held.
    """
    first, stop = stored_hop_range(indices, frames)
    require(len(hops) == stop - first and 0 <= position < len(indices), "hop_layout_window")
    step = indices[position]
    start = step - (frames - 1)
    lead = max(0, -start)
    require(start + lead >= first and step < stop and destination.shape == (frames, hops.shape[1]),
            "hop_layout_window")
    destination[:lead] = 0
    destination[lead:] = hops[start + lead - first:step + 1 - first]


# ---------------------------------------------------------------- the layout a document declares

def declared_layout(origin, reason):
    """The per-hop layout an origin block declares, or None for the packed-window layout.

    The storage projection that the origin names (it is part of every cache key) decides which layout
    the store has. A per-hop store states its layout next to it as `store_layout`; a packed-window store
    states none. Any other projection, a per-hop store without its layout, a layout beside the other
    projection or a layout of another shape is refused with `reason`.
    """
    projection = _member(origin, "receipt_identity", "implementation", "storage_projection")
    layout = origin.get("store_layout") if isinstance(origin, dict) else None
    if projection == STORAGE_PROJECTION:
        require(layout is None, reason)
        return None
    require(projection == HOP_STORAGE_PROJECTION and isinstance(layout, dict) and set(layout) == LAYOUT_MEMBERS
            and layout["projection"] == projection and layout["dtype"] == HOP_DTYPE.name
            and all(type(layout[name]) is int and layout[name] > 0 for name in ("hop_dimensions", "window_hops")),
            reason)
    return dict(layout)


def _member(document, *path):
    for name in path:
        document = document.get(name) if isinstance(document, dict) else None
    return document


def layout_description(layout):
    """What a document states about the layout of its store: the per-hop layout, or the packed projection."""
    return dict(layout) if layout is not None else {"projection": STORAGE_PROJECTION}


def require_profile_layout(layout, profile, reason):
    """A per-hop layout is the profile's window of its embedding vectors; anything else is refused with `reason`."""
    require(layout is None or layout == store_layout(profile), reason)


def stored_array_bytes(indices, frames, dimensions):
    """Exact size of a row's `.npy` file: the header numpy writes for its shape, then the float32 payload."""
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {
        "descr": np.lib.format.dtype_to_descr(HOP_DTYPE), "fortran_order": False,
        "shape": stored_hop_shape(indices, frames, dimensions)})
    return header.tell() + stored_hop_bytes(indices, frames, dimensions)


def require_row_array_sizes(layout, rows, reason):
    """Each row of a per-hop store pins an array of exactly the size its eligible windows need."""
    if layout is None:
        return
    for row in rows:
        require(row["array"]["bytes"] == stored_array_bytes(row["indices"], layout["window_hops"],
                                                            layout["hop_dimensions"]), reason)


def array_header(path):
    """`(shape, dtype, fortran_order)` of an `.npy` file from its header alone; anything unreadable is refused."""
    try:
        with open(path, "rb") as stream:
            version = np.lib.format.read_magic(stream)
            require(version in ((1, 0), (2, 0)), "hop_layout_array")
            reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                      else np.lib.format.read_array_header_2_0)
            shape, fortran_order, dtype = reader(stream, max_header_size=MAXIMUM_HEADER_BYTES)
    except (OSError, ValueError, EOFError) as error:
        raise IntakeError("hop_layout_array") from error
    return shape, dtype, fortran_order


def require_array_layout(layout, path, indices, reason):
    """A stored array of a per-hop store has one float32 vector per stored step of its row, in C order."""
    if layout is None:
        return
    shape, dtype, fortran_order = array_header(path)
    require(shape == stored_hop_shape(indices, layout["window_hops"], layout["hop_dimensions"])
            and dtype == HOP_DTYPE and not fortran_order, reason)
