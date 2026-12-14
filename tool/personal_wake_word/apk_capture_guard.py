"""Check that an APK holds no wake-stream capture code.

The capture of the wake stream exists only in the Android debug source set. A release or profile APK
must contain none of its classes or strings. This reads the APK as a zip and searches every
``classes*.dex`` for the markers of the capture implementation; the no-op object that release builds
keep for the shared call sites is named differently on purpose and does not match.

    python -m tool.personal_wake_word.apk_capture_guard <release.apk>
    python -m tool.personal_wake_word.apk_capture_guard --require-markers <debug.apk>

``--require-markers`` is the positive control: it succeeds only when the markers are present, so a
guard that has gone blind (a renamed class, an obfuscated debug build) is noticed.
"""

import argparse
from pathlib import Path
import sys
import zipfile

# Class-name prefix of the debug implementation, the private directory it writes, and a sidecar field.
MARKERS = (b"WakeStreamCapture", b"wake_stream_capture", b"pcm_sha256")


def is_dex(entry_name):
    return "/" not in entry_name and entry_name.startswith("classes") and entry_name.endswith(".dex")


def markers_in(apk_path):
    """Map each dex entry holding a marker to the markers found in it."""
    found = {}
    with zipfile.ZipFile(apk_path) as apk:
        dex_entries = [name for name in apk.namelist() if is_dex(name)]
        if not dex_entries:
            raise ValueError(f"{apk_path} has no classes*.dex entry; it is not an APK this guard can judge")
        for name in dex_entries:
            data = apk.read(name)
            present = [marker.decode() for marker in MARKERS if marker in data]
            if present:
                found[name] = present
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("apk", type=Path)
    parser.add_argument("--require-markers", action="store_true",
                        help="succeed only when the markers are present (for the debug APK)")
    arguments = parser.parse_args(argv)
    try:
        found = markers_in(arguments.apk)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for entry, present in found.items():
        print(f"{entry}: {', '.join(present)}")
    if arguments.require_markers:
        if not found:
            print("error: no capture marker found; the guard cannot tell a clean APK from a changed one", file=sys.stderr)
            return 1
        print("capture markers present, as expected for a debug APK")
        return 0
    if found:
        print("error: the APK contains wake-stream capture code", file=sys.stderr)
        return 1
    print("no wake-stream capture marker in any classes*.dex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
