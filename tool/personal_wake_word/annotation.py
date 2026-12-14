"""Private loopback phrase review with source-bound, immutable label evidence."""

from __future__ import annotations

import argparse
import array
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import threading
from urllib.parse import urlsplit
import wave

from contract import ContractError
from prepared_runtime.document_schema import has_schema, schema_fields
from evaluation import SAMPLE_RATE, full_phrase_mask, STEP_SAMPLES
from segmentation import propose_intervals
from prepared_runtime import private_destination

REVIEW_SCHEMA = "spc-reviewed-phrases"
DRAFT_SCHEMA = "spc-phrase-review-draft"
INPUT_SCHEMA = "spc-annotation-inputs"
MAX_BODY_BYTES = 512 * 1024
MAX_ATTEMPTS = 2000
STATUSES = {"proposed", "accepted", "rejected", "uncertain"}
ASSET = Path(__file__).with_name("annotation_ui.html")


class RangeNotSatisfiable(ValueError):
    """A requested HTTP byte range cannot be served from the current file."""

    def __init__(self, size: int):
        self.size = size


def parse_single_byte_range(value: str | None, size: int) -> tuple[int, int] | None:
    """Parse one RFC 9110 bytes range, or return None when no range was requested."""
    if value is None:
        return None
    if size <= 0:
        raise RangeNotSatisfiable(size)
    raw = value.strip()
    if not raw.startswith("bytes="):
        raise RangeNotSatisfiable(size)
    spec = raw.removeprefix("bytes=")
    if "," in spec or spec.count("-") != 1:
        raise RangeNotSatisfiable(size)
    start_text, end_text = spec.split("-", 1)
    if start_text:
        if not start_text.isascii() or not start_text.isdecimal():
            raise RangeNotSatisfiable(size)
        start = int(start_text)
        if start >= size:
            raise RangeNotSatisfiable(size)
        if not end_text:
            return start, size - 1
        if not end_text.isascii() or not end_text.isdecimal():
            raise RangeNotSatisfiable(size)
        end = min(int(end_text), size - 1)
        if end < start:
            raise RangeNotSatisfiable(size)
        return start, end
    if not end_text.isascii() or not end_text.isdecimal():
        raise RangeNotSatisfiable(size)
    suffix_size = int(end_text)
    if suffix_size == 0:
        raise RangeNotSatisfiable(size)
    return max(size - suffix_size, 0), size - 1


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def require_private(path: Path) -> Path:
    """Check ignored, untracked storage outside any .git directory."""
    try:
        return private_destination.require_private_destination(path)
    except private_destination.PrivateDestinationRefused as refusal:
        if refusal.reason == private_destination.INSIDE_GIT_DIRECTORY:
            raise ContractError("review files must not be inside a .git directory") from None
        raise ContractError("review file is not ignored and untracked") from None


def read_source(path: Path) -> tuple[dict, array.array]:
    """Read canonical PCM and public-in-UI identity without exposing its pathname."""
    with wave.open(str(path), "rb") as source:
        if (
            source.getnchannels(),
            source.getsampwidth(),
            source.getframerate(),
            source.getcomptype(),
        ) != (1, 2, SAMPLE_RATE, "NONE"):
            raise ContractError("review input must be mono 16 kHz PCM16 WAV")
        count = source.getnframes()
        raw = source.readframes(count)
    if not count or len(raw) != count * 2:
        raise ContractError("review input is empty or incomplete")
    values = array.array("h", raw)
    if sys.byteorder != "little":
        values.byteswap()
    return {
        "wav_sha256": digest(path),
        "pcm_sha256": hashlib.sha256(raw).hexdigest(),
        "sample_rate": SAMPLE_RATE,
        "sample_count": count,
    }, values


def validate_attempts(attempts, count: int, *, complete: bool) -> list[dict]:
    if not isinstance(attempts, list) or len(attempts) > MAX_ATTEMPTS:
        raise ContractError("invalid phrase review attempt list")
    result, identifiers, accepted = [], set(), []
    for attempt in attempts:
        if not isinstance(attempt, dict):
            raise ContractError("invalid phrase review attempt")
        identifier = attempt.get("attempt_id")
        if (
            not isinstance(identifier, str)
            or not re.fullmatch(r"attempt-[a-zA-Z0-9-]{1,80}", identifier)
            or identifier in identifiers
        ):
            raise ContractError("review attempts need distinct stable identifiers")
        identifiers.add(identifier)
        start, end = attempt.get("start_sample"), attempt.get("end_sample")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= count
        ):
            raise ContractError("review boundaries are outside the canonical source")
        status = attempt.get("status")
        if status not in STATUSES:
            raise ContractError("invalid phrase review status")
        reason = attempt.get("reason", "")
        if not isinstance(reason, str) or len(reason) > 500:
            raise ContractError("invalid review reason")
        if complete and (
            status in {"proposed", "uncertain"} or attempt.get("reviewed") is not True
        ):
            raise ContractError(
                "every attempt needs an explicit accepted or rejected review"
            )
        if complete and status == "rejected" and not reason.strip():
            raise ContractError("rejected attempts require a reason")
        if status == "accepted":
            accepted.append((start, end))
            endpoint = ((end + STEP_SAMPLES - 1) // STEP_SAMPLES) * STEP_SAMPLES
            if complete and (
                endpoint > count or not full_phrase_mask([endpoint], [(start, end)])[0]
            ):
                raise ContractError(
                    "a true phrase has no full scoring window; review or reject with a reason"
                )
        result.append(dict(attempt))
    accepted.sort()
    if any(left[1] > right[0] for left, right in zip(accepted, accepted[1:])):
        raise ContractError("accepted phrase intervals overlap")
    return sorted(result, key=lambda row: (row["start_sample"], row["attempt_id"]))


def accepted_phrases(attempts: list[dict]) -> list[dict]:
    return [
        {
            "attempt_id": row["attempt_id"],
            "start_sample": row["start_sample"],
            "end_sample": row["end_sample"],
            "label": "hey_spotify_full_phrase",
        }
        for row in attempts
        if row["status"] == "accepted"
    ]


def validate_review_for_entry(entry: dict, sample_count: int, *, path_policy=None) -> list[tuple[int, int]]:
    """Validate real original labels against the exact saved listening-review artifact."""
    reference = entry.get("annotation_review")
    path = entry.get("_review_path")
    if not isinstance(reference, dict) or not isinstance(path, Path):
        raise ContractError(
            "real positive labels require source-bound listening review"
        )
    input_guard = path_policy.input if path_policy is not None else require_private
    path = input_guard(path)
    if not path.is_file() or digest(path) != reference.get("sha256"):
        raise ContractError("listening review identity mismatch")
    review = json.loads(path.read_text(encoding="utf-8"))
    if (
        not has_schema(review, REVIEW_SCHEMA)
        or review.get("session_review_complete") is not True
        or not isinstance(review.get("reviewer"), str)
        or not review["reviewer"].strip()
        or not review.get("reviewed_at")
        or not review.get("tool_identity")
    ):
        raise ContractError("listening review is incomplete")
    identity, _ = read_source(input_guard(entry["_path"]))
    if identity != review.get("source") or sample_count != identity["sample_count"]:
        raise ContractError("listening review does not describe these source samples")
    if entry.get("sha256") != identity["wav_sha256"]:
        raise ContractError("listening review source hash mismatch")
    attempts = validate_attempts(review.get("attempts"), sample_count, complete=True)
    if (
        entry.get("role") != "positive_verified"
        or entry.get("phrase_boundaries_verified") is not True
        or entry.get("phrases") != accepted_phrases(attempts)
        or not entry.get("phrases")
    ):
        raise ContractError("positive labels differ from the reviewed full phrases")
    return [(row["start_sample"], row["end_sample"]) for row in entry["phrases"]]


class ReviewStore:
    """Own a small fixed input allowlist and persist only private review artifacts."""

    def __init__(self, inputs: Path, output: Path):
        require_private(inputs)
        self.output = require_private(output)
        data = json.loads(inputs.read_text(encoding="utf-8"))
        if (
            not has_schema(data, INPUT_SCHEMA)
            or not isinstance(data.get("files"), list)
            or not data["files"]
        ):
            raise ContractError("invalid annotation input locator")
        self.sources = {}
        self.lock = threading.RLock()
        self.output.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(data["files"], 1):
            path = require_private(Path(row["audio_path"]))
            identity, values = read_source(path)
            identifier = f"source-{index:04d}"
            stride = max(1, math.ceil(len(values) / 1400))
            waveform = [
                [
                    min(values[start : start + stride]) / 32768,
                    max(values[start : start + stride]) / 32768,
                ]
                for start in range(0, len(values), stride)
            ]
            self.sources[identifier] = {
                "path": path,
                "identity": identity,
                "entry": dict(row.get("entry", {})),
                "label": f"Recording {index}",
                "waveform": waveform,
                "proposals": propose_intervals(values),
            }

    def _source(self, identifier: str) -> dict:
        if identifier not in self.sources:
            raise ContractError("unknown review source")
        source = self.sources[identifier]
        if digest(source["path"]) != source["identity"]["wav_sha256"]:
            raise ContractError("source changed after the review opened")
        return source

    def _draft_path(self, identifier: str) -> Path:
        source = self._source(identifier)
        return self.output / f"{source['identity']['wav_sha256']}.draft.json"

    def draft(self, identifier: str) -> dict:
        source = self._source(identifier)
        path = self._draft_path(identifier)
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            if (
                not has_schema(value, DRAFT_SCHEMA)
                or value.get("source") != source["identity"]
            ):
                raise ContractError("saved review draft does not match this source")
            validate_attempts(
                value.get("attempts"),
                source["identity"]["sample_count"],
                complete=False,
            )
            return value
        attempts = []
        for index, (start, end) in enumerate(source["proposals"], 1):
            attempts.append(
                {
                    "attempt_id": f"attempt-{index:04d}",
                    "start_sample": start,
                    "end_sample": end,
                    "proposal_start": start,
                    "proposal_end": end,
                    "status": "proposed",
                    "reviewed": False,
                    "reason": "",
                }
            )
        return {
            **schema_fields(DRAFT_SCHEMA),
            "source": source["identity"],
            "attempts": attempts,
            "session_review_complete": False,
            "reviewer": "owner",
            "exported": False,
            "revision": 0,
        }

    def view(self, identifier: str) -> dict:
        with self.lock:
            source = self._source(identifier)
            draft = self.draft(identifier)
            return {
                "id": identifier,
                "label": source["label"],
                "sample_rate": SAMPLE_RATE,
                "sample_count": source["identity"]["sample_count"],
                "waveform": source["waveform"],
                "draft": {
                    key: value for key, value in draft.items() if key != "source"
                },
            }

    def save(self, identifier: str, payload: dict) -> dict:
        with self.lock:
            source = self._source(identifier)
            previous = self.draft(identifier)
            if previous.get("exported"):
                raise ContractError(
                    "review is already exported; start a new explicit review version"
                )
            revision = payload.get("revision")
            if type(revision) is not int or revision != previous.get("revision", 0):
                raise ContractError(
                    "review draft changed in another request; reload before editing"
                )
            reviewer = payload.get("reviewer", "owner")
            if (
                not isinstance(reviewer, str)
                or not reviewer.strip()
                or len(reviewer) > 120
            ):
                raise ContractError("reviewer identifier is required")
            complete = payload.get("session_review_complete")
            if type(complete) is not bool:
                raise ContractError("complete-session review must be explicit")
            attempts = validate_attempts(
                payload.get("attempts"),
                source["identity"]["sample_count"],
                complete=False,
            )
            previous_ids = {row["attempt_id"] for row in previous["attempts"]}
            if not previous_ids.issubset({row["attempt_id"] for row in attempts}):
                raise ContractError(
                    "preserve rejected attempts instead of silently deleting them"
                )
            draft = {
                **schema_fields(DRAFT_SCHEMA),
                "source": source["identity"],
                "attempts": attempts,
                "reviewer": reviewer.strip(),
                "session_review_complete": complete,
                "updated_at": now(),
                "exported": False,
                "revision": revision + 1,
            }
            self._write_draft(identifier, draft)
            return draft

    def _write_draft(self, identifier: str, draft: dict) -> None:
        path = require_private(self._draft_path(identifier))
        temporary = require_private(path.with_suffix(".partial"))
        temporary.write_text(json.dumps(draft, indent=2), encoding="utf-8")
        temporary.replace(path)

    def export(self, identifier: str, *, revision: int | None = None) -> dict:
        with self.lock:
            source = self._source(identifier)
            draft = self.draft(identifier)
            if revision is not None and revision != draft.get("revision", 0):
                raise ContractError("review draft changed before finish; reload it")
            if (
                draft.get("exported")
                or draft.get("session_review_complete") is not True
            ):
                raise ContractError(
                    "confirm the full session review before exporting once"
                )
            attempts = validate_attempts(
                draft["attempts"], source["identity"]["sample_count"], complete=True
            )
            tool_identity = {
                path.name: digest(path)
                for path in (
                    Path(__file__),
                    ASSET,
                    Path(__file__).with_name("segmentation.py"),
                )
            }
            reviewed = {
                **schema_fields(REVIEW_SCHEMA),
                "source": source["identity"],
                "attempts": attempts,
                "session_review_complete": True,
                "reviewer": draft["reviewer"],
                "reviewed_at": now(),
                "tool_identity": tool_identity,
            }
            encoded = (json.dumps(reviewed, sort_keys=True, indent=2) + "\n").encode(
                "utf-8"
            )
            identity = hashlib.sha256(encoded).hexdigest()
            path = require_private(self.output / f"{identity}.review.json")
            with path.open("xb") as destination:
                destination.write(encoded)
            draft["exported"] = True
            draft["review_sha256"] = identity
            draft["review_filename"] = path.name
            self._write_draft(identifier, draft)
            return {
                "accepted": sum(row["status"] == "accepted" for row in attempts),
                "rejected": sum(row["status"] == "rejected" for row in attempts),
                "exported": True,
            }


def make_server(store: ReviewStore, port: int = 0) -> ThreadingHTTPServer:
    """Serve a fixed private allowlist; never expose a filesystem traversal API."""
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(
            self,
            status: int,
            body: bytes,
            content_type: str = "application/json",
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; connect-src 'self'; media-src 'self' blob:; "
                "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def reply_audio(self, path: Path) -> None:
            size = path.stat().st_size
            byte_range = parse_single_byte_range(self.headers.get("Range"), size)
            headers = {"Accept-Ranges": "bytes"}
            if byte_range is None:
                with path.open("rb") as source:
                    data = source.read()
                return self.reply(200, data, "audio/wav", headers)
            start, end = byte_range
            length = end - start + 1
            with path.open("rb") as source:
                source.seek(start)
                data = source.read(length)
            if len(data) != length:
                raise OSError("audio file changed during range response")
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            return self.reply(206, data, "audio/wav", headers)

        def allowed_path(self) -> str:
            expected_host = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != expected_host:
                raise ContractError("review request host rejected")
            origin = self.headers.get("Origin")
            if origin is not None and origin != "http://" + expected_host:
                raise ContractError("review request origin rejected")
            prefix = f"/{token}/"
            path = urlsplit(self.path).path
            if not path.startswith(prefix):
                raise ContractError("review access token rejected")
            return path[len(prefix) :]

        def do_GET(self):
            try:
                path = self.allowed_path()
                if path in {"", "index.html"}:
                    return self.reply(
                        200, ASSET.read_bytes(), "text/html; charset=utf-8"
                    )
                if path == "api/sources":
                    items = [
                        {"id": identifier, "label": value["label"]}
                        for identifier, value in store.sources.items()
                    ]
                    return self.reply(200, json.dumps(items).encode())
                parts = path.split("/")
                if len(parts) == 3 and parts[:2] == ["api", "source"]:
                    return self.reply(200, json.dumps(store.view(parts[2])).encode())
                if len(parts) == 2 and parts[0] == "audio":
                    return self.reply_audio(store._source(parts[1])["path"])
                self.reply(404, b'{"error":"unknown review endpoint"}')
            except RangeNotSatisfiable as error:
                self.reply(
                    416,
                    b"",
                    extra_headers={
                        "Accept-Ranges": "bytes",
                        "Content-Range": f"bytes */{error.size}",
                    },
                )
            except (ContractError, ValueError, OSError, KeyError):
                self.reply(400, b'{"error":"review request rejected"}')

        def do_POST(self):
            try:
                path = self.allowed_path()
                if (
                    self.headers.get("Origin")
                    != f"http://127.0.0.1:{self.server.server_port}"
                ):
                    raise ContractError("review writes require same-origin requests")
                if self.headers.get(
                    "Content-Type"
                ) != "application/json" or self.headers.get("Transfer-Encoding"):
                    raise ContractError("review writes require bounded JSON")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ContractError("review request body limit")
                self.connection.settimeout(10)
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ContractError("invalid review write payload")
                parts = path.split("/")
                if len(parts) != 3 or parts[0] != "api":
                    raise ContractError("unknown review write endpoint")
                if parts[1] == "save":
                    saved = store.save(parts[2], payload)
                    result = {"saved": True, "revision": saved["revision"]}
                elif parts[1] == "export":
                    if type(payload.get("revision")) is not int:
                        raise ContractError(
                            "finishing requires the current saved draft revision"
                        )
                    result = store.export(parts[2], revision=payload["revision"])
                else:
                    raise ContractError("unknown review action")
                self.reply(200, json.dumps(result).encode())
            except ContractError as error:
                self.reply(400, json.dumps({"error": str(error)}).encode())
            except (ValueError, OSError, KeyError, TypeError):
                self.reply(400, b'{"error":"review write rejected"}')

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.review_url = f"http://127.0.0.1:{server.server_port}/{token}/"
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    store = ReviewStore(args.inputs, args.output_dir)
    server = make_server(store, args.port)
    ready = {
        "url": server.review_url,
        "sources": len(store.sources),
        "pid": os.getpid(),
    }
    if args.ready_file:
        destination = require_private(args.ready_file)
        with destination.open("x", encoding="utf-8") as output:
            json.dump(ready, output)
    print(
        json.dumps({"status": "review_server_ready", "sources": len(store.sources)}),
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print(
            json.dumps({"status": "stopped", "reason": "local review setup failed"}),
            file=sys.stderr,
        )
        raise SystemExit(2)
