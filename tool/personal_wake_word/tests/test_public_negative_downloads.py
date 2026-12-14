"""Downloads of public sources: verified before they take their name, resumable, and read by byte range."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from pathlib import Path
import tempfile
import threading
import unittest
import zipfile

from ..negative_sources.http_sources import DownloadError, RangeFile, fetch_file, http_range_reader

BLOCK = 1 << 20


class RangeServer:
    """Serves byte strings by path and honours single `Range: bytes=a-b` requests; counts bytes sent."""

    def __init__(self, payloads):
        outer = self
        self.sent = 0

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                data = payloads[self.path]
                header = self.headers.get("Range")
                if header:
                    first, _, last = header.removeprefix("bytes=").partition("-")
                    start, stop = int(first), (int(last) + 1 if last else len(data))
                    chunk = data[start:stop]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{start + len(chunk) - 1}/{len(data)}")
                else:
                    chunk = data
                    self.send_response(200)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                outer.sent += len(chunk)

            def log_message(self, *arguments):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class DownloadTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.body = bytes(range(256)) * 400
        self.server = RangeServer({"/body": self.body})
        self.addCleanup(self.server.close)

    def test_a_file_is_stored_under_its_name_with_its_digest(self):
        destination = self.root / "nested" / "body.bin"
        digest = fetch_file(f"{self.server.url}/body", destination, hashlib.sha256(self.body).hexdigest())
        self.assertEqual((destination.read_bytes(), digest), (self.body, hashlib.sha256(self.body).hexdigest()))
        self.assertFalse(destination.with_name("body.bin.partial").exists())

    def test_a_digest_mismatch_leaves_no_file_under_the_final_or_the_partial_name(self):
        destination = self.root / "body.bin"
        with self.assertRaisesRegex(DownloadError, "^download_digest_mismatch$"):
            fetch_file(f"{self.server.url}/body", destination, "0" * 64)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_an_interrupted_download_resumes_from_the_partial_file(self):
        destination = self.root / "body.bin"
        destination.with_name("body.bin.partial").write_bytes(self.body[:30000])
        fetch_file(f"{self.server.url}/body", destination, hashlib.sha256(self.body).hexdigest())
        self.assertEqual(destination.read_bytes(), self.body)
        self.assertEqual(self.server.sent, len(self.body) - 30000)

    def test_an_existing_file_is_verified_and_not_fetched_again(self):
        destination = self.root / "body.bin"
        destination.write_bytes(self.body)
        fetch_file(f"{self.server.url}/body", destination, hashlib.sha256(self.body).hexdigest())
        self.assertEqual(self.server.sent, 0)
        with self.assertRaisesRegex(DownloadError, "^existing_file_digest_mismatch$"):
            fetch_file(f"{self.server.url}/body", destination, "0" * 64)


class RangeFileTest(unittest.TestCase):
    def test_a_zip_member_is_read_without_fetching_the_whole_archive(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
            archive.writestr("small.txt", b"needle")
            for index in range(3):
                archive.writestr(f"large-{index}.bin", bytes([index]) * (2 * BLOCK))
        data = buffer.getvalue()
        server = RangeServer({"/archive.zip": data})
        self.addCleanup(server.close)
        read_range, size = http_range_reader(f"{server.url}/archive.zip")
        self.assertEqual(size, len(data))
        with zipfile.ZipFile(RangeFile(read_range, size)) as archive:
            self.assertEqual(archive.read("small.txt"), b"needle")
            self.assertEqual(archive.read("large-1.bin")[:3], bytes([1]) * 3)
        # The small member and the directory need two blocks, one large member three more: under 3/4 of the 6 MiB.
        self.assertLess(server.sent, len(data) * 3 // 4)


if __name__ == "__main__":
    unittest.main()
