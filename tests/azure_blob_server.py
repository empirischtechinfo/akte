"""A small in-memory Azure Blob Storage server for the tests.

The tests run the real azure-storage-blob SDK against it, as they would against Azurite,
so they check akte's SDK calls too. It knows only the REST calls that akte makes: list,
put (in one request or in blocks), get (with ranges), head and delete. It doesn't check
SharedKey signatures, but it refuses a SAS token whose signature it wasn't given.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit
from xml.etree import ElementTree
from xml.sax.saxutils import escape

ACCOUNT = "devstoreaccount1"
# Azurite's published development key: it only works on emulators.
ACCOUNT_KEY = "Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw=="
MESSAGES = {
    "AuthenticationFailed": "Server failed to authenticate the request.",
    "AuthorizationPermissionMismatch": "This request is not authorized to perform this operation using this permission.",
    "BlobAlreadyExists": "The specified blob already exists.",
    "BlobNotFound": "The specified blob does not exist.",
    "ContainerAlreadyExists": "The specified container already exists.",
    "ContainerNotFound": "The specified container does not exist.",
    "InvalidRange": "The range specified is invalid for the current size of the resource.",
    "UnsupportedQueryParameter": "The test server doesn't support this request.",
}


@dataclass
class Blob:
    data: bytes
    content_type: str
    etag: str
    modified: str


class BlobServer:
    """Use it as a context manager. `url` is the account's blob endpoint."""

    def __init__(self) -> None:
        self.containers: dict[str, dict[str, Blob]] = {}
        self.blocks: dict[tuple[str, str], dict[str, bytes]] = {}
        self.sas_signatures: set[str] = set()  # if any: refuse every other SAS signature
        self.requests: list[str] = []  # "METHOD path?query", for the tests to look at
        self._lock = threading.Lock()
        self._etag = 0
        self._http = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._http.daemon_threads = True
        self._thread = threading.Thread(target=self._http.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._http.server_address[1]}/{ACCOUNT}"

    def connection_string(self) -> str:
        return f"DefaultEndpointsProtocol=http;AccountName={ACCOUNT};AccountKey={ACCOUNT_KEY};BlobEndpoint={self.url};"

    def __enter__(self) -> BlobServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._http.shutdown()
        self._http.server_close()

    # -- one request -------------------------------------------------------------------

    def handle(self, req: BaseHTTPRequestHandler, method: str) -> None:
        parts = urlsplit(req.path)
        query = {k: v[0] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}
        body = _read_body(req) if method == "PUT" else b""
        self.requests.append(f"{method} {req.path}")
        segments = parts.path.lstrip("/").split("/", 2)
        container = unquote(segments[1]) if len(segments) > 1 else ""
        blob = unquote(segments[2]) if len(segments) > 2 else ""
        refused = self._refusal(req, method, query)
        if refused:
            status, headers, payload = _error(403, refused)
        else:
            with self._lock:
                status, headers, payload = self._route(method, container, blob, query, req.headers, body)
        req.send_response(status)
        for name, value in headers.items():
            req.send_header(name, value)
        req.send_header("x-ms-request-id", "test")
        if "Content-Length" not in headers:
            req.send_header("Content-Length", str(len(payload)))
        req.end_headers()
        if method != "HEAD":
            req.wfile.write(payload)

    def _refusal(self, req: BaseHTTPRequestHandler, method: str, query: dict[str, str]) -> str | None:
        """The error code that Azure sends for a request it refuses, or None."""
        if "sig" not in query:
            return None if req.headers.get("Authorization") else "AuthenticationFailed"
        if self.sas_signatures and query["sig"] not in self.sas_signatures:
            return "AuthenticationFailed"
        # A SAS token lists its rights in sp: r(ead), w(rite), d(elete), l(ist), ...
        needed = "l" if query.get("comp") == "list" else {"GET": "r", "HEAD": "r", "PUT": "w", "DELETE": "d"}[method]
        return None if needed in query.get("sp", "") else "AuthorizationPermissionMismatch"

    def _route(self, method, container, blob, query, headers, body):
        if query.get("restype") == "container":
            if query.get("comp") == "list" and method == "GET":
                return self._list(container, query)
            if method == "PUT" and "comp" not in query:
                if container in self.containers:
                    return _error(409, "ContainerAlreadyExists")
                self.containers[container] = {}
                return 201, self._stamp(), b""
            if method in ("GET", "HEAD") and "comp" not in query:
                return (200, self._stamp(), b"") if container in self.containers else _error(404, "ContainerNotFound")
            return _error(400, "UnsupportedQueryParameter")
        if container not in self.containers:
            return _error(404, "ContainerNotFound")
        blobs = self.containers[container]
        comp = query.get("comp")
        if method == "PUT" and comp == "block":
            self.blocks.setdefault((container, blob), {})[query["blockid"]] = body
            return 201, {}, b""
        if method == "PUT" and comp == "blocklist":
            staged = self.blocks.pop((container, blob), {})
            data = b"".join(staged[element.text or ""] for element in ElementTree.fromstring(body))
            return self._put(blobs, blob, data, headers)
        if method == "PUT" and comp is None:
            return self._put(blobs, blob, body, headers)
        if method in ("GET", "HEAD") and comp is None:
            return self._get(blobs, blob, headers)
        if method == "DELETE" and comp is None:
            if blobs.pop(blob, None) is None:
                return _error(404, "BlobNotFound")
            return 202, {}, b""
        return _error(400, "UnsupportedQueryParameter")

    def _stamp(self) -> dict[str, str]:
        self._etag += 1
        return {"ETag": f'"0x{self._etag:X}"', "Last-Modified": formatdate(usegmt=True)}

    def _put(self, blobs, name, data, headers):
        if headers.get("If-None-Match") == "*" and name in blobs:
            return _error(409, "BlobAlreadyExists")
        stamp = self._stamp()
        content_type = headers.get("x-ms-blob-content-type") or "application/octet-stream"
        blobs[name] = Blob(data, content_type, stamp["ETag"], stamp["Last-Modified"])
        return 201, {**stamp, "x-ms-request-server-encrypted": "true"}, b""

    def _get(self, blobs, name, headers):
        if name not in blobs:
            return _error(404, "BlobNotFound")
        blob = blobs[name]
        size = len(blob.data)
        found = {
            "ETag": blob.etag,
            "Last-Modified": blob.modified,
            "Content-Type": blob.content_type,
            "x-ms-blob-type": "BlockBlob",
            "x-ms-creation-time": blob.modified,
            "x-ms-lease-state": "available",
            "x-ms-lease-status": "unlocked",
            "Accept-Ranges": "bytes",
        }
        wanted = headers.get("x-ms-range") or headers.get("Range")
        if not wanted:
            return 200, {**found, "Content-Length": str(size)}, blob.data
        start_text, _, end_text = wanted.removeprefix("bytes=").partition("-")
        start = int(start_text)
        if start >= size:
            return _error(416, "InvalidRange")
        end = min(int(end_text) if end_text else size - 1, size - 1)
        piece = blob.data[start : end + 1]
        return 206, {**found, "Content-Length": str(len(piece)), "Content-Range": f"bytes {start}-{end}/{size}"}, piece

    def _list(self, container, query):
        if container not in self.containers:
            return _error(404, "ContainerNotFound")
        prefix, delimiter = query.get("prefix", ""), query.get("delimiter", "")
        entries: dict[str, Blob | None] = {}  # name -> blob, or None for a prefix
        for name, blob in self.containers[container].items():
            if not name.startswith(prefix):
                continue
            rest = name[len(prefix) :]
            if delimiter and delimiter in rest:
                entries[prefix + rest.split(delimiter, 1)[0] + delimiter] = None
            else:
                entries[name] = blob
        names = sorted(n for n in entries if n >= query.get("marker", ""))
        page_size = int(query.get("maxresults") or 5000)
        page, rest = names[:page_size], names[page_size:]
        items = []
        for name in page:
            blob = entries[name]
            if blob is None:
                items.append(f"<BlobPrefix><Name>{escape(name)}</Name></BlobPrefix>")
            else:
                items.append(
                    f"<Blob><Name>{escape(name)}</Name><Properties>"
                    f"<Creation-Time>{blob.modified}</Creation-Time><Last-Modified>{blob.modified}</Last-Modified>"
                    f"<Etag>{escape(blob.etag)}</Etag><Content-Length>{len(blob.data)}</Content-Length>"
                    f"<Content-Type>{escape(blob.content_type)}</Content-Type><BlobType>BlockBlob</BlobType>"
                    "<LeaseStatus>unlocked</LeaseStatus><LeaseState>available</LeaseState>"
                    "</Properties></Blob>"
                )
        xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<EnumerationResults ServiceEndpoint="{escape(self.url)}/" ContainerName="{escape(container)}">'
            + (f"<Prefix>{escape(prefix)}</Prefix>" if prefix else "")
            + (f"<MaxResults>{page_size}</MaxResults>" if "maxresults" in query else "")
            + (f"<Delimiter>{escape(delimiter)}</Delimiter>" if delimiter else "")
            + "<Blobs>" + "".join(items) + "</Blobs>"
            + (f"<NextMarker>{escape(rest[0])}</NextMarker>" if rest else "<NextMarker />")
            + "</EnumerationResults>"
        )
        return 200, {"Content-Type": "application/xml"}, xml.encode()


def _read_body(req: BaseHTTPRequestHandler) -> bytes:
    if req.headers.get("Transfer-Encoding", "").lower() == "chunked":
        chunks = []
        while True:
            size = int(req.rfile.readline().split(b";")[0].strip(), 16)
            if size == 0:
                req.rfile.readline()
                return b"".join(chunks)
            chunks.append(req.rfile.read(size))
            req.rfile.readline()
    return req.rfile.read(int(req.headers.get("Content-Length") or 0))


def _error(status: int, code: str) -> tuple[int, dict[str, str], bytes]:
    body = (
        '<?xml version="1.0" encoding="utf-8"?>'
        f"<Error><Code>{code}</Code><Message>{MESSAGES[code]}</Message></Error>"
    ).encode()
    return status, {"x-ms-error-code": code, "Content-Type": "application/xml"}, body


def _handler(server: BlobServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            server.handle(self, "GET")

        def do_HEAD(self) -> None:
            server.handle(self, "HEAD")

        def do_PUT(self) -> None:
            server.handle(self, "PUT")

        def do_DELETE(self) -> None:
            server.handle(self, "DELETE")

    return Handler
