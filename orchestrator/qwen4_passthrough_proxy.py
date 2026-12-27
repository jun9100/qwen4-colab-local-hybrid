#!/usr/bin/env python3
"""Zero-translation streaming HTTP/1.1 passthrough proxy for the active Colab Basalt-Ada slot.

Reads `/srv/colab-pool/orchestrator-state.json` on every request to follow `slot-a` / `slot-b`
hot rotations automatically, forwarding allowlisted Anthropic (`/v1/messages`,
`/v1/messages/count_tokens`) and OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`)
endpoints byte-for-byte without JSON rewriting or SSE buffering.

Pure Python 3 stdlib (no third-party dependencies).
"""
from __future__ import annotations

import hmac
import http.client
import json
import os
import re
import signal
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

DEFAULT_POOL_DIR = "/srv/colab-pool"
DEFAULT_BIND_HOST = "127.0.0.1"
DEFAULT_BIND_PORT = 18087
DEFAULT_UPSTREAM_HOST = "127.0.0.1"
DEFAULT_UPSTREAM_TIMEOUT = 600.0
DEFAULT_CLIENT_TIMEOUT = 30.0
DEFAULT_MAX_CONCURRENT = 64
DEFAULT_MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_CHUNK_LINE_BYTES = 65536
MAX_TRAILER_LINES = 64
MAX_TRAILER_BYTES = 65536

HOP_BY_HOP = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
})

STRIPPED_REQ_HEADERS = HOP_BY_HOP | frozenset({
    "authorization",
    "x-api-key",
    "content-length",
    "expect",
})

STRIPPED_RESP_HEADERS = HOP_BY_HOP | frozenset({
    "content-length",
    "server",
    "date",
})

ALLOWED_POST_PATHS = frozenset({
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/chat/completions",
    "/v1/responses",
})

_SAFE_MODEL_ID_RX = re.compile(r"^[A-Za-z0-9._:@-]{1,128}$")
_ASCII_DIGITS_RX = re.compile(r"^[0-9]+$")
_HEX_DIGITS_RX = re.compile(rb"^[0-9A-Fa-f]+$")


def log(msg: str) -> None:
    print(f"[passthrough-proxy] {msg}", file=sys.stderr, flush=True)


def load_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        out[key] = val
    return out


def is_allowed_request_path(method: str, raw_target: str) -> tuple[bool, int, str]:
    """Validate request target and enforce strict inference-only path allowlist.

    Blocks Basalt admin endpoints (`/pause`, `/wake`, `/status`, `/metrics`, `/config`),
    URI fragments, control characters, and traversal paths before opening any upstream socket.
    """
    if not raw_target or not raw_target.startswith("/") or raw_target.startswith("//"):
        return False, 400, "Invalid request path"
    if "#" in raw_target or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in raw_target):
        return False, 400, "Invalid characters in request path"
    parsed = urlsplit(raw_target)
    if parsed.scheme or parsed.netloc or parsed.fragment:
        return False, 400, "Invalid URI form"
    path = parsed.path
    low_target = raw_target.lower()
    if ".." in path.split("/") or "%2e" in low_target or "%2f" in low_target:
        return False, 400, "Path traversal not allowed"

    if method == "GET":
        if path == "/health" or path == "/v1/models":
            return True, 200, ""
        if path.startswith("/v1/models/"):
            model_id = path[len("/v1/models/"):]
            if _SAFE_MODEL_ID_RX.fullmatch(model_id):
                return True, 200, ""
        return False, 404, "Endpoint not exposed by passthrough proxy"

    if method == "POST":
        if path in ALLOWED_POST_PATHS:
            return True, 200, ""
        return False, 404, "Endpoint not exposed by passthrough proxy"

    return False, 405, "Method not allowed"


def _connection_tokens(headers: Any) -> set[str]:
    tokens: set[str] = set()
    get_all = getattr(headers, "get_all", None)
    raw_vals = get_all("Connection") if callable(get_all) else ([headers.get("Connection")] if headers.get("Connection") else [])
    for val in raw_vals or []:
        if not val:
            continue
        for tok in str(val).split(","):
            cleaned = tok.strip().lower()
            if cleaned:
                tokens.add(cleaned)
    return tokens


def _read_exact(rfile: Any, length: int) -> bytes:
    if length == 0:
        return b""
    buf = bytearray()
    remaining = length
    while remaining > 0:
        chunk = rfile.read(remaining)
        if not chunk:
            raise EOFError("truncated request body")
        buf.extend(chunk)
        remaining -= len(chunk)
    return bytes(buf)


def _read_chunked_body(
    rfile: Any,
    max_bytes: int,
    *,
    max_line_bytes: int = MAX_CHUNK_LINE_BYTES,
    max_trailer_lines: int = MAX_TRAILER_LINES,
    max_trailer_bytes: int = MAX_TRAILER_BYTES,
) -> bytes:
    buf = bytearray()
    while True:
        size_line = rfile.readline(max_line_bytes + 1)
        if not size_line:
            raise EOFError("unexpected EOF reading chunk size")
        if len(size_line) > max_line_bytes or not size_line.endswith((b"\r\n", b"\n")):
            raise ValueError("chunk size line too long or unterminated")
        size_str = size_line.split(b";", 1)[0].strip()
        if not _HEX_DIGITS_RX.fullmatch(size_str):
            raise ValueError("invalid hex chunk size")
        n = int(size_str, 16)
        if n == 0:
            trailer_lines = 0
            trailer_bytes = 0
            while True:
                trailer = rfile.readline(max_line_bytes + 1)
                if not trailer:
                    raise EOFError("unexpected EOF reading chunk trailers")
                if len(trailer) > max_line_bytes or not trailer.endswith((b"\r\n", b"\n")):
                    raise ValueError("trailer line too long or unterminated")
                if trailer in (b"\r\n", b"\n"):
                    break
                trailer_lines += 1
                trailer_bytes += len(trailer)
                if trailer_lines > max_trailer_lines or trailer_bytes > max_trailer_bytes:
                    raise ValueError("too many trailer headers")
            break
        if len(buf) + n > max_bytes:
            raise OverflowError("request body exceeds limit")
        buf.extend(_read_exact(rfile, n))
        crlf = rfile.readline(4)
        if crlf not in (b"\r\n", b"\n"):
            raise ValueError("missing chunk terminator")
    return bytes(buf)


def _parse_request_framing(headers: Any) -> tuple[str, int | None, int, str]:
    """Validate RFC 9112 request body framing.

    Returns (mode, content_length, error_status, error_message) where mode is
    'none' | 'chunked' | 'length' | 'error'.
    """
    te_vals = headers.get_all("Transfer-Encoding") or []
    cl_vals = headers.get_all("Content-Length") or []

    if te_vals and cl_vals:
        return "error", None, 400, "Conflicting Transfer-Encoding and Content-Length headers"

    if te_vals:
        codings: list[str] = []
        for raw in te_vals:
            for tok in str(raw).split(","):
                cleaned = tok.strip().lower()
                if cleaned:
                    codings.append(cleaned)
        if not codings:
            return "error", None, 400, "Empty Transfer-Encoding header"
        if codings == ["chunked"]:
            return "chunked", None, 200, ""
        if "chunked" in codings:
            return "error", None, 400, "Invalid Transfer-Encoding chain"
        return "error", None, 501, "Unsupported Transfer-Encoding"

    if cl_vals:
        if len(cl_vals) != 1:
            return "error", None, 400, "Multiple Content-Length headers not allowed"
        raw_cl = str(cl_vals[0]).strip()
        if not _ASCII_DIGITS_RX.fullmatch(raw_cl) or len(raw_cl) > 20:
            return "error", None, 400, "Invalid Content-Length header"
        return "length", int(raw_cl), 200, ""

    return "none", None, 200, ""


def _format_host_header(host: str, port: int) -> str:
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


class ProxyRuntimeConfig:
    """Thread-safe stat-cached view of orchestrator config, state, and client key."""

    def __init__(
        self,
        *,
        config_path: Path,
        state_path: Path,
        client_key_path: Path,
        upstream_host: str = DEFAULT_UPSTREAM_HOST,
        upstream_timeout: float = DEFAULT_UPSTREAM_TIMEOUT,
        client_timeout: float = DEFAULT_CLIENT_TIMEOUT,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        self.config_path = config_path
        self.state_path = state_path
        self.client_key_path = client_key_path
        self.upstream_host = upstream_host
        self.upstream_timeout = float(upstream_timeout)
        self.client_timeout = float(client_timeout)
        self.max_concurrent = max(1, int(max_concurrent))
        self.max_body_bytes = int(max_body_bytes)
        self._lock = threading.Lock()
        self._cfg_cache: tuple[tuple[int, int, int, int] | None, dict[str, str]] = (None, {})
        self._key_cache: tuple[tuple[int, int, int, int] | None, str] = (None, "")

    @staticmethod
    def _stat_sig(path: Path) -> tuple[int, int, int, int] | None:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_size)
        except OSError:
            return None

    def get_config(self) -> dict[str, str]:
        sig = self._stat_sig(self.config_path)
        if sig is None:
            with self._lock:
                self._cfg_cache = (None, {})
            return {}
        with self._lock:
            if self._cfg_cache[0] == sig:
                return self._cfg_cache[1]
            try:
                parsed = load_env_file(self.config_path)
            except (OSError, UnicodeError):
                return {}
            self._cfg_cache = (sig, parsed)
            return parsed

    def get_client_key(self) -> str:
        sig = self._stat_sig(self.client_key_path)
        if sig is None:
            with self._lock:
                self._key_cache = (None, "")
            return ""
        with self._lock:
            if self._key_cache[0] == sig:
                return self._key_cache[1]
            try:
                val = self.client_key_path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError):
                return ""
            self._key_cache = (sig, val)
            return val

    def resolve_active_colab_target(self, cfg: dict[str, str]) -> tuple[int | None, dict[str, Any]]:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError):
            return None, {"backend": "unknown", "slot": None}
        if not isinstance(state, dict):
            return None, {"backend": "unknown", "slot": None}
        backend = state.get("active_backend")
        slot = state.get("active_slot")
        meta = {
            "backend": backend,
            "slot": slot,
            "engine": state.get("active_colab_engine"),
        }
        if backend != "colab" or slot not in ("a", "b"):
            return None, meta
        # Match qwen4_orchestrator.py (SLOT_A_PORT / SLOT_B_PORT), with COLAB_SLOT_* fallback
        if slot == "a":
            raw_port = (cfg.get("SLOT_A_PORT") or cfg.get("COLAB_SLOT_A_PORT") or "").strip()
            default_port = 18001
        else:
            raw_port = (cfg.get("SLOT_B_PORT") or cfg.get("COLAB_SLOT_B_PORT") or "").strip()
            default_port = 18002
        try:
            port = int(raw_port) if raw_port else default_port
        except ValueError:
            port = default_port
        if not (1 <= port <= 65535):
            return None, meta
        return port, meta


class PassthroughServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        runtime: ProxyRuntimeConfig,
    ) -> None:
        self.runtime = runtime
        self._conn_sem = threading.BoundedSemaphore(runtime.max_concurrent)
        super().__init__(server_address, handler_cls)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(blocking=False):
            try:
                request.settimeout(1.0)
                body = b'{"error":{"type":"overloaded_error","message":"Too many concurrent connections"}}'
                resp = (
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
                    b"Connection: close\r\n\r\n" + body
                )
                request.sendall(resp)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()


class PassthroughHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: PassthroughServer

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def setup(self) -> None:
        self.timeout = self.server.runtime.client_timeout
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def _send_json(self, code: int, payload: dict[str, Any], *, extra_headers: list[tuple[str, str]] | None = None) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for k, v in extra_headers or ():
            self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(raw)
        self.wfile.flush()

    def _check_auth(self) -> bool:
        expected = self.server.runtime.get_client_key()
        if not expected:
            return False
        expected_b = expected.encode("utf-8")
        x_key = (self.headers.get("x-api-key") or "").strip()
        if x_key and hmac.compare_digest(x_key.encode("utf-8"), expected_b):
            return True
        auth = (self.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
            if tok and hmac.compare_digest(tok.encode("utf-8"), expected_b):
                return True
        return False

    def _handle_health(self) -> None:
        rt = self.server.runtime
        cfg = rt.get_config()
        port, meta = rt.resolve_active_colab_target(cfg)
        if port is None:
            self._send_json(503, {"status": "unavailable", "backend": meta.get("backend"), "slot": meta.get("slot")})
            self.close_connection = True
            return
        conn = http.client.HTTPConnection(rt.upstream_host, port, timeout=min(5.0, rt.upstream_timeout))
        headers_sent = False
        try:
            hdrs = {"Host": _format_host_header(rt.upstream_host, port), "Connection": "close"}
            upstream_key = cfg.get("COLAB_API_KEY", "").strip()
            if upstream_key:
                hdrs["Authorization"] = f"Bearer {upstream_key}"
                hdrs["x-api-key"] = upstream_key
            conn.request("GET", "/health", headers=hdrs)
            resp = conn.getresponse()
            body = resp.read(65536)
            headers_sent = True
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout) as exc:
            if not headers_sent:
                log(f"health probe failed on {rt.upstream_host}:{port}: {exc}")
                try:
                    self._send_json(502, {"status": "error", "backend": meta.get("backend"), "slot": meta.get("slot")})
                except OSError:
                    pass
        except Exception as exc:
            log(f"health probe failed on {rt.upstream_host}:{port}: {exc}")
            if not headers_sent:
                try:
                    self._send_json(502, {"status": "error", "backend": meta.get("backend"), "slot": meta.get("slot")})
                except OSError:
                    pass
        finally:
            conn.close()
            self.close_connection = True

    def _forward(self, method: str) -> None:
        ok_path, err_code, err_msg = is_allowed_request_path(method, self.path)
        if not ok_path:
            self._send_json(err_code, {"error": {"type": "invalid_request_error", "message": err_msg}})
            self.close_connection = True
            return

        if method == "GET" and urlsplit(self.path).path == "/health":
            self._handle_health()
            return

        if not self._check_auth():
            self._send_json(401, {"error": {"type": "authentication_error", "message": "Invalid API key"}})
            self.close_connection = True
            return

        rt = self.server.runtime
        cfg = rt.get_config()
        port, meta = rt.resolve_active_colab_target(cfg)
        if port is None:
            self._send_json(
                503,
                {
                    "error": {
                        "type": "overloaded_error",
                        "message": f"No active Colab slot (backend={meta.get('backend')})",
                    }
                },
            )
            self.close_connection = True
            return

        mode, cl, frame_code, frame_msg = _parse_request_framing(self.headers)
        if mode == "error":
            self._send_json(frame_code, {"error": {"type": "invalid_request_error", "message": frame_msg}})
            self.close_connection = True
            return

        body: bytes | None = None
        try:
            if mode == "chunked":
                body = _read_chunked_body(self.rfile, rt.max_body_bytes)
            elif mode == "length" and cl is not None:
                if cl > rt.max_body_bytes:
                    self._send_json(413, {"error": {"type": "invalid_request_error", "message": "Payload too large"}})
                    self.close_connection = True
                    return
                body = _read_exact(self.rfile, cl)
        except OverflowError:
            self._send_json(413, {"error": {"type": "invalid_request_error", "message": "Payload too large"}})
            self.close_connection = True
            return
        except (TimeoutError, socket.timeout):
            try:
                self._send_json(408, {"error": {"type": "invalid_request_error", "message": "Request body read timed out"}})
            except OSError:
                pass
            self.close_connection = True
            return
        except Exception:
            self._send_json(400, {"error": {"type": "invalid_request_error", "message": "Malformed or truncated request body"}})
            self.close_connection = True
            return

        req_conn_tokens = _connection_tokens(self.headers)
        fwd_headers: list[tuple[str, str]] = []
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in STRIPPED_REQ_HEADERS or kl in req_conn_tokens:
                continue
            fwd_headers.append((k, v))
        if body is not None:
            fwd_headers.append(("Content-Length", str(len(body))))
        elif method == "POST":
            fwd_headers.append(("Content-Length", "0"))
        fwd_headers.append(("Host", _format_host_header(rt.upstream_host, port)))
        fwd_headers.append(("Connection", "close"))

        upstream_key = cfg.get("COLAB_API_KEY", "").strip()
        if upstream_key:
            fwd_headers.append(("Authorization", f"Bearer {upstream_key}"))
            fwd_headers.append(("x-api-key", upstream_key))

        conn = http.client.HTTPConnection(rt.upstream_host, port, timeout=rt.upstream_timeout)
        headers_sent = False
        try:
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            conn.putrequest(method, self.path, skip_host=True, skip_accept_encoding=True)
            for k, v in fwd_headers:
                conn.putheader(k, v)
            conn.endheaders(body)
            resp = conn.getresponse()

            resp_conn_tokens = _connection_tokens(resp.headers)
            resp_ct = ""
            pass_headers: list[tuple[str, str]] = []
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in STRIPPED_RESP_HEADERS or kl in resp_conn_tokens:
                    continue
                if kl == "content-type":
                    resp_ct = v
                pass_headers.append((k, v))

            no_body = resp.status in (204, 304) or (100 <= resp.status < 200)
            is_stream = (not no_body) and (
                bool(resp.chunked) or ("text/event-stream" in resp_ct.lower()) or (resp.length is None)
            )

            headers_sent = True
            self.send_response(resp.status)
            for k, v in pass_headers:
                if is_stream and k.lower() in ("cache-control", "x-accel-buffering"):
                    continue
                self.send_header(k, v)

            if no_body:
                self.send_header("Connection", "close")
                self.end_headers()
                return

            if is_stream:
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = resp.read1(4096)
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                if not resp.chunked and resp.length is not None and resp.length > 0:
                    raise EOFError("truncated upstream streaming response")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                assert resp.length is not None
                self.send_header("Content-Length", str(resp.length))
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                if not resp.chunked and resp.length is not None and resp.length > 0:
                    raise EOFError("truncated upstream response")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError) as exc:
            if not headers_sent:
                log(f"upstream forward error ({method} {urlsplit(self.path).path} -> :{port}): {exc}")
                try:
                    self._send_json(502, {"error": {"type": "api_error", "message": "Upstream backend unavailable"}})
                except OSError:
                    pass
        except Exception as exc:
            log(f"upstream forward error ({method} {urlsplit(self.path).path} -> :{port}): {exc}")
            if not headers_sent:
                try:
                    self._send_json(502, {"error": {"type": "api_error", "message": "Upstream backend unavailable"}})
                except OSError:
                    pass
        finally:
            try:
                conn.close()
            except Exception:
                pass
            self.close_connection = True

    def _method_not_allowed(self) -> None:
        self._send_json(
            405,
            {"error": {"type": "invalid_request_error", "message": "Method not allowed"}},
            extra_headers=[("Allow", "GET, POST")],
        )
        self.close_connection = True

    def do_GET(self) -> None:
        self._forward("GET")

    def do_POST(self) -> None:
        self._forward("POST")

    def do_PUT(self) -> None:
        self._method_not_allowed()

    def do_DELETE(self) -> None:
        self._method_not_allowed()

    def do_PATCH(self) -> None:
        self._method_not_allowed()

    def do_OPTIONS(self) -> None:
        self._method_not_allowed()

    def do_HEAD(self) -> None:
        self._method_not_allowed()


def create_passthrough_server(
    *,
    bind_host: str = DEFAULT_BIND_HOST,
    bind_port: int = DEFAULT_BIND_PORT,
    config_path: Path | None = None,
    state_path: Path | None = None,
    client_key_path: Path | None = None,
    upstream_host: str = DEFAULT_UPSTREAM_HOST,
    upstream_timeout: float = DEFAULT_UPSTREAM_TIMEOUT,
    client_timeout: float = DEFAULT_CLIENT_TIMEOUT,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
) -> PassthroughServer:
    pool_dir = Path(os.environ.get("QWEN4_POOL_DIR", DEFAULT_POOL_DIR))
    rt = ProxyRuntimeConfig(
        config_path=config_path or Path(os.environ.get("QWEN4_CONFIG_PATH", str(pool_dir / "config.env"))),
        state_path=state_path or Path(os.environ.get("QWEN4_STATE_PATH", str(pool_dir / "orchestrator-state.json"))),
        client_key_path=client_key_path or Path(os.environ.get("QWEN4_PASSTHROUGH_KEY_FILE", str(pool_dir / "passthrough-client-key.txt"))),
        upstream_host=upstream_host,
        upstream_timeout=upstream_timeout,
        client_timeout=client_timeout,
        max_concurrent=max_concurrent,
        max_body_bytes=max_body_bytes,
    )
    return PassthroughServer((bind_host, int(bind_port)), PassthroughHandler, rt)


def main() -> int:
    bind_host = os.environ.get("QWEN4_PASSTHROUGH_BIND", DEFAULT_BIND_HOST).strip() or DEFAULT_BIND_HOST
    bind_port = int(os.environ.get("QWEN4_PASSTHROUGH_PORT", str(DEFAULT_BIND_PORT)))
    upstream_host = os.environ.get("QWEN4_PASSTHROUGH_UPSTREAM_HOST", DEFAULT_UPSTREAM_HOST).strip() or DEFAULT_UPSTREAM_HOST
    upstream_timeout = float(os.environ.get("QWEN4_PASSTHROUGH_TIMEOUT", str(DEFAULT_UPSTREAM_TIMEOUT)))
    client_timeout = float(os.environ.get("QWEN4_PASSTHROUGH_CLIENT_TIMEOUT", str(DEFAULT_CLIENT_TIMEOUT)))
    max_concurrent = int(os.environ.get("QWEN4_PASSTHROUGH_MAX_CONCURRENT", str(DEFAULT_MAX_CONCURRENT)))
    srv = create_passthrough_server(
        bind_host=bind_host,
        bind_port=bind_port,
        upstream_host=upstream_host,
        upstream_timeout=upstream_timeout,
        client_timeout=client_timeout,
        max_concurrent=max_concurrent,
    )

    def _stop(_sig: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log(f"listening on {bind_host}:{bind_port}")
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
