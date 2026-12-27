from __future__ import annotations

import http.client
import http.server
import importlib.util
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROXY_PATH = REPO_ROOT / "orchestrator" / "qwen4_passthrough_proxy.py"

spec = importlib.util.spec_from_file_location("qwen4_passthrough_proxy", PROXY_PATH)
proxy_mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(proxy_mod)


class _SlotHandler(http.server.BaseHTTPRequestHandler):
    slot_label = "unset"
    seen: list[dict] = []

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"status": "ok", "loaded": True, "slot": self.slot_label}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.seen.append({
            "slot": self.slot_label,
            "method": "GET",
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "x_api_key": self.headers.get("x-api-key"),
            "custom_conn": self.headers.get("X-Hop-Secret"),
        })
        body = json.dumps({"data": [{"id": "qwen4", "slot": self.slot_label}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        cl = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(cl) if cl > 0 else b""
        self.seen.append({
            "slot": self.slot_label,
            "method": "POST",
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "x_api_key": self.headers.get("x-api-key"),
            "anthropic_version": self.headers.get("anthropic-version"),
            "anthropic_beta": self.headers.get("anthropic-beta"),
            "custom_conn": self.headers.get("X-Hop-Secret"),
            "body": raw.decode("utf-8", errors="replace"),
        })
        if self.path.startswith("/v1/messages") and "stream_sse" in raw.decode("utf-8", errors="replace"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for idx in range(3):
                evt = f"event: content_block_delta\ndata: {json.dumps({'slot': self.slot_label, 'idx': idx})}\n\n".encode()
                self.wfile.write(f"{len(evt):x}\r\n".encode("ascii") + evt + b"\r\n")
                self.wfile.flush()
                time.sleep(0.05)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        body = json.dumps({"ok": True, "slot": self.slot_label, "echo": raw.decode("utf-8", errors="replace")}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_slot(label: str, seen: list[dict]):
    cls = type(f"SlotHandler_{label}", (_SlotHandler,), {"slot_label": label, "seen": seen})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), cls)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, srv.server_address[1]


class TestPathAllowlist(unittest.TestCase):
    def test_allows_only_inference_paths_and_blocks_admin_or_traversal(self):
        self.assertEqual(proxy_mod.is_allowed_request_path("GET", "/health")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("GET", "/v1/models")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("GET", "/v1/models/qwen4")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("POST", "/v1/messages?beta=true")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("POST", "/v1/messages/count_tokens")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("POST", "/v1/chat/completions")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("POST", "/v1/responses")[:2], (True, 200))

        # Admin / non-inference endpoints must be blocked
        for method, path in [
            ("POST", "/pause"),
            ("POST", "/wake"),
            ("GET", "/status"),
            ("GET", "/metrics"),
            ("GET", "/config"),
            ("POST", "/v1/models"),
            ("GET", "/v1/messages"),
        ]:
            ok, code, _ = proxy_mod.is_allowed_request_path(method, path)
            self.assertFalse(ok, (method, path))
            self.assertEqual(code, 404)

        # Traversal and malformed targets must return 400
        for bad in ("//evil.example/v1/messages", "/v1/messages/../../pause", "/v1/models/%2e%2e/pause", "/v1/messages\r\nX-Inject: 1"):
            ok, code, _ = proxy_mod.is_allowed_request_path("POST", bad)
            self.assertFalse(ok, bad)
            self.assertEqual(code, 400)


class TestPassthroughProxyIntegration(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.seen: list[dict] = []
        self.slot_a_srv, self.slot_a_th, self.slot_a_port = _start_slot("a", self.seen)
        self.slot_b_srv, self.slot_b_th, self.slot_b_port = _start_slot("b", self.seen)

        self.cfg_path = self.root / "config.env"
        self.state_path = self.root / "orchestrator-state.json"
        self.key_path = self.root / "passthrough-client-key.txt"

        self.cfg_path.write_text(
            f'COLAB_API_KEY="upstream-secret-token"\n'
            f'COLAB_SLOT_A_PORT="{self.slot_a_port}"\n'
            f'COLAB_SLOT_B_PORT="{self.slot_b_port}"\n',
            encoding="utf-8",
        )
        self.key_path.write_text("client-passthrough-token\n", encoding="utf-8")
        self._write_state("colab", "a")

        self.proxy = proxy_mod.create_passthrough_server(
            bind_host="127.0.0.1",
            bind_port=0,
            config_path=self.cfg_path,
            state_path=self.state_path,
            client_key_path=self.key_path,
            max_body_bytes=4096,
        )
        self.proxy_port = self.proxy.server_address[1]
        self.proxy_th = threading.Thread(target=self.proxy.serve_forever, daemon=True)
        self.proxy_th.start()

    def tearDown(self):
        self.proxy.shutdown()
        self.proxy.server_close()
        self.proxy_th.join(timeout=5)
        for srv, th in ((self.slot_a_srv, self.slot_a_th), (self.slot_b_srv, self.slot_b_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5)
        self.td.cleanup()

    def _write_state(self, backend: str, slot: str | None):
        self.state_path.write_text(
            json.dumps({"active_backend": backend, "active_slot": slot, "active_colab_engine": "basalt-ada"}),
            encoding="utf-8",
        )

    def _req(self, method: str, path: str, *, headers: dict[str, str] | None = None, body: bytes | None = None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.proxy_port}{path}",
            data=body,
            headers=headers or {},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_auth_fail_closed_and_upstream_key_replacement(self):
        # Missing or wrong key -> 401
        code, _ = self._req("GET", "/v1/models")
        self.assertEqual(code, 401)
        code, _ = self._req("GET", "/v1/models", headers={"x-api-key": "wrong-key"})
        self.assertEqual(code, 401)

        # Valid x-api-key -> 200; upstream receives COLAB_API_KEY and NEVER client key; hop-by-hop Connection token stripped
        conn = http.client.HTTPConnection("127.0.0.1", self.proxy_port, timeout=5)
        try:
            payload = b'{"model":"qwen4"}'
            conn.request(
                "POST",
                "/v1/messages?beta=true",
                body=payload,
                headers={
                    "x-api-key": "client-passthrough-token",
                    "anthropic-version": "2023-06-01",
                    "anthropic-beta": "interleaved-thinking-2025-05-14",
                    "Content-Type": "application/json",
                    "Content-Length": str(len(payload)),
                    "Connection": "close, X-Hop-Secret",
                    "X-Hop-Secret": "must-not-forward",
                },
            )
            resp = conn.getresponse()
            code, raw = resp.status, resp.read()
        finally:
            conn.close()
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["slot"], "a")
        rec = self.seen[-1]
        self.assertEqual(rec["path"], "/v1/messages?beta=true")
        self.assertEqual(rec["auth"], "Bearer upstream-secret-token")
        self.assertEqual(rec["x_api_key"], "upstream-secret-token")
        self.assertEqual(rec["anthropic_version"], "2023-06-01")
        self.assertEqual(rec["anthropic_beta"], "interleaved-thinking-2025-05-14")
        self.assertIsNone(rec["custom_conn"])

        # Missing key file fails closed (401)
        os.unlink(self.key_path)
        code, _ = self._req("GET", "/v1/models", headers={"Authorization": "Bearer client-passthrough-token"})
        self.assertEqual(code, 401)

    def test_follows_slot_rotation_and_returns_503_when_not_on_colab(self):
        code, raw = self._req("GET", "/health")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["slot"], "a")

        self._write_state("colab", "b")
        code, raw = self._req("GET", "/v1/models", headers={"Authorization": "Bearer client-passthrough-token"})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["data"][0]["slot"], "b")

        self._write_state("emergency", None)
        code, _ = self._req("GET", "/v1/models", headers={"Authorization": "Bearer client-passthrough-token"})
        self.assertEqual(code, 503)
        code_h, _ = self._req("GET", "/health")
        self.assertEqual(code_h, 503)

    def test_streams_sse_chunks_incrementally_without_buffering(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.proxy_port, timeout=5)
        try:
            payload = b'{"model":"qwen4","stream_sse":true}'
            conn.request(
                "POST",
                "/v1/messages",
                body=payload,
                headers={
                    "x-api-key": "client-passthrough-token",
                    "Content-Type": "application/json",
                    "Content-Length": str(len(payload)),
                },
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.getheader("Content-Type") or "")
            arrivals = []
            chunks = []
            while True:
                data = resp.read1(4096)
                if not data:
                    break
                arrivals.append(time.monotonic())
                chunks.append(data.decode("utf-8"))
            joined = "".join(chunks)
            self.assertIn('"idx": 0', joined)
            self.assertIn('"idx": 2', joined)
            # Multiple chunks arrived incrementally over ~100ms rather than buffered until EOF
            self.assertGreaterEqual(len(arrivals), 2)
            self.assertGreaterEqual(arrivals[-1] - arrivals[0], 0.05)
        finally:
            conn.close()

    def test_handles_chunked_request_body_and_enforces_size_limit(self):
        # Chunked POST request body
        conn = http.client.HTTPConnection("127.0.0.1", self.proxy_port, timeout=5)
        try:
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Authorization", "Bearer client-passthrough-token")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()
            p1, p2 = b'{"msg":', b'"chunked"}'
            conn.send(f"{len(p1):x}\r\n".encode() + p1 + b"\r\n" + f"{len(p2):x}\r\n".encode() + p2 + b"\r\n0\r\n\r\n")
            resp = conn.getresponse()
            raw = resp.read()
            self.assertEqual(resp.status, 200)
            self.assertEqual(json.loads(raw)["echo"], '{"msg":"chunked"}')
        finally:
            conn.close()

        # Oversized body (>4096 test cap) -> 413
        code, _ = self._req(
            "POST",
            "/v1/messages",
            headers={"x-api-key": "client-passthrough-token", "Content-Type": "application/json"},
            body=b"x" * 5000,
        )
        self.assertEqual(code, 413)

        # Admin endpoint blocked with 404
        code, _ = self._req("POST", "/pause", headers={"x-api-key": "client-passthrough-token"}, body=b'{"unload":true}')
        self.assertEqual(code, 404)


if __name__ == "__main__":
    unittest.main()
