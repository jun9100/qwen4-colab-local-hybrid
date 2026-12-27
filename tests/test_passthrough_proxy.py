from __future__ import annotations

import http.client
import http.server
import importlib.util
import json
import os
import socket
import struct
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
        text = raw.decode("utf-8", errors="replace")
        self.seen.append({
            "slot": self.slot_label,
            "method": "POST",
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "x_api_key": self.headers.get("x-api-key"),
            "expect": self.headers.get("Expect"),
            "anthropic_version": self.headers.get("anthropic-version"),
            "anthropic_betas": self.headers.get_all("anthropic-beta") or [],
            "content_length": self.headers.get("Content-Length"),
            "custom_conn": self.headers.get("X-Hop-Secret"),
            "body": text,
        })
        if "slow_hold" in text:
            time.sleep(0.35)
        if "truncate_stream" in text:
            # Fixed-length SSE response that drops mid-body before Content-Length is fulfilled
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", "500")
            self.end_headers()
            self.wfile.write(b"data: partial\n\n")
            self.wfile.flush()
            self.close_connection = True
            return
        if self.path.startswith("/v1/messages") and "stream_sse" in text:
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
        body = json.dumps({"ok": True, "slot": self.slot_label, "echo": text}).encode()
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


def _raw_http_exchange(port: int, raw_request: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(raw_request)
        chunks = []
        while True:
            part = s.recv(4096)
            if not part:
                break
            chunks.append(part)
        return b"".join(chunks)


class TestPathAllowlist(unittest.TestCase):
    def test_allows_only_inference_paths_and_blocks_admin_fragments_and_traversal(self):
        self.assertEqual(proxy_mod.is_allowed_request_path("GET", "/health")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("GET", "/v1/models")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("GET", "/v1/models/qwen4")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("POST", "/v1/messages?beta=true")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("POST", "/v1/messages/count_tokens")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("POST", "/v1/chat/completions")[:2], (True, 200))
        self.assertEqual(proxy_mod.is_allowed_request_path("POST", "/v1/responses")[:2], (True, 200))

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

        for bad in (
            "//evil.example/v1/messages",
            "/v1/messages/../../pause",
            "/v1/models/%2e%2e/pause",
            "/v1/messages#frag",
            "/v1/messages?a=1\x01b",
            "/v1/messages\r\nX-Inject: 1",
        ):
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

        # Use canonical SLOT_A_PORT / SLOT_B_PORT matching qwen4_orchestrator.py
        self.cfg_path.write_text(
            f'COLAB_API_KEY="upstream-secret-token"\n'
            f'SLOT_A_PORT="{self.slot_a_port}"\n'
            f'SLOT_B_PORT="{self.slot_b_port}"\n',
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
            client_timeout=5.0,
            max_concurrent=2,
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

    def test_auth_fail_closed_headers_expect_and_non_ascii_key(self):
        # Missing or wrong key -> 401
        code, _ = self._req("GET", "/v1/models")
        self.assertEqual(code, 401)
        code, _ = self._req("GET", "/v1/models", headers={"x-api-key": "wrong-key"})
        self.assertEqual(code, 401)

        # Non-ASCII bytes in x-api-key must return clean 401 (never TypeError crash)
        resp_non_ascii = _raw_http_exchange(
            self.proxy_port,
            b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: \xff\xfe\r\nConnection: close\r\n\r\n",
        )
        self.assertTrue(resp_non_ascii.startswith(b"HTTP/1.1 401 "), resp_non_ascii[:80])

        # Valid request: strips Expect & Connection-listed hop header, preserves repeated headers, swaps auth key
        payload = b'{"model":"qwen4"}'
        raw_req = (
            b"POST /v1/messages?beta=true HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"x-api-key: client-passthrough-token\r\n"
            b"anthropic-version: 2023-06-01\r\n"
            b"anthropic-beta: interleaved-thinking-2025-05-14\r\n"
            b"anthropic-beta: prompt-caching-2024-07-31\r\n"
            b"Expect: 100-continue\r\n"
            b"Connection: close, X-Hop-Secret\r\n"
            b"X-Hop-Secret: must-not-forward\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: " + str(len(payload)).encode("ascii") + b"\r\n\r\n" + payload
        )
        raw_resp = _raw_http_exchange(self.proxy_port, raw_req)
        self.assertIn(b"200 OK", raw_resp)
        rec = self.seen[-1]
        self.assertEqual(rec["path"], "/v1/messages?beta=true")
        self.assertEqual(rec["auth"], "Bearer upstream-secret-token")
        self.assertEqual(rec["x_api_key"], "upstream-secret-token")
        self.assertIsNone(rec["expect"])
        self.assertIsNone(rec["custom_conn"])
        self.assertEqual(
            rec["anthropic_betas"],
            ["interleaved-thinking-2025-05-14", "prompt-caching-2024-07-31"],
        )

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

    def test_streams_sse_chunks_incrementally_and_detects_truncation(self):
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
            self.assertGreaterEqual(len(arrivals), 2)
            self.assertGreaterEqual(arrivals[-1] - arrivals[0], 0.05)
        finally:
            conn.close()

        # Truncated fixed-length SSE upstream must NOT emit terminating chunk 0\r\n\r\n
        payload_t = b'{"model":"qwen4","truncate_stream":true}'
        raw_t = _raw_http_exchange(
            self.proxy_port,
            (
                b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"x-api-key: client-passthrough-token\r\nContent-Type: application/json\r\n"
                b"Content-Length: " + str(len(payload_t)).encode("ascii") + b"\r\nConnection: close\r\n\r\n" + payload_t
            ),
        )
        self.assertIn(b"data: partial", raw_t)
        self.assertNotIn(b"\r\n0\r\n\r\n", raw_t)

    def test_request_framing_hardening_chunked_bounds_methods_and_concurrency_cap(self):
        # 1) Valid chunked POST request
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

        # 2) CL + TE smuggling attempt -> 400
        r_smug = _raw_http_exchange(
            self.proxy_port,
            b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: client-passthrough-token\r\n"
            b"Content-Length: 5\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n",
        )
        self.assertTrue(r_smug.startswith(b"HTTP/1.1 400 "), r_smug[:80])

        # 3) Duplicate Content-Length -> 400; non-RFC Content-Length (+5) -> 400
        r_dup = _raw_http_exchange(
            self.proxy_port,
            b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: client-passthrough-token\r\n"
            b"Content-Length: 2\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        )
        self.assertTrue(r_dup.startswith(b"HTTP/1.1 400 "), r_dup[:80])
        r_plus = _raw_http_exchange(
            self.proxy_port,
            b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: client-passthrough-token\r\n"
            b"Content-Length: +2\r\nConnection: close\r\n\r\n{}",
        )
        self.assertTrue(r_plus.startswith(b"HTTP/1.1 400 "), r_plus[:80])

        # 3b) Excessively long Content-Length digit string (>int_max_str_digits) -> clean 400
        r_huge_cl = _raw_http_exchange(
            self.proxy_port,
            b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: client-passthrough-token\r\n"
            b"Content-Length: " + (b"9" * 5000) + b"\r\nConnection: close\r\n\r\n",
        )
        self.assertTrue(r_huge_cl.startswith(b"HTTP/1.1 400 "), r_huge_cl[:80])

        # 3c) Empty POST without Content-Length emits Content-Length: 0 upstream
        before_len = len(self.seen)
        r_empty_post = _raw_http_exchange(
            self.proxy_port,
            b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: client-passthrough-token\r\n"
            b"Connection: close\r\n\r\n",
        )
        self.assertTrue(r_empty_post.startswith(b"HTTP/1.1 200 "), r_empty_post[:80])
        self.assertEqual(len(self.seen), before_len + 1)
        self.assertEqual(self.seen[-1]["content_length"], "0")

        # 4) Unsupported Transfer-Encoding -> 501
        r_te = _raw_http_exchange(
            self.proxy_port,
            b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: client-passthrough-token\r\n"
            b"Transfer-Encoding: gzip\r\nConnection: close\r\n\r\n{}",
        )
        self.assertTrue(r_te.startswith(b"HTTP/1.1 501 "), r_te[:80])

        # 5) Invalid hex chunk size (0x2) & excessive trailers -> 400
        r_hex = _raw_http_exchange(
            self.proxy_port,
            b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: client-passthrough-token\r\n"
            b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n0x2\r\n{}\r\n0\r\n\r\n",
        )
        self.assertTrue(r_hex.startswith(b"HTTP/1.1 400 "), r_hex[:80])
        trailers = b"".join(f"X-T-{i}: v\r\n".encode() for i in range(70))
        r_tr = _raw_http_exchange(
            self.proxy_port,
            b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: client-passthrough-token\r\n"
            b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n" + trailers + b"\r\n",
        )
        self.assertTrue(r_tr.startswith(b"HTTP/1.1 400 "), r_tr[:80])

        # 6) Oversized body (>4096 test cap) -> 413; admin route -> 404; unsupported method -> 405 JSON
        code, _ = self._req(
            "POST",
            "/v1/messages",
            headers={"x-api-key": "client-passthrough-token", "Content-Type": "application/json"},
            body=b"x" * 5000,
        )
        self.assertEqual(code, 413)
        code, _ = self._req("POST", "/pause", headers={"x-api-key": "client-passthrough-token"}, body=b'{"unload":true}')
        self.assertEqual(code, 404)
        code, raw_405 = self._req("DELETE", "/v1/models", headers={"x-api-key": "client-passthrough-token"})
        self.assertEqual(code, 405)
        self.assertIn("Method not allowed", json.loads(raw_405)["error"]["message"])

        # 6b) HEAD returns 405 headers with empty body (RFC 9110 §9.3.2)
        r_head = _raw_http_exchange(
            self.proxy_port,
            b"HEAD /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: client-passthrough-token\r\nConnection: close\r\n\r\n",
        )
        head_hdrs, _, head_body = r_head.partition(b"\r\n\r\n")
        self.assertTrue(head_hdrs.startswith(b"HTTP/1.1 405 "), head_hdrs[:80])
        self.assertIn(b"Allow: GET, POST", head_hdrs)
        self.assertEqual(head_body, b"")

        # 7) Bounded concurrency (max_concurrent=2): 3rd simultaneous request gets fast 503
        results: list[int] = []
        def hold_req():
            c, _ = self._req(
                "POST",
                "/v1/messages",
                headers={"x-api-key": "client-passthrough-token", "Content-Type": "application/json"},
                body=b'{"slow_hold":true}',
            )
            results.append(c)

        t1 = threading.Thread(target=hold_req)
        t2 = threading.Thread(target=hold_req)
        t1.start()
        t2.start()
        time.sleep(0.08)
        c3, _ = self._req(
            "POST",
            "/v1/messages",
            headers={"x-api-key": "client-passthrough-token", "Content-Type": "application/json"},
            body=b'{"quick":true}',
        )
        t1.join(timeout=5)
        t2.join(timeout=5)
        self.assertEqual(c3, 503)
        self.assertEqual(sorted(results), [200, 200])

    def test_upstream_reset_and_timeout_return_502_json(self):
        # 1) Upstream TCP RST (standard ssh -L failure mode when remote Basalt is down)
        rst_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        rst_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        rst_sock.bind(("127.0.0.1", 0))
        rst_sock.listen(8)
        rst_port = rst_sock.getsockname()[1]
        stop_rst = threading.Event()

        def accept_and_rst():
            rst_sock.settimeout(0.2)
            while not stop_rst.is_set():
                try:
                    client, _ = rst_sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    client.settimeout(0.2)
                    try:
                        client.recv(1024)
                    except OSError:
                        pass
                    client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                finally:
                    client.close()

        rst_th = threading.Thread(target=accept_and_rst, daemon=True)
        rst_th.start()

        # 2) Upstream silent hang (tests timeout -> 502 before headers_sent on both /health and /v1/messages)
        hang_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        hang_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        hang_sock.bind(("127.0.0.1", 0))
        hang_sock.listen(4)
        hang_port = hang_sock.getsockname()[1]
        held_conns: list[socket.socket] = []
        stop_hang = threading.Event()

        def accept_and_hang():
            hang_sock.settimeout(0.2)
            while not stop_hang.is_set():
                try:
                    client, _ = hang_sock.accept()
                    held_conns.append(client)
                except socket.timeout:
                    continue
                except OSError:
                    break

        hang_th = threading.Thread(target=accept_and_hang, daemon=True)
        hang_th.start()

        timeout_srv = None
        try:
            self.cfg_path.write_text(
                f"COLAB_API_KEY=upstream-secret-token\nSLOT_A_PORT={rst_port}\nSLOT_B_PORT={hang_port}\n",
                encoding="utf-8",
            )
            # Both /health and /v1/messages must return HTTP 502 JSON on upstream RST
            code_h, body_h = self._req("GET", "/health")
            self.assertEqual(code_h, 502)
            self.assertEqual(json.loads(body_h)["status"], "error")

            code_m, body_m = self._req(
                "POST",
                "/v1/messages",
                headers={"x-api-key": "client-passthrough-token", "Content-Type": "application/json"},
                body=b'{"ping":1}',
            )
            self.assertEqual(code_m, 502)
            self.assertEqual(json.loads(body_m)["error"]["type"], "api_error")

            # Switch active slot to hanging upstream with short timeout proxy -> 502 JSON on both routes
            self.state_path.write_text(
                json.dumps({"active_backend": "colab", "active_account": "11", "active_slot": "b"}),
                encoding="utf-8",
            )
            timeout_srv = proxy_mod.create_passthrough_server(
                bind_host="127.0.0.1",
                bind_port=0,
                config_path=self.cfg_path,
                state_path=self.state_path,
                client_key_path=self.key_path,
                upstream_timeout=0.2,
                client_timeout=5.0,
            )
            timeout_th = threading.Thread(target=timeout_srv.serve_forever, daemon=True)
            timeout_th.start()
            t_port = timeout_srv.server_address[1]

            conn_h = http.client.HTTPConnection("127.0.0.1", t_port, timeout=5)
            try:
                conn_h.request("GET", "/health")
                resp_h = conn_h.getresponse()
                raw_h = resp_h.read()
                self.assertEqual(resp_h.status, 502)
                self.assertEqual(json.loads(raw_h)["status"], "error")
            finally:
                conn_h.close()

            conn_m = http.client.HTTPConnection("127.0.0.1", t_port, timeout=5)
            try:
                conn_m.request(
                    "POST",
                    "/v1/messages",
                    body=b'{"ping":2}',
                    headers={"x-api-key": "client-passthrough-token", "Content-Type": "application/json"},
                )
                resp_m = conn_m.getresponse()
                raw_m = resp_m.read()
                self.assertEqual(resp_m.status, 502)
                self.assertEqual(json.loads(raw_m)["error"]["type"], "api_error")
            finally:
                conn_m.close()
        finally:
            stop_rst.set()
            stop_hang.set()
            if timeout_srv is not None:
                timeout_srv.shutdown()
                timeout_srv.server_close()
            for c in held_conns:
                try:
                    c.close()
                except OSError:
                    pass
            rst_sock.close()
            hang_sock.close()
            rst_th.join(timeout=2)
            hang_th.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
