import ast
import datetime as dt
import fcntl
import http.server
import importlib.util
import json
import os
import re
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ORCH_PATH = REPO_ROOT / "orchestrator" / "qwen4_orchestrator.py"

spec = importlib.util.spec_from_file_location("qwen4_orchestrator", ORCH_PATH)
orch = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(orch)


class TestExpertProfileValidation(unittest.TestCase):
    def test_valid_profile_bytes(self):
        pairs = [(layer, expert) for layer in range(8) for expert in range(8)]
        raw = struct.pack("<5I", 1, 40, 256, 10240, len(pairs)) + b"".join(
            struct.pack("<2H", l, e) for l, e in pairs
        )
        ok, desc = orch.validate_expert_profile_bytes(raw)
        self.assertTrue(ok, desc)
        self.assertIn("40x256", desc)

    def test_rejects_short_truncated_out_of_range_and_duplicates(self):
        self.assertFalse(orch.validate_expert_profile_bytes(b"short")[0])
        truncated = struct.pack("<5I", 1, 40, 256, 10240, 10) + b"\x00" * 12
        self.assertFalse(orch.validate_expert_profile_bytes(truncated)[0])
        oob = struct.pack("<5I", 1, 40, 256, 10240, 1) + struct.pack("<2H", 40, 0)
        self.assertFalse(orch.validate_expert_profile_bytes(oob)[0])
        dup = struct.pack("<5I", 1, 40, 256, 10240, 2) + struct.pack("<4H", 3, 7, 3, 7)
        self.assertFalse(orch.validate_expert_profile_bytes(dup)[0])


class TestBootstrapScripts(unittest.TestCase):
    def _base_cfg(self):
        return {
            "COLAB_ENGINE": "basalt-ada",
            "COLAB_API_KEY": "test-placeholder-key",
            "COLAB_BASALT_KV": "nvfp4",
            "COLAB_BASALT_MAX_CONTEXT": "262144",
            "COLAB_BASALT_MAX_RUNNING": "2",
            "COLAB_BASALT_DRAFTER": "dflash2",
            "COLAB_BASALT_PLE_IO": "ram",
            "COLAB_BASALT_VISION": "dynamic",
            "COLAB_BASALT_CONV_CACHE_MIB": "16384",
            "COLAB_BASALT_CONV_CACHE_SLOTS": "24",
            "COLAB_BASALT_CONV_CACHE_MIN_TOKENS": "8192",
            "COLAB_BASALT_CONV_CACHE_EVICTION": "lru",
            "COLAB_BASALT_REASONING_BUDGET_TOKENS": "8192",
            "COLAB_BASALT_REASONING_WRAP_UP": "bare",
            "COLAB_BASALT_THINKING_MAX_CODEBLOCKS": "8",
            "COLAB_BASALT_FIT_MAX_TOKENS": "true",
            "COLAB_BASALT_FORCE_CALL_ON_REOPEN": "true",
            "COLAB_BASALT_EXPERT_PROFILE_SAVE": "/content/qwen4-l4.prof",
            "COLAB_BASALT_EXPERT_PROFILE_LOCAL": "/nonexistent/qwen4-l4.prof",
        }

    def test_basalt_ada_bootstrap_without_seed_passes_bash_syntax(self):
        script = orch.remote_basalt_ada_bootstrap_script(self._base_cfg())
        bash_src = orch.strip_jupyter_bash_magic(script)
        r = subprocess.run(["bash", "-n"], input=bash_src, text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("v0.12.0-ada.1/basalt-v0.12.0-ada.1-linux-x64.tar.gz", script)
        self.assertIn('"reasoning-wrap-up": "bare"', script)
        self.assertIn('"expert-profile-save": "/content/qwen4-l4.prof"', script)
        self.assertIn("--api-key-file /content/basalt-api-key", script)
        self.assertNotIn("BASALT_PROF_B64", script)

    def test_basalt_ada_bootstrap_with_valid_seed_embeds_profile(self):
        pairs = [(0, 1), (0, 2), (1, 0), (2, 5)]
        raw = struct.pack("<5I", 1, 40, 256, 10240, len(pairs)) + b"".join(
            struct.pack("<2H", l, e) for l, e in pairs
        )
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(raw)
            tmp_path = tf.name
        try:
            cfg = self._base_cfg()
            cfg["COLAB_BASALT_EXPERT_PROFILE_LOCAL"] = tmp_path
            script = orch.remote_basalt_ada_bootstrap_script(cfg)
            bash_src = orch.strip_jupyter_bash_magic(script)
            r = subprocess.run(["bash", "-n"], input=bash_src, text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("BASALT_PROF_B64", script)
        finally:
            os.unlink(tmp_path)

    def test_llama_fallback_bootstrap_passes_bash_syntax_with_or_without_api_key(self):
        for api_key in ("", "test-key"):
            cfg = {"COLAB_ENGINE": "llama.cpp", "COLAB_API_KEY": api_key}
            script = orch.remote_llama_bootstrap_script(cfg)
            bash_src = orch.strip_jupyter_bash_magic(script)
            r = subprocess.run(["bash", "-n"], input=bash_src, text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            if not api_key:
                self.assertNotIn("--api-key", bash_src)
            else:
                self.assertIn("--api-key test-key", bash_src)


class TestSchedulingAndSecurityHelpers(unittest.TestCase):
    def test_webhook_signature_is_deterministic_hex_sha256(self):
        sig1 = orch.sign_webhook("secret", "/hooks/qwen4", "1700000000", "evt-1", b'{"ok":true}')
        sig2 = orch.sign_webhook("secret", "/hooks/qwen4", "1700000000", "evt-1", b'{"ok":true}')
        sig3 = orch.sign_webhook("other", "/hooks/qwen4", "1700000000", "evt-1", b'{"ok":true}')
        self.assertEqual(sig1, sig2)
        self.assertEqual(len(sig1), 64)
        self.assertNotEqual(sig1, sig3)

    def test_read_tunnel_stderr_redacts_emails_and_sk_keys(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {"POOL_DIR": td}
            log_path = orch.tunnel_stderr_path(cfg, 18001)
            log_path.write_text("auth failed for alice@example.com with key sk-abcdefgh123456\n", encoding="utf-8")
            cleaned = orch.read_tunnel_stderr(cfg, 18001)
            self.assertNotIn("alice@example.com", cleaned)
            self.assertNotIn("sk-abcdefgh123456", cleaned)
            self.assertIn("<email>", cleaned)
            self.assertIn("<secret>", cleaned)

    def test_select_best_account_respects_priority_cu_threshold_active_and_cooldown(self):
        now = 1_800_000_000.0
        accounts_state = {
            "01": {"auth_ok": True, "remaining_cu": 20.0, "cooldown_until": 0, "last_used_at": 0},
            "02": {"auth_ok": True, "remaining_cu": 190.0, "cooldown_until": now + 600, "last_used_at": 0},
            "03": {"auth_ok": False, "remaining_cu": 200.0, "cooldown_until": 0, "last_used_at": 0},
            "04": {"auth_ok": True, "remaining_cu": 199.0, "cooldown_until": 0, "last_used_at": 100},
            "05": {"auth_ok": True, "remaining_cu": 120.0, "cooldown_until": 0, "last_used_at": 200},
            "06": {"auth_ok": True, "remaining_cu": 199.0, "cooldown_until": 0, "last_used_at": 50},
            "07": {"auth_ok": True, "remaining_cu": 200.0, "cooldown_until": 0, "last_used_at": 10},
        }
        ranked = orch.select_best_account(
            ["01", "02", "03", "04", "05", "06", "07"],
            accounts_state,
            active_account="07",
            min_cu=32.0,
            now=now,
            priority_accounts=["05"],
        )
        self.assertEqual(ranked, ["05", "06", "04"])

    def test_sub2api_config_key_aliases_and_example_env_compat(self):
        # Canonical keys from orchestrator.env.example
        cfg_canonical = orch.load_env_file(REPO_ROOT / "configs" / "orchestrator.env.example")
        self.assertTrue(orch.sub2api_http_configured(cfg_canonical))
        self.assertEqual(orch.slot_sub2api_id(cfg_canonical, "a"), "1")
        self.assertEqual(orch.slot_sub2api_id(cfg_canonical, "b"), "2")
        self.assertTrue(len(orch.account_ids_from(cfg_canonical)) >= 1)

        # Legacy alias keys also supported
        cfg_alias = {
            "SUB2API_BASE_URL": "http://127.0.0.1:8080",
            "SUB2API_ADMIN_KEY": "alias-key",
            "SUB2API_COLAB_SLOT_A_ID": "11",
            "SUB2API_COLAB_SLOT_B_ID": "12",
        }
        self.assertTrue(orch.sub2api_http_configured(cfg_alias))
        self.assertEqual(orch.slot_sub2api_id(cfg_alias, "a"), "11")
        self.assertEqual(orch.slot_sub2api_id(cfg_alias, "b"), "12")

    def test_effective_schedule_target_supports_local_only_alias(self):
        noon = dt.datetime(2026, 12, 23, 12, 0)
        want_local, reason = orch.effective_schedule_target({"LOCAL_OVERRIDE_MODE": "local-only"}, noon)
        self.assertTrue(want_local)
        self.assertEqual(reason, "override:local-preferred")

    def test_is_tunnel_pid_alive_checks_persisted_external_pid(self):
        self.assertTrue(orch.is_tunnel_pid_alive(os.getpid()))
        self.assertFalse(orch.is_tunnel_pid_alive(999_999_999))
        self.assertFalse(orch.is_tunnel_pid_alive(None))

    def test_headless_linux_local_mode_checks_basalt_health_without_llm_ctl(self):
        cfg = {
            "BASALT_URL": "http://192.0.2.20:8080",
            "LLM_CTL_URL": "   ",
        }
        self.assertFalse(orch.local_ctl_configured(cfg))
        self.assertEqual(orch.local_ctl_status(cfg)[0], 0)
        orig_health = orch.local_basalt_health
        try:
            orch.local_basalt_health = lambda _cfg: (True, {"loaded": True, "max_context": 262144})
            self.assertEqual(orch.local_availability_block_reason(cfg), (None, ""))

            orch.local_basalt_health = lambda _cfg: (False, None)
            blk, detail = orch.local_availability_block_reason(cfg)
            self.assertEqual(blk, "linux_vm_unavailable")
            self.assertIn("Windows", detail)
        finally:
            orch.local_basalt_health = orig_health

    def test_cmd_switch_to_local_headless_unavailable_sets_backoff(self):
        cfg = {
            "BASALT_URL": "http://192.0.2.20:8080",
            "LLM_CTL_URL": "",
            "LOCAL_FAILURE_BACKOFF_MIN": "15",
            "SUB2API_LOCAL_GPU_ID": "1",
        }
        state = {}
        orig_health = orch.local_basalt_health
        orig_alert = orch.send_dedup_local_alert
        alerts = []
        try:
            orch.local_basalt_health = lambda _cfg: (False, None)
            orch.send_dedup_local_alert = lambda _cfg, _st, ev, summary, details, dry_run=False: alerts.append((ev, details))
            ok = orch.cmd_switch_to_local(cfg, state, dry_run=False)
            self.assertFalse(ok)
            self.assertGreater(state.get("local_backoff_until", 0), 0)
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0][0], "qwen4.local_unreachable")
            self.assertEqual(alerts[0][1].get("mode"), "headless-linux")
        finally:
            orch.local_basalt_health = orig_health
            orch.send_dedup_local_alert = orig_alert

    def test_profile_harvest_script_passes_bash_syntax_for_both_modes(self):
        paths = ["/content/qwen4-l4.prof", "/content/dir with spaces/prof $(id) 'a'.prof"]
        for path in paths:
            for flush_remote in (True, False):
                script = orch.build_profile_harvest_script(path, flush_remote=flush_remote)
                res = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("<<<PROF_B64_START>>>", script)
                self.assertNotIn("127.0.0.1:8080", script)
                if flush_remote:
                    self.assertIn("http://127.0.0.1:18080/pause", script)
                    self.assertIn("BEFORE=$(stat -c", script)
                    self.assertIn("FLUSH_OK", script)
                    self.assertIn("pkill -TERM", script)
                    m = re.search(
                        r"python3 - <<'PY_BASALT_FLUSH'\n(.*?)\nPY_BASALT_FLUSH",
                        script,
                        re.DOTALL,
                    )
                    self.assertIsNotNone(m)
                    ast.parse(m.group(1))
                else:
                    self.assertNotIn("/pause", script)

    def test_flush_colab_expert_profile_handles_unload_states_errors_and_engine(self):
        seen = []
        mode = {"status": 200, "body": b'{"paused":true,"unload":"unloaded"}'}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                seen.append((self.path, self.headers.get("Authorization"), json.loads(raw.decode("utf-8"))))
                self.send_response(mode["status"])
                self.send_header("Content-Length", str(len(mode["body"])))
                self.end_headers()
                self.wfile.write(mode["body"])

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            cfg = {
                "COLAB_ENGINE": "basalt-ada",
                "COLAB_API_KEY": "test-bearer-key",
                "COLAB_BASALT_EXPERT_PROFILE_SAVE": "/content/qwen4-l4.prof",
                "COLAB_BASALT_EXPERT_PROFILE_LOCAL": "/tmp/qwen4-l4.prof",
            }
            # 1) Confirmed unloaded
            self.assertTrue(orch.flush_colab_expert_profile(cfg, port, engine="basalt-ada", tunnel_pid=os.getpid()))
            self.assertEqual(seen[-1], ("/pause", "Bearer test-bearer-key", {"unload": True}))

            # 2) Confirmed not loaded
            mode["body"] = b'{"paused":true,"unload":"not loaded"}'
            self.assertTrue(orch.flush_colab_expert_profile(cfg, port, engine="basalt-ada"))

            # 3) Busy HTTP 200 must return False so remote SSH fallback runs
            mode["body"] = b'{"paused":true,"unload":"busy"}'
            self.assertFalse(orch.flush_colab_expert_profile(cfg, port, engine="basalt-ada"))

            # 4) Non-JSON HTTP 200 must return False
            mode["body"] = b"<html>ok</html>"
            self.assertFalse(orch.flush_colab_expert_profile(cfg, port, engine="basalt-ada"))

            # 5) Non-2xx returns False
            mode["status"] = 503
            mode["body"] = b'{"error":"draining"}'
            self.assertFalse(orch.flush_colab_expert_profile(cfg, port, engine="basalt-ada"))

            # 6) Fallback llama.cpp engine or dead tunnel_pid skips HTTP call entirely
            before_count = len(seen)
            self.assertFalse(orch.flush_colab_expert_profile(cfg, port, engine="llama.cpp"))
            self.assertFalse(orch.flush_colab_expert_profile(cfg, port, engine="basalt-ada", tunnel_pid=999_999_999))
            self.assertTrue(orch.flush_colab_expert_profile(cfg, port, dry_run=True, engine="basalt-ada"))
            self.assertEqual(len(seen), before_count)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

        # 7) Dropped connection mid-response (http.client.RemoteDisconnected / HTTPException) must not raise
        drop_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        drop_sock.bind(("127.0.0.1", 0))
        drop_sock.listen(1)
        drop_port = drop_sock.getsockname()[1]

        def drop_once():
            conn, _ = drop_sock.accept()
            try:
                conn.recv(4096)
            finally:
                conn.close()

        dt_thread = threading.Thread(target=drop_once, daemon=True)
        dt_thread.start()
        try:
            self.assertFalse(orch.flush_colab_expert_profile(cfg, drop_port, engine="basalt-ada"))
        finally:
            dt_thread.join(timeout=5)
            drop_sock.close()

    def test_harvest_colab_expert_profile_skips_non_basalt_engine(self):
        cfg = {
            "COLAB_ENGINE": "basalt-ada",
            "COLAB_BASALT_EXPERT_PROFILE_SAVE": "/content/qwen4-l4.prof",
            "COLAB_BASALT_EXPERT_PROFILE_LOCAL": "/tmp/qwen4-l4.prof",
        }
        called = []
        orig_run = orch.run_colab
        try:
            orch.run_colab = lambda *a, **kw: called.append((a, kw))
            self.assertFalse(orch.harvest_colab_expert_profile(cfg, "01", "qwen4-slot-a", engine="llama.cpp"))
            self.assertEqual(called, [])
        finally:
            orch.run_colab = orig_run

    def test_start_ssh_tunnel_enables_compression_by_default_and_respects_toggle(self):
        captured: list[list[str]] = []

        class FakeProc:
            pid = 424242

            def poll(self):
                return None

        orig_popen = orch.subprocess.Popen
        try:
            def fake_popen(cmd, **kwargs):
                captured.append(list(cmd))
                return FakeProc()

            orch.subprocess.Popen = fake_popen
            with tempfile.TemporaryDirectory() as td:
                base_cfg = {"POOL_DIR": td, "COLAB_AUTH_MODE": "colab-ext", "COLAB_BIN": "/usr/bin/colab"}
                orch.start_ssh_tunnel(base_cfg, "01", "qwen4-slot-a", 18001)
                self.assertIn("-C", captured[-1])
                self.assertIn("127.0.0.1:18001:127.0.0.1:18080", captured[-1])

                off_cfg = {**base_cfg, "COLAB_SSH_COMPRESSION": "false"}
                orch.start_ssh_tunnel(off_cfg, "01", "qwen4-slot-a", 18001)
                self.assertNotIn("-C", captured[-1])
        finally:
            orch.subprocess.Popen = orig_popen
            orch._LOCAL_TUNNEL_PROCS.pop(424242, None)

    def test_file_lock_supports_non_blocking_and_bounded_wait(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "orchestrator.lock"
            holder_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(holder_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                with self.assertRaises(RuntimeError):
                    with orch.file_lock(lock_path, wait_sec=0.0):
                        pass

                t0 = time.monotonic()
                with self.assertRaises(RuntimeError):
                    with orch.file_lock(lock_path, wait_sec=0.25):
                        pass
                elapsed = time.monotonic() - t0
                self.assertGreaterEqual(elapsed, 0.2)
                self.assertLess(elapsed, 1.0)

                with self.assertRaises(ValueError):
                    with orch.file_lock(lock_path, wait_sec="bad"):  # type: ignore[arg-type]
                        pass

                def release_soon():
                    time.sleep(0.25)
                    fcntl.flock(holder_fd, fcntl.LOCK_UN)

                t = threading.Thread(target=release_soon, daemon=True)
                t.start()
                with orch.file_lock(lock_path, wait_sec=3.0):
                    acquired = True
                t.join(timeout=5)
                self.assertTrue(acquired)
            finally:
                try:
                    fcntl.flock(holder_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                os.close(holder_fd)


if __name__ == "__main__":
    unittest.main()
