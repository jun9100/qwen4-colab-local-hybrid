import http.server
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
HANDOFF_PATH = REPO_ROOT / "scripts" / "proxmox" / "pve_gpu_handoff.py"
SWITCH_CLI_PATH = REPO_ROOT / "scripts" / "proxmox" / "switch-gpu.sh"

spec = importlib.util.spec_from_file_location("pve_gpu_handoff", HANDOFF_PATH)
handoff = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["pve_gpu_handoff"] = handoff
spec.loader.exec_module(handoff)


class _StubServer:
    def __init__(self, handler_cls):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class TestConfigValidation(unittest.TestCase):
    def test_loads_example_env_cleanly(self):
        cfg = handoff.load_config(str(REPO_ROOT / "scripts" / "proxmox" / "pve-gpu-handoff.env.example"))
        self.assertEqual(cfg.win_vmid, 103)
        self.assertEqual(cfg.linux_vmid, 107)
        self.assertEqual(cfg.gpu_pci_base, "0000:01:00")
        self.assertEqual(cfg.webhook_format, "generic")

    def test_fails_closed_when_config_missing_or_incomplete(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                handoff.load_config(str(Path(td) / "nonexistent.env"))

            empty_env = Path(td) / "empty.env"
            empty_env.write_text("# empty\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                handoff.load_config(str(empty_env))

            no_pci = Path(td) / "no_pci.env"
            no_pci.write_text("WIN_VMID=103\nLINUX_VMID=107\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                handoff.load_config(str(no_pci))

    def test_rejects_same_vmid_bad_pci_or_non_http_url(self):
        with tempfile.TemporaryDirectory() as td:
            bad_vmid = Path(td) / "same.env"
            bad_vmid.write_text("WIN_VMID=103\nLINUX_VMID=103\nGPU_PCI_BASE=0000:01:00\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                handoff.load_config(str(bad_vmid))

            bad_pci = Path(td) / "pci.env"
            bad_pci.write_text("WIN_VMID=103\nLINUX_VMID=107\nGPU_PCI_BASE=not-a-pci\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                handoff.load_config(str(bad_pci))

            bad_url = Path(td) / "url.env"
            bad_url.write_text(
                "WIN_VMID=103\nLINUX_VMID=107\nGPU_PCI_BASE=0000:01:00\nWEBHOOK_URL=file:///etc/passwd\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                handoff.load_config(str(bad_url))


class TestHandoffGuardsAndLifecycle(unittest.TestCase):
    def _make_cfg(self, td: str, **overrides) -> handoff.HandoffConfig:
        base = {
            "WIN_VMID": "103",
            "LINUX_VMID": "107",
            "GPU_PCI_BASE": "0000:01:00",
            "LOCK_FILE": f"{td}/handoff.lock",
            "WIN_WANTED_FILE": f"{td}/win-wanted",
            "LAST_PRESTART_FILE": f"{td}/last-prestart.json",
            "DISABLE_FILE": f"{td}/disabled",
            "PAUSE_FILE": f"{td}/paused",
            "PCI_RESERVATION_FILE": f"{td}/pci-id-reservations",
            "QEMU_RUN_DIR": f"{td}/qemu-run",
            "PVE_CONF_DIR": f"{td}/pve-conf",
            "LOG_FILE": f"{td}/handoff.log",
            "RETURN_SETTLE_SEC": "0",
            "PCI_RELEASE_TIMEOUT_SEC": "2",
            "BASALT_READY_TIMEOUT_SEC": "5",
        }
        base.update(overrides)
        Path(base["QEMU_RUN_DIR"]).mkdir(parents=True, exist_ok=True)
        Path(base["PVE_CONF_DIR"]).mkdir(parents=True, exist_ok=True)
        Path(base["PVE_CONF_DIR"], "103.conf").write_text("memory: 36864\nhostpci0: 0000:01:00,pcie=1,x-vga=1\n", encoding="utf-8")
        Path(base["PVE_CONF_DIR"], "107.conf").write_text("memory: 45056\nhostpci0: 0000:01:00,pcie=1\n", encoding="utf-8")
        env_path = Path(td) / "handoff.env"
        env_path.write_text("\n".join(f'{k}="{v}"' for k, v in base.items()) + "\n", encoding="utf-8")
        return handoff.load_config(str(env_path))

    def test_active_conf_ignores_snapshot_and_pending_sections(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._make_cfg(td)
            # Active section lowered memory and dropped GPU; snapshot section still has old GPU/memory & a lock
            Path(cfg.pve_conf_dir, "107.conf").write_text(
                "memory: 6144\n"
                "onboot: 0\n\n"
                "[snap_with_gpu]\n"
                "memory: 45056\n"
                "hostpci0: 0000:01:00,pcie=1\n"
                "lock: backup\n",
                encoding="utf-8",
            )
            self.assertEqual(handoff.vm_lock_name(cfg, 107), "")
            called = []

            def fake_run(cmd, timeout=120):
                called.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(handoff, "run_cmd", side_effect=fake_run):
                handoff.ensure_linux_vm_config(cfg)

            self.assertEqual(len(called), 1)
            self.assertEqual(
                called[0],
                ["qm", "set", "107", "--memory", "45056", "--hostpci0", "0000:01:00,pcie=1"],
            )

    def test_linux_pre_start_blocks_when_windows_running_rebooting_pid_or_locked(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._make_cfg(td)
            with mock.patch.object(handoff, "vm_status", return_value="running"):
                self.assertEqual(handoff.handle_linux_pre_start(cfg), 1)

            with mock.patch.object(handoff, "vm_status", return_value="stopped"):
                self.assertEqual(handoff.handle_linux_pre_start(cfg), 0)

                Path(cfg.qemu_run_dir, "103.reboot").write_text("1", encoding="utf-8")
                self.assertEqual(handoff.handle_linux_pre_start(cfg), 1)
                Path(cfg.qemu_run_dir, "103.reboot").unlink()

                Path(cfg.qemu_run_dir, "103.pid").write_text("999", encoding="utf-8")
                self.assertEqual(handoff.handle_linux_pre_start(cfg), 1)
                Path(cfg.qemu_run_dir, "103.pid").unlink()

                Path(cfg.pve_conf_dir, "103.conf").write_text("lock: backup\nmemory: 36864\n", encoding="utf-8")
                self.assertEqual(handoff.handle_linux_pre_start(cfg), 1)

    def test_win_post_stop_skips_on_reboot_host_stop_lock_or_pause(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._make_cfg(td)
            with mock.patch.object(handoff, "is_host_stopping", return_value=True), \
                 mock.patch.object(handoff, "spawn_detached") as sp:
                self.assertEqual(handoff.handle_win_post_stop(cfg), 0)
                sp.assert_not_called()

            Path(cfg.qemu_run_dir, "103.reboot").write_text("1", encoding="utf-8")
            with mock.patch.object(handoff, "is_host_stopping", return_value=False), \
                 mock.patch.object(handoff, "spawn_detached") as sp:
                self.assertEqual(handoff.handle_win_post_stop(cfg), 0)
                sp.assert_not_called()
            Path(cfg.qemu_run_dir, "103.reboot").unlink()

            Path(cfg.pve_conf_dir, "103.conf").write_text("lock: backup\nmemory: 36864\n", encoding="utf-8")
            with mock.patch.object(handoff, "is_host_stopping", return_value=False), \
                 mock.patch.object(handoff, "spawn_detached") as sp:
                self.assertEqual(handoff.handle_win_post_stop(cfg), 0)
                sp.assert_not_called()

            Path(cfg.pve_conf_dir, "103.conf").write_text("memory: 36864\n", encoding="utf-8")
            Path(cfg.pause_file_temp).write_text("", encoding="utf-8")
            with mock.patch.object(handoff, "is_host_stopping", return_value=False), \
                 mock.patch.object(handoff, "spawn_detached") as sp:
                self.assertEqual(handoff.handle_win_post_stop(cfg), 0)
                self.assertEqual(sp.call_count, 1)
                self.assertEqual(sp.call_args.args[1], "pve-gpu-notify-paused")
            Path(cfg.pause_file_temp).unlink()

            with mock.patch.object(handoff, "is_host_stopping", return_value=False), \
                 mock.patch.object(handoff, "spawn_detached") as sp:
                self.assertEqual(handoff.handle_win_post_stop(cfg), 0)
                self.assertEqual(sp.call_count, 1)
                self.assertEqual(sp.call_args.args[1], "pve-gpu-return-linux")

    def test_win_pre_start_stops_linux_and_waits_for_pci_release(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._make_cfg(td)
            state = {"107": "running"}
            Path(cfg.pci_reservation_file).write_text("0000:01:00.0 107 pid:1234\n", encoding="utf-8")

            def fake_run(cmd, timeout=120):
                if cmd[:3] == ["qm", "shutdown", "107"]:
                    state["107"] = "stopped"
                    Path(cfg.pci_reservation_file).write_text("", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(handoff, "vm_status", side_effect=lambda v: state.get(str(v), "stopped")), \
                 mock.patch.object(handoff, "run_cmd", side_effect=fake_run), \
                 mock.patch.object(handoff.time, "sleep", return_value=None):
                rc = handoff.handle_win_pre_start(cfg)
                self.assertEqual(rc, 0)
                meta = json.loads(Path(cfg.last_prestart_file).read_text(encoding="utf-8"))
                self.assertTrue(meta["stopped_linux"])
                self.assertFalse(meta["forced_stop"])

    def test_win_backup_lock_protects_running_linux_and_suppresses_webhook(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._make_cfg(td)
            Path(cfg.pve_conf_dir, "103.conf").write_text(
                "lock: backup\nmemory: 36864\nhostpci0: 0000:01:00,pcie=1,x-vga=1\n",
                encoding="utf-8",
            )

            # Case 1: Linux VM running -> refuse temp backup KVM start without stopping Linux or setting win_wanted
            with mock.patch.object(handoff, "vm_status", return_value="running"), \
                 mock.patch.object(handoff, "stop_linux_vm_cleanly") as stop_mock:
                rc = handoff.handle_win_pre_start(cfg)
                self.assertEqual(rc, 1)
                stop_mock.assert_not_called()
                self.assertFalse(Path(cfg.win_wanted_file).exists())

            # Case 2: Linux VM stopped & GPU free -> allow backup KVM start without handoff, suppress post-start webhook
            with mock.patch.object(handoff, "vm_status", return_value="stopped"), \
                 mock.patch.object(handoff, "stop_linux_vm_cleanly") as stop_mock, \
                 mock.patch.object(handoff, "spawn_detached") as spawn_mock:
                self.assertEqual(handoff.handle_win_pre_start(cfg), 0)
                self.assertEqual(handoff.handle_win_post_start(cfg), 0)
                stop_mock.assert_not_called()
                spawn_mock.assert_not_called()
                self.assertFalse(Path(cfg.win_wanted_file).exists())
                self.assertFalse(Path(cfg.last_prestart_file).exists())

            # Case 3: Normal Windows start (no backup lock) -> post-start emits Windows-started webhook
            Path(cfg.pve_conf_dir, "103.conf").write_text(
                "memory: 36864\nhostpci0: 0000:01:00,pcie=1,x-vga=1\n",
                encoding="utf-8",
            )
            with mock.patch.object(handoff, "spawn_detached") as spawn_mock:
                self.assertEqual(handoff.handle_win_post_start(cfg), 0)
                spawn_mock.assert_called_once_with(cfg, "pve-gpu-notify-win", ["notify-win-started"])

    def test_return_to_linux_empty_health_url_notifies_immediately(self):
        received = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                received.append(json.loads(self.rfile.read(length).decode("utf-8")))
                self.send_response(202)
                self.send_header("Content-Length", "11")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

        with tempfile.TemporaryDirectory() as td, _StubServer(Handler) as srv:
            cfg = self._make_cfg(
                td,
                LINUX_HEALTH_URL="",
                WEBHOOK_URL=f"http://127.0.0.1:{srv.port}/hooks/gpu",
            )
            vm_states = {103: "stopped", 107: "stopped"}

            def fake_run(cmd, timeout=120):
                if cmd[:3] == ["qm", "start", "107"]:
                    vm_states[107] = "running"
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(handoff, "is_host_stopping", return_value=False), \
                 mock.patch.object(handoff, "vm_status", side_effect=lambda v: vm_states[v]), \
                 mock.patch.object(handoff, "run_cmd", side_effect=fake_run):
                rc = handoff.cmd_return_to_linux(cfg, no_settle=True)

            self.assertEqual(rc, 0)
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0]["type"], "pve.gpu_handoff.linux_started")
            self.assertEqual(received[0]["severity"], "info")

    def test_post_json_does_not_follow_3xx_redirects(self):
        redirected_to_target = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                if self.path == "/redirect":
                    self.send_response(307)
                    self.send_header("Location", "/secret-leak")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                redirected_to_target.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

        with _StubServer(Handler) as srv:
            ok, status, _ = handoff.post_json(
                f"http://127.0.0.1:{srv.port}/redirect",
                {"hello": "world"},
                {"X-Relay-Token": "sensitive"},
                attempts=1,
            )
            self.assertFalse(ok)
            self.assertEqual(status, 307)
            self.assertEqual(redirected_to_target, [])

    def test_return_to_linux_real_loopback_health_and_signed_webhook(self):
        received = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "loaded": True, "paused": False}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                received.append({
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "raw": raw,
                    "json": json.loads(raw.decode("utf-8")),
                })
                body = b'{"ok":true}'
                self.send_response(202)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with tempfile.TemporaryDirectory() as td, _StubServer(Handler) as srv:
            secret = "test-hmac-secret-123"
            cfg = self._make_cfg(
                td,
                LINUX_HEALTH_URL=f"http://127.0.0.1:{srv.port}/health",
                WEBHOOK_URL=f"http://127.0.0.1:{srv.port}/hooks/gpu",
                WEBHOOK_SECRET=secret,
                WEBHOOK_HEADER_NAME="X-Custom-Auth",
                WEBHOOK_HEADER_VALUE="relay-token-abc",
            )
            vm_states = {103: "stopped", 107: "stopped"}

            def fake_run(cmd, timeout=120):
                if cmd[:3] == ["qm", "start", "107"]:
                    vm_states[107] = "running"
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(handoff, "is_host_stopping", return_value=False), \
                 mock.patch.object(handoff, "vm_status", side_effect=lambda v: vm_states[v]), \
                 mock.patch.object(handoff, "run_cmd", side_effect=fake_run):
                rc = handoff.cmd_return_to_linux(cfg, no_settle=True)

            self.assertEqual(rc, 0)
            self.assertEqual(vm_states[107], "running")
            self.assertEqual(len(received), 1)
            req = received[0]
            self.assertEqual(req["path"], "/hooks/gpu")
            self.assertEqual(req["headers"].get("x-custom-auth"), "relay-token-abc")
            self.assertEqual(req["json"]["type"], "pve.gpu_handoff.linux_ready")
            expected_sig = handoff.sign_webhook(
                secret,
                "/hooks/gpu",
                req["headers"]["x-webhook-timestamp"],
                req["headers"]["x-webhook-event-id"],
                req["raw"],
            )
            self.assertEqual(req["headers"].get("x-webhook-signature"), f"sha256={expected_sig}")


class TestSwitchGpuCli(unittest.TestCase):
    def test_switch_gpu_fails_closed_when_config_missing(self):
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env["PVE_GPU_HANDOFF_CONFIG"] = str(Path(td) / "missing.env")
            proc = subprocess.run(
                ["bash", str(SWITCH_CLI_PATH), "status"],
                env=env,
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Config file not found", proc.stderr)

    def test_switch_gpu_parses_crlf_empty_values_and_no_eof_newline(self):
        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "bin"
            fake_bin.mkdir()
            fake_qm = fake_bin / "qm"
            fake_qm.write_text(
                "#!/usr/bin/env bash\n"
                "case \"$1:$2\" in\n"
                "  status:203) echo 'status: stopped' ;;\n"
                "  status:207) echo 'status: running' ;;\n"
                "  config:203) printf 'memory: 36864\\nhostpci0: 0000:01:00,pcie=1,x-vga=1\\nhookscript: local:snippets/gpu-handoff-hook.sh\\n\\n[snap1]\\nmemory: 8192\\n' ;;\n"
                "  config:207) printf 'memory: 45056\\nhostpci0: 0000:01:00,pcie=1\\nhookscript: local:snippets/gpu-handoff-hook.sh\\n\\n[snap1]\\nmemory: 6144\\n' ;;\n"
                "esac\n",
                encoding="utf-8",
            )
            fake_qm.chmod(0o755)

            pause_file = Path(td) / "paused"
            res_file = Path(td) / "pci-res"
            res_file.write_text("0000:01:00.0 207 pid:42\n", encoding="utf-8")

            # CRLF, whitespace around '=', empty DISABLE_FILE (must NOT clear default), no trailing newline
            cfg_file = Path(td) / "handoff.env"
            cfg_file.write_bytes(
                (
                    f"WIN_VMID = \"203\"\r\n"
                    f"LINUX_VMID = '207'\r\n"
                    f"DISABLE_FILE=\"\"\r\n"
                    f"PAUSE_FILE=\"{pause_file}\"\r\n"
                    f"PCI_RESERVATION_FILE=\"{res_file}\"\r\n"
                    f"GPU_PCI_BASE=\"0000:01:00\""
                ).encode("utf-8")
            )

            env = os.environ.copy()
            env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
            env["PVE_GPU_HANDOFF_CONFIG"] = str(cfg_file)

            proc = subprocess.run(
                ["bash", str(SWITCH_CLI_PATH), "status"],
                env=env,
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("VM 203 (Windows11):   status=stopped  gpu=yes  mem=36864MiB", proc.stdout)
            self.assertIn("VM 207 (qwen4-linux): status=running  gpu=yes  mem=45056MiB", proc.stdout)
            self.assertIn("0000:01:00.0 207 pid:42", proc.stdout)


if __name__ == "__main__":
    unittest.main()
