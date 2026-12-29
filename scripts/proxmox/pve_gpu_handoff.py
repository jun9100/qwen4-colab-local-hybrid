#!/usr/bin/env python3
"""
Proxmox VE automatic exclusive single-GPU & RAM handoff between:
  - A priority Windows VM (gaming / desktop)
  - A headless Linux inference VM (e.g. Ubuntu 24.04 + Basalt v0.12.0)

Lifecycle rules:
  1. Windows VM pre-start:
       Gracefully stop the Linux VM if running (fallback force-stop on hang),
       wait for QEMU exit, cleanup flag removal, and PCI reservation release
       so Windows starts cleanly with the GPU and host RAM.
  2. Windows VM post-start:
       Send an asynchronous webhook notification confirming Windows took the GPU.
  3. Windows VM post-stop:
       Unless the PVE host is shutting down, Windows is rebooting, Windows has
       an active Proxmox lock (backup/rollback/migrate), or auto-handoff is
       paused/disabled: asynchronously start the Linux VM, wait for the
       inference service /health loaded=true, and send a webhook notification.
  4. Linux VM pre-start:
       Refuse to start if the Windows VM is running, starting, rebooting,
       cleaning up, or holding a Proxmox lock (Windows always has priority).

Configuration:
  Loaded from --config <path>, $PVE_GPU_HANDOFF_CONFIG, or
  /etc/pve-gpu-handoff.env (chmod 600). Fails closed if the config file is
  missing or omits WIN_VMID, LINUX_VMID, or GPU_PCI_BASE.
"""

from __future__ import annotations

import datetime
import fcntl
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

DEFAULT_CONFIG_PATH = "/etc/pve-gpu-handoff.env"
PCI_ADDR_RE = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}(\.[0-7])?$")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_WEBHOOK_OPENER = urllib.request.build_opener(_NoRedirectHandler())
_DIRECT_LAN_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())


@dataclass(frozen=True)
class HandoffConfig:
    config_path: str
    script_path: str
    win_vmid: int
    linux_vmid: int
    win_name: str
    linux_name: str
    gpu_pci_base: str
    win_hostpci0: str
    linux_hostpci0: str
    linux_run_mem_mib: int
    win_mem_gib: int
    linux_health_url: str
    hostname_label: str
    lock_file: str
    win_wanted_file: str
    last_prestart_file: str
    disable_file_persistent: str
    pause_file_temp: str
    pci_reservation_file: str
    qemu_run_dir: str
    pve_conf_dir: str
    log_file: str
    win_wanted_ttl_sec: int
    linux_shutdown_timeout_sec: int
    linux_force_stop_timeout_sec: int
    pci_release_timeout_sec: int
    return_settle_sec: int
    basalt_ready_timeout_sec: int
    webhook_url: str
    webhook_secret: str
    webhook_header_name: str
    webhook_header_value: str
    webhook_format: str
    extra_webhook_url: str
    extra_webhook_header_name: str
    extra_webhook_header_value: str

    @property
    def effective_lock_timeout_sec(self) -> int:
        return max(
            150,
            self.linux_shutdown_timeout_sec
            + self.linux_force_stop_timeout_sec
            + self.pci_release_timeout_sec
            + 65,
        )

    @property
    def effective_win_wanted_ttl_sec(self) -> int:
        return max(self.win_wanted_ttl_sec, self.effective_lock_timeout_sec + 30)


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")


def load_env_file(path: str) -> dict[str, str]:
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    result: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            result[key] = val
    return result


def _cfg_int(
    env: dict[str, str],
    key: str,
    default: int | None = None,
    *,
    min_value: int = 1,
    required: bool = False,
) -> int:
    raw = (env.get(key) or "").strip()
    if not raw:
        if required or default is None:
            raise ValueError(f"Missing required integer setting: {key}")
        return default
    val = int(raw)
    if val < min_value:
        raise ValueError(f"{key} must be >= {min_value}, got {val}")
    return val


def validate_http_url(url: str, *, field_name: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{field_name} must be an http(s) URL, got {raw!r}")
    return raw


def load_config(config_path: str | None = None) -> HandoffConfig:
    path = (config_path or os.environ.get("PVE_GPU_HANDOFF_CONFIG") or DEFAULT_CONFIG_PATH).strip()
    env = load_env_file(path)

    win_vmid = _cfg_int(env, "WIN_VMID", min_value=100, required=True)
    linux_vmid = _cfg_int(env, "LINUX_VMID", min_value=100, required=True)
    if win_vmid == linux_vmid:
        raise ValueError(f"WIN_VMID and LINUX_VMID must differ (both {win_vmid})")

    gpu_pci = (env.get("GPU_PCI_BASE") or "").strip()
    if not gpu_pci:
        raise ValueError("Missing required setting: GPU_PCI_BASE")
    if not PCI_ADDR_RE.match(gpu_pci):
        raise ValueError(f"Invalid GPU_PCI_BASE format: {gpu_pci!r}")

    win_hostpci0 = (env.get("WIN_HOSTPCI0") or f"{gpu_pci},pcie=1,x-vga=1").strip()
    linux_hostpci0 = (env.get("LINUX_HOSTPCI0") or f"{gpu_pci},pcie=1").strip()
    if not win_hostpci0.startswith(gpu_pci) or not linux_hostpci0.startswith(gpu_pci):
        raise ValueError("WIN_HOSTPCI0 and LINUX_HOSTPCI0 must start with GPU_PCI_BASE")

    health_url = validate_http_url(env.get("LINUX_HEALTH_URL", ""), field_name="LINUX_HEALTH_URL")
    webhook_url = validate_http_url(env.get("WEBHOOK_URL", ""), field_name="WEBHOOK_URL")
    extra_webhook_url = validate_http_url(env.get("EXTRA_WEBHOOK_URL", ""), field_name="EXTRA_WEBHOOK_URL")

    webhook_format = (env.get("WEBHOOK_FORMAT") or "generic").strip().lower()
    if webhook_format not in ("generic", "pve-relay"):
        raise ValueError(f"Unsupported WEBHOOK_FORMAT: {webhook_format!r}")

    return HandoffConfig(
        config_path=path,
        script_path=os.path.abspath((env.get("HANDOFF_SCRIPT_PATH") or "").strip() or __file__),
        win_vmid=win_vmid,
        linux_vmid=linux_vmid,
        win_name=(env.get("WIN_NAME") or "Windows11").strip(),
        linux_name=(env.get("LINUX_NAME") or "qwen4-linux").strip(),
        gpu_pci_base=gpu_pci,
        win_hostpci0=win_hostpci0,
        linux_hostpci0=linux_hostpci0,
        linux_run_mem_mib=_cfg_int(env, "LINUX_RUN_MEM_MIB", 45056, min_value=2048),
        win_mem_gib=_cfg_int(env, "WIN_MEM_GIB", 36, min_value=2),
        linux_health_url=health_url,
        hostname_label=(env.get("HOSTNAME_LABEL") or "pve.example").strip(),
        lock_file=(env.get("LOCK_FILE") or "/run/gpu-handoff.lock").strip(),
        win_wanted_file=(env.get("WIN_WANTED_FILE") or "/run/gpu-handoff-windows-wanted").strip(),
        last_prestart_file=(env.get("LAST_PRESTART_FILE") or "/run/gpu-handoff-last-prestart.json").strip(),
        disable_file_persistent=(env.get("DISABLE_FILE") or "/etc/pve-gpu-handoff.disabled").strip(),
        pause_file_temp=(env.get("PAUSE_FILE") or "/run/pve-gpu-handoff.paused").strip(),
        pci_reservation_file=(env.get("PCI_RESERVATION_FILE") or "/run/qemu-server/pci-id-reservations").strip(),
        qemu_run_dir=(env.get("QEMU_RUN_DIR") or "/run/qemu-server").strip(),
        pve_conf_dir=(env.get("PVE_CONF_DIR") or "/etc/pve/qemu-server").strip(),
        log_file=(env.get("LOG_FILE") or "/var/log/pve-gpu-handoff.log").strip(),
        win_wanted_ttl_sec=_cfg_int(env, "WIN_WANTED_TTL_SEC", 180, min_value=10),
        linux_shutdown_timeout_sec=_cfg_int(env, "LINUX_SHUTDOWN_TIMEOUT_SEC", 60, min_value=5),
        linux_force_stop_timeout_sec=_cfg_int(env, "LINUX_FORCE_STOP_TIMEOUT_SEC", 20, min_value=5),
        pci_release_timeout_sec=_cfg_int(env, "PCI_RELEASE_TIMEOUT_SEC", 15, min_value=1),
        return_settle_sec=_cfg_int(env, "RETURN_SETTLE_SEC", 4, min_value=0),
        basalt_ready_timeout_sec=_cfg_int(env, "BASALT_READY_TIMEOUT_SEC", 120, min_value=5),
        webhook_url=webhook_url,
        webhook_secret=(env.get("WEBHOOK_SECRET") or "").strip(),
        webhook_header_name=(env.get("WEBHOOK_HEADER_NAME") or "").strip(),
        webhook_header_value=(env.get("WEBHOOK_HEADER_VALUE") or "").strip(),
        webhook_format=webhook_format,
        extra_webhook_url=extra_webhook_url,
        extra_webhook_header_name=(env.get("EXTRA_WEBHOOK_HEADER_NAME") or "").strip(),
        extra_webhook_header_value=(env.get("EXTRA_WEBHOOK_HEADER_VALUE") or "").strip(),
    )


def log(cfg: HandoffConfig, msg: str, *, stderr: bool = False) -> None:
    line = f"[{now_iso()}] {msg}"
    if cfg.log_file:
        try:
            with open(cfg.log_file, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass
    stream = sys.stderr if stderr else sys.stdout
    print(line, file=stream, flush=True)


def run_cmd(cmd: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            close_fds=True,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return subprocess.CompletedProcess(cmd, 124, out, f"{err}\ncommand timed out after {timeout}s".strip())


def vm_status(vmid: int) -> str:
    proc = run_cmd(["qm", "status", str(vmid)], timeout=15)
    if proc.returncode != 0:
        return "unknown"
    parts = proc.stdout.strip().split()
    return parts[1] if len(parts) >= 2 else "unknown"


def vm_active_conf_text(cfg: HandoffConfig, vmid: int) -> str:
    """Return only the active top-level stanza of a Proxmox VM .conf (excluding [snapshot]/[PENDING])."""
    path = os.path.join(cfg.pve_conf_dir, f"{vmid}.conf")
    lines: list[str] = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lstrip().startswith("["):
                    break
                lines.append(line)
    except OSError:
        return ""
    return "".join(lines)


def vm_lock_name(cfg: HandoffConfig, vmid: int) -> str:
    text = vm_active_conf_text(cfg, vmid)
    match = re.search(r"^lock:\s*(\S+)", text, flags=re.MULTILINE)
    return match.group(1) if match else ""


def vm_pid_exists(cfg: HandoffConfig, vmid: int) -> bool:
    return os.path.exists(os.path.join(cfg.qemu_run_dir, f"{vmid}.pid"))


def vm_cleanup_flag_exists(cfg: HandoffConfig, vmid: int) -> bool:
    return os.path.exists(os.path.join(cfg.qemu_run_dir, f"{vmid}.cleanup"))


def is_win_rebooting(cfg: HandoffConfig) -> bool:
    return os.path.exists(os.path.join(cfg.qemu_run_dir, f"{cfg.win_vmid}.reboot"))


def is_host_stopping() -> bool:
    p1 = run_cmd(["systemctl", "is-system-running"], timeout=10)
    if p1.stdout.strip() == "stopping":
        return True
    p2 = run_cmd(["systemctl", "is-active", "pve-guests.service"], timeout=10)
    if p2.stdout.strip() == "deactivating":
        return True
    return False


def is_auto_handoff_paused(cfg: HandoffConfig) -> tuple[bool, str]:
    if os.path.exists(cfg.disable_file_persistent):
        return True, "disabled"
    if os.path.exists(cfg.pause_file_temp):
        return True, "paused"
    return False, "enabled"


def _atomic_write_private(path: str, content: str) -> None:
    tmp = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def set_win_wanted(cfg: HandoffConfig) -> None:
    try:
        _atomic_write_private(cfg.win_wanted_file, f"{time.time():.3f}\n")
    except OSError as exc:
        log(cfg, f"WARN: failed to write {cfg.win_wanted_file}: {exc}", stderr=True)


def clear_win_wanted(cfg: HandoffConfig) -> None:
    try:
        os.unlink(cfg.win_wanted_file)
    except OSError:
        pass


def is_win_wanted_fresh(cfg: HandoffConfig) -> bool:
    try:
        st = os.stat(cfg.win_wanted_file)
    except FileNotFoundError:
        return False
    age = time.time() - st.st_mtime
    if age < cfg.effective_win_wanted_ttl_sec:
        return True
    if vm_status(cfg.win_vmid) == "running":
        return True
    clear_win_wanted(cfg)
    return False


def pci_reservations_for_gpu(cfg: HandoffConfig) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    try:
        with open(cfg.pci_reservation_file, "r", encoding="utf-8") as fh:
            for raw in fh:
                parts = raw.strip().split()
                if len(parts) >= 2 and parts[0].startswith(cfg.gpu_pci_base):
                    try:
                        out.append((parts[0], int(parts[1])))
                    except ValueError:
                        out.append((parts[0], -1))
    except OSError:
        pass
    return out


def wait_pci_released(
    cfg: HandoffConfig,
    *,
    allowed_vmid: int | None = None,
    timeout: int | None = None,
) -> bool:
    limit = cfg.pci_release_timeout_sec if timeout is None else timeout
    deadline = time.monotonic() + limit
    while True:
        res = pci_reservations_for_gpu(cfg)
        blocking = [item for item in res if item[1] != allowed_vmid]
        if not blocking:
            return True
        if time.monotonic() >= deadline:
            log(cfg, f"WARN: PCI {cfg.gpu_pci_base} still reserved by {blocking} after {limit}s", stderr=True)
            return False
        time.sleep(0.5)


def host_mem_summary() -> str:
    mem_total_kb = 0
    mem_avail_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
    except OSError:
        return "unknown"
    if mem_total_kb <= 0:
        return "unknown"
    total_gib = mem_total_kb / (1024 * 1024)
    avail_gib = mem_avail_kb / (1024 * 1024)
    used_gib = max(0.0, total_gib - avail_gib)
    return f"Host RAM used {used_gib:.1f} / {total_gib:.1f} GiB (available {avail_gib:.1f} GiB)"


@contextmanager
def handoff_lock(cfg: HandoffConfig, timeout_sec: int | None = None) -> Iterator[None]:
    limit = cfg.effective_lock_timeout_sec if timeout_sec is None else timeout_sec
    fd = os.open(cfg.lock_file, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    os.set_inheritable(fd, False)
    deadline = time.monotonic() + limit
    acquired = False
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting {limit}s for {cfg.lock_file}")
                time.sleep(0.5)
        yield
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def sign_webhook(secret_key: str, path: str, timestamp: str, event_id: str, raw_body: bytes) -> str:
    """Compute hex HMAC-SHA256 over POST\\n<path>\\n<timestamp>\\n<event_id>\\n<sha256(body)>."""
    body_sha256 = hashlib.sha256(raw_body).hexdigest()
    payload = "\n".join(["POST", path, str(timestamp), event_id, body_sha256]).encode("utf-8")
    return hmac.new(secret_key.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def post_json(
    url: str,
    payload: dict,
    headers: dict[str, str],
    *,
    secret: str = "",
    attempts: int = 2,
    timeout: int = 12,
) -> tuple[bool, int, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False, 0, "invalid webhook URL scheme"

    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    if secret:
        ts = str(int(time.time()))
        event_id = f"pve-gpu-{uuid.uuid4().hex[:16]}"
        sig = sign_webhook(secret, parsed.path or "/", ts, event_id, raw)
        req_headers["X-Webhook-Timestamp"] = ts
        req_headers["X-Webhook-Event-Id"] = event_id
        req_headers["X-Webhook-Signature"] = f"sha256={sig}"

    last_status = 0
    last_detail = ""
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, data=raw, method="POST", headers=req_headers)
        try:
            with _WEBHOOK_OPENER.open(req, timeout=timeout) as resp:
                status = resp.status
                body = resp.read(512).decode("utf-8", "replace").strip()
                if 200 <= status < 300:
                    return True, status, body
                last_status = status
                last_detail = body
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            try:
                last_detail = exc.read(512).decode("utf-8", "replace").strip()
            except Exception:
                last_detail = str(exc)
        except Exception as exc:
            last_status = 0
            last_detail = f"{type(exc).__name__}: {exc}"
        if attempt < attempts:
            time.sleep(2)
    return False, last_status, last_detail


def send_webhook(
    cfg: HandoffConfig,
    title: str,
    message: str,
    *,
    severity: str = "info",
    event_code: str = "gpu_handoff",
) -> bool:
    ts = now_iso()
    any_ok = False

    if cfg.webhook_url:
        headers: dict[str, str] = {}
        if cfg.webhook_header_name and cfg.webhook_header_value:
            headers[cfg.webhook_header_name] = cfg.webhook_header_value

        if cfg.webhook_format == "pve-relay":
            payload = {
                "title": title,
                "message": message,
                "severity": severity,
                "pve_type": f"gpu-handoff:{event_code}",
                "hostname": cfg.hostname_label,
                "timestamp": ts,
            }
        else:
            payload = {
                "type": f"pve.gpu_handoff.{event_code}",
                "severity": severity,
                "title": title,
                "summary": title,
                "message": message,
                "hostname": cfg.hostname_label,
                "timestamp": ts,
            }
        ok, status, detail = post_json(
            cfg.webhook_url,
            payload,
            headers,
            secret=cfg.webhook_secret,
        )
        if ok:
            log(cfg, f"webhook delivered: event={event_code} status={status}")
            any_ok = True
        else:
            log(cfg, f"WARN: primary webhook failed: event={event_code} status={status} detail={detail[:200]}", stderr=True)

    if cfg.extra_webhook_url:
        extra_headers: dict[str, str] = {}
        if cfg.extra_webhook_header_name and cfg.extra_webhook_header_value:
            extra_headers[cfg.extra_webhook_header_name] = cfg.extra_webhook_header_value
        extra_payload = {
            "event": event_code,
            "severity": severity,
            "title": title,
            "message": message,
            "hostname": cfg.hostname_label,
            "timestamp": ts,
        }
        ok, status, detail = post_json(cfg.extra_webhook_url, extra_payload, extra_headers)
        if ok:
            log(cfg, f"extra webhook delivered: event={event_code} status={status}")
            any_ok = True
        else:
            log(cfg, f"WARN: extra webhook failed: event={event_code} status={status} detail={detail[:200]}", stderr=True)

    return any_ok


def spawn_detached(cfg: HandoffConfig, unit_prefix: str, args: list[str]) -> None:
    unit = f"{unit_prefix}-{int(time.time())}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    proc = run_cmd(
        [
            "systemd-run",
            "--no-block",
            "--collect",
            f"--unit={unit}",
            f"--description=PVE GPU handoff ({unit_prefix})",
            "--",
            sys.executable,
            cfg.script_path,
            "--config",
            cfg.config_path,
            *args,
        ],
        timeout=15,
    )
    if proc.returncode != 0:
        log(cfg, f"WARN: systemd-run {unit} returned {proc.returncode}: {proc.stderr.strip()}", stderr=True)


def stop_linux_vm_cleanly(cfg: HandoffConfig) -> tuple[bool, bool, float, str]:
    """Stop the Linux VM gracefully (fallback force-stop). Returns (ok, forced, elapsed_sec, err)."""
    t0 = time.monotonic()
    if (
        vm_status(cfg.linux_vmid) == "stopped"
        and not vm_pid_exists(cfg, cfg.linux_vmid)
        and not vm_cleanup_flag_exists(cfg, cfg.linux_vmid)
    ):
        return True, False, 0.0, ""

    log(
        cfg,
        f"VM {cfg.win_vmid} ({cfg.win_name}) starting: gracefully shutting down VM {cfg.linux_vmid} ({cfg.linux_name})...",
        stderr=True,
    )
    last_err = ""
    shut_proc = run_cmd(
        ["qm", "shutdown", str(cfg.linux_vmid), "--timeout", str(cfg.linux_shutdown_timeout_sec)],
        timeout=cfg.linux_shutdown_timeout_sec + 15,
    )
    if shut_proc.returncode != 0:
        last_err = (shut_proc.stderr or shut_proc.stdout).strip()[:300]
        log(cfg, f"WARN: qm shutdown {cfg.linux_vmid} exited {shut_proc.returncode}: {last_err}", stderr=True)

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if (
            vm_status(cfg.linux_vmid) == "stopped"
            and not vm_pid_exists(cfg, cfg.linux_vmid)
            and not vm_cleanup_flag_exists(cfg, cfg.linux_vmid)
        ):
            return True, False, round(time.monotonic() - t0, 1), ""
        time.sleep(0.5)

    if vm_status(cfg.linux_vmid) == "stopped" and not vm_pid_exists(cfg, cfg.linux_vmid):
        return True, False, round(time.monotonic() - t0, 1), ""

    log(cfg, f"WARN: VM {cfg.linux_vmid} did not stop gracefully; falling back to qm stop...", stderr=True)
    stop_proc = run_cmd(
        ["qm", "stop", str(cfg.linux_vmid), "--timeout", str(cfg.linux_force_stop_timeout_sec)],
        timeout=cfg.linux_force_stop_timeout_sec + 15,
    )
    if stop_proc.returncode != 0:
        last_err = (stop_proc.stderr or stop_proc.stdout).strip()[:300] or last_err
        log(cfg, f"WARN: qm stop {cfg.linux_vmid} exited {stop_proc.returncode}: {last_err}", stderr=True)

    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if (
            vm_status(cfg.linux_vmid) == "stopped"
            and not vm_pid_exists(cfg, cfg.linux_vmid)
            and not vm_cleanup_flag_exists(cfg, cfg.linux_vmid)
        ):
            return True, True, round(time.monotonic() - t0, 1), ""
        time.sleep(0.5)

    if vm_status(cfg.linux_vmid) == "stopped" and not vm_pid_exists(cfg, cfg.linux_vmid):
        return True, True, round(time.monotonic() - t0, 1), ""

    err_detail = f"VM {cfg.linux_vmid} still running after graceful shutdown and force stop"
    if last_err:
        err_detail = f"{err_detail} ({last_err})"
    return False, True, round(time.monotonic() - t0, 1), err_detail


def ensure_linux_vm_config(cfg: HandoffConfig) -> None:
    text = vm_active_conf_text(cfg, cfg.linux_vmid)
    args: list[str] = []
    if not re.search(rf"^memory:\s*{cfg.linux_run_mem_mib}\b", text, flags=re.MULTILINE):
        args.extend(["--memory", str(cfg.linux_run_mem_mib)])
    if not re.search(rf"^hostpci0:\s*{re.escape(cfg.gpu_pci_base)}\b", text, flags=re.MULTILINE):
        args.extend(["--hostpci0", cfg.linux_hostpci0])
    if args:
        joined = " ".join(args)
        log(cfg, f"Reconciling VM {cfg.linux_vmid} config: qm set {cfg.linux_vmid} {joined}")
        proc = run_cmd(["qm", "set", str(cfg.linux_vmid), *args], timeout=30)
        if proc.returncode != 0:
            raise RuntimeError(f"qm set {cfg.linux_vmid} failed: {proc.stderr.strip()}")


def probe_basalt_loaded(cfg: HandoffConfig) -> tuple[bool, str]:
    if not cfg.linux_health_url:
        return False, ""
    parsed = urllib.parse.urlparse(cfg.linux_health_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False, ""
    try:
        with _DIRECT_LAN_OPENER.open(cfg.linux_health_url, timeout=3) as resp:
            body = resp.read(2048).decode("utf-8", "replace").strip()
            if resp.status == 200:
                data = json.loads(body)
                if isinstance(data, dict) and data.get("loaded") is True and not data.get("paused"):
                    return True, body
    except Exception:
        pass
    return False, ""


def handle_win_pre_start(cfg: HandoffConfig) -> int:
    if vm_lock_name(cfg, cfg.win_vmid) == "backup":
        try:
            with handoff_lock(cfg, timeout_sec=30):
                linux_busy = (
                    vm_status(cfg.linux_vmid) != "stopped"
                    or vm_pid_exists(cfg, cfg.linux_vmid)
                    or vm_cleanup_flag_exists(cfg, cfg.linux_vmid)
                    or any(v != cfg.win_vmid for _, v in pci_reservations_for_gpu(cfg))
                )
                if linux_busy:
                    log(
                        cfg,
                        f"BLOCKED: VM {cfg.win_vmid} ({cfg.win_name}) has lock=backup while VM {cfg.linux_vmid} ({cfg.linux_name}) "
                        f"or another VM holds {cfg.gpu_pci_base}; refusing temporary backup KVM start so VM {cfg.linux_vmid} is not stopped.",
                        stderr=True,
                    )
                    return 1
                log(
                    cfg,
                    f"VM {cfg.win_vmid} ({cfg.win_name}) has lock=backup and VM {cfg.linux_vmid} is stopped; "
                    f"allowing temporary backup KVM start without GPU handoff.",
                    stderr=True,
                )
                return 0
        except Exception as exc:
            log(cfg, f"ERROR in VM {cfg.win_vmid} pre-start (lock=backup): {exc}", stderr=True)
            return 1

    set_win_wanted(cfg)
    try:
        with handoff_lock(cfg):
            had_linux = (
                vm_status(cfg.linux_vmid) != "stopped"
                or vm_pid_exists(cfg, cfg.linux_vmid)
                or vm_cleanup_flag_exists(cfg, cfg.linux_vmid)
            )
            ok, forced, stop_sec, err = stop_linux_vm_cleanly(cfg)
            if not ok:
                clear_win_wanted(cfg)
                log(cfg, f"ERROR: {err}; aborting VM {cfg.win_vmid} start.", stderr=True)
                spawn_detached(
                    cfg,
                    "pve-gpu-notify-err",
                    [
                        "notify-custom",
                        "error",
                        "win_start_blocked",
                        f"GPU handoff failed: VM {cfg.win_vmid} start aborted",
                        f"Could not stop VM {cfg.linux_vmid} ({cfg.linux_name}) before starting VM {cfg.win_vmid} ({cfg.win_name}): {err}",
                    ],
                )
                return 1

            if not wait_pci_released(cfg, allowed_vmid=cfg.win_vmid):
                clear_win_wanted(cfg)
                err_msg = f"PCI device {cfg.gpu_pci_base} still reserved by another VM"
                log(cfg, f"ERROR: {err_msg}; aborting VM {cfg.win_vmid} start.", stderr=True)
                spawn_detached(
                    cfg,
                    "pve-gpu-notify-err",
                    [
                        "notify-custom",
                        "error",
                        "win_pci_busy",
                        f"GPU handoff failed: PCI {cfg.gpu_pci_base} still busy",
                        f"Timed out waiting for {cfg.gpu_pci_base} release before starting VM {cfg.win_vmid} ({cfg.win_name}).",
                    ],
                )
                return 1

            if had_linux:
                time.sleep(1.5)

            meta = {
                "stopped_linux": had_linux,
                "forced_stop": forced,
                "linux_stop_sec": stop_sec,
                "ts": time.time(),
            }
            try:
                _atomic_write_private(cfg.last_prestart_file, json.dumps(meta))
            except OSError:
                pass
            log(
                cfg,
                f"VM {cfg.win_vmid} pre-start ready: stopped_linux={had_linux} forced={forced} stop_sec={stop_sec}s",
                stderr=True,
            )
            return 0
    except Exception as exc:
        clear_win_wanted(cfg)
        log(cfg, f"ERROR in VM {cfg.win_vmid} pre-start: {exc}", stderr=True)
        return 1


def handle_win_post_start(cfg: HandoffConfig) -> int:
    clear_win_wanted(cfg)
    if vm_lock_name(cfg, cfg.win_vmid) == "backup":
        log(
            cfg,
            f"VM {cfg.win_vmid} ({cfg.win_name}) post-start during lock=backup; suppressing Windows-started webhook.",
        )
        return 0
    spawn_detached(cfg, "pve-gpu-notify-win", ["notify-win-started"])
    return 0


def cmd_notify_win_started(cfg: HandoffConfig) -> int:
    meta: dict = {}
    try:
        with open(cfg.last_prestart_file, "r", encoding="utf-8") as fh:
            loaded = json.load(fh)
            if isinstance(loaded, dict) and (time.time() - float(loaded.get("ts", 0))) < 300:
                meta = loaded
    except Exception:
        pass
    try:
        os.unlink(cfg.last_prestart_file)
    except OSError:
        pass

    stopped_linux = bool(meta.get("stopped_linux", False))
    forced = bool(meta.get("forced_stop", False))
    stop_sec = meta.get("linux_stop_sec", 0.0)
    mem_info = host_mem_summary()

    if stopped_linux:
        mode = "force-stopped" if forced else "gracefully stopped"
        linux_line = f"- Automatically {mode} VM {cfg.linux_vmid} ({cfg.linux_name}) in {stop_sec}s"
        severity = "warning" if forced else "info"
    else:
        linux_line = f"- VM {cfg.linux_vmid} ({cfg.linux_name}) was already stopped"
        severity = "info"

    title = f"GPU Handoff: {cfg.win_name} (VM {cfg.win_vmid}) started"
    message = (
        f"{cfg.win_name} (VM {cfg.win_vmid}) started and claimed the GPU.\n"
        f"{linux_line}\n"
        f"- Assigned PCI {cfg.gpu_pci_base} and {cfg.win_mem_gib} GiB RAM to VM {cfg.win_vmid}\n"
        f"- {mem_info}"
    )
    send_webhook(cfg, title, message, severity=severity, event_code="windows_started")
    return 0


def handle_win_post_stop(cfg: HandoffConfig) -> int:
    clear_win_wanted(cfg)

    if is_host_stopping():
        log(cfg, "PVE host is stopping; skipping return-to-linux handoff.")
        return 0

    if is_win_rebooting(cfg):
        log(cfg, f"VM {cfg.win_vmid} reboot flag present; keeping GPU for Windows reboot.")
        return 0

    lock_name = vm_lock_name(cfg, cfg.win_vmid)
    if lock_name:
        log(cfg, f"VM {cfg.win_vmid} has active lock ({lock_name}); skipping return-to-linux handoff.")
        return 0

    paused, mode = is_auto_handoff_paused(cfg)
    if paused:
        log(cfg, f"Auto-handoff is {mode}; skipping VM {cfg.linux_vmid} auto-start after Windows shutdown.")
        spawn_detached(
            cfg,
            "pve-gpu-notify-paused",
            [
                "notify-custom",
                "info",
                "windows_stopped_handoff_paused",
                f"{cfg.win_name} (VM {cfg.win_vmid}) stopped (auto-handoff {mode})",
                f"{cfg.win_name} (VM {cfg.win_vmid}) stopped while auto-handoff is {mode}; VM {cfg.linux_vmid} ({cfg.linux_name}) remains stopped.",
            ],
        )
        return 0

    log(cfg, f"VM {cfg.win_vmid} post-stop detected: scheduling async return-to-linux handoff to VM {cfg.linux_vmid}.")
    spawn_detached(cfg, "pve-gpu-return-linux", ["return-to-linux"])
    return 0


def cmd_return_to_linux(cfg: HandoffConfig, *, no_settle: bool = False, manual: bool = False) -> int:
    t0 = time.monotonic()
    if not no_settle and cfg.return_settle_sec > 0:
        time.sleep(cfg.return_settle_sec)

    def should_abort_reason() -> str:
        if is_host_stopping():
            return "PVE host is stopping"
        if not manual:
            paused, mode = is_auto_handoff_paused(cfg)
            if paused:
                return f"auto-handoff is {mode}"
        if is_win_rebooting(cfg):
            return f"VM {cfg.win_vmid} reboot flag detected"
        if is_win_wanted_fresh(cfg):
            return f"VM {cfg.win_vmid} start requested"
        win_state = vm_status(cfg.win_vmid)
        if win_state != "stopped":
            return f"VM {cfg.win_vmid} is no longer stopped ({win_state})"
        lock_name = vm_lock_name(cfg, cfg.win_vmid)
        if lock_name:
            return f"VM {cfg.win_vmid} has lock={lock_name}"
        return ""

    reason = should_abort_reason()
    if reason:
        log(cfg, f"return-to-linux aborted before lock: {reason}")
        return 0

    started_now = False
    try:
        with handoff_lock(cfg):
            reason = should_abort_reason()
            if reason:
                log(cfg, f"return-to-linux aborted inside lock: {reason}")
                return 0

            if not wait_pci_released(cfg, allowed_vmid=cfg.linux_vmid):
                err_msg = f"PCI {cfg.gpu_pci_base} still reserved; cannot start VM {cfg.linux_vmid}"
                log(cfg, f"ERROR: {err_msg}", stderr=True)
                send_webhook(
                    cfg,
                    f"GPU handoff failed: cannot start VM {cfg.linux_vmid} ({cfg.linux_name})",
                    f"{cfg.win_name} (VM {cfg.win_vmid}) stopped, but {err_msg}.",
                    severity="error",
                    event_code="linux_return_pci_busy",
                )
                return 1

            if vm_status(cfg.linux_vmid) != "running":
                ensure_linux_vm_config(cfg)
                log(
                    cfg,
                    f"Starting VM {cfg.linux_vmid} ({cfg.linux_name}) with PCI {cfg.gpu_pci_base} and {cfg.linux_run_mem_mib} MiB RAM...",
                )
                proc = run_cmd(["qm", "start", str(cfg.linux_vmid)], timeout=90)
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout).strip()[:400]
                    log(cfg, f"ERROR: qm start {cfg.linux_vmid} failed: {err}", stderr=True)
                    if not is_win_wanted_fresh(cfg) and vm_status(cfg.win_vmid) == "stopped":
                        send_webhook(
                            cfg,
                            f"GPU handoff failed: VM {cfg.linux_vmid} ({cfg.linux_name}) failed to start",
                            f"{cfg.win_name} (VM {cfg.win_vmid}) stopped, but qm start {cfg.linux_vmid} failed:\n{err}",
                            severity="error",
                            event_code="linux_start_failed",
                        )
                    return 1
                started_now = True
            else:
                log(cfg, f"VM {cfg.linux_vmid} is already running; proceeding to health readiness check.")
    except Exception as exc:
        log(cfg, f"ERROR during return-to-linux lock phase: {exc}", stderr=True)
        if not is_win_wanted_fresh(cfg) and vm_status(cfg.win_vmid) == "stopped":
            send_webhook(
                cfg,
                f"GPU handoff error: VM {cfg.linux_vmid} ({cfg.linux_name})",
                f"Exception while returning GPU after VM {cfg.win_vmid} shutdown: {exc}",
                severity="error",
                event_code="linux_return_exception",
            )
        return 1

    linux_mem_gib = round(cfg.linux_run_mem_mib / 1024, 1)
    action_note = "auto-started" if started_now else "already running"

    # If no health endpoint is configured, confirm VM boot immediately without spinning.
    if not cfg.linux_health_url:
        elapsed = round(time.monotonic() - t0, 1)
        mem_info = host_mem_summary()
        title = f"GPU Returned: VM {cfg.linux_vmid} ({cfg.linux_name}) started"
        message = (
            f"{cfg.win_name} (VM {cfg.win_vmid}) stopped; returned PCI {cfg.gpu_pci_base} and {linux_mem_gib:g} GiB RAM to VM {cfg.linux_vmid} ({cfg.linux_name}).\n"
            f"- VM {cfg.linux_vmid} {action_note} in {elapsed}s (health polling disabled: LINUX_HEALTH_URL is empty)\n"
            f"- {mem_info}"
        )
        send_webhook(cfg, title, message, severity="info", event_code="linux_started")
        log(cfg, f"return-to-linux complete: VM {cfg.linux_vmid} started in {elapsed}s (no health URL)")
        return 0

    # Lock is released before polling so Windows startup can preempt cleanly mid-load.
    deadline = time.monotonic() + cfg.basalt_ready_timeout_sec
    loaded = False
    while time.monotonic() < deadline:
        if is_host_stopping() or is_win_wanted_fresh(cfg) or vm_status(cfg.win_vmid) != "stopped":
            log(cfg, "return-to-linux health monitor preempted by Windows VM or host shutdown; exiting quietly.")
            return 0
        if vm_status(cfg.linux_vmid) != "running":
            log(cfg, f"VM {cfg.linux_vmid} stopped during startup wait; exiting quietly.")
            return 0
        ok, _ = probe_basalt_loaded(cfg)
        if ok:
            loaded = True
            break
        time.sleep(2)

    elapsed = round(time.monotonic() - t0, 1)
    mem_info = host_mem_summary()

    if loaded:
        title = f"GPU Returned: VM {cfg.linux_vmid} ({cfg.linux_name}) ready"
        message = (
            f"{cfg.win_name} (VM {cfg.win_vmid}) stopped; returned PCI {cfg.gpu_pci_base} and {linux_mem_gib:g} GiB RAM to VM {cfg.linux_vmid} ({cfg.linux_name}).\n"
            f"- VM {cfg.linux_vmid} {action_note}; inference service loaded=true in {elapsed}s\n"
            f"- {mem_info}"
        )
        send_webhook(cfg, title, message, severity="info", event_code="linux_ready")
        log(cfg, f"return-to-linux complete: VM {cfg.linux_vmid} loaded=true in {elapsed}s")
        return 0

    if not is_win_wanted_fresh(cfg) and vm_status(cfg.win_vmid) == "stopped":
        title = f"GPU Return Warning: VM {cfg.linux_vmid} booted but service not ready"
        message = (
            f"{cfg.win_name} (VM {cfg.win_vmid}) stopped and VM {cfg.linux_vmid} ({cfg.linux_name}) started with PCI {cfg.gpu_pci_base}, "
            f"but health endpoint did not report loaded=true within {cfg.basalt_ready_timeout_sec}s.\n"
            f"- Check Basalt logs inside VM {cfg.linux_vmid}\n"
            f"- {mem_info}"
        )
        send_webhook(cfg, title, message, severity="warning", event_code="linux_basalt_timeout")
        log(cfg, f"WARN: VM {cfg.linux_vmid} started but not loaded within {cfg.basalt_ready_timeout_sec}s", stderr=True)
    return 0


def handle_linux_pre_start(cfg: HandoffConfig) -> int:
    win_lock = vm_lock_name(cfg, cfg.win_vmid)
    if (
        vm_status(cfg.win_vmid) != "stopped"
        or vm_pid_exists(cfg, cfg.win_vmid)
        or vm_cleanup_flag_exists(cfg, cfg.win_vmid)
        or is_win_wanted_fresh(cfg)
        or is_win_rebooting(cfg)
        or bool(win_lock)
    ):
        reason = f"lock={win_lock}" if win_lock else "running, starting, rebooting, or cleaning up"
        msg = (
            f"Refusing to start VM {cfg.linux_vmid} ({cfg.linux_name}): "
            f"VM {cfg.win_vmid} ({cfg.win_name}) is {reason} and has priority over PCI {cfg.gpu_pci_base}."
        )
        log(cfg, f"BLOCKED: {msg}", stderr=True)
        return 1
    return 0


def cmd_hook(cfg: HandoffConfig, vmid_str: str, phase: str) -> int:
    try:
        vmid = int(vmid_str)
    except ValueError:
        log(cfg, f"ERROR: invalid vmid {vmid_str!r}", stderr=True)
        return 1

    if vmid == cfg.win_vmid:
        if phase == "pre-start":
            return handle_win_pre_start(cfg)
        if phase == "post-start":
            return handle_win_post_start(cfg)
        if phase == "post-stop":
            return handle_win_post_stop(cfg)
        return 0

    if vmid == cfg.linux_vmid:
        if phase == "pre-start":
            return handle_linux_pre_start(cfg)
        return 0

    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    config_path: str | None = None
    if len(args) >= 2 and args[0] == "--config":
        config_path = args[1]
        args = args[2:]

    if not args:
        print(
            "Usage: pve_gpu_handoff.py [--config <env>] "
            "{hook <vmid> <phase>|notify-win-started|return-to-linux [--no-settle] [--manual]|"
            "notify-custom <severity> <event> <title> <message>}",
            file=sys.stderr,
        )
        return 2

    cfg = load_config(config_path)
    cmd = args[0]
    if cmd == "hook" and len(args) >= 3:
        return cmd_hook(cfg, args[1], args[2])
    if cmd == "notify-win-started":
        return cmd_notify_win_started(cfg)
    if cmd == "return-to-linux":
        return cmd_return_to_linux(
            cfg,
            no_settle="--no-settle" in args[1:],
            manual="--manual" in args[1:],
        )
    if cmd == "notify-custom" and len(args) >= 5:
        send_webhook(cfg, args[3], args[4], severity=args[1], event_code=args[2])
        return 0

    print(f"Unknown command/args: {args}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
