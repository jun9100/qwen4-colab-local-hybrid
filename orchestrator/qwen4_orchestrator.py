#!/usr/bin/env python3
"""Hybrid Qwen4 orchestrator: Local GPU (e.g. RTX 5060 Ti, Basalt + llm-ctl) <-> Google Colab L4 pool.

Pure Python 3 stdlib (no third-party dependencies).
Supports:
  - Both `colab-ext` (`colab -a acc-01 ...`) and standalone `adc` (`colab --auth=adc --config ...`)
  - Both Sub2API HTTP Admin API (`/api/v1/admin/accounts/{id}/{clear-error,schedulable}` + PATCH fallback)
    and `sub2api-admin.js` CLI fallback
  - Dynamic `docker://<container>:<port>` proxy resolution (survives container IP changes)
  - Zero-downtime Sub2API handoffs, zombie session reaping, and HMAC-SHA256 Webhook alerts
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import fcntl
import gzip
import hashlib
import hmac
import http.client
import io
import json
import os
import re
import shlex
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path("/srv/colab-pool/config.env")
DEFAULT_CTL_URL = "http://127.0.0.1:18086"
DEFAULT_CTL_TOKEN_FILE = "/srv/colab-pool/ctl-token"
COLAB_REMOTE_SERVER_PORT = 18080
SCHEMA_VERSION = 1
_LOCAL_TUNNEL_PROCS: dict[int, subprocess.Popen[Any]] = {}
_LOCAL_TUNNEL_EXIT_CODES: dict[int, int | None] = {}


def now_ts() -> float:
    return time.time()


def iso_now(ts: float | None = None) -> str:
    return dt.datetime.fromtimestamp(ts if ts is not None else now_ts()).astimezone().isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[{iso_now()}] {msg}", file=sys.stderr, flush=True)


def load_env_file(path: Path) -> dict[str, str]:
    """Parse a simple POSIX KEY=VALUE env file (supports single/double quotes and comments)."""
    data: dict[str, str] = {}
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        data[key] = val
    return data


def cfg_int(cfg: dict[str, str], key: str, default: int) -> int:
    raw = cfg.get(key, "").strip()
    return int(raw) if raw else default


def cfg_float(cfg: dict[str, str], key: str, default: float) -> float:
    raw = cfg.get(key, "").strip()
    return float(raw) if raw else default


def cfg_bool(cfg: dict[str, str], key: str, default: bool = False) -> bool:
    raw = cfg.get(key, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def account_ids_from(cfg: dict[str, str]) -> list[str]:
    raw = cfg.get("ACCOUNT_IDS", "")
    return [tok for tok in re.split(r"[\s,]+", raw.strip()) if tok]


def priority_account_ids_from(cfg: dict[str, str]) -> list[str]:
    raw = cfg.get("PRIORITY_ACCOUNT_IDS", "")
    return [tok for tok in re.split(r"[\s,]+", raw.strip()) if tok]


def pool_dir_from(cfg: dict[str, str]) -> Path:
    return Path(cfg.get("POOL_DIR", "/srv/colab-pool"))


def state_path_from(cfg: dict[str, str]) -> Path:
    return pool_dir_from(cfg) / "orchestrator-state.json"


def colab_bin_from(cfg: dict[str, str]) -> str:
    explicit = cfg.get("COLAB_BIN", "").strip()
    if explicit:
        return explicit
    venv_bin = pool_dir_from(cfg) / "venv" / "bin" / "colab"
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    return "colab"


def colab_auth_mode_from(cfg: dict[str, str]) -> str:
    mode = cfg.get("COLAB_AUTH_MODE", "adc").strip().lower()
    if mode not in ("adc", "colab-ext"):
        raise ValueError(f"Unsupported COLAB_AUTH_MODE: {mode}")
    return mode


def colab_engine_from(cfg: dict[str, str]) -> str:
    engine = cfg.get("COLAB_ENGINE", "llama.cpp").strip().lower()
    if engine in ("", "llama", "llama.cpp", "llama-cpp"):
        return "llama.cpp"
    if engine in ("basalt", "basalt-ada", "basalt_ada"):
        return "basalt-ada"
    raise ValueError(f"Unsupported COLAB_ENGINE: {engine}")


def colab_bootstrap_transport_from(cfg: dict[str, str]) -> str:
    mode = cfg.get("COLAB_BOOTSTRAP_TRANSPORT", "ssh").strip().lower()
    if mode in ("", "ssh"):
        return "ssh"
    if mode == "exec":
        return "exec"
    raise ValueError(f"Unsupported COLAB_BOOTSTRAP_TRANSPORT: {mode}")


def strip_jupyter_bash_magic(script: str) -> str:
    if script.startswith("%%bash\n"):
        return script[len("%%bash\n"):]
    return script


def is_local_port_open(port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def tunnel_stderr_path(cfg: dict[str, str], local_port: int) -> Path:
    return pool_dir_from(cfg) / f"ssh-tunnel-{local_port}.log"


def read_tunnel_stderr(cfg: dict[str, str], local_port: int, *, max_chars: int = 300) -> str:
    path = tunnel_stderr_path(cfg, local_port)
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    text = raw[-2000:].strip()
    if not text:
        return ""
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<email>", text)
    text = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "<secret>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def tunnel_exit_code(pid: int | None) -> int | None:
    if not pid:
        return None
    proc = _LOCAL_TUNNEL_PROCS.get(pid)
    if proc is not None:
        return proc.poll()
    return _LOCAL_TUNNEL_EXIT_CODES.get(pid)


def is_tunnel_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 1:
        return False
    proc = _LOCAL_TUNNEL_PROCS.get(pid)
    if proc is not None:
        rc = proc.poll()
        if rc is not None:
            _LOCAL_TUNNEL_EXIT_CODES[pid] = rc
            _LOCAL_TUNNEL_PROCS.pop(pid, None)
            return False
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def resolve_proxy_url(raw: str, *, runner=subprocess.run) -> str:
    """Resolve `docker://<container>:<port>` to `http://<container-ip>:<port>`; pass other URLs through."""
    val = (raw or "").strip()
    if not val:
        return ""
    if not val.startswith("docker://"):
        return val
    target = val[len("docker://"):].strip("/")
    if ":" in target:
        container, port = target.rsplit(":", 1)
    else:
        container, port = target, "2080"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", container) or not port.isdigit():
        raise ValueError(f"Invalid docker:// proxy spec: {raw}")
    res = runner(
        ["docker", "inspect", container, "--format", "{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to inspect proxy container {container}: {res.stderr.strip()}")
    ips = [tok for tok in res.stdout.strip().split() if tok]
    if not ips:
        raise RuntimeError(f"Proxy container {container} has no IP address")
    return f"http://{ips[0]}:{port}"


def default_state() -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "active_backend": "none",  # "none" | "local" | "colab"
        "active_slot": None,       # "a" | "b"
        "active_account": None,    # e.g. "01"
        "active_session": None,    # e.g. "qwen4-slot-a"
        "active_tunnel_pid": None,
        "active_colab_engine": None,
        "active_colab_gpu": None,
        "shift_started_at": None,
        "consecutive_health_fails": 0,
        "local_backoff_until": 0.0,
        "local_skip_alert_at": 0.0,
        "daytime_fallback_retry_at": 0.0,
        "fallback_gpu_recover_at": 0.0,
        "emergency_fallback_retry_at": 0.0,
        "colab_outage_backoff_until": 0.0,
        "colab_rotation_backoff_until": 0.0,
        "colab_alert_at": 0.0,
        "last_ttft_check_at": 0.0,
        "last_dashboard_sync_at": 0.0,
        "accounts": {},            # id -> {auth_ok, remaining_cu, rate_cu_hr, last_used_at, cooldown_until, last_audit_at, last_error}
        "ttft_alert": {},          # {breach_streak, normal_streak, active, last_alert_at, last_breach_at, last_sample_at, last_reason}
        "updated_at": None,
    }


def load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return default_state()
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            return default_state()
        merged = default_state()
        merged.update(parsed)
        if not isinstance(merged.get("accounts"), dict):
            merged["accounts"] = {}
        return merged
    except (OSError, ValueError):
        return default_state()


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = iso_now()
    tmp = path.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


@contextmanager
def file_lock(lock_path: Path, *, wait_sec: float = 0.0):
    wait = max(0.0, float(wait_sec))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    deadline = time.monotonic() + wait
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError(f"Another orchestrator instance holds lock: {lock_path}") from None
                time.sleep(min(0.5, remaining))
    except BaseException:
        os.close(fd)
        raise
    try:
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


# ---------------------------------------------------------------------------
# Pure scheduling & selection logic (covered by test_orchestrator.py)
# ---------------------------------------------------------------------------

def in_local_window(now_dt: dt.datetime, start_hour: int, end_hour: int) -> bool:
    """Return True when local clock hour is within [start_hour, end_hour), wrapping midnight cleanly."""
    if not (0 <= start_hour <= 23 and 0 <= end_hour <= 23):
        raise ValueError("start_hour and end_hour must be in 0..23")
    if start_hour == end_hour:
        return False
    h = now_dt.hour
    if start_hour < end_hour:
        return start_hour <= h < end_hour
    return h >= start_hour or h < end_hour


def next_local_boundary(now_dt: dt.datetime, target_hour: int) -> dt.datetime:
    """Return the next future datetime with hour == target_hour and minute/second == 0."""
    candidate = now_dt.replace(hour=target_hour, minute=0, second=0, microsecond=0)
    if candidate <= now_dt:
        candidate += dt.timedelta(days=1)
    return candidate


def is_date_in_holiday_list(target_date: dt.date, raw_spec: str) -> bool:
    """Check if target_date matches comma/whitespace-separated YYYY-MM-DD or YYYY-MM-DD..YYYY-MM-DD entries."""
    for tok in re.split(r"[\s,;]+", (raw_spec or "").strip()):
        if not tok:
            continue
        try:
            if ".." in tok:
                s_raw, e_raw = tok.split("..", 1)
                d_start = dt.date.fromisoformat(s_raw.strip())
                d_end = dt.date.fromisoformat(e_raw.strip())
                if d_start <= target_date <= d_end:
                    return True
            else:
                if dt.date.fromisoformat(tok) == target_date:
                    return True
        except ValueError:
            continue
    return False


def effective_schedule_target(cfg: dict[str, str], now_dt: dt.datetime) -> tuple[bool, str]:
    """Return (want_local, reason) applying override mode/expiry, holiday dates, and daily local window."""
    mode = (cfg.get("LOCAL_OVERRIDE_MODE", "auto") or "auto").strip().lower()
    if mode == "local-only":
        mode = "local-preferred"
    if mode not in ("auto", "colab-only", "local-preferred"):
        mode = "auto"
    if mode != "auto":
        until_raw = (cfg.get("LOCAL_OVERRIDE_UNTIL", "") or "").strip()
        if until_raw:
            try:
                until_dt = dt.datetime.fromisoformat(until_raw)
                if until_dt.tzinfo is None and now_dt.tzinfo is not None:
                    until_dt = until_dt.replace(tzinfo=now_dt.tzinfo)
                elif until_dt.tzinfo is not None and now_dt.tzinfo is None:
                    until_dt = until_dt.astimezone().replace(tzinfo=None)
                if until_dt <= now_dt:
                    mode = "auto"
            except ValueError:
                pass
    if mode == "colab-only":
        return False, "override:colab-only"
    if mode == "local-preferred":
        return True, "override:local-preferred"
    if is_date_in_holiday_list(now_dt.date(), cfg.get("HOLIDAY_DATES", "")):
        return False, "holiday"
    want_local = in_local_window(
        now_dt,
        cfg_int(cfg, "LOCAL_START_HOUR", 1),
        cfg_int(cfg, "LOCAL_END_HOUR", 7),
    )
    return want_local, ("schedule:local" if want_local else "schedule:colab")


def parse_time_windows(spec: str) -> list[tuple[int, int, str]]:
    """Parse comma/whitespace-separated HH:MM-HH:MM windows into (start_min, end_min, label)."""
    windows: list[tuple[int, int, str]] = []
    for raw in re.split(r"[\s,;]+", (spec or "").strip()):
        if not raw:
            continue
        m = re.match(r"^(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})$", raw)
        if not m:
            continue
        sh, sm, eh, em = (int(m.group(i)) for i in range(1, 5))
        if not (0 <= sh <= 23 and 0 <= sm <= 59):
            continue
        if not ((0 <= eh <= 23 and 0 <= em <= 59) or (eh == 24 and em == 0)):
            continue
        start_min = sh * 60 + sm
        end_min = eh * 60 + em
        if start_min == end_min:
            continue
        windows.append((start_min, end_min, raw))
    return windows


def active_offpeak_rotate_window(now_dt: dt.datetime, spec: str) -> tuple[int, int, str] | None:
    """Return the first matching (start_min, end_min, label) window containing now_dt."""
    cur_min = now_dt.hour * 60 + now_dt.minute
    for start_min, end_min, label in parse_time_windows(spec):
        if start_min < end_min:
            if start_min <= cur_min < end_min:
                return start_min, end_min, label
        else:
            if cur_min >= start_min or cur_min < end_min:
                return start_min, end_min, label
    return None


def should_rotate_colab_shift(
    cfg: dict[str, str],
    state: dict[str, Any],
    now_dt: dt.datetime,
    *,
    now: float | None = None,
) -> tuple[bool, str]:
    """Decide whether the active Colab shift should rotate by age limit or clock-aligned off-peak window."""
    ts = now_ts() if now is None else float(now)
    shift_hours = cfg_float(cfg, "COLAB_SHIFT_HOURS", 11.0)
    started = state.get("shift_started_at")
    age_hours = (ts - float(started)) / 3600.0 if started else 999.0
    if age_hours >= shift_hours:
        return True, f"age:{age_hours:.2f}h>={shift_hours:.2f}h"
    match = active_offpeak_rotate_window(now_dt, cfg.get("COLAB_OFFPEAK_ROTATE_WINDOWS", ""))
    if match is not None:
        start_min, _end_min, label = match
        min_age = cfg_float(cfg, "COLAB_OFFPEAK_MIN_AGE_HOURS", 2.0)
        cur_min = now_dt.hour * 60 + now_dt.minute
        since_win_start_min = (cur_min - start_min) % 1440
        age_min = age_hours * 60.0
        if age_hours >= min_age and age_min > since_win_start_min + 1.0:
            return True, f"offpeak:{label}"
    return False, ""


def local_ctl_block_reason(
    ctl_code: int,
    ctl_data: dict[str, Any] | None,
    *,
    respect_game_window: bool = False,
) -> tuple[str | None, str]:
    """Return (reason_code, detail) if the local GPU backend should not be used right now."""
    if ctl_code != 200 or not isinstance(ctl_data, dict):
        return "unreachable", f"llm-ctl HTTP {ctl_code}"
    game = ctl_data.get("game")
    if game:
        return "game", str(game)
    manual = ctl_data.get("manual")
    if isinstance(manual, dict) and manual.get("mode") == "off" and manual.get("by") == "local":
        return "manual_local_stop", str(manual.get("until") or "manual")
    if respect_game_window and ctl_data.get("in_game_window"):
        return "game_window", str(ctl_data.get("game_window_end") or "window")
    return None, ""


def send_dedup_local_alert(
    cfg: dict[str, str],
    state: dict[str, Any],
    event_type: str,
    summary: str,
    details: dict[str, Any] | None = None,
    *,
    dry_run: bool = False,
    now: float | None = None,
) -> bool:
    """Emit local-backend skip/unreachable webhook at most once per LOCAL_FAILURE_BACKOFF_MIN."""
    ts = now_ts() if now is None else float(now)
    last_at = float(state.get("local_skip_alert_at") or 0.0)
    cooldown_sec = cfg_float(cfg, "LOCAL_FAILURE_BACKOFF_MIN", 30.0) * 60.0
    if last_at > 0.0 and (ts - last_at) < cooldown_sec:
        log(f"[alert deduped] {event_type}: {summary}")
        return False
    if not dry_run:
        state["local_skip_alert_at"] = ts
    send_webhook(cfg, event_type, summary, details or {}, dry_run=dry_run)
    return True


def send_dedup_colab_alert(
    cfg: dict[str, str],
    state: dict[str, Any],
    event_type: str,
    summary: str,
    details: dict[str, Any] | None = None,
    *,
    dry_run: bool = False,
    now: float | None = None,
) -> bool:
    """Emit Colab pool shortage/failure webhook at most once per COLAB_ALERT_COOLDOWN_MIN."""
    ts = now_ts() if now is None else float(now)
    last_at = float(state.get("colab_alert_at") or 0.0)
    cooldown_sec = cfg_float(cfg, "COLAB_ALERT_COOLDOWN_MIN", 30.0) * 60.0
    if last_at > 0.0 and (ts - last_at) < cooldown_sec:
        log(f"[colab alert deduped] {event_type}: {summary}")
        return False
    if not dry_run:
        state["colab_alert_at"] = ts
    send_webhook(cfg, event_type, summary, details or {}, dry_run=dry_run)
    return True


def select_best_account(
    account_ids: list[str],
    accounts_state: dict[str, dict[str, Any]],
    *,
    active_account: str | None = None,
    min_cu: float = 25.0,
    now: float | None = None,
    priority_accounts: list[str] | None = None,
) -> list[str]:
    """Return ranked candidate account IDs: priority accounts first, then highest remaining CU, then oldest last_used_at."""
    ts = now if now is not None else now_ts()
    prio_list = list(priority_accounts or [])
    prio_index = {acc: idx for idx, acc in enumerate(prio_list)}
    default_rank = len(prio_list)
    eligible: list[tuple[int, float, float, str]] = []
    for acc_id in account_ids:
        if active_account and acc_id == active_account:
            continue
        info = accounts_state.get(acc_id, {})
        if info.get("auth_ok") is False:
            continue
        cooldown_until = float(info.get("cooldown_until") or 0.0)
        if cooldown_until > ts:
            continue
        cu = info.get("remaining_cu")
        if cu is not None and float(cu) < min_cu:
            continue
        score_cu = float(cu) if cu is not None else min_cu
        last_used = float(info.get("last_used_at") or 0.0)
        eligible.append((prio_index.get(acc_id, default_rank), -score_cu, last_used, acc_id))
    eligible.sort()
    return [item[3] for item in eligible]


def parse_usage_output(text: str) -> dict[str, float | None]:
    """Extract remaining compute units and burn rate (CU/hr) from `colab usage` text or JSON."""
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            nested = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
            src = nested if nested else obj
            rem = src.get("remaining_cu")
            if rem is None:
                rem = src.get("balance", src.get("compute_units", src.get("remaining")))
            rate = src.get("rate_hourly")
            if rate is None:
                rate = src.get("rate", src.get("burn_rate", src.get("cu_per_hour")))
            return {
                "remaining_cu": float(rem) if rem is not None else None,
                "rate_cu_hr": float(rate) if rate is not None else None,
            }
        except (ValueError, TypeError):
            pass

    rem_val: float | None = None
    rate_val: float | None = None
    m_rem = re.search(
        r"(?:balance|remaining|available|compute\s+units?)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
        text,
        re.IGNORECASE,
    )
    if not m_rem:
        m_rem = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:CU|compute\s+units?)\s*(?:left|remaining|available)", text, re.IGNORECASE)
    if m_rem:
        rem_val = float(m_rem.group(1))

    m_rate = re.search(r"(?:usage\s+rate|burn\s+rate|rate)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:CU|compute\s+units?)?\s*/\s*(?:h|hr|hour)", text, re.IGNORECASE)
    if not m_rate:
        m_rate = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:CU|compute\s+units?)\s*/\s*(?:h|hr|hour)", text, re.IGNORECASE)
    if m_rate:
        rate_val = float(m_rate.group(1))
    return {"remaining_cu": rem_val, "rate_cu_hr": rate_val}


def parse_sessions_output(text: str) -> list[dict[str, Any]]:
    """Extract active session names/endpoints from `colab sessions` JSON or table output."""
    stripped = text.strip()
    if not stripped or re.search(r"no\s+(?:active\s+)?sessions", stripped, re.IGNORECASE):
        return []
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                rows = parsed
            else:
                rows = parsed.get("sessions")
                if rows is None:
                    rows = parsed.get("assignments", [])
            out: list[dict[str, Any]] = []
            for row in rows or []:
                if isinstance(row, dict):
                    name = row.get("name") or row.get("session") or row.get("endpoint")
                    endpoint = row.get("endpoint") or ""
                    if name:
                        out.append({"name": str(name), "endpoint": str(endpoint), "raw": row})
                elif isinstance(row, str) and row.strip():
                    out.append({"name": row.strip(), "endpoint": "", "raw": row})
            return out
        except (ValueError, TypeError):
            pass

    sessions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in stripped.splitlines():
        s = line.strip()
        if not s or s.startswith(("=", "-", "NAME", "Session", "ID")):
            continue
        # Handle colab-cli display lines: "[?] gpu-l4-... | Hardware: L4" or "[qwen4-slot-a] gpu-l4-... | ..."
        m_bracket = re.match(r"^\[([^\]]+)\]\s+([A-Za-z0-9][A-Za-z0-9_.-]{1,127})\b", s)
        if m_bracket:
            label = m_bracket.group(1).strip()
            endpoint = m_bracket.group(2).strip()
            target = endpoint if label == "?" else label
            if target not in seen:
                seen.add(target)
                sessions.append({"name": target, "endpoint": endpoint, "raw": s})
            continue
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]{1,127})\b", s)
        if m:
            name = m.group(1)
            if name not in seen and name.lower() not in ("total", "active", "none"):
                seen.add(name)
                sessions.append({"name": name, "endpoint": "", "raw": s})
    return sessions


def find_zombie_sessions(
    acc_id: str,
    sessions: list[dict[str, Any]],
    state: dict[str, Any],
    *,
    max_session_hours: float,
    now: float | None = None,
) -> list[str]:
    """Return session names belonging to `acc_id` that are orphaned or exceed max_session_hours."""
    ts = now if now is not None else now_ts()
    active_acc = state.get("active_account")
    active_sess = state.get("active_session")
    shift_started = state.get("shift_started_at")
    zombies: list[str] = []
    for item in sessions:
        name = str(item.get("name", ""))
        if not name:
            continue
        is_active = (
            state.get("active_backend") == "colab"
            and active_acc == acc_id
            and active_sess == name
        )
        if not is_active:
            zombies.append(name)
        elif shift_started is not None and (ts - float(shift_started)) >= max_session_hours * 3600.0:
            zombies.append(name)
    return zombies


# ---------------------------------------------------------------------------
# Generic HMAC-SHA256 Webhook client (X-Webhook-Timestamp / X-Webhook-Event-Id / X-Webhook-Signature)
# ---------------------------------------------------------------------------

ALL_WEBHOOK_EVENT_TYPES: tuple[str, ...] = (
    "qwen4.auth_expired",
    "qwen4.colab_fallback_api",
    "qwen4.colab_fallback_gpu",
    "qwen4.colab_fallback_local",
    "qwen4.colab_start_failed",
    "qwen4.local_failover_colab",
    "qwen4.local_skipped_game",
    "qwen4.local_skipped_game_window",
    "qwen4.local_skipped_manual",
    "qwen4.local_unreachable",
    "qwen4.local_wake_failed",
    "qwen4.local_yield_colab",
    "qwen4.no_account_available",
    "qwen4.port_in_use",
    "qwen4.proxy_recalibrate_failed",
    "qwen4.proxy_recalibrated",
    "qwen4.stop_unverified",
    "qwen4.sub2api_switch_failed",
    "qwen4.switched_colab",
    "qwen4.switched_local",
    "qwen4.ttft_high",
    "qwen4.ttft_recovered",
    "qwen4.zombie_killed",
)


def sign_webhook(secret_key: str, path: str, timestamp: str, event_id: str, raw_body: bytes) -> str:
    """Compute hex HMAC-SHA256 over timestamp, event_id, path, and raw JSON body."""
    body_sha256 = hashlib.sha256(raw_body).hexdigest()
    payload = "\n".join(["POST", path, str(timestamp), event_id, body_sha256]).encode("utf-8")
    return hmac.new(secret_key.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def send_webhook(
    cfg: dict[str, str],
    event_type: str,
    summary: str,
    details: dict[str, Any] | None = None,
    *,
    dry_run: bool = False,
) -> bool:
    url = cfg.get("WEBHOOK_URL", "").strip()
    secret_key = cfg.get("WEBHOOK_SECRET", "").strip()
    if not url or not secret_key:
        log(f"[webhook skipped: not configured] {event_type}: {summary}")
        return False
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        log(f"[webhook skipped: unsupported scheme {parsed.scheme!r}] {event_type}")
        return False
    path = parsed.path or "/"
    body_obj = {
        "type": event_type,
        "summary": summary,
        "details": details or {},
        "timestamp": iso_now(),
    }
    raw_body = json.dumps(body_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ts = str(int(now_ts()))
    event_id = f"qwen4-{uuid.uuid4().hex[:16]}"
    sig = sign_webhook(secret_key, path, ts, event_id, raw_body)
    if dry_run:
        log(f"[dry-run webhook] {event_type}: {summary}")
        return True
    req = urllib.request.Request(
        url,
        data=raw_body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Webhook-Timestamp": ts,
            "X-Webhook-Event-Id": event_id,
            "X-Webhook-Signature": f"sha256={sig}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            ok = 200 <= resp.status < 300
            if not ok:
                log(f"[webhook HTTP {resp.status}] {event_type}")
            return ok
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="replace").strip()[:200]
        except Exception:
            err_body = ""
        if err_body:
            log(f"[webhook failed] {event_type}: HTTP {exc.code} ({err_body})")
        else:
            log(f"[webhook failed] {event_type}: HTTP {exc.code}")
        return False
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        log(f"[webhook failed] {event_type}: {exc}")
        return False


# ---------------------------------------------------------------------------
# Subprocess & HTTP helpers
# ---------------------------------------------------------------------------

def build_account_env(cfg: dict[str, str], acc_id: str, *, runner=subprocess.run) -> dict[str, str]:
    pool = pool_dir_from(cfg)
    acc_dir = pool / f"acc-{acc_id}"
    env = os.environ.copy()
    env_file = acc_dir / "env"
    if env_file.is_file():
        env.update(load_env_file(env_file))
    proxy_keys = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")
    for k in proxy_keys:
        if env.get(k, "").startswith("docker://"):
            env[k] = resolve_proxy_url(env[k], runner=runner)
    if not any(env.get(k, "").strip() for k in proxy_keys):
        default_proxy = cfg.get("COLAB_DEFAULT_PROXY", "").strip()
        if default_proxy:
            resolved = resolve_proxy_url(default_proxy, runner=runner)
            env["HTTP_PROXY"] = resolved
            env["HTTPS_PROXY"] = resolved
            env["http_proxy"] = resolved
            env["https_proxy"] = resolved
    if colab_auth_mode_from(cfg) == "adc":
        adc_path = acc_dir / "gcloud" / "application_default_credentials.json"
        env["GOOGLE_APPLICATION_CREDENTIALS"] = str(adc_path)
    return env


def colab_cmd(cfg: dict[str, str], acc_id: str, args: list[str]) -> list[str]:
    binary = colab_bin_from(cfg)
    mode = colab_auth_mode_from(cfg)
    if mode == "colab-ext":
        return [binary, "-a", f"acc-{acc_id}", *args]
    sessions_file = pool_dir_from(cfg) / f"acc-{acc_id}" / "sessions.json"
    return [binary, "--auth=adc", "--config", str(sessions_file), *args]


def run_colab(
    cfg: dict[str, str],
    acc_id: str,
    args: list[str],
    *,
    input_text: str | None = None,
    timeout: int = 120,
    dry_run: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = colab_cmd(cfg, acc_id, args)
    if dry_run:
        log(f"[dry-run] acc-{acc_id}: {shlex.join(cmd)}")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    env = build_account_env(cfg, acc_id)
    try:
        return subprocess.run(
            cmd,
            env=env,
            input=input_text,
            stdin=subprocess.DEVNULL if input_text is None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return subprocess.CompletedProcess(cmd, 124, out, f"timeout after {timeout}s")


def http_json(
    url: str,
    *,
    method: str = "GET",
    token: str = "",
    auth_header: str = "bearer",
    body: dict[str, Any] | None = None,
    proxy_url: str = "",
    timeout: int = 10,
) -> tuple[int, dict[str, Any] | None, str]:
    resolved_proxy = resolve_proxy_url(proxy_url) if proxy_url else ""
    handlers: list[urllib.request.BaseHandler] = []
    if resolved_proxy:
        handlers.append(urllib.request.ProxyHandler({"http": resolved_proxy, "https": resolved_proxy}))
    else:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    headers: dict[str, str] = {"Accept": "application/json"}
    if token:
        if auth_header.lower() == "x-api-key":
            headers["x-api-key"] = token
        else:
            headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with opener.open(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(text), text
            except ValueError:
                return resp.status, None, text
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(text), text
        except ValueError:
            return exc.code, None, text
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, RuntimeError) as exc:
        return 0, None, str(exc)


def run_sub2api_admin(cfg: dict[str, str], args: list[str], *, dry_run: bool = False) -> bool:
    base_cmd = shlex.split(cfg.get("SUB2API_ADMIN_CMD", "").strip())
    if not base_cmd:
        log(f"[sub2api skipped: neither SUB2API_BASE_URL nor SUB2API_ADMIN_CMD configured] {args}")
        return False
    cmd = [*base_cmd, *args]
    if dry_run:
        log(f"[dry-run] sub2api cli: {shlex.join(cmd)}")
        return True
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        log(f"[sub2api cli error rc={res.returncode}] {shlex.join(args)}: {res.stderr.strip() or res.stdout.strip()}")
        return False
    return True


def sub2api_admin_api_key_from(cfg: dict[str, str]) -> str:
    return (cfg.get("SUB2API_ADMIN_API_KEY") or cfg.get("SUB2API_ADMIN_KEY") or "").strip()


def sub2api_http_configured(cfg: dict[str, str]) -> bool:
    return bool(cfg.get("SUB2API_BASE_URL", "").strip() and sub2api_admin_api_key_from(cfg))


def sub2api_clear_error(cfg: dict[str, str], account_id: str, *, dry_run: bool = False) -> bool:
    if not account_id:
        return False
    if sub2api_http_configured(cfg):
        base = cfg["SUB2API_BASE_URL"].strip().rstrip("/")
        url = f"{base}/api/v1/admin/accounts/{account_id}/clear-error"
        if dry_run:
            log(f"[dry-run] sub2api HTTP POST {url}")
            return True
        code, _, raw = http_json(
            url,
            method="POST",
            token=sub2api_admin_api_key_from(cfg),
            auth_header=cfg.get("SUB2API_AUTH_HEADER", "x-api-key").strip() or "x-api-key",
            body={},
            proxy_url=cfg.get("SUB2API_PROXY", "").strip(),
            timeout=15,
        )
        if not (200 <= code < 300):
            log(f"[sub2api HTTP error {code}] POST {url}: {raw[:200]}")
            return False
        return True
    return run_sub2api_admin(cfg, ["accounts", "clear-error", account_id], dry_run=dry_run)


def sub2api_set_schedulable(cfg: dict[str, str], account_id: str, schedulable: bool, *, dry_run: bool = False) -> bool:
    if not account_id:
        return False
    if sub2api_http_configured(cfg):
        base = cfg["SUB2API_BASE_URL"].strip().rstrip("/")
        token = sub2api_admin_api_key_from(cfg)
        auth_header = cfg.get("SUB2API_AUTH_HEADER", "x-api-key").strip() or "x-api-key"
        proxy = cfg.get("SUB2API_PROXY", "").strip()
        url = f"{base}/api/v1/admin/accounts/{account_id}/schedulable"
        if dry_run:
            log(f"[dry-run] sub2api HTTP POST {url} schedulable={schedulable}")
            return True
        code, _, raw = http_json(
            url,
            method="POST",
            token=token,
            auth_header=auth_header,
            body={"schedulable": bool(schedulable)},
            proxy_url=proxy,
            timeout=15,
        )
        if code in (404, 405):
            # Older Sub2API releases update schedulable via PATCH /api/v1/admin/accounts/{id}
            patch_url = f"{base}/api/v1/admin/accounts/{account_id}"
            code, _, raw = http_json(
                patch_url,
                method="PATCH",
                token=token,
                auth_header=auth_header,
                body={"schedulable": bool(schedulable)},
                proxy_url=proxy,
                timeout=15,
            )
        if not (200 <= code < 300):
            log(f"[sub2api HTTP error {code}] set-schedulable({account_id}, {schedulable}): {raw[:200]}")
            return False
        return True
    return run_sub2api_admin(cfg, ["accounts", "set-schedulable", account_id, "true" if schedulable else "false"], dry_run=dry_run)


def sub2api_enable(cfg: dict[str, str], account_id: str, *, dry_run: bool = False) -> bool:
    if not account_id:
        return False
    sub2api_clear_error(cfg, account_id, dry_run=dry_run)
    return sub2api_set_schedulable(cfg, account_id, True, dry_run=dry_run)


def parse_proxy_endpoint(url: str) -> tuple[str, str, int] | None:
    """Parse `(protocol, host, port)` from a proxy URL, returning None if invalid."""
    raw = (url or "").strip()
    if not raw:
        return None
    parsed = urllib.parse.urlparse(raw)
    proto = (parsed.scheme or "").lower()
    host = parsed.hostname or ""
    try:
        port = parsed.port
    except ValueError:
        return None
    if proto not in ("http", "https", "socks5", "socks5h") or not host or port is None or not (1 <= port <= 65535):
        return None
    return proto, host, port


def sub2api_admin_jwt(cfg: dict[str, str]) -> str | None:
    """Obtain a short-lived Sub2API admin JWT on demand from SUB2API_ENV_FILE."""
    base = cfg.get("SUB2API_BASE_URL", "").rstrip("/")
    env_file_raw = cfg.get("SUB2API_ENV_FILE", "").strip()
    if not base or not env_file_raw:
        return None
    env_path = Path(env_file_raw)
    if not env_path.is_file():
        log(f"SUB2API_ENV_FILE not found: {env_path}")
        return None
    creds = load_env_file(env_path)
    email = creds.get("ADMIN_EMAIL", "").strip()
    password = creds.get("ADMIN_PASSWORD", "")
    if not email or not password:
        log("SUB2API_ENV_FILE missing ADMIN_EMAIL or ADMIN_PASSWORD")
        return None
    code, data, raw = http_json(
        f"{base}/api/v1/auth/login",
        method="POST",
        body={"email": email, "password": password},
        proxy_url=cfg.get("SUB2API_PROXY", ""),
        timeout=15,
    )
    if code != 200 or not isinstance(data, dict):
        log(f"Sub2API admin login failed HTTP {code}: {raw[:160]}")
        return None
    token = (data.get("data") or {}).get("access_token") if isinstance(data.get("data"), dict) else data.get("access_token")
    if not token or not isinstance(token, str):
        log("Sub2API admin login response missing access_token")
        return None
    return token


def sync_sub2api_local_proxy(
    cfg: dict[str, str],
    state: dict[str, Any],
    *,
    force_check: bool = False,
    dry_run: bool = False,
) -> bool:
    """Keep Sub2API's local proxy record aligned with LOCAL_PROXY (e.g. docker://<proxy-container>:2080)."""
    proxy_id = cfg.get("SUB2API_LOCAL_PROXY_ID", "").strip()
    raw_proxy = cfg.get("LOCAL_PROXY", "").strip()
    if not proxy_id or not raw_proxy:
        return True
    base = cfg.get("SUB2API_BASE_URL", "").rstrip("/")
    if not base:
        return False

    try:
        resolved = resolve_proxy_url(raw_proxy)
    except (RuntimeError, ValueError) as exc:
        log(f"Failed to resolve LOCAL_PROXY ({raw_proxy}): {exc}")
        return False
    want = parse_proxy_endpoint(resolved)
    if want is None:
        log(f"Invalid resolved LOCAL_PROXY URL: {resolved}")
        return False
    want_proto, want_host, want_port = want
    want_url = f"{want_proto}://{want_host}:{want_port}"

    if not force_check and state.get("sub2api_local_proxy") == want_url:
        return True

    token = sub2api_admin_jwt(cfg)
    if not token:
        send_webhook(
            cfg,
            "qwen4.proxy_recalibrate_failed",
            f"校准 Sub2API 代理 #{proxy_id}（目标 {want_url}）失败：无法获取管理员令牌。",
            {"proxy_id": proxy_id, "target": want_url},
            dry_run=dry_run,
        )
        return False

    code, data, raw = http_json(
        f"{base}/api/v1/admin/proxies/{proxy_id}",
        token=token,
        auth_header="bearer",
        proxy_url=cfg.get("SUB2API_PROXY", ""),
        timeout=15,
    )
    cur = (data.get("data") if isinstance(data, dict) and isinstance(data.get("data"), dict) else data) if code == 200 and isinstance(data, dict) else None
    if code != 200 or not isinstance(cur, dict):
        log(f"Sub2API GET /admin/proxies/{proxy_id} failed HTTP {code}: {raw[:160]}")
        send_webhook(
            cfg,
            "qwen4.proxy_recalibrate_failed",
            f"读取 Sub2API 代理 #{proxy_id} 失败（HTTP {code}）。",
            {"proxy_id": proxy_id, "status": code, "target": want_url},
            dry_run=dry_run,
        )
        return False

    cur_proto = str(cur.get("protocol") or "").lower()
    cur_host = str(cur.get("host") or "")
    try:
        cur_port = int(cur.get("port") or 0)
    except (TypeError, ValueError):
        cur_port = 0
    old_url = f"{cur_proto}://{cur_host}:{cur_port}"

    if (cur_proto, cur_host, cur_port) == (want_proto, want_host, want_port):
        if not dry_run:
            state["sub2api_local_proxy"] = want_url
        return True

    if dry_run:
        log(f"[dry-run] Sub2API proxy {proxy_id} drift: {old_url} -> {want_url}")
        return True

    put_body = {
        "name": cur.get("name") or f"proxy-{proxy_id}",
        "protocol": want_proto,
        "host": want_host,
        "port": want_port,
        "username": cur.get("username") or "",
        "status": cur.get("status") or "active",
        "fallback_mode": cur.get("fallback_mode") or "none",
        "backup_proxy_id": cur.get("backup_proxy_id"),
        "expiry_warn_days": cur.get("expiry_warn_days") or 0,
    }
    pc, _, praw = http_json(
        f"{base}/api/v1/admin/proxies/{proxy_id}",
        method="PUT",
        token=token,
        auth_header="bearer",
        body=put_body,
        proxy_url=cfg.get("SUB2API_PROXY", ""),
        timeout=15,
    )
    if pc != 200:
        log(f"Sub2API PUT /admin/proxies/{proxy_id} failed HTTP {pc}: {praw[:160]}")
        send_webhook(
            cfg,
            "qwen4.proxy_recalibrate_failed",
            f"更新 Sub2API 代理 #{proxy_id} 失败（{old_url} -> {want_url}，HTTP {pc}）。",
            {"proxy_id": proxy_id, "old": old_url, "new": want_url, "status": pc},
            dry_run=dry_run,
        )
        return False

    state["sub2api_local_proxy"] = want_url
    log(f"Sub2API proxy {proxy_id} recalibrated: {old_url} -> {want_url}")
    send_webhook(
        cfg,
        "qwen4.proxy_recalibrated",
        f"检测到本地代理地址变化，已自动校准 Sub2API 代理 #{proxy_id}：{old_url} → {want_url}。",
        {"proxy_id": proxy_id, "old": old_url, "new": want_url},
        dry_run=dry_run,
    )
    return True


def sub2api_disable(cfg: dict[str, str], account_id: str, *, dry_run: bool = False) -> bool:
    if not account_id:
        return False
    return sub2api_set_schedulable(cfg, account_id, False, dry_run=dry_run)


def local_ctl_status(cfg: dict[str, str]) -> tuple[int, dict[str, Any] | None, str]:
    base = (cfg.get("LLM_CTL_URL") or "").strip().rstrip("/")
    if not base:
        return 0, None, "LLM_CTL_URL not configured"
    return http_json(
        f"{base}/status",
        token=cfg.get("LLM_CTL_TOKEN", ""),
        auth_header="bearer",
        proxy_url=cfg.get("LOCAL_PROXY", ""),
        timeout=10,
    )


def local_basalt_health(cfg: dict[str, str]) -> tuple[bool, dict[str, Any] | None]:
    base = (cfg.get("BASALT_URL") or "").strip().rstrip("/")
    if not base:
        return False, None
    code, data, _ = http_json(
        f"{base}/health",
        token=cfg.get("BASALT_API_KEY", ""),
        auth_header="bearer",
        proxy_url=cfg.get("LOCAL_PROXY", ""),
        timeout=8,
    )
    ok = code == 200 and isinstance(data, dict) and data.get("loaded") is True and not data.get("paused")
    return ok, data


def local_ctl_configured(cfg: dict[str, str]) -> bool:
    return bool((cfg.get("LLM_CTL_URL") or "").strip())


def local_availability_block_reason(
    cfg: dict[str, str],
    *,
    respect_game_window: bool = False,
) -> tuple[str | None, str]:
    """Check whether the local GPU backend is available (llm-ctl mode or headless Linux VM mode)."""
    if local_ctl_configured(cfg):
        ctl_code, ctl_data, _ = local_ctl_status(cfg)
        return local_ctl_block_reason(ctl_code, ctl_data, respect_game_window=respect_game_window)
    healthy, _ = local_basalt_health(cfg)
    if healthy:
        return None, ""
    return "linux_vm_unavailable", "headless Linux Basalt unavailable (Windows VM may hold GPU)"


def slot_port(cfg: dict[str, str], slot: str) -> int:
    return cfg_int(cfg, "SLOT_A_PORT", 18001) if slot == "a" else cfg_int(cfg, "SLOT_B_PORT", 18002)


def slot_sub2api_id(cfg: dict[str, str], slot: str) -> str:
    if slot == "a":
        return (cfg.get("SUB2API_SLOT_A_ID") or cfg.get("SUB2API_COLAB_SLOT_A_ID") or "").strip()
    return (cfg.get("SUB2API_SLOT_B_ID") or cfg.get("SUB2API_COLAB_SLOT_B_ID") or "").strip()


def check_tunnel_health(
    port: int,
    timeout: int = 10,
    *,
    api_key: str = "",
    engine: str = "llama.cpp",
) -> bool:
    code, data, raw = http_json(
        f"http://127.0.0.1:{port}/health",
        token=api_key,
        auth_header="bearer",
        timeout=timeout,
    )
    if code != 200:
        return False
    if isinstance(data, dict):
        if engine == "basalt-ada" or "loaded" in data:
            return data.get("loaded") is True and not data.get("paused")
        return data.get("status") in ("ok", "healthy") or data.get("ok") is True
    if engine == "basalt-ada":
        return False
    return "ok" in raw.lower()


def kill_pid(pid: int | None) -> None:
    if not pid or pid <= 1:
        return
    proc = _LOCAL_TUNNEL_PROCS.pop(pid, None)
    try:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)
        else:
            os.kill(pid, signal.SIGTERM)
            for _ in range(10):
                time.sleep(0.3)
                os.kill(pid, 0)
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError as exc:
        log(f"kill_pid({pid}) error: {exc}")
    finally:
        _LOCAL_TUNNEL_EXIT_CODES.pop(pid, None)


def remote_llama_bootstrap_script(cfg: dict[str, str]) -> str:
    repo = cfg.get("COLAB_MODEL_REPO", "unsloth/Qwen4-35B-A3B-GGUF")
    include = cfg.get("COLAB_MODEL_INCLUDE", "*UD-IQ3_S*.gguf")
    mmproj_include = cfg.get("COLAB_MMPROJ_INCLUDE", "mmproj-F16.gguf").strip()
    mmproj_enabled = mmproj_include.lower() not in ("", "none", "off", "false")
    mmproj_repo = cfg.get("COLAB_MMPROJ_REPO", "").strip() or repo
    mmproj_offload = cfg.get("COLAB_MMPROJ_OFFLOAD", "true").strip().lower() not in ("0", "false", "no", "off")
    alias = shlex.quote(cfg.get("COLAB_MODEL_ALIAS", "qwen4"))
    raw_api_key = cfg.get("COLAB_API_KEY", "").strip()
    api_key_flag = f"  --api-key {shlex.quote(raw_api_key)} \\\n" if raw_api_key else ""
    ctx = str(cfg_int(cfg, "COLAB_CTX_SIZE", 131072))
    kv = shlex.quote(cfg.get("COLAB_KV_TYPE", "q4_0"))
    np_slots = str(cfg_int(cfg, "COLAB_PARALLEL", 1))
    kv_unified = cfg.get("COLAB_KV_UNIFIED", "false").strip().lower() in ("1", "true", "yes", "on")
    kv_unified_per_slot = cfg_int(cfg, "COLAB_KV_UNIFIED_PER_SLOT", 0)
    cache_ram_mib = cfg_int(cfg, "COLAB_CACHE_RAM_MIB", 32768)
    spec_type = cfg.get("COLAB_SPEC_TYPE", "draft-mtp").strip()
    spec_enabled = spec_type.lower() not in ("", "none", "off", "false")
    spec_draft_n_max = cfg_int(cfg, "COLAB_SPEC_DRAFT_N_MAX", 3)
    spec_draft_include = cfg.get("COLAB_SPEC_DRAFT_INCLUDE", "").strip()
    spec_draft_repo = cfg.get("COLAB_SPEC_DRAFT_REPO", "").strip() or repo
    spec_draft_ngl = cfg.get("COLAB_SPEC_DRAFT_NGL", "99").strip()
    llama_url = cfg.get("COLAB_LLAMA_SERVER_URL", "").strip()
    cudart_url = cfg.get("COLAB_CUDART_URL", "").strip()
    install_parts: list[str] = ["mkdir -p /content/llama-bin /content/model"]
    if llama_url:
        q_url = shlex.quote(llama_url)
        install_parts.append(f"""
if [ ! -x /content/llama-bin/llama-server ]; then
  curl -fsSL {q_url} -o /content/llama.tar.gz
  mkdir -p /content/llama-extract
  tar -xzf /content/llama.tar.gz -C /content/llama-extract
  BIN_FOUND=$(find /content/llama-extract -type f -name llama-server | head -n1)
  if [ -z "$BIN_FOUND" ]; then
    echo "ERROR: llama-server binary not found in archive" >&2
    exit 1
  fi
  BIN_DIR=$(dirname "$BIN_FOUND")
  cp -a "$BIN_DIR"/. /content/llama-bin/
  chmod +x /content/llama-bin/llama-server
  rm -rf /content/llama-extract /content/llama.tar.gz
fi""")
    if cudart_url:
        q_cu = shlex.quote(cudart_url)
        install_parts.append(f"""
if ! ls /content/llama-bin/libcudart*.so* >/dev/null 2>&1; then
  curl -fsSL {q_cu} -o /content/cudart.tar.gz
  mkdir -p /content/cudart-extract
  tar -xzf /content/cudart.tar.gz -C /content/cudart-extract
  find /content/cudart-extract -type f -name '*.so*' -exec cp -a {{}} /content/llama-bin/ \\;
  rm -rf /content/cudart-extract /content/cudart.tar.gz
fi""")
    llama_install = "\n".join(install_parts)
    py_repo = json.dumps(repo)
    py_inc = json.dumps(include)
    extra_opt_blocks: list[str] = []
    if kv_unified:
        kv_lines = [
            "if grep -q -- '--kv-unified' <<<\"$HELP_OUT\"; then",
            "  EXTRA_FLAGS+=(--kv-unified)",
        ]
        if kv_unified_per_slot > 0:
            kv_lines.extend([
                "  if grep -q -- '--kv-unified-per-slot' <<<\"$HELP_OUT\"; then",
                f"    EXTRA_FLAGS+=(--kv-unified-per-slot {kv_unified_per_slot})",
                "  fi",
            ])
        kv_lines.append("fi")
        extra_opt_blocks.append("\n" + "\n".join(kv_lines))
    if cache_ram_mib > 0 or cache_ram_mib == -1:
        extra_opt_blocks.append(f"""
if grep -q -- '--cache-ram' <<<"$HELP_OUT"; then
  EXTRA_FLAGS+=(--cache-ram {cache_ram_mib})
fi""")
    if spec_enabled:
        q_spec = shlex.quote(spec_type)
        spec_lines = [
            "if grep -q -- '--spec-type' <<<\"$HELP_OUT\"; then",
            f"  EXTRA_FLAGS+=(--spec-type {q_spec})",
        ]
        if spec_draft_include and spec_draft_include.lower() not in ("none", "off", "false"):
            draft_url = f"https://huggingface.co/{spec_draft_repo}/resolve/main/{spec_draft_include.lstrip('/')}"
            q_draft_url = shlex.quote(draft_url)
            py_draft_repo = json.dumps(spec_draft_repo)
            py_draft_inc = json.dumps(spec_draft_include)
            draft_target = f"/content/draft-model/{spec_draft_include.lstrip('/')}"
            q_draft_target = shlex.quote(draft_target)
            spec_lines.extend([
                "  if grep -q -- '--spec-draft-model' <<<\"$HELP_OUT\"; then",
                "    mkdir -p /content/draft-model",
                "    DRAFT_MODEL_FILE=$(find /content/draft-model -type f -name '*.gguf' | sort | head -n1 || true)",
                f"    if [ -z \"$DRAFT_MODEL_FILE\" ]; then",
                f"      if [ -f {q_draft_target} ]; then DRAFT_MODEL_FILE={q_draft_target}; fi",
                "    fi",
                "    if [ -z \"$DRAFT_MODEL_FILE\" ]; then",
                f"      mkdir -p \"$(dirname {q_draft_target})\"",
                f"      if curl -fsSL -o {q_draft_target}.part {q_draft_url}; then",
                f"        mv {q_draft_target}.part {q_draft_target}",
                "      else",
                f"        rm -f {q_draft_target}.part",
                "        python3 -m pip install -q -U huggingface_hub hf_transfer",
                "        HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PYDR'",
                "from huggingface_hub import snapshot_download",
                f"snapshot_download(repo_id={py_draft_repo}, allow_patterns=[{py_draft_inc}], local_dir=\"/content/draft-model\")",
                "PYDR",
                "      fi",
                "      DRAFT_MODEL_FILE=$(find /content/draft-model -type f -name '*.gguf' | sort | head -n1 || true)",
                "    fi",
                "    if [ -z \"$DRAFT_MODEL_FILE\" ]; then",
                "      echo \"ERROR: No draft GGUF found under /content/draft-model\" >&2",
                "      exit 1",
                "    fi",
                "    echo \"DRAFT_MODEL_FILE=$DRAFT_MODEL_FILE\" >> /content/llama.log",
                "    EXTRA_FLAGS+=(--spec-draft-model \"$DRAFT_MODEL_FILE\")",
                "    if grep -q -- '--spec-draft-ngl' <<<\"$HELP_OUT\"; then",
                f"      EXTRA_FLAGS+=(--spec-draft-ngl {shlex.quote(spec_draft_ngl or '99')})",
                "    fi",
                "  fi",
            ])
        if spec_draft_n_max > 0:
            spec_lines.extend([
                "  if grep -q -- '--spec-draft-n-max' <<<\"$HELP_OUT\"; then",
                f"    EXTRA_FLAGS+=(--spec-draft-n-max {spec_draft_n_max})",
                "  fi",
            ])
        spec_lines.append("fi")
        extra_opt_blocks.append("\n" + "\n".join(spec_lines))
    extra_opt_block = "\n".join(extra_opt_blocks)

    if mmproj_enabled:
        py_mmproj_repo = json.dumps(mmproj_repo)
        py_mmproj_inc = json.dumps(mmproj_include)
        no_offload_block = (
            "\nif grep -q -- '--no-mmproj-offload' <<<\"$HELP_OUT\"; then\n"
            "  EXTRA_FLAGS+=(--no-mmproj-offload)\n"
            "fi"
        ) if not mmproj_offload else ""
        mmproj_block = f"""
if ! find /content/model -type f -iname '*mmproj*.gguf' | grep -q .; then
  python3 -m pip install -q -U huggingface_hub hf_transfer
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PYMM'
from huggingface_hub import snapshot_download
snapshot_download(repo_id={py_mmproj_repo}, allow_patterns=[{py_mmproj_inc}], local_dir="/content/model")
PYMM
fi
MMPROJ_FILE=$(find /content/model -type f -iname '*mmproj*.gguf' | sort | head -n1 || true)
if [ -z "$MMPROJ_FILE" ]; then
  echo "ERROR: No mmproj GGUF found under /content/model" >&2
  exit 1
fi
echo "MMPROJ_FILE=$MMPROJ_FILE" >> /content/llama.log
EXTRA_FLAGS+=(--mmproj "$MMPROJ_FILE"){no_offload_block}"""
    else:
        mmproj_block = ""
    return f"""%%bash
set -euo pipefail
{llama_install}
export LD_LIBRARY_PATH="/content/llama-bin:${{LD_LIBRARY_PATH:-}}"
LLAMA_BIN="/content/llama-bin/llama-server"
if [ ! -x "$LLAMA_BIN" ]; then
  echo "ERROR: $LLAMA_BIN missing. Set COLAB_LLAMA_SERVER_URL in config.env." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > /content/llama.log 2>&1 || true
"$LLAMA_BIN" --version >> /content/llama.log 2>&1 || true

if ! find /content/model -type f -name '*.gguf' ! -iname '*mmproj*' | grep -q .; then
  python3 -m pip install -q -U huggingface_hub hf_transfer
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PYDL'
from huggingface_hub import snapshot_download
snapshot_download(repo_id={py_repo}, allow_patterns=[{py_inc}], local_dir="/content/model")
PYDL
fi

MODEL_FILE=$(find /content/model -type f -name '*00001-of-*.gguf' ! -iname '*mmproj*' | sort | head -n1 || true)
if [ -z "$MODEL_FILE" ]; then
  MODEL_FILE=$(find /content/model -type f -name '*.gguf' ! -iname '*mmproj*' | sort | head -n1 || true)
fi
if [ -z "$MODEL_FILE" ]; then
  echo "ERROR: No GGUF model found under /content/model" >&2
  exit 1
fi
echo "MODEL_FILE=$MODEL_FILE" >> /content/llama.log

HELP_OUT=$("$LLAMA_BIN" --help 2>&1 || true)
EXTRA_FLAGS=()
if grep -q -- '--flash-attn' <<<"$HELP_OUT"; then
  EXTRA_FLAGS+=(-fa on)
elif grep -q -- '-fa' <<<"$HELP_OUT"; then
  EXTRA_FLAGS+=(-fa)
fi
if grep -q -- '--load-mode' <<<"$HELP_OUT"; then
  EXTRA_FLAGS+=(--load-mode mmap)
fi
if grep -q -- '--lazy-mode' <<<"$HELP_OUT"; then
  EXTRA_FLAGS+=(--lazy-mode on)
fi{extra_opt_block}
{mmproj_block}

pkill -TERM -f '^/content/llama-bin/llama-server' >/dev/null 2>&1 || true
for _i in $(seq 1 20); do
  if ! pgrep -f '^/content/llama-bin/llama-server' >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done
if pgrep -f '^/content/llama-bin/llama-server' >/dev/null 2>&1; then
  pkill -KILL -f '^/content/llama-bin/llama-server' >/dev/null 2>&1 || true
  sleep 1
fi
if command -v setsid >/dev/null 2>&1; then
  setsid nohup env LD_LIBRARY_PATH="/content/llama-bin:${{LD_LIBRARY_PATH:-}}" "$LLAMA_BIN" \\
  -m "$MODEL_FILE" \\
  --host 127.0.0.1 --port {COLAB_REMOTE_SERVER_PORT} \\
  --alias {alias} \\
{api_key_flag}  --jinja \\
  -ngl 99 -c {ctx} -np {np_slots} -ctk {kv} -ctv {kv} \\
  "${{EXTRA_FLAGS[@]}}" \\
  -ot '.*per_layer_token_embd.*=CPU' \\
  >> /content/llama.log 2>&1 < /dev/null &
else
  nohup env LD_LIBRARY_PATH="/content/llama-bin:${{LD_LIBRARY_PATH:-}}" "$LLAMA_BIN" \\
  -m "$MODEL_FILE" \\
  --host 127.0.0.1 --port {COLAB_REMOTE_SERVER_PORT} \\
  --alias {alias} \\
{api_key_flag}  --jinja \\
  -ngl 99 -c {ctx} -np {np_slots} -ctk {kv} -ctv {kv} \\
  "${{EXTRA_FLAGS[@]}}" \\
  -ot '.*per_layer_token_embd.*=CPU' \\
  >> /content/llama.log 2>&1 < /dev/null &
fi
echo "STARTED_PID=$!"
"""


def validate_expert_profile_bytes(raw: bytes) -> tuple[bool, str]:
    """Validate Basalt binary expert profile matching src/core/expert_cache.cpp."""
    if len(raw) < 20:
        return False, f"too short ({len(raw)} bytes)"
    version, nl, ne, want, n_ranked = struct.unpack_from("<5I", raw, 0)
    if nl == 0 or ne == 0 or n_ranked == 0:
        return False, f"empty geometry/ranks ({nl}x{ne}, ranked={n_ranked})"
    max_pairs = nl * ne
    if n_ranked > want or n_ranked > max_pairs:
        return False, f"invalid rank count (ranked={n_ranked}, want={want}, max={max_pairs})"
    need_bytes = 20 + 4 * n_ranked
    if len(raw) < need_bytes:
        return False, f"truncated ({len(raw)} < {need_bytes})"
    seen: set[int] = set()
    for i in range(n_ranked):
        layer, expert = struct.unpack_from("<2H", raw, 20 + 4 * i)
        if layer >= nl or expert >= ne:
            return False, f"out-of-range pair #{i}: ({layer}, {expert}) vs {nl}x{ne}"
        key = layer * ne + expert
        if key in seen:
            return False, f"duplicate pair #{i}: ({layer}, {expert})"
        seen.add(key)
    return True, f"v{version} {nl}x{ne} ranked={n_ranked}/{want} ({len(raw)} bytes)"


def _pause_response_confirmed_unload(code: int, data: Any) -> bool:
    """Return True when Basalt POST /pause {'unload': True} confirms unload completion."""
    if not (200 <= code < 300) or not isinstance(data, dict):
        return False
    if "unload" in data:
        return data.get("unload") in ("unloaded", "not loaded")
    return True


def flush_colab_expert_profile(
    cfg: dict[str, str],
    port: int | None,
    *,
    dry_run: bool = False,
    engine: str | None = None,
    tunnel_pid: int | None = None,
) -> bool:
    """Ask an outgoing Basalt-Ada instance to unload via POST /pause so expert-profile-save flushes cleanly."""
    try:
        effective_engine = (engine or colab_engine_from(cfg)).strip().lower()
        if effective_engine not in ("basalt", "basalt-ada", "basalt_ada") or not port:
            return False
        remote_path = cfg.get("COLAB_BASALT_EXPERT_PROFILE_SAVE", "/content/qwen4-l4.prof").strip()
        local_path = cfg.get("COLAB_BASALT_EXPERT_PROFILE_LOCAL", "/srv/colab-pool/qwen4-l4.prof").strip()
        if not remote_path or not local_path:
            return False
        if dry_run:
            log(f"[dry-run] would flush Basalt expert profile via http://127.0.0.1:{port}/pause")
            return True
        if tunnel_pid is not None and not is_tunnel_pid_alive(tunnel_pid):
            log(f"Local tunnel pid {tunnel_pid} (:{port}) already exited; skipping local /pause flush and using remote SSH fallback")
            return False
        code, data, _ = http_json(
            f"http://127.0.0.1:{port}/pause",
            method="POST",
            token=cfg.get("COLAB_API_KEY", "").strip(),
            auth_header="bearer",
            body={"unload": True},
            timeout=25,
        )
        if _pause_response_confirmed_unload(code, data):
            log(f"Flushed outgoing Basalt expert profile via local tunnel :{port} (/pause unload)")
            return True
        unload_state = data.get("unload") if isinstance(data, dict) else None
        if 200 <= code < 300 and unload_state is not None:
            log(f"Local tunnel :{port} /pause returned HTTP {code} with unload={unload_state!r}; will retry flush over remote SSH")
        else:
            log(f"Local tunnel :{port} /pause flush returned HTTP {code}; will retry flush over remote SSH")
        return False
    except Exception as exc:
        log(f"Local tunnel :{port} /pause flush failed (non-fatal): {exc}")
        return False


def build_profile_harvest_script(remote_path: str, *, flush_remote: bool = True) -> str:
    """Build remote bash snippet that triggers Basalt /pause unload (when needed) before streaming .prof."""
    q_remote = shlex.quote(remote_path)
    lines: list[str] = []
    if flush_remote:
        pause_url = f"http://127.0.0.1:{COLAB_REMOTE_SERVER_PORT}/pause"
        lines.extend([
            f"BEFORE=$(stat -c '%Y:%y:%i:%s' {q_remote} 2>/dev/null || echo missing)",
            "FLUSH_OK=0",
            "if python3 - <<'PY_BASALT_FLUSH'",
            "import json, sys, time, urllib.request",
            "try:",
            "    key = open('/content/basalt-api-key', 'r', encoding='utf-8').read().strip()",
            "except OSError:",
            "    key = ''",
            "hdrs = {'Content-Type': 'application/json', 'Accept': 'application/json'}",
            "if key:",
            "    hdrs['Authorization'] = f'Bearer {key}'",
            "opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))",
            "for attempt in range(3):",
            "    try:",
            f"        req = urllib.request.Request({pause_url!r}, data=b'{{\"unload\":true}}', method='POST', headers=hdrs)",
            "        with opener.open(req, timeout=15) as resp:",
            "            body = resp.read().decode('utf-8', errors='replace')",
            "            status = getattr(resp, 'status', 200)",
            "    except Exception:",
            "        sys.exit(1)",
            "    if not (200 <= status < 300):",
            "        sys.exit(1)",
            "    try:",
            "        data = json.loads(body)",
            "    except ValueError:",
            "        sys.exit(1)",
            "    if not isinstance(data, dict):",
            "        sys.exit(1)",
            "    unload = data.get('unload')",
            "    if unload is None or unload in ('unloaded', 'not loaded'):",
            "        sys.exit(0)",
            "    if attempt < 2:",
            "        time.sleep(2)",
            "sys.exit(1)",
            "PY_BASALT_FLUSH",
            "then",
            "  FLUSH_OK=1",
            "fi",
            'if [ "$FLUSH_OK" -eq 1 ]; then',
            "  for _ in 1 2 3; do",
            f"    AFTER=$(stat -c '%Y:%y:%i:%s' {q_remote} 2>/dev/null || echo missing)",
            f'    if [ -s {q_remote} ] && [ "$AFTER" != "$BEFORE" ]; then break; fi',
            "    sleep 1",
            "  done",
            "else",
            "  pkill -TERM -f '/content/basalt-ada/.*[b]asalt|[s]erve\\.server|/[b]asalt ' 2>/dev/null || true",
            "  for _ in 1 2 3 4 5 6; do",
            "    if ! pgrep -f '/content/basalt-ada/.*[b]asalt|[s]erve\\.server|/[b]asalt ' >/dev/null 2>&1; then break; fi",
            "    sleep 1",
            "  done",
            "fi",
        ])
    else:
        lines.append(f"for _ in 1 2 3; do [ -s {q_remote} ] && break; sleep 1; done")
    lines.extend([
        f"if [ -s {q_remote} ]; then",
        "  printf '<<<PROF_B64_START>>>'",
        f"  gzip -c {q_remote} | base64 | tr -d '\\n'",
        "  printf '<<<PROF_B64_END>>>\\n'",
        "fi",
    ])
    return "\n".join(lines) + "\n"


def harvest_colab_expert_profile(
    cfg: dict[str, str],
    acc_id: str,
    session_name: str,
    *,
    dry_run: bool = False,
    already_flushed: bool = False,
    engine: str | None = None,
) -> bool:
    """Best-effort pull of learned Basalt expert profile before stopping an outgoing Colab session."""
    try:
        effective_engine = (engine or colab_engine_from(cfg)).strip().lower()
        if effective_engine not in ("basalt", "basalt-ada", "basalt_ada"):
            return False
        remote_path = cfg.get("COLAB_BASALT_EXPERT_PROFILE_SAVE", "/content/qwen4-l4.prof").strip()
        local_path = cfg.get("COLAB_BASALT_EXPERT_PROFILE_LOCAL", "/srv/colab-pool/qwen4-l4.prof").strip()
        if not remote_path or not local_path:
            return False
        if dry_run:
            log(f"[dry-run] would harvest expert profile {remote_path} from acc-{acc_id}/{session_name} -> {local_path}")
            return True
        harvest_timeout = max(15, cfg_int(cfg, "COLAB_BASALT_PROFILE_HARVEST_TIMEOUT_SEC", 45))
        cmd_body = build_profile_harvest_script(remote_path, flush_remote=not already_flushed)
        transport = colab_bootstrap_transport_from(cfg)
        if transport == "ssh":
            res = run_colab(
                cfg,
                acc_id,
                ["ssh", "--force", "-s", session_name, "--", "bash", "-s"],
                input_text=cmd_body,
                timeout=harvest_timeout,
            )
        else:
            exec_timeout = max(10, harvest_timeout - 5)
            res = run_colab(
                cfg,
                acc_id,
                ["exec", "-s", session_name, "--timeout", str(exec_timeout)],
                input_text="%%bash\n" + cmd_body,
                timeout=harvest_timeout,
            )
        if res.returncode != 0:
            log(f"acc-{acc_id}: expert profile harvest skipped (rc={res.returncode})")
            return False
        m = re.search(r"<<<PROF_B64_START>>>([A-Za-z0-9+/=]+)<<<PROF_B64_END>>>", res.stdout or "")
        if not m:
            log(f"acc-{acc_id}: no learned expert profile found at {remote_path} (will start harvesting next shift)")
            return False
        b64_payload = m.group(1)
        if len(b64_payload) > 512 * 1024:
            log(f"acc-{acc_id}: harvested expert profile payload too large ({len(b64_payload)} chars); rejecting")
            return False
        gz_bytes = base64.b64decode(b64_payload, validate=True)
        with gzip.GzipFile(fileobj=io.BytesIO(gz_bytes)) as gz:
            raw = gz.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            log(f"acc-{acc_id}: decompressed expert profile exceeds 2 MiB safety cap; rejecting")
            return False
        ok, desc = validate_expert_profile_bytes(raw)
        if not ok:
            log(f"acc-{acc_id}: harvested expert profile rejected ({desc})")
            return False
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
        with open(tmp, "wb") as f:
            f.write(raw)
        os.chmod(tmp, 0o600)
        os.replace(tmp, dst)
        log(f"acc-{acc_id}: harvested learned expert profile -> {local_path} ({desc})")
        return True
    except Exception as exc:
        log(f"acc-{acc_id}: expert profile harvest failed (non-fatal): {exc}")
        return False


def remote_basalt_ada_bootstrap_script(cfg: dict[str, str]) -> str:
    url = cfg.get(
        "COLAB_BASALT_ADA_URL",
        "https://github.com/KurrynDev13/Basalt-Ada/releases/download/v0.12.0-ada.1/basalt-v0.12.0-ada.1-linux-x64.tar.gz",
    ).strip()
    pack_repo = cfg.get("COLAB_BASALT_PACK_REPO", "jesdga/Qwen4-35B-A3B-Basalt").strip()
    pack_file = cfg.get("COLAB_BASALT_PACK_FILE", "Qwen4-35B-A3B-NVFP4.basalt").strip()
    alias = cfg.get("COLAB_MODEL_ALIAS", "qwen4").strip() or "qwen4"
    api_key = cfg.get("COLAB_API_KEY", "").strip()
    kv_mode = cfg.get("COLAB_BASALT_KV", "nvfp4").strip() or "nvfp4"
    max_ctx = cfg_int(cfg, "COLAB_BASALT_MAX_CONTEXT", 262144)
    max_running = cfg_int(cfg, "COLAB_BASALT_MAX_RUNNING", 2)
    drafter = cfg.get("COLAB_BASALT_DRAFTER", "dflash2").strip()
    ple_io = cfg.get("COLAB_BASALT_PLE_IO", "ram").strip() or "ram"
    vision = cfg.get("COLAB_BASALT_VISION", "dynamic").strip() or "dynamic"
    conv_cache_mib = cfg_int(cfg, "COLAB_BASALT_CONV_CACHE_MIB", 16384)
    conv_cache_slots = cfg_int(cfg, "COLAB_BASALT_CONV_CACHE_SLOTS", 24)
    conv_cache_min_tokens = cfg_int(cfg, "COLAB_BASALT_CONV_CACHE_MIN_TOKENS", 8192)
    conv_cache_eviction = cfg.get("COLAB_BASALT_CONV_CACHE_EVICTION", "lru").strip() or "lru"
    reasoning_budget_tokens = cfg_int(cfg, "COLAB_BASALT_REASONING_BUDGET_TOKENS", 8192)
    reasoning_wrap_up = cfg.get("COLAB_BASALT_REASONING_WRAP_UP", "bare").strip().lower()
    thinking_max_codeblocks = cfg_int(cfg, "COLAB_BASALT_THINKING_MAX_CODEBLOCKS", 8)
    fit_max_tokens = cfg_bool(cfg, "COLAB_BASALT_FIT_MAX_TOKENS", True)
    force_call_on_reopen = cfg_bool(cfg, "COLAB_BASALT_FORCE_CALL_ON_REOPEN", True)
    expert_profile_save = cfg.get("COLAB_BASALT_EXPERT_PROFILE_SAVE", "/content/qwen4-l4.prof").strip()
    expert_profile_local = cfg.get("COLAB_BASALT_EXPERT_PROFILE_LOCAL", "/srv/colab-pool/qwen4-l4.prof").strip()

    pack_path = f"/content/model-basalt/{pack_file}"
    model_cfg: dict[str, Any] = {
        "model": pack_path,
        "alias": alias,
        "gpu": 0,
        "kv": kv_mode,
        "max-context": max_ctx,
        "max-running": max_running,
        "ple-io": ple_io,
        "vision": vision,
        "conversation-cache-mib": conv_cache_mib,
        "conversation-cache-slots": conv_cache_slots,
        "conversation-cache-min-tokens": conv_cache_min_tokens,
        "conversation-cache-eviction": conv_cache_eviction,
    }
    if drafter and drafter.lower() not in ("none", "off", "false"):
        model_cfg["drafter"] = drafter
    if reasoning_budget_tokens > 0:
        model_cfg["reasoning-budget-tokens"] = reasoning_budget_tokens
    if reasoning_wrap_up in ("bare", "model"):
        model_cfg["reasoning-wrap-up"] = reasoning_wrap_up
    if thinking_max_codeblocks > 0:
        model_cfg["thinking-max-codeblocks"] = thinking_max_codeblocks
    if fit_max_tokens:
        model_cfg["fit-max-tokens"] = True
    if expert_profile_save:
        model_cfg["expert-profile-save"] = expert_profile_save

    server_cfg: dict[str, Any] = {"host": "127.0.0.1", "port": COLAB_REMOTE_SERVER_PORT}
    if force_call_on_reopen:
        server_cfg["force-call-on-reopen"] = True

    basalt_cfg_json = json.dumps(
        {
            "version": 2,
            "models": [model_cfg],
            "server": server_cfg,
        },
        indent=2,
    )

    q_url = shlex.quote(url)
    q_pack_path = shlex.quote(pack_path)
    py_repo = json.dumps(pack_repo)
    py_file = json.dumps(pack_file)

    if api_key:
        q_api_key = shlex.quote(api_key)
        auth_setup = f"""(
  umask 077
  printf '%s' {q_api_key} > /content/basalt-api-key
)
chmod 600 /content/basalt-api-key
EXTRA_ARGS=(--api-key-file /content/basalt-api-key)"""
    else:
        auth_setup = """rm -f /content/basalt-api-key
EXTRA_ARGS=()"""

    prof_seed_setup = ""
    if expert_profile_save and expert_profile_local and os.path.isfile(expert_profile_local):
        try:
            raw_prof = Path(expert_profile_local).read_bytes()
            ok_prof, desc_prof = validate_expert_profile_bytes(raw_prof)
            if ok_prof:
                b64_prof = base64.b64encode(gzip.compress(raw_prof, compresslevel=9)).decode("ascii")
                q_prof_dst = shlex.quote(expert_profile_save)
                prof_seed_setup = (
                    f'mkdir -p "$(dirname {q_prof_dst})"\n'
                    f"if base64 -d <<'BASALT_PROF_B64' | gzip -dc > {q_prof_dst}.tmp 2>/dev/null; then\n"
                    f"{b64_prof}\n"
                    "BASALT_PROF_B64\n"
                    f"  mv -f {q_prof_dst}.tmp {q_prof_dst}\n"
                    f'  echo "seeded expert profile: {desc_prof}" >> /content/basalt.log\n'
                    "else\n"
                    f"  rm -f {q_prof_dst}.tmp\n"
                    "fi\n"
                )
            else:
                log(f"Skipping invalid local expert profile {expert_profile_local}: {desc_prof}")
        except Exception as exc:
            log(f"Skipping local expert profile {expert_profile_local}: {exc}")

    return f"""%%bash
set -euo pipefail
mkdir -p /content/basalt-ada /content/model-basalt

BASALT_BIN=$(find /content/basalt-ada -type f -name basalt -executable 2>/dev/null | head -n1 || true)
if [ -z "$BASALT_BIN" ]; then
  curl -fsSL {q_url} -o /content/basalt-ada.tar.gz
  tar -xzf /content/basalt-ada.tar.gz -C /content/basalt-ada
  rm -f /content/basalt-ada.tar.gz
  BASALT_BIN=$(find /content/basalt-ada -type f -name basalt -executable 2>/dev/null | head -n1 || true)
fi
if [ -z "$BASALT_BIN" ] || [ ! -x "$BASALT_BIN" ]; then
  echo "ERROR: basalt binary not found in archive" >&2
  exit 1
fi
BASALT_DIR=$(dirname "$(dirname "$BASALT_BIN")")

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > /content/basalt.log 2>&1 || true
"$BASALT_BIN" --version >> /content/basalt.log 2>&1 || true

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q uv
fi
(cd "$BASALT_DIR" && uv sync >> /content/basalt.log 2>&1)

PACK_PATH={q_pack_path}
if [ ! -s "$PACK_PATH" ]; then
  if ! python3 -c "import huggingface_hub" >/dev/null 2>&1; then
    python3 -m pip install -q -U huggingface_hub hf_transfer
  fi
  python3 - <<'PYDL'
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id={py_repo}, filename={py_file}, local_dir="/content/model-basalt")
PYDL
fi
if [ ! -s "$PACK_PATH" ]; then
  echo "ERROR: Basalt pack missing or empty: $PACK_PATH" >&2
  exit 1
fi
echo "PACK_PATH=$PACK_PATH" >> /content/basalt.log

cat <<'BASALT_CFG' > /content/basalt-colab.json
{basalt_cfg_json}
BASALT_CFG

{prof_seed_setup}{auth_setup}

for PAT in '/content/basalt-ada/.*basalt' '^/content/llama-bin/llama-server'; do
  pkill -TERM -f "$PAT" >/dev/null 2>&1 || true
done
for _i in $(seq 1 20); do
  if ! pgrep -f '/content/basalt-ada/.*basalt' >/dev/null 2>&1 && ! pgrep -f '^/content/llama-bin/llama-server' >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done
for PAT in '/content/basalt-ada/.*basalt' '^/content/llama-bin/llama-server'; do
  if pgrep -f "$PAT" >/dev/null 2>&1; then
    pkill -KILL -f "$PAT" >/dev/null 2>&1 || true
  fi
done
sleep 1

CUDA13_LIB=""
for CAND in /usr/local/cuda-13.0/lib64 /usr/local/cuda-13*/lib64 /usr/local/cuda/lib64; do
  if [ -d "$CAND" ] && ls "$CAND"/libcublas.so.13* >/dev/null 2>&1; then
    CUDA13_LIB="$CAND"
    break
  fi
done
if [ -z "$CUDA13_LIB" ] && [ -d /usr/local/cuda-13.0/lib64 ]; then
  CUDA13_LIB="/usr/local/cuda-13.0/lib64"
fi
if [ -n "$CUDA13_LIB" ]; then
  RUN_LD="${{CUDA13_LIB}}:${{LD_LIBRARY_PATH:-}}"
else
  RUN_LD="${{LD_LIBRARY_PATH:-}}"
fi

cd "$BASALT_DIR"
if command -v setsid >/dev/null 2>&1; then
  setsid nohup env LD_LIBRARY_PATH="$RUN_LD" "$BASALT_BIN" serve \\
    --config /content/basalt-colab.json \\
    "${{EXTRA_ARGS[@]}}" \\
    >> /content/basalt.log 2>&1 < /dev/null &
else
  nohup env LD_LIBRARY_PATH="$RUN_LD" "$BASALT_BIN" serve \\
    --config /content/basalt-colab.json \\
    "${{EXTRA_ARGS[@]}}" \\
    >> /content/basalt.log 2>&1 < /dev/null &
fi
echo "STARTED_PID=$!"
"""


def remote_colab_bootstrap_script(cfg: dict[str, str]) -> str:
    if colab_engine_from(cfg) == "basalt-ada":
        return remote_basalt_ada_bootstrap_script(cfg)
    return remote_llama_bootstrap_script(cfg)


def start_ssh_tunnel(
    cfg: dict[str, str],
    acc_id: str,
    session_name: str,
    local_port: int,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> int | None:
    binary = colab_bin_from(cfg)
    mode = colab_auth_mode_from(cfg)
    force_flag = "--force " if force else ""
    if mode == "colab-ext":
        proxy_cmd = f"{shlex.quote(binary)} -a {shlex.quote(f'acc-{acc_id}')} ssh --proxy-mode {force_flag}-s {shlex.quote(session_name)}"
    else:
        pool = pool_dir_from(cfg)
        adc = pool / f"acc-{acc_id}" / "gcloud" / "application_default_credentials.json"
        sessions_file = pool / f"acc-{acc_id}" / "sessions.json"
        proxy_cmd = (
            f"env GOOGLE_APPLICATION_CREDENTIALS={shlex.quote(str(adc))} "
            f"{shlex.quote(binary)} --auth=adc --config {shlex.quote(str(sessions_file))} "
            f"ssh --proxy-mode {force_flag}-s {shlex.quote(session_name)}"
        )
    cmd = ["ssh", "-N"]
    if cfg_bool(cfg, "COLAB_SSH_COMPRESSION", True):
        cmd.append("-C")
    cmd.extend([
        "-L", f"127.0.0.1:{local_port}:127.0.0.1:{COLAB_REMOTE_SERVER_PORT}",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=20",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-o", "ExitOnForwardFailure=yes",
        "-o", f"ProxyCommand={proxy_cmd}",
        "root@colab",
    ])
    if dry_run:
        log(f"[dry-run] ssh tunnel: {shlex.join(cmd)}")
        return 99999
    env = build_account_env(cfg, acc_id)
    err_fd: int | None = None
    stderr_target: Any = subprocess.DEVNULL
    log_path = tunnel_stderr_path(cfg, local_port)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        err_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.fchmod(err_fd, 0o600)
        stderr_target = err_fd
    except OSError:
        stderr_target = subprocess.DEVNULL
    try:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr_target,
            start_new_session=True,
        )
    finally:
        if err_fd is not None:
            os.close(err_fd)
    _LOCAL_TUNNEL_PROCS[proc.pid] = proc
    return proc.pid


def _sessions_args(cfg: dict[str, str]) -> list[str]:
    return ["sessions", "--json"] if colab_auth_mode_from(cfg) == "colab-ext" else ["sessions"]


def _usage_args(cfg: dict[str, str]) -> list[str]:
    return ["usage", "--json"] if colab_auth_mode_from(cfg) == "colab-ext" else ["usage"]


def stop_colab_and_verify(cfg: dict[str, str], acc_id: str, session_name: str, *, dry_run: bool = False) -> bool:
    run_colab(cfg, acc_id, ["stop", "-s", session_name], timeout=60, dry_run=dry_run)
    if dry_run:
        return True
    check = run_colab(cfg, acc_id, _sessions_args(cfg), timeout=30)
    if check.returncode != 0:
        return False
    remaining = parse_sessions_output(check.stdout)
    still_alive = any(session_name in (s.get("name"), s.get("endpoint")) for s in remaining)
    if still_alive:
        cleanup_untracked_sessions(cfg, acc_id, dry_run=dry_run)
        check2 = run_colab(cfg, acc_id, _sessions_args(cfg), timeout=30)
        if check2.returncode != 0:
            return False
        remaining2 = parse_sessions_output(check2.stdout)
        return not any(session_name in (s.get("name"), s.get("endpoint")) for s in remaining2)
    return True


def cleanup_untracked_sessions(cfg: dict[str, str], acc_id: str, *, dry_run: bool = False) -> list[str]:
    """Stop any server-side active/orphan sessions on `acc_id` (including `[?] gpu-l4-...`)."""
    if dry_run:
        return []
    res = run_colab(cfg, acc_id, _sessions_args(cfg), timeout=30)
    if res.returncode != 0:
        return []
    stopped: list[str] = []
    for item in parse_sessions_output(res.stdout):
        target = item.get("endpoint") or item.get("name") or ""
        if target:
            log(f"acc-{acc_id}: cleaning up untracked/orphan session {target}")
            run_colab(cfg, acc_id, ["stop", "-s", target], timeout=60)
            stopped.append(target)
    return stopped


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def trigger_dashboard_sync(cfg: dict[str, str], *, dry_run: bool = False) -> bool:
    """Best-effort nudge to qwen4-ctl POST /sync-dashboard (opt-in via DASHBOARD_AUTO_SYNC=1)."""
    if not cfg_bool(cfg, "DASHBOARD_AUTO_SYNC", False):
        return False
    if dry_run:
        return True
    token_file = Path(cfg.get("QWEN4_CTL_TOKEN_FILE", DEFAULT_CTL_TOKEN_FILE).strip() or DEFAULT_CTL_TOKEN_FILE)
    if not token_file.is_file():
        return False
    try:
        token = token_file.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    if not token:
        return False
    ctl_base = (cfg.get("QWEN4_CTL_URL", DEFAULT_CTL_URL).strip() or DEFAULT_CTL_URL).rstrip("/")
    try:
        code, data, _ = http_json(
            f"{ctl_base}/sync-dashboard",
            method="POST",
            token=token,
            auth_header="bearer",
            body={},
            timeout=10,
        )
        if code == 200 and isinstance(data, dict) and data.get("ok"):
            if not data.get("skipped"):
                log(f"Dashboard synced (rev={data.get('revision')}, bytes={data.get('data_bytes')})")
            return True
        log(f"Dashboard sync non-fatal HTTP {code}")
        return False
    except Exception as exc:
        log(f"Dashboard sync skipped: {exc}")
        return False


def _fmt_ms_zh(ms: Any) -> str:
    if ms is None:
        return "—"
    try:
        v = float(ms)
    except (TypeError, ValueError):
        return "—"
    return f"{v / 1000.0:.2f}s" if v >= 1000 else f"{round(v)}ms"


def fetch_ctl_metrics(cfg: dict[str, str], window: str = "1h", *, http_fn=None) -> dict[str, Any] | None:
    """Fail-soft read of qwen4-ctl GET /metrics?window=... using Bearer token."""
    token_file = Path(cfg.get("QWEN4_CTL_TOKEN_FILE", DEFAULT_CTL_TOKEN_FILE).strip() or DEFAULT_CTL_TOKEN_FILE)
    if not token_file.is_file():
        return None
    try:
        token = token_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not token:
        return None
    ctl_base = (cfg.get("QWEN4_CTL_URL", DEFAULT_CTL_URL).strip() or DEFAULT_CTL_URL).rstrip("/")
    url = f"{ctl_base}/metrics?window={urllib.parse.quote(window)}"
    call_http = http_fn or http_json
    try:
        code, data, _ = call_http(
            url,
            method="GET",
            token=token,
            auth_header="bearer",
            timeout=8,
        )
    except Exception as exc:
        log(f"TTFT metrics fetch failed: {exc}")
        return None
    if code != 200 or not isinstance(data, dict) or data.get("available") is not True:
        return None
    return data


def evaluate_ttft_alert(
    metrics: dict[str, Any],
    state: dict[str, Any],
    cfg: dict[str, str],
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Pure state-machine evaluating sustained TTFT threshold breaches and recovery."""
    if not cfg_bool(cfg, "TTFT_ALERT_ENABLED", False):
        return {"action": "disabled"}

    ts = now_ts() if now is None else float(now)
    window_key = cfg.get("TTFT_ALERT_WINDOW", "5m").strip() or "5m"
    p50_limit = cfg_float(cfg, "TTFT_ALERT_P50_MS", 3000.0)
    p95_limit = cfg_float(cfg, "TTFT_ALERT_P95_MS", 30000.0)
    min_samples = cfg_int(cfg, "TTFT_ALERT_MIN_SAMPLES", 3)
    streak_required = max(1, cfg_int(cfg, "TTFT_ALERT_STREAK", 2))
    cooldown_sec = cfg_float(cfg, "TTFT_ALERT_COOLDOWN_MINUTES", 60.0) * 60.0
    idle_clear_sec = cfg_float(cfg, "TTFT_ALERT_IDLE_CLEAR_MINUTES", 30.0) * 60.0

    alert_state = state.get("ttft_alert")
    if not isinstance(alert_state, dict):
        alert_state = {}
        state["ttft_alert"] = alert_state
    alert_state.setdefault("breach_streak", 0)
    alert_state.setdefault("normal_streak", 0)
    alert_state.setdefault("active", False)
    alert_state.setdefault("last_alert_at", None)
    alert_state.setdefault("last_breach_at", None)
    alert_state.setdefault("last_sample_at", None)
    alert_state.setdefault("last_reason", "")

    windows = metrics.get("windows") if isinstance(metrics.get("windows"), dict) else {}
    win = windows.get(window_key) if isinstance(windows.get(window_key), dict) else {}
    win_1h = windows.get("1h") if isinstance(windows.get("1h"), dict) else {}
    ttft = win.get("ttft_ms") if isinstance(win.get("ttft_ms"), dict) else {}
    ttft_1h = win_1h.get("ttft_ms") if isinstance(win_1h.get("ttft_ms"), dict) else {}

    samples = int(ttft.get("samples") or 0)
    p50 = ttft.get("p50")
    p95 = ttft.get("p95")
    avg = ttft.get("avg")
    latest = ttft.get("latest")

    backend = state.get("active_backend") or "none"
    account = state.get("active_account")
    slot = state.get("active_slot")
    backend_label = (
        f"Colab acc-{account or '?'}/slot-{slot or '?'}"
        if backend == "colab"
        else ("本地独显" if backend == "local" else str(backend))
    )

    def _details(reason: str, streak_val: int) -> dict[str, Any]:
        return {
            "window": window_key,
            "p50_ms": p50,
            "p95_ms": p95,
            "avg_ms": avg,
            "latest_ms": latest,
            "samples": samples,
            "thresholds": {"p50_ms": int(p50_limit), "p95_ms": int(p95_limit)},
            "streak": streak_val,
            "reason": reason,
            "backend": backend,
            "account": account,
            "slot": slot,
            "errors": int(win.get("errors") or 0),
            "error_rate_pct": win.get("error_rate_pct"),
            "win_1h_p50_ms": ttft_1h.get("p50"),
            "win_1h_p95_ms": ttft_1h.get("p95"),
        }

    # Idle: no sampled requests in the window
    if samples == 0:
        alert_state["breach_streak"] = 0
        if alert_state.get("active"):
            ref_ts = float(alert_state.get("last_breach_at") or alert_state.get("last_alert_at") or 0.0)
            if ref_ts > 0 and (ts - ref_ts) >= idle_clear_sec:
                alert_state["active"] = False
                alert_state["normal_streak"] = 0
                alert_state["last_reason"] = ""
        return {"action": "idle"}

    p50_bad = p50 is not None and float(p50) > p50_limit
    p95_bad = p95 is not None and float(p95) > p95_limit

    # Insufficient samples: don't increment breach streak, allow gradual recovery
    if samples < min_samples:
        if alert_state.get("active") and not p50_bad and not p95_bad:
            alert_state["normal_streak"] = int(alert_state.get("normal_streak") or 0) + 1
            if alert_state["normal_streak"] >= 2:
                prev_reason = str(alert_state.get("last_reason") or "")
                alert_state["active"] = False
                alert_state["breach_streak"] = 0
                alert_state["normal_streak"] = 0
                alert_state["last_reason"] = ""
                alert_state["last_sample_at"] = ts
                summary = (
                    f"TTFT 首字延迟已恢复正常（{backend_label}，{window_key} P50 {_fmt_ms_zh(p50)} / "
                    f"P95 {_fmt_ms_zh(p95)}，采样 {samples} 条）。"
                )
                return {
                    "action": "recovered",
                    "event_type": "qwen4.ttft_recovered",
                    "summary": summary,
                    "details": _details(prev_reason or "recovered", 0),
                }
        else:
            alert_state["normal_streak"] = 0
        return {"action": "insufficient_samples", "samples": samples}

    alert_state["last_sample_at"] = ts

    if p50_bad or p95_bad:
        streak = int(alert_state.get("breach_streak") or 0) + 1
        alert_state["breach_streak"] = streak
        alert_state["normal_streak"] = 0
        alert_state["last_breach_at"] = ts
        if p50_bad and p95_bad:
            reason = "p50_and_p95"
        elif p50_bad:
            reason = "p50"
        else:
            reason = "p95"

        was_active = bool(alert_state.get("active"))
        last_alert = alert_state.get("last_alert_at")
        cooldown_ok = (last_alert is None) or ((ts - float(last_alert)) >= cooldown_sec)
        if streak >= streak_required and (not was_active or cooldown_ok):
            alert_state["active"] = True
            alert_state["last_alert_at"] = ts
            alert_state["last_reason"] = reason
            summary = (
                f"TTFT 首字延迟持续超阈值（{backend_label}，{window_key} P50 {_fmt_ms_zh(p50)} / "
                f"P95 {_fmt_ms_zh(p95)}，阈值 {_fmt_ms_zh(p50_limit)} / {_fmt_ms_zh(p95_limit)}，"
                f"连续 {streak} 次，采样 {samples} 条）。"
            )
            return {
                "action": "alert",
                "event_type": "qwen4.ttft_high",
                "summary": summary,
                "details": _details(reason, streak),
            }
        return {"action": "cooldown" if was_active else "pending", "breach_streak": streak}

    # Healthy with sufficient samples
    alert_state["breach_streak"] = 0
    if alert_state.get("active"):
        prev_reason = str(alert_state.get("last_reason") or "")
        alert_state["active"] = False
        alert_state["normal_streak"] = 0
        alert_state["last_reason"] = ""
        summary = (
            f"TTFT 首字延迟已恢复正常（{backend_label}，{window_key} P50 {_fmt_ms_zh(p50)} / "
            f"P95 {_fmt_ms_zh(p95)}，采样 {samples} 条）。"
        )
        return {
            "action": "recovered",
            "event_type": "qwen4.ttft_recovered",
            "summary": summary,
            "details": _details(prev_reason or "recovered", 0),
        }
    alert_state["normal_streak"] = 0
    return {"action": "ok"}


def check_ttft_alert(
    cfg: dict[str, str],
    state: dict[str, Any],
    *,
    dry_run: bool = False,
    fetcher=None,
    webhook_fn=None,
    now: float | None = None,
) -> str:
    """Fetch ctl metrics, update TTFT alert state, and emit Webhook on transition."""
    if not cfg_bool(cfg, "TTFT_ALERT_ENABLED", False):
        return "disabled"
    metrics = (fetcher or fetch_ctl_metrics)(cfg, "1h")
    if metrics is None:
        log("TTFT alert check skipped: qwen4-ctl /metrics unavailable")
        return "unavailable"
    res = evaluate_ttft_alert(metrics, state, cfg, now=now)
    action = str(res.get("action") or "ok")
    if action in ("alert", "recovered"):
        log(f"TTFT alert transition -> {res['event_type']}: {res['summary']}")
        (webhook_fn or send_webhook)(
            cfg,
            res["event_type"],
            res["summary"],
            res["details"],
            dry_run=dry_run,
        )
    return action


def try_recover_colab_tunnel(
    cfg: dict[str, str],
    state: dict[str, Any],
    *,
    dry_run: bool = False,
    wait_sec: int = 20,
) -> bool:
    """Attempt fast SSH tunnel reconnect to the existing warm Colab session without reloading the VM."""
    slot = state.get("active_slot")
    acc_id = state.get("active_account")
    sess = state.get("active_session")
    old_pid = state.get("active_tunnel_pid")
    active_engine = state.get("active_colab_engine") or "llama.cpp"
    if not slot or not acc_id or not sess:
        return False
    port = slot_port(cfg, slot)
    if dry_run:
        log(f"[dry-run] would attempt SSH tunnel reconnect for acc-{acc_id}/{sess} on port {port}")
        return False
    log(f"Attempting fast SSH tunnel reconnect for acc-{acc_id}/{sess} on port {port}")
    kill_pid(old_pid)
    for _ in range(4):
        if not is_local_port_open(port):
            break
        time.sleep(0.5)
    if is_local_port_open(port):
        log(f"Fast tunnel reconnect aborted: port {port} still occupied by unknown process")
        return False
    api_key = cfg.get("COLAB_API_KEY", "").strip()
    max_attempts = max(1, cfg_int(cfg, "COLAB_RECOVER_ATTEMPTS", 3))
    for rec_attempt in range(max_attempts):
        force = rec_attempt > 0
        if force:
            for _ in range(4):
                if not is_local_port_open(port):
                    break
                time.sleep(0.5)
            if is_local_port_open(port):
                log(f"Fast tunnel reconnect aborted: port {port} still occupied by unknown process")
                return False
            log(f"Retrying fast SSH tunnel reconnect with --force for acc-{acc_id}/{sess} on port {port} (attempt {rec_attempt + 1}/{max_attempts})")
        new_pid = start_ssh_tunnel(cfg, acc_id, sess, port, dry_run=dry_run, force=force) if force else start_ssh_tunnel(cfg, acc_id, sess, port, dry_run=dry_run)
        if not new_pid:
            return False
        deadline = time.time() + max(2, int(wait_sec))
        exited_early = False
        while time.time() < deadline:
            if not is_tunnel_pid_alive(new_pid):
                rc = _LOCAL_TUNNEL_EXIT_CODES.pop(new_pid, None)
                err_tail = read_tunnel_stderr(cfg, port)
                suffix = f": {err_tail}" if err_tail else ""
                log(f"Fast tunnel reconnect exited early (pid={new_pid}, rc={rc}, attempt={rec_attempt + 1}/{max_attempts}){suffix}")
                exited_early = True
                break
            if check_tunnel_health(port, api_key=api_key, engine=active_engine):
                state["active_tunnel_pid"] = new_pid
                state["consecutive_health_fails"] = 0
                log(f"Fast SSH tunnel reconnect succeeded (acc-{acc_id}/{sess}, pid={new_pid}, port={port})")
                return True
            time.sleep(2)
        kill_pid(new_pid)
        if not exited_early:
            break
        if rec_attempt + 1 < max_attempts:
            time.sleep(min(6.0, 2.0 * (rec_attempt + 1)))
    return False


def _is_transient_network_error(text: str) -> bool:
    low = (text or "").lower()
    if any(
        tok in low
        for tok in (
            "invalid_grant",
            "invalid_token",
            "unauthorized",
            "token has been expired",
            "not logged in",
            "authentication failed",
            "401",
            "403",
        )
    ):
        return False
    return any(
        tok in low
        for tok in (
            "urlopen error",
            "connection reset",
            "timed out",
            "timeout",
            "temporary failure in name resolution",
            "remote end closed",
            "ssl:",
            "eof occurred",
            "bad gateway",
            "502",
            "503",
            "504",
            "proxy",
            "network is unreachable",
            "connection refused",
            "connection aborted",
        )
    )


def cmd_audit(cfg: dict[str, str], state: dict[str, Any], *, dry_run: bool = False) -> int:
    ids = account_ids_from(cfg)
    max_h = cfg_float(cfg, "MAX_SESSION_HOURS", 11.4)
    whoami_attempts = max(1, cfg_int(cfg, "AUDIT_WHOAMI_ATTEMPTS", 2))
    whoami_retry_sec = max(0.0, cfg_float(cfg, "AUDIT_WHOAMI_RETRY_DELAY_SEC", 3.0))
    expired_accounts: list[str] = []
    killed_zombies: list[str] = []
    ts = now_ts()

    for acc_id in ids:
        info = state["accounts"].setdefault(acc_id, {})
        who = subprocess.CompletedProcess([], 1, "", "")
        err_txt = ""
        transient = False
        for attempt in range(1, whoami_attempts + 1):
            who = run_colab(cfg, acc_id, ["whoami"], timeout=30, dry_run=dry_run)
            if who.returncode == 0:
                break
            err_txt = (who.stderr or who.stdout).strip()[:240]
            transient = (who.returncode == 124) or _is_transient_network_error(err_txt)
            if not transient:
                break
            if attempt < whoami_attempts:
                log(f"acc-{acc_id}: whoami transient network error (attempt {attempt}/{whoami_attempts}), retrying")
                if not dry_run and whoami_retry_sec > 0:
                    time.sleep(whoami_retry_sec)
        if who.returncode != 0:
            if transient and info.get("auth_ok") is True:
                info["last_error"] = err_txt
                info["last_audit_at"] = ts
                log(f"acc-{acc_id}: whoami transient network error after {whoami_attempts} attempts; keeping previous auth_ok=True")
                continue
            info["auth_ok"] = False
            info["last_error"] = err_txt
            info["last_audit_at"] = ts
            expired_accounts.append(acc_id)
            log(f"acc-{acc_id}: whoami FAILED")
            continue
        info["auth_ok"] = True
        info["last_error"] = ""

        usage = run_colab(cfg, acc_id, _usage_args(cfg), timeout=30, dry_run=dry_run)
        if usage.returncode == 0 and not dry_run:
            parsed_usage = parse_usage_output(usage.stdout)
            if parsed_usage["remaining_cu"] is not None:
                info["remaining_cu"] = parsed_usage["remaining_cu"]
            if parsed_usage["rate_cu_hr"] is not None:
                info["rate_cu_hr"] = parsed_usage["rate_cu_hr"]

        sess = run_colab(cfg, acc_id, _sessions_args(cfg), timeout=30, dry_run=dry_run)
        if sess.returncode == 0 and not dry_run:
            active_list = parse_sessions_output(sess.stdout)
            zombies = find_zombie_sessions(acc_id, active_list, state, max_session_hours=max_h, now=ts)
            for z in zombies:
                log(f"acc-{acc_id}: stopping zombie session {z}")
                ok = stop_colab_and_verify(cfg, acc_id, z, dry_run=dry_run)
                killed_zombies.append(f"acc-{acc_id}:{z}({'stopped' if ok else 'check-failed'})")
        info["last_audit_at"] = ts
        log(f"acc-{acc_id}: auth=ok remaining_cu={info.get('remaining_cu')} rate={info.get('rate_cu_hr')}")

    if expired_accounts:
        send_webhook(
            cfg,
            "qwen4.auth_expired",
            f"Colab 账号授权失效：{', '.join(expired_accounts)}，请尽快重新登录。",
            {"accounts": expired_accounts},
            dry_run=dry_run,
        )
    if killed_zombies:
        send_webhook(
            cfg,
            "qwen4.zombie_killed",
            f"检测到并清理僵尸 Colab 会话：{', '.join(killed_zombies)}",
            {"zombies": killed_zombies},
            dry_run=dry_run,
        )
    trigger_dashboard_sync(cfg, dry_run=dry_run)
    return 0


def cmd_switch_to_local(
    cfg: dict[str, str],
    state: dict[str, Any],
    *,
    dry_run: bool = False,
    state_path: Path | None = None,
    emit_switched_webhook: bool = True,
) -> bool:
    local_id = (cfg.get("SUB2API_LOCAL_GPU_ID") or cfg.get("SUB2API_LOCAL_5060TI_ID", "")).strip()
    local_end_hour = cfg_int(cfg, "LOCAL_END_HOUR", 7)
    until_dt = next_local_boundary(dt.datetime.now(), local_end_hour)
    until_str = until_dt.strftime("%Y-%m-%dT%H:%M")

    backoff_sec = cfg_float(cfg, "LOCAL_FAILURE_BACKOFF_MIN", 30.0) * 60.0
    if not dry_run and local_ctl_configured(cfg):
        code, ctl_data, _ = local_ctl_status(cfg)
        blk, detail = local_ctl_block_reason(
            code,
            ctl_data,
            respect_game_window=cfg_bool(cfg, "RESPECT_LOCAL_GAME_WINDOW", False),
        )
        if blk == "game":
            log(f"Local GPU skipped: game detected ({detail})")
            send_dedup_local_alert(
                cfg,
                state,
                "qwen4.local_skipped_game",
                f"本地独显 检测到游戏运行（{detail}），保持 Colab 继续服务。",
                {"game": detail},
                dry_run=dry_run,
            )
            return False
        if blk == "manual_local_stop":
            log(f"Local GPU skipped: desktop manual stop active until {detail}")
            send_dedup_local_alert(
                cfg,
                state,
                "qwen4.local_skipped_manual",
                f"本地独显 已由桌面手动让出显卡（至 {detail}），保持 Colab 继续服务。",
                {"until": detail},
                dry_run=dry_run,
            )
            return False
        if blk == "game_window":
            log(f"Local GPU skipped: in local game window until {detail}")
            send_dedup_local_alert(
                cfg,
                state,
                "qwen4.local_skipped_game_window",
                f"本地独显 处于周末游戏免打扰窗口（至 {detail}），保持 Colab 继续服务。",
                {"until": detail},
                dry_run=dry_run,
            )
            return False
        if blk == "unreachable" and cfg.get("LLM_CTL_URL", "").strip():
            backoff_min = cfg_float(cfg, "LOCAL_FAILURE_BACKOFF_MIN", 30.0)
            state["local_backoff_until"] = now_ts() + backoff_sec
            log(f"Local GPU unreachable ({detail}); backing off for {backoff_min:g}m")
            send_dedup_local_alert(
                cfg,
                state,
                "qwen4.local_unreachable",
                f"本地独显 不可达（可能已关机或休眠），冷却 {backoff_min:g} 分钟并继续使用 Colab。",
                {"detail": detail, "backoff_min": backoff_min},
                dry_run=dry_run,
            )
            return False

    if not dry_run:
        healthy, _ = local_basalt_health(cfg)
        if not healthy:
            ctl_base = (cfg.get("LLM_CTL_URL") or "").strip().rstrip("/")
            if not ctl_base:
                backoff_min = cfg_float(cfg, "LOCAL_FAILURE_BACKOFF_MIN", 30.0)
                state["local_backoff_until"] = now_ts() + backoff_sec
                log(f"Local GPU (headless Linux VM) unavailable (Windows VM may hold GPU); backing off for {backoff_min:g}m")
                send_dedup_local_alert(
                    cfg,
                    state,
                    "qwen4.local_unreachable",
                    f"本地独显 (Linux VM) 当前不可用（可能 Windows 正在占用显卡或加载中），冷却 {backoff_min:g} 分钟并继续使用 Colab。",
                    {"mode": "headless-linux", "backoff_min": backoff_min},
                    dry_run=dry_run,
                )
                return False
            log(f"Waking local GPU via llm-ctl until {until_str}")
            sc, _, sraw = http_json(
                f"{ctl_base}/start",
                method="POST",
                token=cfg.get("LLM_CTL_TOKEN", ""),
                auth_header="bearer",
                body={"until": until_str, "force": False},
                proxy_url=cfg.get("LOCAL_PROXY", ""),
                timeout=30,
            )
            if sc not in (200, 202):
                state["local_backoff_until"] = now_ts() + backoff_sec
                log(f"llm-ctl /start failed HTTP {sc}: {sraw[:200]}")
                send_dedup_local_alert(
                    cfg,
                    state,
                    "qwen4.local_wake_failed",
                    f"唤醒本地独显 失败（HTTP {sc}），继续使用 Colab。",
                    {"status": sc, "response": sraw[:200]},
                    dry_run=dry_run,
                )
                return False
            deadline = time.time() + cfg_int(cfg, "LOCAL_WAKE_TIMEOUT_SEC", 150)
            while time.time() < deadline:
                healthy, _ = local_basalt_health(cfg)
                if healthy:
                    break
                time.sleep(5)
            if not healthy:
                state["local_backoff_until"] = now_ts() + backoff_sec
                log("Timed out waiting for Basalt /health loaded=true")
                send_dedup_local_alert(
                    cfg,
                    state,
                    "qwen4.local_wake_failed",
                    "等待本地 Basalt 就绪超时，继续使用 Colab。",
                    {"until": until_str},
                    dry_run=dry_run,
                )
                return False

    if not sync_sub2api_local_proxy(cfg, state, force_check=True, dry_run=dry_run):
        log("Local proxy recalibration failed; aborting switch to local GPU")
        return False
    if not sub2api_enable(cfg, local_id, dry_run=dry_run):
        log(f"Failed to enable local Sub2API account {local_id}; keeping previous backend")
        send_webhook(
            cfg,
            "qwen4.sub2api_switch_failed",
            f"切换至本地独显 时启用 Sub2API 账号 {local_id} 失败，保持原后端不变。",
            {"target": "local", "account_id": local_id},
            dry_run=dry_run,
        )
        return False
    prev_backend = state.get("active_backend")
    prev_slot = state.get("active_slot")
    prev_acc = state.get("active_account")
    prev_sess = state.get("active_session")
    prev_pid = state.get("active_tunnel_pid")
    prev_engine = state.get("active_colab_engine")
    if prev_backend == "colab" and prev_slot:
        sub2api_disable(cfg, slot_sub2api_id(cfg, prev_slot), dry_run=dry_run)
    elif prev_backend == "emergency":
        sub2api_disable(cfg, cfg.get("SUB2API_EMERGENCY_FALLBACK_ID", "").strip(), dry_run=dry_run)

    state.update(
        active_backend="local",
        active_slot=None,
        active_account=None,
        active_session=None,
        active_tunnel_pid=None,
        active_colab_engine=None,
        active_colab_gpu=None,
        shift_started_at=now_ts(),
        consecutive_health_fails=0,
        local_backoff_until=0.0,
        local_skip_alert_at=0.0,
        daytime_fallback_retry_at=0.0,
        emergency_fallback_retry_at=0.0,
    )
    if state_path is not None and not dry_run:
        save_state(state_path, state)

    if prev_backend == "colab" and prev_slot:
        drain = cfg_int(cfg, "DRAIN_SECONDS", 30)
        log(f"Draining old Colab slot {prev_slot} for {drain}s")
        if not dry_run:
            time.sleep(drain)
        flushed = flush_colab_expert_profile(
            cfg,
            slot_port(cfg, prev_slot),
            dry_run=dry_run,
            engine=prev_engine,
            tunnel_pid=prev_pid,
        )
        if not dry_run:
            kill_pid(prev_pid)
        if prev_acc and prev_sess:
            harvest_colab_expert_profile(
                cfg,
                prev_acc,
                prev_sess,
                dry_run=dry_run,
                already_flushed=flushed,
                engine=prev_engine,
            )
            ok = stop_colab_and_verify(cfg, prev_acc, prev_sess, dry_run=dry_run)
            if not ok:
                send_webhook(
                    cfg,
                    "qwen4.stop_unverified",
                    f"切换至本地后，acc-{prev_acc} 会话 {prev_sess} 未确认归零，请人工检查避免空转扣 CU！",
                    {"account": prev_acc, "session": prev_sess},
                    dry_run=dry_run,
                )

    if emit_switched_webhook:
        send_webhook(
            cfg,
            "qwen4.switched_local",
            f"已切换至本地独显节点 (Basalt)，计划持续至 {until_str}。",
            {"until": until_str, "previous_account": prev_acc},
            dry_run=dry_run,
        )
    trigger_dashboard_sync(cfg, dry_run=dry_run)
    return True


def cmd_switch_to_colab(
    cfg: dict[str, str],
    state: dict[str, Any],
    *,
    dry_run: bool = False,
    state_path: Path | None = None,
    gpu_override: str | None = None,
    engine_override: str | None = None,
    emit_switched_webhook: bool = True,
    is_fallback_gpu: bool = False,
) -> bool:
    prev_backend = state.get("active_backend")
    prev_slot = state.get("active_slot")
    prev_acc = state.get("active_account")
    prev_sess = state.get("active_session")
    prev_pid = state.get("active_tunnel_pid")
    prev_engine = state.get("active_colab_engine")

    new_slot = "b" if prev_slot == "a" else "a"
    new_port = slot_port(cfg, new_slot)
    if not dry_run and is_local_port_open(new_port):
        alt_slot = "b" if new_slot == "a" else "a"
        alt_port = slot_port(cfg, alt_slot)
        if alt_slot != prev_slot and not is_local_port_open(alt_port):
            log(f"WARNING: target port {new_port} (slot-{new_slot}) is already in use; switching to free slot-{alt_slot} ({alt_port})")
            new_slot = alt_slot
            new_port = alt_port
        else:
            log(f"ERROR: target port {new_port} (slot-{new_slot}) is already in use and no alternate free slot port is available")
            send_webhook(
                cfg,
                "qwen4.port_in_use",
                f"Colab 切换中止：本地隧道端口 {new_port} 已被占用且无空闲备用槽位，请检查残留 SSH 进程。",
                {"port": new_port, "slot": new_slot, "prev_slot": prev_slot},
                dry_run=dry_run,
            )
            return False
    new_session = f"qwen4-slot-{new_slot}"
    max_candidates = cfg_int(cfg, "COLAB_FAILOVER_CANDIDATES", 3)
    if is_fallback_gpu:
        max_candidates = min(max_candidates, 2)
        candidates = select_best_account(
            account_ids_from(cfg),
            {
                aid: ({**info, "cooldown_until": 0.0} if isinstance(info, dict) else {})
                for aid, info in state["accounts"].items()
            },
            active_account=prev_acc if prev_backend == "colab" else None,
            min_cu=cfg_float(cfg, "MIN_CU_THRESHOLD", 25.0),
            priority_accounts=priority_account_ids_from(cfg),
        )[:max_candidates]
    else:
        candidates = select_best_account(
            account_ids_from(cfg),
            state["accounts"],
            active_account=prev_acc if prev_backend == "colab" else None,
            min_cu=cfg_float(cfg, "MIN_CU_THRESHOLD", 25.0),
            priority_accounts=priority_account_ids_from(cfg),
        )[:max_candidates]

    if not candidates:
        log("No eligible Colab accounts available!")
        if not is_fallback_gpu:
            send_dedup_colab_alert(
                cfg,
                state,
                "qwen4.no_account_available",
                "没有可用的 Colab 账号（余额不足、冷却中或授权失效）。",
                {"active_backend": prev_backend},
                dry_run=dry_run,
            )
        return False

    chosen_acc: str | None = None
    chosen_pid: int | None = None
    gpu = (gpu_override or cfg.get("COLAB_GPU", "L4")).strip() or "L4"
    engine = colab_engine_from({"COLAB_ENGINE": engine_override}) if engine_override else colab_engine_from(cfg)
    transport = colab_bootstrap_transport_from(cfg)
    colab_api_key = cfg.get("COLAB_API_KEY", "").strip()
    health_timeout = cfg_int(cfg, "COLAB_HEALTH_TIMEOUT_SEC", 600)
    cooldown_sec = cfg_float(cfg, "ACCOUNT_COOLDOWN_HOURS", 12.0) * 3600.0
    cap_cd_sec = cfg_float(cfg, "COLAB_CAPACITY_COOLDOWN_MIN", 20.0) * 60.0
    candidate_interval_sec = max(0.0, cfg_float(cfg, "COLAB_CANDIDATE_INTERVAL_SEC", 60.0))
    consec_503 = 0
    consec_fb_err = 0
    last_attempt_started_at: float | None = None

    for idx, acc_id in enumerate(candidates):
        if idx > 0 and candidate_interval_sec > 0 and not dry_run and last_attempt_started_at is not None:
            elapsed = time.monotonic() - last_attempt_started_at
            remaining = candidate_interval_sec - elapsed
            if remaining > 0:
                log(f"Cooling down {remaining:.1f}s before trying next Colab candidate acc-{acc_id}")
                time.sleep(remaining)
        last_attempt_started_at = time.monotonic()
        log(f"Trying acc-{acc_id} on slot-{new_slot} (port {new_port}, gpu={gpu}, engine={engine}, transport={transport}, mode={colab_auth_mode_from(cfg)})")
        res_new = run_colab(cfg, acc_id, ["new", "--gpu", gpu, "-s", new_session], timeout=300, dry_run=dry_run)
        if res_new.returncode != 0:
            err_txt = (res_new.stderr or res_new.stdout).strip()
            log(f"acc-{acc_id}: colab new failed (rc={res_new.returncode}): {err_txt[:240]}")
            if res_new.returncode == 124 and not dry_run:
                cleanup_untracked_sessions(cfg, acc_id, dry_run=dry_run)
            if is_fallback_gpu:
                # Fallback GPU failure (e.g. 400 no A100 entitlement or 503) must not poison primary L4 cooldowns
                if "400" in err_txt or "503" in err_txt:
                    consec_fb_err += 1
                    if consec_fb_err >= 2:
                        log(f"Fallback Colab {gpu} unavailable ({consec_fb_err} consecutive); fast-failing remaining fallback candidates")
                        break
                continue
            is_capacity_503 = "503" in err_txt
            if is_capacity_503:
                state["accounts"].setdefault(acc_id, {})["cooldown_until"] = now_ts() + cap_cd_sec
                consec_503 += 1
                if consec_503 >= 2:
                    log(f"Regional Colab {gpu} capacity 503 detected ({consec_503} consecutive); fast-failing remaining candidates")
                    break
            else:
                consec_503 = 0
                state["accounts"].setdefault(acc_id, {})["cooldown_until"] = now_ts() + cooldown_sec
            continue
        consec_503 = 0

        script = remote_basalt_ada_bootstrap_script(cfg) if engine == "basalt-ada" else remote_llama_bootstrap_script(cfg)
        if transport == "ssh":
            res_exec = run_colab(
                cfg,
                acc_id,
                ["ssh", "-s", new_session, "--", "bash", "-s"],
                input_text=strip_jupyter_bash_magic(script),
                timeout=660,
                dry_run=dry_run,
            )
        else:
            res_exec = run_colab(
                cfg,
                acc_id,
                ["exec", "-s", new_session, "--timeout", "600"],
                input_text=script,
                timeout=660,
                dry_run=dry_run,
            )
        if res_exec.returncode != 0:
            log(f"acc-{acc_id}: remote bootstrap failed: {(res_exec.stderr or res_exec.stdout).strip()[:240]}")
            stop_colab_and_verify(cfg, acc_id, new_session, dry_run=dry_run)
            state["accounts"].setdefault(acc_id, {})["cooldown_until"] = now_ts() + cooldown_sec
            continue

        tunnel_settle_sec = max(0.0, cfg_float(cfg, "COLAB_TUNNEL_SETTLE_SEC", 3.0))
        max_tunnel_retries = max(0, cfg_int(cfg, "COLAB_TUNNEL_RETRIES", 4))
        if transport == "ssh" and not dry_run and tunnel_settle_sec > 0:
            time.sleep(tunnel_settle_sec)

        attempt = 0
        pid = start_ssh_tunnel(cfg, acc_id, new_session, new_port, dry_run=dry_run)
        healthy = dry_run
        if not dry_run:
            deadline = time.time() + health_timeout
            while time.time() < deadline:
                if not is_tunnel_pid_alive(pid):
                    rc = _LOCAL_TUNNEL_EXIT_CODES.pop(pid, None)
                    err_tail = read_tunnel_stderr(cfg, new_port)
                    suffix = f": {err_tail}" if err_tail else ""
                    log(
                        f"acc-{acc_id}: ssh tunnel pid {pid} exited before port {new_port} became healthy "
                        f"(rc={rc}, attempt={attempt + 1}/{max_tunnel_retries + 1}){suffix}"
                    )
                    kill_pid(pid)
                    if attempt < max_tunnel_retries and time.time() < deadline:
                        attempt += 1
                        backoff = min(15.0, 3.0 * attempt, max(0.0, deadline - time.time()))
                        if backoff > 0:
                            time.sleep(backoff)
                        for _ in range(4):
                            if not is_local_port_open(new_port):
                                break
                            time.sleep(0.5)
                        pid = start_ssh_tunnel(cfg, acc_id, new_session, new_port, dry_run=dry_run, force=True)
                        log(f"acc-{acc_id}: retrying ssh tunnel with --force (attempt {attempt + 1}/{max_tunnel_retries + 1}, pid={pid})")
                        continue
                    pid = None
                    break
                if check_tunnel_health(new_port, api_key=colab_api_key, engine=engine):
                    healthy = True
                    break
                time.sleep(5)
        if not healthy:
            log(f"acc-{acc_id}: health check timed out on port {new_port}")
            if pid is not None:
                kill_pid(pid)
            stop_colab_and_verify(cfg, acc_id, new_session, dry_run=dry_run)
            state["accounts"].setdefault(acc_id, {})["cooldown_until"] = now_ts() + cooldown_sec
            continue

        chosen_acc = acc_id
        chosen_pid = pid
        break

    if not chosen_acc:
        if not is_fallback_gpu:
            send_dedup_colab_alert(
                cfg,
                state,
                "qwen4.colab_start_failed",
                f"连续尝试 {len(candidates)} 个 Colab 账号均启动失败，保持原后端不变。",
                {"tried": candidates, "active_backend": prev_backend},
                dry_run=dry_run,
            )
        return False

    new_sub_id = slot_sub2api_id(cfg, new_slot)
    if not sub2api_enable(cfg, new_sub_id, dry_run=dry_run):
        log(f"Failed to enable Colab Sub2API account {new_sub_id}; rolling back new slot")
        if not dry_run:
            kill_pid(chosen_pid)
            stop_colab_and_verify(cfg, chosen_acc, new_session, dry_run=dry_run)
        send_webhook(
            cfg,
            "qwen4.sub2api_switch_failed",
            f"切换至 Colab slot-{new_slot} 时启用 Sub2API 账号 {new_sub_id} 失败，已回滚新槽位并保持原后端不变。",
            {"target": f"slot-{new_slot}", "account_id": new_sub_id, "account": chosen_acc},
            dry_run=dry_run,
        )
        return False
    if prev_backend == "colab" and prev_slot:
        sub2api_disable(cfg, slot_sub2api_id(cfg, prev_slot), dry_run=dry_run)
    elif prev_backend == "local":
        sub2api_disable(cfg, (cfg.get("SUB2API_LOCAL_GPU_ID") or cfg.get("SUB2API_LOCAL_5060TI_ID", "")).strip(), dry_run=dry_run)
    elif prev_backend == "emergency":
        sub2api_disable(cfg, cfg.get("SUB2API_EMERGENCY_FALLBACK_ID", "").strip(), dry_run=dry_run)

    ts = now_ts()
    acc_info = state["accounts"].setdefault(chosen_acc, {})
    acc_info["last_used_at"] = ts
    state.update(
        active_backend="colab",
        active_slot=new_slot,
        active_account=chosen_acc,
        active_session=new_session,
        active_tunnel_pid=chosen_pid,
        active_colab_engine=engine,
        active_colab_gpu=gpu,
        shift_started_at=ts,
        consecutive_health_fails=0,
        colab_rotation_backoff_until=0.0,
        colab_outage_backoff_until=0.0,
        fallback_gpu_recover_at=0.0,
        emergency_fallback_retry_at=0.0,
        colab_alert_at=0.0,
        daytime_fallback_retry_at=0.0,
    )
    if state_path is not None and not dry_run:
        save_state(state_path, state)

    drain = cfg_int(cfg, "DRAIN_SECONDS", 30)
    if prev_backend in ("colab", "local"):
        log(f"Draining previous backend ({prev_backend}) for {drain}s")
        if not dry_run:
            time.sleep(drain)

    if prev_backend == "colab":
        flushed = False
        if prev_slot:
            flushed = flush_colab_expert_profile(
                cfg,
                slot_port(cfg, prev_slot),
                dry_run=dry_run,
                engine=prev_engine,
                tunnel_pid=prev_pid,
            )
        if not dry_run:
            kill_pid(prev_pid)
        if prev_acc and prev_sess:
            harvest_colab_expert_profile(
                cfg,
                prev_acc,
                prev_sess,
                dry_run=dry_run,
                already_flushed=flushed,
                engine=prev_engine,
            )
            ok = stop_colab_and_verify(cfg, prev_acc, prev_sess, dry_run=dry_run)
            if not ok:
                send_webhook(
                    cfg,
                    "qwen4.stop_unverified",
                    f"热接力后旧账号 acc-{prev_acc} 会话 {prev_sess} 未确认归零，请人工检查！",
                    {"account": prev_acc, "session": prev_sess},
                    dry_run=dry_run,
                )
    elif prev_backend == "local" and cfg_bool(cfg, "PAUSE_LOCAL_DURING_COLAB", True):
        ctl_base = (cfg.get("LLM_CTL_URL") or "").strip().rstrip("/")
        if ctl_base and not dry_run:
            next_local = next_local_boundary(dt.datetime.now(), cfg_int(cfg, "LOCAL_START_HOUR", 1))
            until_str = next_local.strftime("%Y-%m-%dT%H:%M")
            http_json(
                f"{ctl_base}/stop",
                method="POST",
                token=cfg.get("LLM_CTL_TOKEN", ""),
                auth_header="bearer",
                body={"until": until_str},
                proxy_url=cfg.get("LOCAL_PROXY", ""),
                timeout=30,
            )

    if emit_switched_webhook:
        send_webhook(
            cfg,
            "qwen4.switched_colab",
            f"已热切换至 Colab {gpu}（{engine}，acc-{chosen_acc} → slot-{new_slot}:{new_port}）。",
            {"account": chosen_acc, "slot": new_slot, "port": new_port, "gpu": gpu, "engine": engine, "previous_backend": prev_backend},
            dry_run=dry_run,
        )
    trigger_dashboard_sync(cfg, dry_run=dry_run)
    return True


def _maybe_fallback_colab_gpu(
    cfg: dict[str, str],
    state: dict[str, Any],
    *,
    reason: str,
    dry_run: bool = False,
    state_path: Path | None = None,
) -> bool:
    fb_gpu = cfg.get("COLAB_FALLBACK_GPU", "").strip()
    primary_gpu = (cfg.get("COLAB_GPU", "L4").strip() or "L4").upper()
    if dry_run or not fb_gpu or fb_gpu.upper() == primary_gpu:
        return False
    fb_engine = cfg.get("COLAB_FALLBACK_ENGINE", "llama.cpp").strip() or "llama.cpp"
    recover_min = max(10.0, cfg_float(cfg, "COLAB_FALLBACK_GPU_RECOVER_MIN", 60.0))
    log(f"Primary Colab {primary_gpu} unavailable ({reason}); attempting emergency fallback GPU {fb_gpu} ({fb_engine})")
    ok = cmd_switch_to_colab(
        cfg,
        state,
        dry_run=dry_run,
        state_path=state_path,
        gpu_override=fb_gpu,
        engine_override=fb_engine,
        emit_switched_webhook=False,
        is_fallback_gpu=True,
    )
    if ok:
        state["fallback_gpu_recover_at"] = now_ts() + recover_min * 60.0
        if state_path is not None:
            save_state(state_path, state)
        send_webhook(
            cfg,
            "qwen4.colab_fallback_gpu",
            f"Colab {primary_gpu} 暂不可用（{reason}），已应急切换至 {fb_gpu}（{fb_engine}，acc-{state.get('active_account')}），将在 {recover_min:g} 分钟后自动尝试切回 {primary_gpu}。",
            {
                "primary_gpu": primary_gpu,
                "fallback_gpu": fb_gpu,
                "engine": fb_engine,
                "account": state.get("active_account"),
                "slot": state.get("active_slot"),
                "reason": reason,
                "recover_min": recover_min,
            },
            dry_run=dry_run,
        )
        return True
    return False


def _maybe_emergency_api_fallback(
    cfg: dict[str, str],
    state: dict[str, Any],
    *,
    reason: str,
    dry_run: bool = False,
    state_path: Path | None = None,
) -> bool:
    fb_id = cfg.get("SUB2API_EMERGENCY_FALLBACK_ID", "").strip()
    if dry_run or not fb_id:
        return False
    prev_backend = state.get("active_backend")
    prev_slot = state.get("active_slot")
    prev_acc = state.get("active_account")
    prev_sess = state.get("active_session")
    prev_pid = state.get("active_tunnel_pid")
    prev_engine = state.get("active_colab_engine")
    label = cfg.get("EMERGENCY_FALLBACK_LABEL", "").strip() or f"Sub2API #{fb_id}"
    primary_gpu = (cfg.get("COLAB_GPU", "L4").strip() or "L4").upper()
    retry_min = max(5.0, cfg_float(cfg, "EMERGENCY_FALLBACK_RETRY_MIN", 20.0))

    if not sub2api_enable(cfg, fb_id, dry_run=dry_run):
        log(f"Failed to enable Layer-5 emergency API Sub2API account {fb_id}; keeping previous backend")
        send_webhook(
            cfg,
            "qwen4.sub2api_switch_failed",
            f"切换至第 5 层应急 API（{label}）时启用 Sub2API 账号 {fb_id} 失败，保持原后端不变。",
            {"target": "emergency", "account_id": fb_id, "reason": reason},
            dry_run=dry_run,
        )
        return False

    if prev_backend == "colab" and prev_slot:
        sub2api_disable(cfg, slot_sub2api_id(cfg, prev_slot), dry_run=dry_run)
    elif prev_backend == "local":
        sub2api_disable(cfg, (cfg.get("SUB2API_LOCAL_GPU_ID") or cfg.get("SUB2API_LOCAL_5060TI_ID", "")).strip(), dry_run=dry_run)

    state.update(
        active_backend="emergency",
        active_slot=None,
        active_account=None,
        active_session=None,
        active_tunnel_pid=None,
        active_colab_engine=None,
        active_colab_gpu=None,
        consecutive_health_fails=0,
        daytime_fallback_retry_at=0.0,
        fallback_gpu_recover_at=0.0,
        emergency_fallback_retry_at=now_ts() + retry_min * 60.0,
    )
    if state_path is not None and not dry_run:
        save_state(state_path, state)

    if prev_backend == "colab":
        flushed = False
        if reason != "active_slot_unhealthy":
            drain = cfg_int(cfg, "DRAIN_SECONDS", 30)
            log(f"Draining old Colab slot {prev_slot} for {drain}s before emergency API handoff")
            if not dry_run:
                time.sleep(drain)
            if prev_slot:
                flushed = flush_colab_expert_profile(
                    cfg,
                    slot_port(cfg, prev_slot),
                    dry_run=dry_run,
                    engine=prev_engine,
                    tunnel_pid=prev_pid,
                )
        if not dry_run:
            kill_pid(prev_pid)
        if prev_acc and prev_sess:
            if reason != "active_slot_unhealthy":
                harvest_colab_expert_profile(
                    cfg,
                    prev_acc,
                    prev_sess,
                    dry_run=dry_run,
                    already_flushed=flushed,
                    engine=prev_engine,
                )
            ok = stop_colab_and_verify(cfg, prev_acc, prev_sess, dry_run=dry_run)
            if not ok:
                send_webhook(
                    cfg,
                    "qwen4.stop_unverified",
                    f"切换至第 5 层应急 API 后，acc-{prev_acc} 会话 {prev_sess} 未确认归零，请人工检查避免空转扣 CU！",
                    {"account": prev_acc, "session": prev_sess},
                    dry_run=dry_run,
                )

    send_webhook(
        cfg,
        "qwen4.colab_fallback_api",
        f"Colab 算力暂不可用（{reason}），已应急切换至第 5 层 API：{label}，将在 {retry_min:g} 分钟后自动尝试切回 Colab {primary_gpu}。",
        {
            "account_id": fb_id,
            "label": label,
            "reason": reason,
            "previous_backend": prev_backend,
            "previous_account": prev_acc,
            "retry_min": retry_min,
        },
        dry_run=dry_run,
    )
    trigger_dashboard_sync(cfg, dry_run=dry_run)
    return True


def _maybe_monitor_colab_slot(
    cfg: dict[str, str],
    state: dict[str, Any],
    *,
    dry_run: bool = False,
    state_path: Path | None = None,
    allow_local_fallback: bool = False,
) -> None:
    slot = state.get("active_slot") or "a"
    active_engine = state.get("active_colab_engine") or "llama.cpp"
    port = slot_port(cfg, slot)
    api_key = cfg.get("COLAB_API_KEY", "").strip()
    old_pid = state.get("active_tunnel_pid")
    probe_attempts = max(1, cfg_int(cfg, "COLAB_HEALTH_ATTEMPTS", 2))
    retry_delay = max(0.0, cfg_float(cfg, "COLAB_HEALTH_RETRY_DELAY_SEC", 3.0))
    if check_tunnel_health(port, api_key=api_key, engine=active_engine):
        state["consecutive_health_fails"] = 0
        return
    if old_pid and is_tunnel_pid_alive(old_pid) and probe_attempts > 1:
        for attempt in range(2, probe_attempts + 1):
            if not dry_run and retry_delay > 0:
                time.sleep(retry_delay)
            if not is_tunnel_pid_alive(old_pid):
                break
            if check_tunnel_health(port, api_key=api_key, engine=active_engine):
                log(f"Colab slot-{slot} health recovered on retry ({attempt}/{probe_attempts}); keeping live tunnel pid={old_pid}")
                state["consecutive_health_fails"] = 0
                return
    if try_recover_colab_tunnel(cfg, state, dry_run=dry_run):
        if state_path is not None and not dry_run:
            save_state(state_path, state)
        return
    fails = int(state.get("consecutive_health_fails", 0)) + 1
    state["consecutive_health_fails"] = fails
    log(f"Colab slot-{slot} health check failed ({fails}/3)")
    if fails >= 3:
        if not dry_run and float(state.get("colab_outage_backoff_until") or 0.0) > now_ts():
            log("Colab outage backoff active; deferring failover attempt")
            return
        ok = cmd_switch_to_colab(cfg, state, dry_run=dry_run, state_path=state_path)
        if not ok:
            if allow_local_fallback:
                ok = _maybe_daytime_fallback_local(cfg, state, dry_run=dry_run, state_path=state_path)
            if not ok:
                ok = _maybe_fallback_colab_gpu(
                    cfg,
                    state,
                    reason="active_slot_unhealthy",
                    dry_run=dry_run,
                    state_path=state_path,
                )
            if not ok:
                ok = _maybe_emergency_api_fallback(
                    cfg,
                    state,
                    reason="active_slot_unhealthy",
                    dry_run=dry_run,
                    state_path=state_path,
                )
            if not ok and not dry_run:
                outage_min = max(1.0, cfg_float(cfg, "COLAB_OUTAGE_RETRY_MIN", 10.0))
                state["colab_outage_backoff_until"] = now_ts() + outage_min * 60.0


def _maybe_daytime_fallback_local(
    cfg: dict[str, str],
    state: dict[str, Any],
    *,
    dry_run: bool = False,
    state_path: Path | None = None,
) -> bool:
    if dry_run or not cfg_bool(cfg, "DAYTIME_LOCAL_FALLBACK", True):
        return False
    blk, detail = local_availability_block_reason(cfg, respect_game_window=True)
    if blk is not None:
        log(f"Daytime fallback to local GPU skipped ({blk}: {detail})")
        return False
    prev_acc = state.get("active_account")
    if cmd_switch_to_local(cfg, state, dry_run=dry_run, state_path=state_path, emit_switched_webhook=False):
        retry_min = cfg_float(cfg, "DAYTIME_FALLBACK_RETRY_MIN", 30.0)
        state["daytime_fallback_retry_at"] = now_ts() + retry_min * 60.0
        if state_path is not None:
            save_state(state_path, state)
        send_webhook(
            cfg,
            "qwen4.colab_fallback_local",
            f"Colab 池暂不可用，已临时借用空闲的本地独显 兜底（{retry_min:g} 分钟后再试切回 Colab）。",
            {"retry_min": retry_min, "previous_account": prev_acc},
            dry_run=dry_run,
        )
        return True
    return False


def _maybe_rotate_colab_shift(
    cfg: dict[str, str],
    state: dict[str, Any],
    now_dt: dt.datetime,
    *,
    dry_run: bool = False,
    state_path: Path | None = None,
    allow_local_fallback: bool = False,
    require_started: bool = False,
) -> None:
    if require_started and not state.get("shift_started_at"):
        return
    should_rot, rot_reason = should_rotate_colab_shift(cfg, state, now_dt)
    if not should_rot:
        return
    started = state.get("shift_started_at")
    age_hours = (now_ts() - float(started)) / 3600.0 if started else 999.0
    urgent_hours = cfg_float(cfg, "COLAB_URGENT_FALLBACK_HOURS", 11.2)
    rot_retry_sec = cfg_float(cfg, "COLAB_ROTATION_RETRY_MIN", 15.0) * 60.0
    rot_backoff = float(state.get("colab_rotation_backoff_until") or 0.0)
    if dry_run or rot_backoff <= now_ts() or age_hours >= urgent_hours:
        log(f"Colab shift rotation triggered ({rot_reason}, age={age_hours:.2f}h); rotating account")
        ok = cmd_switch_to_colab(cfg, state, dry_run=dry_run, state_path=state_path)
        if not ok and not dry_run:
            state["colab_rotation_backoff_until"] = now_ts() + rot_retry_sec
            if age_hours >= urgent_hours:
                fell_back = False
                if allow_local_fallback:
                    log(f"Colab shift age {age_hours:.2f}h >= {urgent_hours:.2f}h and rotation failed; proactively falling back to idle local GPU before 12h kill")
                    fell_back = _maybe_daytime_fallback_local(cfg, state, dry_run=dry_run, state_path=state_path)
                if not fell_back:
                    fell_back = _maybe_fallback_colab_gpu(
                        cfg,
                        state,
                        reason=f"age_{age_hours:.2f}h_urgent",
                        dry_run=dry_run,
                        state_path=state_path,
                    )
                if not fell_back:
                    _maybe_emergency_api_fallback(
                        cfg,
                        state,
                        reason=f"age_{age_hours:.2f}h_urgent",
                        dry_run=dry_run,
                        state_path=state_path,
                    )
    else:
        log(f"Colab shift rotation deferred ({rot_reason}, age={age_hours:.2f}h): rotation backoff active; monitoring active slot")


def cmd_reconcile(
    cfg: dict[str, str],
    state: dict[str, Any],
    *,
    dry_run: bool = False,
    state_path: Path | None = None,
) -> int:
    sync_sub2api_local_proxy(cfg, state, force_check=False, dry_run=dry_run)
    now_dt = dt.datetime.now()
    want_local, target_reason = effective_schedule_target(cfg, now_dt)
    active_backend = state.get("active_backend", "none")
    backoff_sec = cfg_float(cfg, "LOCAL_FAILURE_BACKOFF_MIN", 30.0) * 60.0

    if want_local:
        if active_backend != "local":
            if not dry_run and float(state.get("local_backoff_until") or 0.0) > now_ts():
                log(f"In local window ({target_reason}) but local backoff active; keeping {active_backend}")
                if active_backend == "none":
                    cmd_switch_to_colab(cfg, state, dry_run=dry_run, state_path=state_path)
            else:
                log(f"In local window ({target_reason}): switching to local GPU (Basalt)")
                if not cmd_switch_to_local(cfg, state, dry_run=dry_run, state_path=state_path) and active_backend != "colab":
                    log("Local wake unavailable and no active Colab slot; failing over to Colab")
                    cmd_switch_to_colab(cfg, state, dry_run=dry_run, state_path=state_path)
            if state.get("active_backend") == "colab":
                _maybe_rotate_colab_shift(
                    cfg,
                    state,
                    now_dt,
                    dry_run=dry_run,
                    state_path=state_path,
                    allow_local_fallback=False,
                    require_started=True,
                )
                if state.get("active_backend") == "colab" and not dry_run:
                    _maybe_monitor_colab_slot(
                        cfg,
                        state,
                        dry_run=dry_run,
                        state_path=state_path,
                        allow_local_fallback=False,
                    )
        elif not dry_run:
            if local_ctl_configured(cfg):
                ctl_code, ctl_data, _ = local_ctl_status(cfg)
                blk, blk_detail = local_ctl_block_reason(ctl_code, ctl_data, respect_game_window=False)
            else:
                blk, blk_detail = None, ""
            if blk in ("game", "manual_local_stop"):
                log(f"Local GPU requested yield ({blk}: {blk_detail}); switching immediately to Colab")
                send_webhook(
                    cfg,
                    "qwen4.local_yield_colab",
                    f"检测到本地独显 让卡（{blk}：{blk_detail}），立即切至 Colab 接管。",
                    {"reason": blk, "detail": blk_detail},
                    dry_run=dry_run,
                )
                cmd_switch_to_colab(cfg, state, dry_run=dry_run, state_path=state_path)
            else:
                healthy, _ = local_basalt_health(cfg)
                if not healthy:
                    fails = int(state.get("consecutive_health_fails", 0)) + 1
                    state["consecutive_health_fails"] = fails
                    log(f"Local Basalt health check failed ({fails}/2)")
                    if fails >= 2:
                        state["local_backoff_until"] = now_ts() + backoff_sec
                        send_webhook(
                            cfg,
                            "qwen4.local_failover_colab",
                            "夜间本地独显 不可用（可能游戏启动或关机），自动切回 Colab 接管。",
                            {},
                            dry_run=dry_run,
                        )
                        cmd_switch_to_colab(cfg, state, dry_run=dry_run, state_path=state_path)
                else:
                    state["consecutive_health_fails"] = 0
    else:
        fallback_retry_at = float(state.get("daytime_fallback_retry_at") or 0.0)
        if active_backend == "local" and not dry_run and fallback_retry_at > now_ts():
            blk, blk_detail = local_availability_block_reason(cfg, respect_game_window=True)
            if blk is not None or (local_ctl_configured(cfg) and not local_basalt_health(cfg)[0]):
                log(f"Daytime local fallback interrupted ({blk or 'basalt_unhealthy'}: {blk_detail}); retrying Colab")
                state["daytime_fallback_retry_at"] = 0.0
                cmd_switch_to_colab(cfg, state, dry_run=dry_run, state_path=state_path)
            else:
                log("Maintaining temporary daytime fallback on idle local GPU")
        elif active_backend == "emergency" and not dry_run and float(state.get("emergency_fallback_retry_at") or 0.0) > now_ts():
            log("Maintaining Layer-5 emergency API fallback")
        elif active_backend != "colab":
            if active_backend == "none" and not dry_run and float(state.get("colab_outage_backoff_until") or 0.0) > now_ts():
                log("Colab outage backoff active; waiting before next allocation attempt")
            else:
                log(f"In Colab window ({target_reason}): switching to Colab L4 pool")
                ok = cmd_switch_to_colab(cfg, state, dry_run=dry_run, state_path=state_path)
                if not ok and not dry_run:
                    recovered = False
                    if active_backend == "emergency":
                        retry_min = max(5.0, cfg_float(cfg, "EMERGENCY_FALLBACK_RETRY_MIN", 20.0))
                        state["emergency_fallback_retry_at"] = now_ts() + retry_min * 60.0
                        log(f"Colab primary GPU still unavailable; extending Layer-5 emergency API fallback by {retry_min:g}m")
                        recovered = True
                    elif target_reason == "schedule:colab":
                        if active_backend == "local":
                            blk, _ = local_availability_block_reason(cfg, respect_game_window=True)
                            if blk is None and (not local_ctl_configured(cfg) or local_basalt_health(cfg)[0]):
                                retry_min = cfg_float(cfg, "DAYTIME_FALLBACK_RETRY_MIN", 30.0)
                                state["daytime_fallback_retry_at"] = now_ts() + retry_min * 60.0
                                log(f"Colab still unavailable; extending daytime local GPU fallback by {retry_min:g}m")
                                recovered = True
                        elif active_backend == "none":
                            recovered = _maybe_daytime_fallback_local(cfg, state, dry_run=dry_run, state_path=state_path)
                    if not recovered:
                        recovered = _maybe_fallback_colab_gpu(
                            cfg,
                            state,
                            reason=f"initial_{target_reason}",
                            dry_run=dry_run,
                            state_path=state_path,
                        )
                    if not recovered:
                        recovered = _maybe_emergency_api_fallback(
                            cfg,
                            state,
                            reason=f"initial_{target_reason}",
                            dry_run=dry_run,
                            state_path=state_path,
                        )
                    if not recovered:
                        outage_min = max(1.0, cfg_float(cfg, "COLAB_OUTAGE_RETRY_MIN", 10.0))
                        state["colab_outage_backoff_until"] = now_ts() + outage_min * 60.0
        else:
            primary_gpu = (cfg.get("COLAB_GPU", "L4").strip() or "L4").upper()
            active_gpu = (state.get("active_colab_gpu") or primary_gpu).strip().upper()
            recover_at = float(state.get("fallback_gpu_recover_at") or 0.0)
            if active_gpu != primary_gpu and not dry_run and recover_at <= now_ts():
                log(f"Running on fallback GPU {active_gpu}; attempting recovery back to primary {primary_gpu}")
                rec_ok = cmd_switch_to_colab(cfg, state, dry_run=dry_run, state_path=state_path)
                if not rec_ok:
                    recover_min = max(10.0, cfg_float(cfg, "COLAB_FALLBACK_GPU_RECOVER_MIN", 60.0))
                    state["fallback_gpu_recover_at"] = now_ts() + recover_min * 60.0
                    log(f"Primary {primary_gpu} still unavailable; continuing on fallback {active_gpu} for {recover_min:g}m")
            _maybe_rotate_colab_shift(
                cfg,
                state,
                now_dt,
                dry_run=dry_run,
                state_path=state_path,
                allow_local_fallback=(target_reason == "schedule:colab"),
            )
            if state.get("active_backend") == "colab" and not dry_run:
                _maybe_monitor_colab_slot(
                    cfg,
                    state,
                    dry_run=dry_run,
                    state_path=state_path,
                    allow_local_fallback=(target_reason == "schedule:colab"),
                )

    aux_interval = cfg_float(cfg, "RECONCILE_AUX_INTERVAL_SEC", 300.0)
    now_aux = now_ts()
    if (now_aux - float(state.get("last_ttft_check_at") or 0.0)) >= aux_interval:
        check_ttft_alert(cfg, state, dry_run=dry_run)
        if not dry_run:
            state["last_ttft_check_at"] = now_aux
    if (now_aux - float(state.get("last_dashboard_sync_at") or 0.0)) >= aux_interval:
        trigger_dashboard_sync(cfg, dry_run=dry_run)
        if not dry_run:
            state["last_dashboard_sync_at"] = now_aux
    return 0


def cmd_status(cfg: dict[str, str], state: dict[str, Any]) -> int:
    now_dt = dt.datetime.now()
    want_local, target_reason = effective_schedule_target(cfg, now_dt)
    backoff_until = float(state.get("local_backoff_until") or 0.0)
    colab_rot_backoff = float(state.get("colab_rotation_backoff_until") or 0.0)
    colab_out_backoff = float(state.get("colab_outage_backoff_until") or 0.0)
    fb_recover_at = float(state.get("fallback_gpu_recover_at") or 0.0)
    em_retry_at = float(state.get("emergency_fallback_retry_at") or 0.0)
    started = state.get("shift_started_at")
    elapsed_h = round((now_ts() - float(started)) / 3600.0, 2) if started else None
    code, ctl, _ = local_ctl_status(cfg) if local_ctl_configured(cfg) else (0, None, "headless-linux")
    local_healthy, local_health_data = local_basalt_health(cfg)
    raw_proxy = cfg.get("LOCAL_PROXY", "").strip()
    resolved_proxy = ""
    if raw_proxy:
        try:
            resolved_proxy = resolve_proxy_url(raw_proxy)
        except (RuntimeError, ValueError):
            resolved_proxy = ""
    last_synced_proxy = state.get("sub2api_local_proxy") or ""
    report = {
        "now": iso_now(),
        "colab_auth_mode": colab_auth_mode_from(cfg),
        "colab_engine": colab_engine_from(cfg),
        "colab_bootstrap_transport": colab_bootstrap_transport_from(cfg),
        "active_colab_engine": state.get("active_colab_engine"),
        "active_colab_gpu": state.get("active_colab_gpu") or (cfg.get("COLAB_GPU", "L4") if state.get("active_backend") == "colab" else None),
        "colab_fallback_gpu": cfg.get("COLAB_FALLBACK_GPU", "").strip() or None,
        "colab_fallback_engine": cfg.get("COLAB_FALLBACK_ENGINE", "llama.cpp").strip() or None,
        "fallback_gpu_recover_at": iso_now(fb_recover_at) if fb_recover_at > now_ts() else None,
        "sub2api_emergency_fallback_id": cfg.get("SUB2API_EMERGENCY_FALLBACK_ID", "").strip() or None,
        "emergency_fallback_label": cfg.get("EMERGENCY_FALLBACK_LABEL", "").strip() or None,
        "emergency_fallback_retry_at": iso_now(em_retry_at) if em_retry_at > now_ts() else None,
        "colab_outage_backoff_until": iso_now(colab_out_backoff) if colab_out_backoff > now_ts() else None,
        "colab_bin": colab_bin_from(cfg),
        "sub2api_mode": "http" if sub2api_http_configured(cfg) else ("cli" if cfg.get("SUB2API_ADMIN_CMD", "").strip() else "unconfigured"),
        "sub2api_local_proxy_id": cfg.get("SUB2API_LOCAL_PROXY_ID", "").strip(),
        "local_proxy_resolved": resolved_proxy,
        "sub2api_proxy_last_synced": last_synced_proxy,
        "local_proxy_in_sync": bool(resolved_proxy and last_synced_proxy == resolved_proxy) if cfg.get("SUB2API_LOCAL_PROXY_ID", "").strip() else None,
        "schedule_target": "local" if want_local else "colab",
        "schedule_reason": target_reason,
        "local_override_mode": (cfg.get("LOCAL_OVERRIDE_MODE", "auto") or "auto").strip().lower(),
        "local_override_until": (cfg.get("LOCAL_OVERRIDE_UNTIL", "") or "").strip() or None,
        "holiday_dates": (cfg.get("HOLIDAY_DATES", "") or "").strip(),
        "respect_local_game_window": cfg_bool(cfg, "RESPECT_LOCAL_GAME_WINDOW", False),
        "daytime_local_fallback": cfg_bool(cfg, "DAYTIME_LOCAL_FALLBACK", True),
        "local_backoff_until": iso_now(backoff_until) if backoff_until > now_ts() else None,
        "colab_rotation_backoff_until": iso_now(colab_rot_backoff) if colab_rot_backoff > now_ts() else None,
        "active_backend": state.get("active_backend"),
        "active_slot": state.get("active_slot"),
        "active_account": state.get("active_account"),
        "active_session": state.get("active_session"),
        "shift_elapsed_hours": elapsed_h,
        "colab_shift_limit_hours": cfg_float(cfg, "COLAB_SHIFT_HOURS", 11.0),
        "colab_urgent_fallback_hours": cfg_float(cfg, "COLAB_URGENT_FALLBACK_HOURS", 11.2),
        "max_session_hours": cfg_float(cfg, "MAX_SESSION_HOURS", 11.4),
        "colab_offpeak_rotate_windows": (cfg.get("COLAB_OFFPEAK_ROTATE_WINDOWS", "") or "").strip(),
        "colab_offpeak_min_age_hours": cfg_float(cfg, "COLAB_OFFPEAK_MIN_AGE_HOURS", 2.0),
        "priority_accounts": priority_account_ids_from(cfg),
        "ranked_next_accounts": select_best_account(
            account_ids_from(cfg),
            state["accounts"],
            active_account=state.get("active_account"),
            min_cu=cfg_float(cfg, "MIN_CU_THRESHOLD", 25.0),
            priority_accounts=priority_account_ids_from(cfg),
        ),
        "local_mode": (
            "llm-ctl"
            if local_ctl_configured(cfg)
            else ("headless-linux" if (cfg.get("BASALT_URL") or "").strip() else "disabled")
        ),
        "local_basalt_url": cfg.get("BASALT_URL", "").strip() or None,
        "local_basalt_healthy": local_healthy,
        "local_basalt_max_context": (local_health_data or {}).get("max_context") if isinstance(local_health_data, dict) else None,
        "llm_ctl_http": code,
        "llm_ctl_status": ctl,
        "accounts": {acc_id: state["accounts"].get(acc_id, {}) for acc_id in account_ids_from(cfg)},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hybrid Qwen4 orchestrator (Local GPU <-> Google Colab L4 pool)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.env")
    parser.add_argument("--dry-run", action="store_true", help="Log actions without mutating remote state")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="Check auth, CU balance, and kill zombie Colab sessions")
    sub.add_parser("select-account", help="Print ranked eligible Colab account IDs")
    sub.add_parser("switch-to-local", help="Wake local GPU Basalt and drain active Colab slot")
    sub.add_parser("switch-to-colab", help="Boot standby Colab L4 slot, drain previous backend, and pause local GPU")
    sub.add_parser("reconcile", help="Idempotent schedule & health watchdog")
    sub.add_parser("check-ttft", help="Evaluate sustained TTFT latency alert and emit Webhook if needed")
    sub.add_parser("sync-proxy", help="Recalibrate Sub2API local proxy record from LOCAL_PROXY")
    sub.add_parser("status", help="Print orchestrator and account pool status as JSON")
    args = parser.parse_args(argv)

    cfg = load_env_file(args.config)
    s_path = state_path_from(cfg)
    if args.command == "status":
        return cmd_status(cfg, load_state(s_path))
    if args.command == "select-account":
        state = load_state(s_path)
        ranked = select_best_account(
            account_ids_from(cfg),
            state["accounts"],
            active_account=state.get("active_account"),
            min_cu=cfg_float(cfg, "MIN_CU_THRESHOLD", 25.0),
            priority_accounts=priority_account_ids_from(cfg),
        )
        print(" ".join(ranked))
        return 0

    lock_path = pool_dir_from(cfg) / "orchestrator.lock"
    lock_wait = 0.0 if args.command == "reconcile" else (120.0 if args.command == "audit" else 30.0)
    with file_lock(lock_path, wait_sec=lock_wait):
        state = load_state(s_path)
        if args.command == "audit":
            rc = cmd_audit(cfg, state, dry_run=args.dry_run)
        elif args.command == "switch-to-local":
            rc = 0 if cmd_switch_to_local(cfg, state, dry_run=args.dry_run, state_path=s_path) else 1
        elif args.command == "switch-to-colab":
            rc = 0 if cmd_switch_to_colab(cfg, state, dry_run=args.dry_run, state_path=s_path) else 1
        elif args.command == "reconcile":
            rc = cmd_reconcile(cfg, state, dry_run=args.dry_run, state_path=s_path)
        elif args.command == "check-ttft":
            action = check_ttft_alert(cfg, state, dry_run=args.dry_run)
            print(json.dumps({"action": action, "ttft_alert": state.get("ttft_alert", {})}, ensure_ascii=False))
            rc = 0
        elif args.command == "sync-proxy":
            rc = 0 if sync_sub2api_local_proxy(cfg, state, force_check=True, dry_run=args.dry_run) else 1
        else:
            rc = 2
        if not args.dry_run:
            save_state(s_path, state)
        return rc


if __name__ == "__main__":
    raise SystemExit(main())
