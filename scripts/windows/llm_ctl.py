"""llm_ctl: decides when a local Qwen4 (Basalt) instance may hold the GPU.

Priority: running game > manual stop > manual start > schedule window > default on.
Designed to run as a Windows Scheduled Task (SYSTEM) on shared desktop/gaming hosts;
uses Python standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hmac
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.environ.get("LLM_CTL_ROOT", r"D:\llm")
CONFIG_PATH = os.path.join(ROOT, "llm-ctl.json")
STATE_PATH = os.path.join(ROOT, "llm-ctl-state.json")
LOG_PATH = os.path.join(ROOT, "llm-ctl.log")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
_SAFE_TASK_NAME = re.compile(r"^[A-Za-z0-9_.\-\\ ]{1,128}$")

lock = threading.RLock()
transition_lock = threading.Lock()
status = {
    "engine": "unknown",
    "paused": False,
    "desired": None,
    "reason": "",
    "game": None,
    "last_change": None,
    "error": None,
}
runtime_flags = {
    "start_requested": False,
    "prev_desired": None,
    "unloaded_logged": False,
}

cfg: dict = {}
state: dict = {"manual": None, "skip_dates": []}
CTL_TOKEN = ""
BASALT_KEY = ""


def log(msg: str) -> None:
    line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}\n"
    try:
        if os.path.exists(LOG_PATH) and os.path.getsize(LOG_PATH) > 2_000_000:
            os.replace(LOG_PATH, LOG_PATH + ".1")
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass


def read_json(path: str, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path: str, data) -> None:
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def read_secret(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def load_runtime(root: str | None = None, config_path: str | None = None) -> None:
    """Load config, persisted state, and secret tokens from disk."""
    global ROOT, CONFIG_PATH, STATE_PATH, LOG_PATH, cfg, state, CTL_TOKEN, BASALT_KEY
    if root:
        ROOT = root
    CONFIG_PATH = config_path or os.path.join(ROOT, "llm-ctl.json")
    STATE_PATH = os.path.join(ROOT, "llm-ctl-state.json")
    LOG_PATH = os.path.join(ROOT, "llm-ctl.log")
    cfg = read_json(CONFIG_PATH, {})
    state = read_json(STATE_PATH, {"manual": None, "skip_dates": []})
    CTL_TOKEN = read_secret(cfg["token_file"]) if cfg.get("token_file") else ""
    BASALT_KEY = read_secret(cfg["basalt_key_file"]) if cfg.get("basalt_key_file") else ""


def save_state() -> None:
    write_json(STATE_PATH, state)


# ---------- schedule ----------

def week_minute(day: str, hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"invalid HH:MM time: {hhmm}")
    return DAYS.index(day) * 1440 + h * 60 + m


def window_bounds(win: dict, now: dt.datetime):
    """Return (start, end) datetimes of the occurrence of win that contains or follows now."""
    monday = (now - dt.timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    s = week_minute(win["start_day"], win["start"])
    e = week_minute(win["end_day"], win["end"])
    if e <= s:
        e += 7 * 1440
    for week in (-1, 0, 1):
        start = monday + dt.timedelta(minutes=s + week * 7 * 1440)
        end = monday + dt.timedelta(minutes=e + week * 7 * 1440)
        if now < end:
            return start, end
    return None


def schedule_info(now: dt.datetime):
    """Return (in_window, next_boundary, active_window_end)."""
    in_win, boundaries, active_end = False, [], None
    skips = set(state.get("skip_dates", []))
    for win in cfg.get("game_windows", []):
        b = window_bounds(win, now)
        if not b:
            continue
        start, end = b
        skipped = start.date().isoformat() in skips
        if start <= now < end and not skipped:
            in_win = True
            active_end = max(active_end or end, end)
            boundaries.append(end)
        elif now < start and not skipped:
            boundaries.append(start)
            boundaries.append(end)
    nxt = min(boundaries) if boundaries else None
    return in_win, nxt, active_end


# ---------- game detection ----------

game_seen = {"name": None, "at": 0.0}


def match_game_process(proc_lines: list[str], gpu_app_lines: list[str]) -> str | None:
    """Pure matcher for process list (`name|path`) and `nvidia-smi` compute apps (`proc,mib`)."""
    pats = [p.lower() for p in cfg.get("game_path_patterns", [])]
    names = {n.lower() for n in cfg.get("game_process_names", [])}
    ignore = {n.lower() for n in cfg.get("ignore_process_names", [])}
    for line in proc_lines:
        name, _, path = line.partition("|")
        n, p = name.strip().lower(), path.strip().lower()
        if not n or n in ignore:
            continue
        if n in names or n + ".exe" in names or any(pat in p for pat in pats):
            return name.strip()
    thresh = int(cfg.get("vram_game_threshold_mib", 2048))
    for line in gpu_app_lines:
        parts = [x.strip() for x in line.rsplit(",", 1)]
        if len(parts) == 2 and parts[1].isdigit():
            base = os.path.basename(parts[0].replace("\\", "/")).lower()
            if base.removesuffix(".exe") not in ignore and base not in ignore and int(parts[1]) >= thresh:
                return os.path.basename(parts[0].replace("\\", "/"))
    return None


def scan_games() -> str | None:
    proc_lines: list[str] = []
    gpu_lines: list[str] = []
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-Process | ?{$_.Path} | %{ $_.ProcessName + '|' + $_.Path }"],
            capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW,
        ).stdout
        proc_lines = out.splitlines()
    except Exception as e:  # noqa: BLE001
        log(f"process scan failed: {e}")
        return None
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW,
        ).stdout
        gpu_lines = apps.splitlines()
    except Exception:  # noqa: BLE001
        pass
    return match_game_process(proc_lines, gpu_lines)


def current_game() -> str | None:
    found = scan_games()
    if found:
        game_seen.update(name=found, at=time.time())
        return found
    if game_seen["name"] and time.time() - game_seen["at"] < cfg.get("game_cooldown_min", 10) * 60:
        return game_seen["name"] + " (cooldown)"
    game_seen["name"] = None
    return None


# ---------- basalt ----------

def basalt(method: str, path: str, body=None, timeout: int = 30):
    headers = {"Content-Type": "application/json"}
    if BASALT_KEY:
        headers["Authorization"] = f"Bearer {BASALT_KEY}"
    req = urllib.request.Request(
        cfg["basalt_url"].rstrip("/") + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def basalt_up(timeout: int = 5):
    try:
        return basalt("GET", "/health", timeout=timeout)
    except Exception:  # noqa: BLE001
        return None


def probe_engine(timeout: int = 5) -> tuple[str, bool]:
    """Return (engine_state, is_paused) by querying Basalt /health directly."""
    h = basalt_up(timeout=timeout)
    if h is None:
        return "stopped", False
    is_paused = bool(h.get("paused"))
    if h.get("loading"):
        return "loading", is_paused
    if h.get("loaded"):
        return "running", is_paused
    if is_paused:
        return "stopped", True
    return "unloaded", False


def ensure_process() -> bool:
    if basalt_up() is not None:
        return True
    task_name = str(cfg.get("basalt_task", "")).strip()
    if not _SAFE_TASK_NAME.match(task_name):
        raise ValueError(f"unsafe basalt_task name: {task_name!r}")
    log("starting Basalt scheduled task")
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", f"Start-ScheduledTask -TaskName '{task_name}'"],
        timeout=30,
        creationflags=NO_WINDOW,
        check=False,
    )
    for _ in range(60):
        time.sleep(2)
        if basalt_up() is not None:
            return True
    return False


def engine_stop() -> tuple[str, bool]:
    if basalt_up() is None:
        return "stopped", False
    deadline = time.time() + cfg.get("drain_seconds", 120)
    while True:
        r = basalt("POST", "/pause", {"unload": True}, timeout=60)
        if r.get("unload") in ("unloaded", "not loaded"):
            return "stopped", True
        if time.time() > deadline:
            log(f"pause still busy after drain window: {r}")
            return "stopping", True
        time.sleep(5)


def engine_start() -> str:
    if not ensure_process():
        raise RuntimeError("Basalt did not come up")
    try:
        basalt("POST", "/wake", {}, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code != 409:
            raise
        log("wake returned 409 (already loading/busy); waiting for ready")
    for _ in range(30):
        eng, _ = probe_engine(timeout=5)
        if eng == "running":
            return "running"
        if eng != "loading":
            break
        time.sleep(3)
    for _ in range(3):
        try:
            basalt(
                "POST",
                "/v1/chat/completions",
                {
                    "model": cfg.get("model", "qwen4"),
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                    "reasoning_effort": "off",
                },
                timeout=300,
            )
            return "running"
        except urllib.error.HTTPError as e:
            if e.code not in (503, 409):
                raise
            time.sleep(5)
            if e.code == 503:
                try:
                    basalt("POST", "/wake", {}, timeout=120)
                except urllib.error.HTTPError as we:
                    if we.code != 409:
                        raise
    raise RuntimeError("Basalt stayed unavailable after wake")


# ---------- decision ----------

def manual_active(now: dt.datetime):
    m = state.get("manual")
    if not m:
        return None
    if m.get("until") and dt.datetime.fromisoformat(m["until"]) <= now:
        state["manual"] = None
        save_state()
        log("manual override expired")
        return None
    return m


def decide(now: dt.datetime, game: str | None) -> tuple[bool, str]:
    in_win, _, _ = schedule_info(now)
    m = manual_active(now)
    if game and not (m and m["mode"] == "on" and m.get("force")):
        return False, f"game running: {game}"
    if m and m["mode"] == "off":
        return False, "manual stop"
    if m and m["mode"] == "on":
        return True, "manual start" + (" (force)" if m.get("force") else "")
    if in_win:
        return False, "game window"
    return True, "default"


def notify(text: str) -> None:
    url = cfg.get("webhook_url")
    if not url:
        return
    try:
        headers = {"Content-Type": "application/json"}
        if cfg.get("webhook_token_file"):
            headers["Authorization"] = "Bearer " + read_secret(cfg["webhook_token_file"])
        req = urllib.request.Request(url, data=json.dumps({"text": text}).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except Exception as e:  # noqa: BLE001
        log(f"webhook failed: {e}")


def tick() -> None:
    if not transition_lock.acquire(blocking=False):
        return
    try:
        with lock:
            prev_engine = status["engine"]
            actual, is_paused = probe_engine(timeout=5)
            if prev_engine == "running" and actual == "unloaded":
                if state.get("manual") and state["manual"].get("mode") == "on":
                    state["manual"] = None
                    save_state()
                    log("out-of-band unload detected; cleared manual start")
            now = dt.datetime.now()
            game = current_game()
            want, reason = decide(now, game)
            target = "running" if want else "stopped"
            prev_desired = runtime_flags["prev_desired"]
            status.update(engine=actual, paused=is_paused, desired=target, reason=reason, game=game)

            if actual == "loading" and want:
                return

            if not want:
                runtime_flags["prev_desired"] = "stopped"
                runtime_flags["start_requested"] = False
                if actual == "stopped":
                    return
                action = "stop"
                log(f"transition {actual} (paused={is_paused}) -> stopped ({reason})")
            else:
                runtime_flags["prev_desired"] = "running"
                if actual == "running":
                    runtime_flags["start_requested"] = False
                    runtime_flags["unloaded_logged"] = False
                    return
                if actual == "unloaded" and not runtime_flags["start_requested"] and prev_desired == "running":
                    if not runtime_flags["unloaded_logged"]:
                        log("respecting out-of-band unload")
                        runtime_flags["unloaded_logged"] = True
                    return
                action = "start"
                log(f"transition {actual} (paused={is_paused}) -> running ({reason})")

        try:
            if action == "stop":
                eng, paused_after = engine_stop()
                with lock:
                    status["engine"] = eng
                    status["paused"] = paused_after
                    status["error"] = None
                    status["last_change"] = now.isoformat(timespec="seconds")
                notify(f"本地 Qwen4 已卸载，让出显卡（原因：{reason}）")
            else:
                eng = engine_start()
                with lock:
                    status["engine"] = eng
                    status["paused"] = False
                    runtime_flags["start_requested"] = False
                    runtime_flags["unloaded_logged"] = False
                    status["error"] = None
                    status["last_change"] = now.isoformat(timespec="seconds")
                notify(f"本地 Qwen4 已恢复（原因：{reason}）")
        except Exception as e:  # noqa: BLE001
            with lock:
                status["error"] = str(e)
            log(f"transition failed: {e}")
    finally:
        transition_lock.release()


def loop() -> None:
    actual, is_paused = probe_engine(timeout=5)
    with lock:
        status["engine"] = actual
        status["paused"] = is_paused
        if actual == "unloaded" and state.get("manual") and state["manual"].get("mode") == "on":
            state["manual"] = None
            save_state()
            log("startup saw out-of-band unload; cleared stale manual start")
    while True:
        tick()
        time.sleep(cfg.get("interval_seconds", 30))


# ---------- http api ----------

def parse_until(value, now: dt.datetime):
    if value in (None, "", "auto"):
        _, nxt, _ = schedule_info(now)
        return nxt.isoformat(timespec="minutes") if nxt else None
    if isinstance(value, (int, float)):
        return (now + dt.timedelta(hours=float(value))).isoformat(timespec="minutes")
    if value == "never":
        return None
    return dt.datetime.fromisoformat(value).isoformat(timespec="minutes")


def snapshot(live_probe: bool = True) -> dict:
    actual = None
    is_paused = False
    if live_probe:
        actual, is_paused = probe_engine(timeout=3)
    with lock:
        now = dt.datetime.now()
        in_win, nxt, active_end = schedule_info(now)
        snap = dict(status)
        if live_probe:
            snap["engine"] = actual
            snap["paused"] = is_paused
        return {
            **snap,
            "now": now.isoformat(timespec="seconds"),
            "in_game_window": in_win,
            "game_window_end": active_end.isoformat(timespec="minutes") if active_end else None,
            "next_schedule_change": nxt.isoformat(timespec="minutes") if nxt else None,
            "manual": manual_active(now),
            "skip_dates": list(state.get("skip_dates", [])),
            "game_windows": list(cfg.get("game_windows", [])),
        }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, code: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authed(self) -> bool:
        local = self.client_address[0] in ("127.0.0.1", "::1")
        if self.path.startswith("/local/"):
            if not local:
                return False
            # Block browser cross-origin simple POST CSRF against loopback control endpoints
            if self.headers.get("Origin") or self.headers.get("Sec-Fetch-Site") not in (None, "", "none"):
                return False
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            return ctype == "application/json"
        if not CTL_TOKEN:
            return False
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        tok = auth[len("Bearer "):].strip()
        return hmac.compare_digest(tok.encode(), CTL_TOKEN.encode())

    def body(self) -> dict:
        raw_len = self.headers.get("Content-Length")
        n = int(raw_len) if raw_len is not None and raw_len != "" else 0
        if n < 0 or n > 65536:
            raise ValueError("invalid content length")
        parsed = json.loads(self.rfile.read(n) or b"{}") if n else {}
        if not isinstance(parsed, dict):
            raise ValueError("request body must be a JSON object")
        return parsed

    def do_GET(self) -> None:
        if self.path == "/healthz":
            return self.reply(200, {"ok": True})
        if not self.authed():
            return self.reply(401, {"error": "unauthorized"})
        if self.path in ("/status", "/schedule"):
            return self.reply(200, snapshot(live_probe=True))
        self.reply(404, {"error": "not found"})

    def do_PUT(self) -> None:
        self.do_POST()

    def do_POST(self) -> None:
        if not self.authed():
            return self.reply(401, {"error": "unauthorized"})
        try:
            b = self.body()
            now = dt.datetime.now()
            with lock:
                if self.path in ("/start", "/stop", "/local/stop"):
                    mode = "on" if self.path == "/start" else "off"
                    force = bool(b.get("force")) and mode == "on"
                    if mode == "on" and not force:
                        game = current_game()
                        if game:
                            return self.reply(
                                409,
                                {
                                    **snapshot(live_probe=True),
                                    "error": f"game running: {game}; pass force=true only if the user confirms",
                                },
                            )
                    until = parse_until(b.get("until"), now)
                    state["manual"] = {
                        "mode": mode,
                        "until": until,
                        "force": force,
                        "by": "local" if self.path.startswith("/local") else "api",
                        "at": now.isoformat(timespec="seconds"),
                    }
                    if mode == "on":
                        runtime_flags["start_requested"] = True
                        runtime_flags["unloaded_logged"] = False
                    else:
                        runtime_flags["start_requested"] = False
                elif self.path == "/auto":
                    state["manual"] = None
                    runtime_flags["start_requested"] = False
                elif self.path == "/schedule":
                    if "skip_dates" in b:
                        state["skip_dates"] = sorted({dt.date.fromisoformat(d).isoformat() for d in b["skip_dates"]})
                    if "add_skip_date" in b:
                        state["skip_dates"] = sorted(
                            set(state.get("skip_dates", [])) | {dt.date.fromisoformat(b["add_skip_date"]).isoformat()}
                        )
                    if "remove_skip_date" in b:
                        state["skip_dates"] = [d for d in state.get("skip_dates", []) if d != b["remove_skip_date"]]
                    if "game_windows" in b:
                        for w in b["game_windows"]:
                            week_minute(w["start_day"], w["start"])
                            week_minute(w["end_day"], w["end"])
                        cfg["game_windows"] = b["game_windows"]
                        write_json(CONFIG_PATH, cfg)
                else:
                    return self.reply(404, {"error": "not found"})
                today = now.date()
                state["skip_dates"] = [
                    d for d in state.get("skip_dates", []) if dt.date.fromisoformat(d) >= today - dt.timedelta(days=7)
                ]
                save_state()
                log(f"api {self.path} {json.dumps(b, ensure_ascii=False)}")
                snap = snapshot(live_probe=False)
            threading.Thread(target=tick, daemon=True).start()
            self.reply(202, snap)
        except (ValueError, KeyError) as e:
            self.reply(400, {"error": str(e)})


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU yield daemon for local Basalt inference on Windows")
    parser.add_argument("--root", default=ROOT, help="Directory holding llm-ctl.json and state/log files")
    parser.add_argument("--config", default=None, help="Explicit path to llm-ctl.json")
    args = parser.parse_args()
    load_runtime(root=args.root, config_path=args.config)
    if not CTL_TOKEN:
        raise RuntimeError("token_file is missing or empty; refusing to start with an empty bearer token")
    log("llm-ctl starting")
    threading.Thread(target=loop, daemon=True).start()
    ThreadingHTTPServer((cfg.get("listen_host", "127.0.0.1"), int(cfg.get("listen_port", 8081))), Handler).serve_forever()


if __name__ == "__main__":
    main()
