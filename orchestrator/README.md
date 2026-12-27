# Orchestrator & Windows GPU Yield Daemon Usage

This directory ships the sanitized, pure-stdlib Python runtime components used in our production **Qwen4-35B-A3B** hybrid setup:

1. [`qwen4_orchestrator.py`](qwen4_orchestrator.py) — Runs on a low-power Linux/NAS host to manage a Google Colab L4 account pool, dual-slot SSH tunnels (with `-C` zlib compression enabled by default), off-peak rotation, learned expert-profile carry-over, Sub2API traffic handoffs, optional local GPU scheduling (both Windows `llm-ctl` mode and headless Linux VM mode when `LLM_CTL_URL=""`), and HMAC-SHA256 webhooks.
2. [`qwen4_passthrough_proxy.py`](qwen4_passthrough_proxy.py) — Optional zero-translation HTTP/1.1 streaming passthrough proxy (`:18087`) that tracks `orchestrator-state.json` across `slot-a`/`slot-b` rotations so native Anthropic clients (such as Claude Code / Magpie) can call Basalt-Ada's `/v1/messages` directly without intermediate `Anthropic → Chat → Responses` double-translation or SSE buffering.
3. [`../scripts/proxmox/pve_gpu_handoff.py`](../scripts/proxmox/pve_gpu_handoff.py) — Optional Proxmox VE hookscript engine that shares one physical GPU between a priority Windows 11 gaming VM and a headless Ubuntu Basalt VM with webhook alerts (recommended on Proxmox hosts instead of running Basalt inside Windows).
4. [`../scripts/windows/llm_ctl.py`](../scripts/windows/llm_ctl.py) — Optional companion daemon for single-VM Windows desktop/gaming GPU hosts. Detects active games (by process path and VRAM threshold), honors quiet hours, and unloads Basalt on demand without fighting desktop usage.

---

## Quick Start: Orchestrator (`qwen4_orchestrator.py`)

### 1. Prepare runtime directory & config

```sh
sudo mkdir -p /srv/colab-pool
sudo cp orchestrator/qwen4_orchestrator.py /srv/colab-pool/qwen4_orchestrator.py
sudo cp configs/orchestrator.env.example /srv/colab-pool/config.env
sudo chmod 755 /srv/colab-pool/qwen4_orchestrator.py
sudo chmod 600 /srv/colab-pool/config.env
```

Edit `/srv/colab-pool/config.env` to fill in:
- `ACCOUNT_IDS` & `COLAB_AUTH_MODE`: comma-separated Colab account IDs (e.g. `"01,02,03,04"`) and CLI auth mode (`"colab-ext"` or `"adc"`)
- `LOCAL_OVERRIDE_MODE`: `"colab-only"` (Plan A), `"auto"` (Plan C hybrid), or `"local-preferred"`
- `COLAB_API_KEY`: strong random secret (never reuse real user passwords)
- `SUB2API_BASE_URL` / `SUB2API_ADMIN_API_KEY` and `SUB2API_SLOT_A_ID` / `SUB2API_SLOT_B_ID` / `SUB2API_LOCAL_GPU_ID`
- Optional `WEBHOOK_URL` / `WEBHOOK_SECRET` (receives HMAC-SHA256 headers `X-Webhook-Timestamp`, `X-Webhook-Event-Id`, `X-Webhook-Signature`)

### 2. Verify with `--dry-run` and `status`

```sh
python3 /srv/colab-pool/qwen4_orchestrator.py --config /srv/colab-pool/config.env status
python3 /srv/colab-pool/qwen4_orchestrator.py --config /srv/colab-pool/config.env --dry-run reconcile
```

### 3. Install `systemd` timers

```sh
sudo cp deploy/systemd/qwen4-orchestrator-*.service /etc/systemd/system/
sudo cp deploy/systemd/qwen4-orchestrator-*.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now qwen4-orchestrator-reconcile.timer qwen4-orchestrator-audit.timer
```

> **Note:** `qwen4-orchestrator-reconcile.service` intentionally sets `KillMode=process` and `TimeoutStartSec=1800` so detached SSH tunnels survive oneshot exits and multi-account failover never gets killed mid-handoff.

---

## Optional: Zero-Translation Native `/v1/messages` Passthrough Proxy (`qwen4_passthrough_proxy.py`)

If you connect native Anthropic clients (e.g. Claude Code / Magpie) to your Colab L4 pool alongside an OpenAI-protocol gateway like Sub2API, routing `/v1/messages` through an OpenAI-only gateway causes `Anthropic → Chat Completions → Responses` double-translation and SSE buffering (+1.6–2.0s TTFT per turn).

`qwen4_passthrough_proxy.py` exposes only allowlisted inference routes (`GET /health`, `GET /v1/models`, `POST /v1/messages`, `/v1/messages/count_tokens`, `/v1/chat/completions`, `/v1/responses`), blocks Basalt admin routes (`/pause`, `/wake`, `/status`, `/metrics`), authenticates clients with a dedicated key (keeping `COLAB_API_KEY` local to the host), and follows `orchestrator-state.json` across `slot-a` / `slot-b` hot swaps automatically:

```sh
sudo cp orchestrator/qwen4_passthrough_proxy.py /srv/colab-pool/qwen4_passthrough_proxy.py
sudo chmod 755 /srv/colab-pool/qwen4_passthrough_proxy.py
python3 -c 'import secrets; print("sk-pt-" + secrets.token_hex(24))' | sudo tee /srv/colab-pool/passthrough-client-key.txt >/dev/null
sudo chmod 600 /srv/colab-pool/passthrough-client-key.txt
sudo cp deploy/systemd/qwen4-passthrough-proxy.service.example /etc/systemd/system/qwen4-passthrough-proxy.service
# Edit QWEN4_PASSTHROUGH_BIND (default 127.0.0.1; set to your trusted LAN IP if calling from another LAN machine)
sudo systemctl daemon-reload
sudo systemctl enable --now qwen4-passthrough-proxy.service
```

Combined with `COLAB_SSH_COMPRESSION="true"` (default `-C` on SSH tunnels), our live 220K-context (`800 KB`) benchmark cut upload latency from `1,987ms → 253ms` (`7.9×`) and native `/v1/messages` TTFT from `2.3–4.2s → 0.31s`.

---

## Quick Start: Windows GPU Yield Daemon (`llm_ctl.py`, Optional)

Only needed if your local GPU machine is also used for desktop work or gaming.

1. Place `scripts/windows/llm_ctl.py`, `scripts/windows/llm-ctl.example.json` (renamed to `llm-ctl.json`), `scripts/windows/start-basalt.example.ps1` (renamed to `start-basalt.ps1`), and `scripts/windows/game-mode.example.ps1` in `D:\llm\`.
2. Create `D:\llm\secret\apikey.txt` and `D:\llm\secret\ctltoken.txt` with strong random tokens (restrict NTFS ACLs to `SYSTEM` and `Administrators`).
3. Set `listen_host` in `llm-ctl.json` to `"127.0.0.1"` (local only) or `"0.0.0.0"` (if your LAN orchestrator calls `:8081` behind a firewall).
4. Register two Windows Scheduled Tasks running as `SYSTEM`:
   - `BasaltServer`: `powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File D:\llm\start-basalt.ps1`
   - `LlmCtl`: `pythonw.exe D:\llm\llm_ctl.py --root D:\llm`
5. Put a desktop shortcut to `game-mode.ps1` for 1-click GPU release (~10s unload).

### HTTP API (`llm_ctl.py`)

| Endpoint | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /healthz` | None | Liveness probe |
| `GET /status` | Bearer `ctltoken` | Current Basalt state, active game, quiet-window & manual override status |
| `POST /start` | Bearer `ctltoken` | Request GPU wake (returns `409` if a game is running unless `force: true`) |
| `POST /stop` | Bearer `ctltoken` | Unload Basalt via `POST /pause {"unload": true}` (`by: "api"`) |
| `POST /local/stop` | Loopback (`127.0.0.1`) + `Content-Type: application/json` + no `Origin` header | Desktop 1-click yield (`by: "local"`, respected by remote orchestrator) |
| `POST /auto` | Bearer `ctltoken` | Clear manual override and return to schedule/game-window policy |
| `GET /schedule` | Bearer `ctltoken` | Read current quiet-window schedule & `skip_dates` |
| `POST /schedule` / `PUT /schedule` | Bearer `ctltoken` | Update `skip_dates` (`skip_dates`, `add_skip_date`, `remove_skip_date`) or `game_windows` |

---

## Running Unit Tests

```sh
python3 -B -m unittest discover -s tests -p "test_*.py" -v
```
