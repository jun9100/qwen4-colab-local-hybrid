# Qwen4-35B-A3B Self-Hosting Deployment & Tuning Guide

**English** · [简体中文](deployment-and-tuning-guide.md)

> Production-tested architecture, benchmarks, and lessons learned from running **Qwen4-35B-A3B NVFP4** (`262K` context, vision, multi-agent concurrency, and long-prefix reuse).
> Because every user has different hardware — **not everyone owns an RTX 5060 Ti 16 GB or keeps a desktop GPU powered on 24/7** — this handbook is split into modular paths with all secrets, emails, private IPs, and hostnames replaced by placeholders.

---

## 1. Choose Your Topology

The architecture follows **Unified Gateway + Pluggable Compute Backends**: upstream clients always call one OpenAI/Anthropic-compatible gateway (e.g. `Sub2API`) with `model: "qwen4"`, while the backend swaps seamlessly between a Google Colab L4 pool, a local GPU, or an emergency pay-as-you-go API.

| Dimension | Plan A: Pure Colab L4 Pool | Plan B: Local GPU Only | Plan C: Hybrid (Colab + Local GPU) |
| :--- | :--- | :--- | :--- |
| **Best for** | No local GPU, or travel without leaving a desktop running | Existing 16 GB / 24 GB+ GPU (dedicated Linux box or Windows PC) | Desktop/gaming during the day; local GPU overnight to cut Colab CU burn |
| **Hardware needed** | 1 low-power Linux/NAS host (1 vCPU / 1 GB RAM is plenty for orchestrator + gateway) | RTX 5060 Ti 16 GB / 4060 Ti 16 GB / 3090 / 4090 / 5090 | Low-power Linux/NAS + local GPU host |
| **Operating cost** | Colab CU (~`2.73 CU/h` on L4 → `65.5 CU/day` ≈ `1,966 CU/mo` for 24/7; recommend ≥10 × 200 CU accounts) | Electricity only | ~18 h/day Colab + 6 h/day local (~`49 CU/day` ≈ `1,474 CU/mo`) |
| **Typical latency** | Mean `~4.9s`, P50 `~2.2s`, P50 TTFT `~0.48s` | RTX 5060 Ti mean `~3.4s`, P50 `~1.3s`, P50 TTFT `~0.08s` | Fast overnight, zero desktop disruption by day |
| **Primary risk** | Peak-hour `HTTP 503` L4 shortage; 12 h runtime hard-kill | Power loss / gaming / reboot interrupts traffic | Dual-backend sync, desktop GPU yielding, and holiday rules |

---

## 2. Same-GPU Engine Benchmarks (NVIDIA L4 24 GB)

Measured on the **same NVIDIA L4 (`23,034 MiB` VRAM / `52 GiB` RAM / Ubuntu 24.04 / CUDA 13.0)** across identical workloads (low/high reasoning, 27.2K cold prefill, warm prefix reuse, 2-slot concurrent long+short, conversation switch restore, and vision):

| Engine & Key Flags | Context × Slots | VRAM / RAM | Single Decode | 27.2K Cold Prefill | Warm Reuse (TTFT) | 2-Slot Aggregate | Production Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `llama.cpp b13604` (`UD-IQ3_S`, `q4_0 KV`, `draft-mtp`, `cache-ram 32G`) | `131K × 2` | `20.7G / 5.9G` | `64.5 / 62.0 t/s` | `13.88s` | `99.9%` (`0.27s`) | `111.6 t/s` | **1-line fallback engine** |
| `seppia v0.8.2` (`UD-IQ4_XS`, `int8 KV`) | `131K × 2` | `21.3G / 30.8G` | `106.5 / 114.4 t/s` | `4.90s` | **`0% (reuse=none)`** | Head-of-line block | **Not recommended** |
| `Basalt-Ada v0.10.0-ada.2` (`NVFP4`, `kv=nvfp4`, `drafter=mtp`) | `262K × 2` | `21.9G / 31.5G` | `101.2 / 98.2 t/s` | `6.77s` | `99.7%` (`0.18s`) | `138 t/s` | Solid backup |
| **`Basalt-Ada v0.10.0-ada.2` (`NVFP4`, `kv=nvfp4`, `drafter=dflash2`)** | **`262K × 2`** | **`21.9G / 31.5G`** | **`97.8 / 96.5 t/s`** | **`6.50s`** | **`99.7%` (`0.18s`)** | **`175 t/s`** | **Primary L4 engine** |

**Why `max-context: 262144` matters**: Out of 3,000+ real multi-agent requests, **183 exceeded 131,072 tokens** (peak `163,778`). Thanks to `kv: "nvfp4"` (`7.0 KB/tok`), both L4 24 GB and RTX 5060 Ti 16 GB comfortably serve `262144 × 2` slots.

---

## 3. Module A: Google Colab L4 Pool & Zero-Downtime Handoffs (Plan A / C)

### 3.1 Recommended Colab `Basalt-Ada` Configuration

- Release archive: `KurrynDev13/Basalt-Ada` (**`v0.12.0-ada.2`** Linux x64 `.tar.gz` recommended; syncs upstream `Basalt 0.12.0`, `#203/#205/#206` `sm_89` Ada kernels, and `#294/#304` 262K tool-grammar limits — see [Basalt Tuning Cheatsheet](basalt-tuning-cheatsheet.en.md)).
- Pack: official `jesdga/Qwen4-35B-A3B-Basalt` (`Qwen4-35B-A3B-NVFP4.basalt`) or community abliterated `Shockem/Qwen4-35B-A3B-Abliterated-NVFP4-Basalt` (~`34.4 GB`, downloads in ~`95–99s` on Colab).
- Port pitfall: **Colab already binds `127.0.0.1:8080`**. Bind `Basalt-Ada` to **`127.0.0.1:18080`** and forward it over SSH to local `18001` (`slot-a`) or `18002` (`slot-b`).
- Ready-to-use templates: [`configs/basalt-colab-l4-24gb.example.json`](../configs/basalt-colab-l4-24gb.example.json) and [`scripts/colab/bootstrap-basalt-ada.example.sh`](../scripts/colab/bootstrap-basalt-ada.example.sh).

**Colab L4 Host RAM Red Line (Critical)**
- Colab L4 VMs expose **`52.96 GiB` RAM and zero swap**. With `ple-io: "ram"` and `conversation-cache-mib: 16384`, steady-state resident memory reaches **`47.05 / 52.96 GiB` (88.8%)** once full, leaving ~`5.9 GiB` headroom (Basalt enforces a `2.5 GiB` min-free floor).
- **Never raise `conversation-cache-mib` to `24576` on Colab L4** — it will trigger Linux OOM kills.
- Instead, keep `conversation-cache-mib: 16384`, set **`conversation-cache-eviction: "lru"`**, `conversation-cache-min-tokens: 8192`, `conversation-cache-slots: 24`, and align upstream client auto-summarization to **`128K`** (while keeping `262K` hard max context).

**Cross-Shift Learned Expert Profile Reuse**
- On Colab L4, `9,683 / 10,240` experts (`94.5%`) live in VRAM and ~`557` rotate through RAM.
- Setting `"expert-profile-save": "/content/qwen4-l4.prof"` writes an `81,940`-byte binary ranking every 10 minutes on idle and at exit.
- `orchestrator/qwen4_orchestrator.py` performs a 25-second best-effort `gzip + base64` harvest before terminating an outgoing shift, validates the binary header (`40x256`, no duplicates/truncation), and embeds it into the next shift's bootstrap script so the very first request starts warm.

### 3.2 Off-Peak Lock-In & Beating Peak `HTTP 503`

Matrix-testing **6 distinct exit IPs across 2 cloud ASNs (GCP + Oracle, covering US / TW / HK / JP / SG)** simultaneously with 6 idle accounts returned **`6/6` `HTTP 503`** in `195–198s` during afternoon/evening peak — proving `503` is cluster-level capacity exhaustion, **not** a per-IP or regional limit. Also, `--high-mem` has no effect on L4 (single VM shape).

What actually works for 20–30 days of continuous Pure-Colab uptime:
1. **Off-peak lock-in windows**: Rotate at `00:30`, `07:00`, and **`12:00` local time** (`COLAB_OFFPEAK_ROTATE_WINDOWS="00:30-02:30,07:00-08:00,12:00-14:30"`). A fresh runtime locked at `12:00` runs uninterrupted until `23:05` (`11h` shift, `1h` buffer before Google's `12h` hard kill), avoiding all `14:00–23:00` allocation requests.
2. **Safe `MIN_CU_THRESHOLD`**: Set to **`32`–`35` CU** (strictly above max single-shift burn `11.2h × 2.73 = 30.6 CU`) so an account never runs out of CU mid-shift.
3. **Resilience guards**:
   - Fast-trip after **2 consecutive `503`s** with `COLAB_CAPACITY_COOLDOWN_MIN="20"`, `COLAB_ROTATION_RETRY_MIN="15"`, `COLAB_ALERT_COOLDOWN_MIN="30"`, and `COLAB_CANDIDATE_INTERVAL_SEC="60"` (anti-abuse pacing on fast failures).
   - Launch detached via **`setsid nohup`**, wait `COLAB_TUNNEL_SETTLE_SEC="3"` after bootstrap `colab ssh -- bash -s`, and retry early tunnel exit up to `4` times with `--force` so a transient `HTTP 429 Already-active SSH session` never destroys a healthy L4 that just finished downloading 34 GB.
   - Leave `COLAB_FALLBACK_GPU=""` unless you explicitly accept A100's **`4–5.5×`** CU burn rate (`10.5–15 CU/h`).
   - Optionally configure a **Tier-5 emergency pay-as-you-go API** (`SUB2API_EMERGENCY_FALLBACK_ID`, disabled normally, auto-enabled only when Colab is unreachable, auto-disabled as soon as L4 recovers).

### 3.3 Seven Hard-Won Production Pitfalls

1. **`Basalt /health` returns HTTP `200` while loading**: Always parse JSON and assert `loaded is True and not paused`.
2. **`colab exec` WebSocket hangs**: Default to `COLAB_BOOTSTRAP_TRANSPORT="ssh"` (`colab ssh -s <session> -- bash -s`), keeping `exec` as fallback.
3. **`systemd` timeout mid-handoff**: Set `TimeoutStartSec=1800` on `reconcile.service`, call `save_state()` immediately after switching gateway traffic (before the `30s` drain sleep), and check port conflicts before spawning SSH.
4. **Transient tunnel blips**: Require 2 consecutive `10s`-timeout health failures on a live tunnel PID before reconnecting, and use `try_recover_colab_tunnel()` (`3` attempts, escalating `--force` + `2s/4s` backoff) to preserve VRAM cache.
5. **Log message `mlock locked 0 of ... (hard 8 MiB)`**: Harmless Colab container `RLIMIT_MEMLOCK` cap; conversation cache still restores 65K tokens from RAM in ~`130ms`.
6. **Runaway thinking / small `max_tokens` slowdown**: Set `reasoning-budget-tokens: 8192`, `reasoning-wrap-up: "bare"`, `thinking-max-codeblocks: 8`, `fit-max-tokens: true`, and `server.force-call-on-reopen: true` (must be under `server`, not `models`).
7. **Webhook strict allow-lists**: Keep custom HMAC webhook receivers open to all `qwen4.*` event types listed in `ALL_WEBHOOK_EVENT_TYPES` so new lifecycle events do not fail with `HTTP 422`.

---

## 4. Module B: Local GPU Setup (Plan B / C)

### 4.1 Hardware Sizing

| Local VRAM | Recommended Engine | `kv` | Context × Slots | `ple-io` | Conversation Cache |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **16 GB** (RTX 5060 Ti / 4060 Ti 16 GB) | **`Basalt v0.12.0`** (Blackwell) / `Basalt-Ada v0.12.0-ada.2` (Ada) | `nvfp4` | `262144 × 2` | `direct` + `ple-row-cache: 2097152` | `6144 MiB` RAM (`16` slots, `lru`, `min-tokens: 8192`) + `16384 MiB` NVMe |
| **24 GB+** (RTX 3090 / 4090 / 5090) | `Basalt` / `Basalt-Ada` | `nvfp4` | `262144 × 2` | `ram` (≥48 GB host RAM) or `direct` | `12288–16384 MiB` RAM |

### 4.2 Critical Local Tuning

- **Always enable `conversation-cache-mib`**: Auditing 3,006 real requests showed `conversation-cache-mib: 0` wasted **67 minutes** on 450 cold ≥10K prefills. Enabling `6 GiB RAM + 16 GiB NVMe` dropped overnight mean latency to **`3.43s`**, P50 **`1.27s`**, and P50 TTFT **`0.08s`**.
- **Align `pool-workers` to physical cores in VMs**: When vCPUs exceed host physical cores (e.g. 10 vCPU on a 6C/12T host), auto `pool = vCPU - 1` triggers AVX-2 hyperthread contention (`46%` host `sy`). Set `"pool-workers": <host_physical_cores - 1>` (e.g. `5` on a 6-core host).
- **Disable Windows display-idle timeout**: Run [`scripts/windows/disable-wddm-idle-throttle.ps1`](../scripts/windows/disable-wddm-idle-throttle.ps1) to prevent the ~7% WDDM idle throughput drop.
- **Upgrade note for `Basalt v0.12.0` on Windows**: Copy `cublas64_13.dll` and `cublasLt64_13.dll` into the new `bin\` directory and run `uv sync --frozen --no-dev` (note legacy `--control-vector*` flags moved to `--adapter`).
- **Shared desktop/gaming hosts (`scripts/windows/llm_ctl.py`)**: Runs as a Windows Scheduled Task on `:8081`, detects games by executable path and non-whitelisted VRAM usage (`>= 2048 MiB`), enforces weekend quiet hours, and supports 1-click desktop yielding (`scripts/windows/game-mode.example.ps1`, setting `manual.by = "local"` so the remote orchestrator immediately yields to Colab without fighting your desktop). Dedicated Linux GPU servers can skip `llm_ctl.py` completely.

---

## 5. Module C: Gateway Concurrency & Reasoning Effort Routing (All Plans)

- **Gateway concurrency vs GPU slots**: Keep `max-running: 2` on the GPU, but set gateway (Sub2API) account concurrency `>= max concurrent bots` (e.g. `30`, user concurrency `32`) so bursts flow into Basalt's built-in FIFO queue instead of failing with `429 Concurrency limit exceeded`.
- **Tiered `reasoning_effort`**: By Little's Law ($L = \lambda W$), lowering everyday/routine bots to `effort: "low"` while keeping `high` for complex agents cut gateway mean latency by **`-34.2%`** (`31.16s → 20.49s`), P50 by **`-36.4%`**, P50 TTFT by **`-41.9%`**, and eliminated peak queue pile-ups (`>=4` concurrent time dropped from `1,118s` to `0s`).

---

## 6. Optional: Anti-Flap Proxy Tuning (`sing-box`)

If your network requires an outbound proxy for Colab tunnels:
- Benchmark real hot-path hosts (`colab.googleusercontent.com` SSH data plane, `colab.pa.googleapis.com` control API, `oauth2.googleapis.com`) rather than `gstatic_204`.
- Keep all Google/Colab endpoints in one sticky group so OAuth, control API, and SSH tunnel always share the same exit IP.
- Use [`configs/sing-box-urltest.example.json`](../configs/sing-box-urltest.example.json): `interval: "15m"`, `tolerance: 200`, `interrupt_exist_connections: false`.

---

## 7. Running the Included Orchestrator & Tests

See [`orchestrator/README.md`](../orchestrator/README.md) for quick-start commands, `systemd` timer installation, and unit test instructions:

```sh
python3 -B -m unittest discover -s tests -p "test_*.py" -v
```
