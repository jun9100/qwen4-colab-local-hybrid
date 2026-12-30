# Qwen4-35B-A3B Self-Hosting & Hybrid Tuning Guide (Google Colab L4 + Local GPUs)

**English** · [简体中文](README.md)

> Production-tested deployment architecture, benchmark results, and sanitized Basalt / Basalt-Ada tuning recipes for running **Qwen4-35B-A3B NVFP4** (`262K` context, vision, multi-agent concurrency) across **Google Colab L4 24GB** and/or **local GPUs (e.g. RTX 5060 Ti 16GB)**.
>
> Hardware varies widely across users — **not everyone owns an RTX 5060 Ti or wants a desktop GPU running 24/7** — so this repository is organized into modular paths: **Pure Colab**, **Pure Local GPU**, and **Hybrid Failover / Off-Peak Scheduling**.

---

## Architecture Overview

A **unified OpenAI / Anthropic gateway** (e.g. `Sub2API`) sits in front of pluggable compute backends so upstream agents always target one stable model alias (`qwen4`) while backends hot-swap seamlessly underneath:

```mermaid
flowchart LR
    C["Multi-Agent Clients<br/>(model: qwen4)"] --> G["Unified Gateway (e.g. Sub2API)<br/>Account concurrency >=30"]
    G -. "Plan A / C" .-> O["Orchestrator (Low-power Linux/NAS)<br/>Off-peak rotation + Tunnel self-heal"]
    O -. "Dual-slot hot handoff (SSH)" .-> SA["Colab L4 slot-a (:18001)<br/>Basalt-Ada NVFP4 262K"]
    O -. "Dual-slot hot handoff (SSH)" .-> SB["Colab L4 slot-b (:18002)<br/>Basalt-Ada NVFP4 262K"]
    G -. "Plan B / C" .-> L["Local GPU Node (Optional)<br/>Basalt v0.12.0 NVFP4 262K"]
    L -. "Desktop/Gaming hosts only" .-> D["GPU Yield Daemon (llm-ctl)<br/>Game detection / 1-click unload"]
    G -. "Optional Tier-5" .-> F["Pay-as-you-go Emergency API<br/>(Disabled normally, auto-enabled on outage)"]
```

---

## Choose Your Path

| Path | Best For | Recommended Engine | Key Files |
| :--- | :--- | :--- | :--- |
| **Plan A: Pure Colab L4 Pool** | No local GPU, or 24/7 travel without leaving a desktop powered on | [`Basalt-Ada v0.12.0-ada.2`](https://github.com/KurrynDev13/Basalt-Ada) (`NVFP4`, `dflash2`, `kv=nvfp4`) | [`configs/basalt-colab-l4-24gb.example.json`](configs/basalt-colab-l4-24gb.example.json) · [`scripts/colab/bootstrap-basalt-ada.example.sh`](scripts/colab/bootstrap-basalt-ada.example.sh) |
| **Plan B: Local GPU Only (16GB / 24GB+)** | RTX 5060 Ti 16GB, RTX 4090, RTX 5090, etc. | [`Basalt v0.12.0`](https://github.com/jesdga95/basalt) (Blackwell) or `Basalt-Ada v0.12.0-ada.2` (Ada) | [`configs/basalt-rtx5060ti-16gb-linux.example.json`](configs/basalt-rtx5060ti-16gb-linux.example.json) · [`configs/basalt-rtx5060ti-16gb.example.json`](configs/basalt-rtx5060ti-16gb.example.json) |
| **Plan C: Hybrid (Colab + Local GPU)** | Desktop/gaming when needed, headless Linux or local GPU when idle | Both engines + Orchestrator + Proxmox auto-handoff or `llm-ctl` | [`docs/proxmox-linux-gpu-handoff.en.md`](docs/proxmox-linux-gpu-handoff.en.md) · [`configs/orchestrator.env.example`](configs/orchestrator.env.example) |

---

## Verified Benchmarks

### NVIDIA L4 24GB (Google Colab, Ubuntu 24.04, CUDA 13.0)

| Engine & Key Flags | Context × Slots | VRAM / RAM | Single Decode | 27.2K Cold Prefill | Warm Prefix Reuse (TTFT) | 2-Slot Aggregate | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `llama.cpp b13604` (`UD-IQ3_S`, `q4_0 KV`, `draft-mtp`) | `131K × 2` | `20.7G / 5.9G` | `64.5 t/s` | `13.88s` | `99.9%` (`0.27s`) | `111.6 t/s` | Reliable 1-line fallback |
| `seppia v0.8.2` (`UD-IQ4_XS`, `int8 KV`) | `131K × 2` | `21.3G / 30.8G` | `106.5 t/s` | `4.90s` | **`0% (broken)`** | Head-of-line block | Not recommended |
| **`Basalt-Ada v0.10.0-ada.2` (`NVFP4`, `kv=nvfp4`, `dflash2`)** | **`262K × 2`** | **`21.9G / 31.5G`** | **`97.8 t/s`** | **`6.50s`** | **`99.7%` (`0.18s`)** | **`175 t/s`** | **Primary L4 engine** |

### Local RTX 5060 Ti 16 GB (`Basalt v0.11.0`, `NVFP4`, `kv=nvfp4`, `262K × 2`: Windows 11 VM vs Headless Linux VM)

| Metric | Windows 11 VM (`v0.11.0`) | **Headless Ubuntu 24.04 VM (`v0.11.0`)** | Delta |
| :--- | :--- | :--- | :--- |
| Service reload | `22.7s` (`29.3 GiB`) | **`16.5s`** (`41.9 GiB`, with `ple-io=ram`) | `6.2s` faster; cold VM boot-to-ready `~51–54s` |
| Resident VRAM experts | `6,437 / 10,240` (`10,864 MiB`) | **`6,994 / 10,240`** (`11,804 MiB`) | No WDDM: **`+557` experts / `+1.0 GiB` VRAM** |
| Python LRU (`1,024 tok`) | `253.2 tok/s` / TTFT `0.28s` / hit `94.1%` | **`357.9 tok/s` (+41.4%)** / TTFT **`0.12s` (-57%)** / hit **`97.8%`** | DFlash 2 accept `77.0%`, `pcie=0.0%` |
| Structured JSON (`512 tok`) | `200.9 tok/s` / TTFT `0.42s` / hit `97.0%` | `182.7 tok/s` / TTFT **`0.25s` (-40%)** / hit `96.4%` | `T=0.2` draft variance; TTFT `-40%` |
| `io_uring` vs `epoll` (`1,024 tok`) | *(not run)* | **`186.1 tok/s`** / TTFT **`0.15s`** / hit **`98.6%`** | `pcie=0.0%` |

- **Proxmox VE Automatic Single-GPU Handoff**: Share one RTX 5060 Ti seamlessly between Windows 11 (gaming priority) and a headless Ubuntu 24.04 Basalt VM via [`scripts/proxmox/pve_gpu_handoff.py`](scripts/proxmox/pve_gpu_handoff.py) — Windows start stops the Linux VM in **`5.5s`** and claims the GPU (`13s` total, zero Code 43); Windows shutdown returns the GPU and boots Basalt to `loaded: true` in **`52.5s`** with webhook notifications (see [`docs/proxmox-linux-gpu-handoff.en.md`](docs/proxmox-linux-gpu-handoff.en.md)).
- **Overnight production traffic** (Windows `6 GiB RAM + 16 GiB NVMe` conversation cache): mean `3.43s`, P50 `1.27s`, P50 TTFT **`0.08s`**.

---

## Top Production Lessons & Pitfalls

1. **Colab L4 Host RAM Ceiling**: Colab L4 VMs have ~`53 GiB` RAM and **no swap**. Never raise `conversation-cache-mib` above `16384` (OOM kill risk once full). Instead, align upstream agent auto-summarization to `128K` while keeping the `262K` hard ceiling.
2. **Prevent Cache Eviction Death Spirals**: Under concurrent multi-agent load, use `"conversation-cache-eviction": "lru"`, `"conversation-cache-min-tokens": 8192`, and `16–24` slots instead of `"value"` eviction.
3. **Fix Windows ~7% WDDM Display-Idle Throttling**: Even on High Performance power plan, Windows default `VIDEOIDLE=900s` drops decode/prefill throughput by ~7% once display timeout fires (Basalt PR `#4684`). Run [`scripts/windows/disable-wddm-idle-throttle.ps1`](scripts/windows/disable-wddm-idle-throttle.ps1) (`monitor-timeout-ac 0`).
4. **Match `pool-workers` to Physical Cores in VMs**: Set `"pool-workers": <host_physical_cores - 1>` to avoid AVX-2 hyperthread contention and host `sy` spikes on virtualized 16 GB setups.
5. **Persist Learned Expert Profiles (`expert-profile-save`)**: Saves an `81,940`-byte binary expert hotness ranking on idle/exit. On 16 GB Windows cards, resume skips cold warm-up; on Colab L4 (`94.5%` experts in VRAM), harvest the `.prof` before stopping an outgoing shift and seed it into the next shift's bootstrap script.
6. **Prevent Slow 2-Pass Thinking Wrap-Up & Runaway Outputs**: Set `reasoning-budget-tokens: 8192`, **`reasoning-wrap-up: "bare"`**, `thinking-max-codeblocks: 8`, `fit-max-tokens: true`, and `server.force-call-on-reopen: true` (must live under `"server"`, not `"models"`).
7. **Beat Colab Peak `HTTP 503` Without IP Hopping**: Matrix testing 6 distinct exit IPs across 2 cloud ASNs (US/TW/HK/JP/SG) simultaneously returned `6/6` `HTTP 503` during peak hours — confirming cluster-level L4 scarcity rather than per-IP throttling. Lock fresh runtimes during off-peak windows (e.g. `12:00` local time to cover until `23:05`), keep `MIN_CU_THRESHOLD >= 32` (`> 11.2h × 2.73 CU/h`), fast-trip after 2 consecutive `503`s, and optionally wire a disabled-by-default Tier-5 pay-as-you-go API fallback.
8. **Gateway Concurrency vs GPU Slots**: Keep `max-running: 2` on the GPU, but set gateway account concurrency `>= max concurrent bots` (e.g. `30`) so bursts queue cleanly in Basalt's FIFO queue instead of throwing `429`.
9. **`Basalt /health` Returns HTTP 200 While Loading**: Always parse JSON and require `loaded === true && !paused` before routing traffic.
10. **Engine Versions**: Upgrade Blackwell (`sm_120`, RTX 5060 Ti) to **`Basalt v0.12.0`** (~`+7%` single-card Qwen4 decode, shared-system-prompt slot affinity, and tighter-VRAM DFlash 2 drafting; on Windows remember to place `cublas64_13.dll` & `cublasLt64_13.dll` in `bin\`); upgrade Ada (`sm_89`, Colab L4) to **`Basalt-Ada v0.12.0-ada.2`**, which rebases onto upstream `0.12.0` and includes all `sm_89` Qwen4 optimizations (`#203` table-free E2M1, `#205` L2 prefetch, `#206` INT8 Tensor-Core prefill, `cp.async` expert tiles) plus `#294/#304` 262K grammar-rule support for large tool schemas and Qwen4/Ada stability fixes (existing v2 configs and `.basalt` packs work without conversion).
11. **SSH Tunnel Compression & Native `/v1/messages` Passthrough**: Enabling `-C` zlib compression on Colab SSH tunnels (`COLAB_SSH_COMPRESSION="true"`, default on) cuts 220K-context (`800 KB` JSON) upload latency from **`1,987ms → 253ms` (7.9× faster)**. Pairing it with the optional zero-translation proxy [`orchestrator/qwen4_passthrough_proxy.py`](orchestrator/qwen4_passthrough_proxy.py) lets native Anthropic clients (e.g. Claude Code) hit Basalt's `/v1/messages` directly without `Anthropic → Chat → Responses` double-translation or SSE buffering, cutting live TTFT from `2.3–4.2s` down to **`0.31s`**.

---

## Documentation & Runtime Code

- [`docs/deployment-and-tuning-guide.en.md`](docs/deployment-and-tuning-guide.en.md) / [`docs/deployment-and-tuning-guide.md`](docs/deployment-and-tuning-guide.md) — Full deployment, off-peak rotation, failover, proxy stability, and troubleshooting handbook (English & Chinese)
- [`docs/basalt-tuning-cheatsheet.en.md`](docs/basalt-tuning-cheatsheet.en.md) / [`docs/basalt-tuning-cheatsheet.md`](docs/basalt-tuning-cheatsheet.md) — Side-by-side RTX 5060 Ti 16GB (Linux & Windows) vs Colab L4 24GB tuning & version roadmap (English & Chinese)
- [`docs/proxmox-linux-gpu-handoff.en.md`](docs/proxmox-linux-gpu-handoff.en.md) / [`docs/proxmox-linux-gpu-handoff.md`](docs/proxmox-linux-gpu-handoff.md) — Proxmox VE automatic single-GPU handoff between a headless Linux Basalt VM and a Windows 11 gaming VM, with webhook alerts
- [`orchestrator/qwen4_orchestrator.py`](orchestrator/qwen4_orchestrator.py), [`orchestrator/qwen4_passthrough_proxy.py`](orchestrator/qwen4_passthrough_proxy.py) & [`orchestrator/README.md`](orchestrator/README.md) — Pure-stdlib Colab L4 / hybrid / headless-Linux orchestrator (with `-C` SSH compression), zero-translation streaming `/v1/messages` passthrough proxy, and `deploy/systemd/` units
- [`scripts/proxmox/pve_gpu_handoff.py`](scripts/proxmox/pve_gpu_handoff.py) & [`scripts/proxmox/switch-gpu.sh`](scripts/proxmox/switch-gpu.sh) — Proxmox VE hookscript handoff engine & CLI
- [`scripts/windows/llm_ctl.py`](scripts/windows/llm_ctl.py) & [`scripts/windows/game-mode.example.ps1`](scripts/windows/game-mode.example.ps1) — Optional Windows GPU yield daemon for single-VM Windows gaming hosts

```sh
# Run unit tests
python3 -B -m unittest discover -s tests -p "test_*.py" -v
```

## Disclaimer & Credits

- This repository contains **only original documentation, benchmarks, sanitized example configs, and helper scripts** — no model weights, binaries, credentials, or private infrastructure details.
- Users are responsible for complying with Google Colab and third-party API terms of service.
- Built on top of [`jesdga95/basalt`](https://github.com/jesdga95/basalt), [`KurrynDev13/Basalt-Ada`](https://github.com/KurrynDev13/Basalt-Ada), and [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp).

## License

[MIT](LICENSE)
