# Basalt & Basalt-Ada Tuning Cheatsheet (RTX 5060 Ti 16 GB vs Colab L4 24 GB)

**English** · [简体中文](basalt-tuning-cheatsheet.md)

Side-by-side verified parameters and upgrade guidance for **Qwen4-35B-A3B NVFP4** on:
- **NVIDIA RTX 5060 Ti 16 GB (Blackwell `sm_120`, Windows 11 / Linux)** → [`jesdga95/basalt`](https://github.com/jesdga95/basalt)
- **NVIDIA L4 24 GB (Ada Lovelace `sm_89`, Google Colab Ubuntu 24.04)** → [`KurrynDev13/Basalt-Ada`](https://github.com/KurrynDev13/Basalt-Ada)

---

## 1. Side-by-Side Configuration Matrix

| Flag | RTX 5060 Ti 16 GB (`Basalt v0.12.0`) | Colab L4 24 GB (`Basalt-Ada v0.12.0-ada.2`) | Why |
| :--- | :--- | :--- | :--- |
| `kv` | `"nvfp4"` | `"nvfp4"` | `7.0 KB/tok` (vs `11.8 KB/tok` INT8); fits `262K × 2` on both 16 GB and 24 GB cards |
| `max-context` | `262144` | `262144` | Multi-agent histories routinely pass `131K` |
| `max-running` | `2` | `2` | 2-slot continuous batching on GPU; set gateway concurrency `>= 30` so bursts queue in Basalt |
| `drafter` | `"dflash2"` | `"dflash2"` | Native to NVFP4 pack; `+26.8%` 2-slot aggregate throughput over `mtp` on L4 |
| `ple-io` | `"direct"` | `"ram"` | Preserves host RAM for cold experts on 32–36 GB hosts; avoids slow cloud-disk random 4K I/O on Colab L4 (53 GB RAM) |
| `ple-row-cache` | `2097152` (~180 MiB) | default (unused with `ram`) | Cuts repeated 4 KiB SSD reads under `ple-io: direct` |
| `pool-workers` | `physical_cores - 1` (e.g. `5`) | default / `5` (6C/12T) | Prevents AVX-2 hyperthread contention and VM host `sy` spikes |
| `expert-profile-save` | `"D:/llm/qwen4-5060ti.prof"` | `"/content/qwen4-l4.prof"` (cross-shift reuse) | Persists `81,940`-byte hot-expert ranking across pauses/restarts/shifts |
| `conversation-cache-mib` | `6144` (+ `16384` NVMe disk) | **`16384` (strict ceiling)** | Colab L4 has 53 GB RAM and no swap; exceeding `16384` risks OOM kill |
| `conversation-cache-slots` | `16` | `24` | Pair with `min-tokens: 8192` + `eviction: "lru"` to stop eviction spirals |
| `reasoning-budget-tokens` | `8192` | `8192` | Caps unbudgeted thinking loops (request-level budget still wins) |
| `reasoning-wrap-up` | `"bare"` | `"bare"` | Emits bare `</think>` on budget/answer-room wrap-up; avoids 3–6s transition-text stalls |
| `thinking-max-codeblocks` | `8` | `8` | Stops repeated full-file rewrite loops inside `<think>` |
| `fit-max-tokens` | `true` | `true` | Clamps oversized `max_tokens` to remaining context instead of returning `400` |
| `server.force-call-on-reopen` | `true` (under `server`) | `true` (under `server`) | Forces a tool call if the model reopens `<think>` without output; rejected if placed under `models` |
| `--kv-disk` | **Off** | **Off** | Requires `int8/fp16` KV, `max-running=1`, and disables conversation cache |

---

## 2. RTX 5060 Ti 16 GB: `Basalt v0.12.0` Highlights & Gotchas

### Why Upgrade to `Basalt v0.12.0` (over `v0.10.0` / `v0.11.0`)
- **~`+7%` faster single-card Qwen4 decode**: Fused DFlash 2 drafter + verify kernels (`#4057`, `#4066`) and tighter-VRAM DFlash 2 graph retention below 450 MiB free VRAM (`#5094`, directly helping 16 GB cards).
- **Shared-prefix slot affinity & non-blocking prompt reads**: Requests sharing a system prompt prefill once (`#4107`), returning long chats reclaim their slot (`#4713`, `#4881`), and concurrent prompt reads pause active decode for ~27 ms instead of ~215 ms (`#3936`).
- **Weighted elastic expert cache & stability fixes**: Spare VRAM caches hot expert copies (`#4112`, `#4801`), fixes long-context newest-KV-cell drops (`#5202`), and shrinks oversized images under `--vision dynamic` instead of rejecting (`#5143`).
- **Includes all `v0.11.0` foundations**: Async `ple-io: direct` Layer 0 overlap, WDDM solo DFlash 2 CUDA Graph reuse, Windows free physical RAM vs commit guard, and direct Tensor-Core `kv=nvfp4` decode.
- **Upgrade compatibility**: Existing `.basalt` packs and `version: 2` configs work with zero reconversion (only note legacy `--control-vector*` flags moved to `--adapter` and `Qwen3.6` left default release builds).
- **Live headless Ubuntu 24.04 VM `v0.12.0` verification**: On PVE RTX 5060 Ti 16 GB (driver `595.112.07`, `41.5 GiB` loaded in `23.8s`, `cuda0=13.4 GiB`, `ram=17.4 GiB`, `n-gram=10.7 GiB`), Anthropic `/v1/messages` ran at `320.2 t/s` (`acc=95%`, `hit=94.8%`) and OpenAI `/v1/chat/completions` (`160 tok`) ran at `405.0 t/s` engine decode (`acc=88%`, `dl=6.4`, `hit=94.3%`, `pcie=0.0%`).

### Our Live VM Measurement (Same PVE Host: Win11 VM vs Headless Ubuntu 24.04 VM + RTX 5060 Ti 16 GB + `v0.11.0`)
- **Windows 11 VM**: Warm load `22.7s` for `29.3 GiB` (`6,437 / 10,240` experts in 16 GB VRAM, `16.5 GiB` in RAM, `856 MiB` VRAM free); Python LRU **`253.2 tok/s`** (TTFT `0.28s`, DFlash 2 `75%`, `dl=4.89`, VRAM hit `94.1%`); structured JSON **`200.9 tok/s`** (TTFT `0.42s`, VRAM hit `97.0%`).
- **Headless Ubuntu 24.04 VM (Recommended — eliminates WDDM overhead)**: Service reload **`16.5s`** for `41.9 GiB` (including `10.7 GiB` `ple-io=ram`; `cuda0=13.8 GiB` holds **`6,994 / 10,240`** experts — **`+557` more experts / `+1.0 GiB` VRAM** than Windows); Python LRU **`357.9 tok/s` (+41.4%)** (TTFT **`0.12s` (-57%)**, VRAM hit **`97.8%`**, `dl=4.99`); structured JSON `182.7 tok/s` (TTFT **`0.25s` (-40%)**, hit `96.4%`); `io_uring` vs `epoll` **`186.1 tok/s`** (TTFT **`0.15s`**, hit **`98.6%`**).
  - *44 GiB Linux VM RAM note*: With `ple-io=ram`, model + OS uses `~34 GiB`, leaving `8.1 GiB` free (`~5.5–6 GiB` usable RAM conversation cache above Basalt's `2.5 GiB` floor). Switch to `ple-io: "direct"` + `ple-row-cache: 2097152` if you need `14–16 GiB` of RAM conversation cache.
  - Pair with automatic Windows/Linux single-GPU handoff on Proxmox VE — see [`docs/proxmox-linux-gpu-handoff.en.md`](proxmox-linux-gpu-handoff.en.md).
- Profile saved cleanly on unload/shutdown: `81,940` bytes (`qwen4-5060ti.prof`).

### Two Windows Upgrade Pitfalls
1. **Missing `cublasLt64_13.dll`**: Official Windows release zips omit CUDA 13 cuBLAS DLLs. Copy `cublas64_13.dll` and `cublasLt64_13.dll` from your previous `bin\` (or NVIDIA CUDA 13 `libcublas` redist) into the new `bin\`, then run `uv sync --frozen --no-dev`.
2. **Display-idle ~7% WDDM throttle**: Even on High Performance power plan, Windows default AC `VIDEOIDLE = 900s` triggers ~7% lower decode/prefill throughput once the display times out (`#4684`). Run [`scripts/windows/disable-wddm-idle-throttle.ps1`](../scripts/windows/disable-wddm-idle-throttle.ps1).

---

## 3. Colab L4 24 GB: Upgrading to `Basalt-Ada v0.12.0-ada.2`

[`KurrynDev13/Basalt-Ada v0.12.0-ada.2`](https://github.com/KurrynDev13/Basalt-Ada/releases/tag/v0.12.0-ada.2) rebases onto upstream `Basalt 0.12.0` and incorporates all previously awaited `sm_89` (Ada Lovelace) Qwen4 optimizations and stability fixes:
1. **Upstream `0.12.0` wins**: Multi-agent shared-system-prompt slot affinity (`#4713`), tighter-VRAM DFlash 2 graph retention (`#5094`), elastic weighted expert caching, `--vision dynamic` image downscaling, and long-context KV protection (`#5202`).
2. **Full `sm_89` Ada kernel stack**:
   - `#203`: table-free `__byte_perm` E2M1→FP16 decode
   - `#205`: L2 prefetch of the next layer while waiting on CPU experts (leverages L4's **48 MB L2**)
   - `#206`, `#237`, `#240`: per-row INT8 `m16n8k32` and FP8 Tensor-Core NVFP4 MoE prefill below `sm_100`
   - `#259`, `#263`, `#265`, `67178c021`: `cp.async` expert tiles, in-register 7/8-row hyper-connection reads, and explicit Ada DFlash 2 tap writes.
3. **`ada.2` tool-calling & Qwen4/Ada hardening**: Deduplicates unnamed grammar rules and raises the limit to `262,144` (`#294`, `#304`) so large multi-tool / MCP schemas parse cleanly; fixes Ada 17–32 row split GDN recurrence and FP8 scratch OOM handling (`#286`, `#295`, `#300`); preserves signed FP4 zeros and TF32 residual accuracy below `sm_100` (`#318`); and restores `POST /v1/trim` and request-ID plumbing.
4. **One-line upgrade**: Point `COLAB_BASALT_ADA_URL` to the `v0.12.0-ada.2` `linux-x64.tar.gz` asset — existing `.basalt` packs and `version: 2` configs stay compatible (note value-taking engine flags no longer accept booleans, and legacy `--control-vector*` flags moved to `--adapter`).
