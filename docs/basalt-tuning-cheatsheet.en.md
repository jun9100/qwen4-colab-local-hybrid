# Basalt & Basalt-Ada Tuning Cheatsheet (RTX 5060 Ti 16 GB vs Colab L4 24 GB)

**English** · [简体中文](basalt-tuning-cheatsheet.md)

Side-by-side verified parameters and upgrade guidance for **Qwen4-35B-A3B NVFP4** on:
- **NVIDIA RTX 5060 Ti 16 GB (Blackwell `sm_120`, Windows 11 / Linux)** → [`jesdga95/basalt`](https://github.com/jesdga95/basalt)
- **NVIDIA L4 24 GB (Ada Lovelace `sm_89`, Google Colab Ubuntu 24.04)** → [`KurrynDev13/Basalt-Ada`](https://github.com/KurrynDev13/Basalt-Ada)

---

## 1. Side-by-Side Configuration Matrix

| Flag | RTX 5060 Ti 16 GB (`Basalt v0.11.0`) | Colab L4 24 GB (`Basalt-Ada v0.10.0-ada.2`) | Why |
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

## 2. RTX 5060 Ti 16 GB (Windows): `Basalt v0.11.0` Results & Gotchas

### Measured Improvements (`v0.10.0 → v0.11.0`)
- Community same-card benchmark (`jesdga95/basalt#4517`): Qwen4 NVFP4 decode improved **`351.4 → 371.4 tok/s` (`+5.7%`)**.
- Key `v0.11.0` commits that directly help 16 GB Windows setups:
  - `e32af24e`: async `ple-io: direct` reads overlapped with Layer 0
  - `6823144d` + `fa19e174`: WDDM solo DFlash 2 CUDA Graph reuse + prefill warmup
  - `7cb30546`: separates Windows free physical RAM from commit charge in the memory guard
  - `b40cbbdb`: direct Tensor-Core NVFP4 `verify_attn` decode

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

## 3. Colab L4 24 GB: Why Stay on `v0.10.0-ada.2` for Now

Although `KurrynDev13/Basalt-Ada v0.11.0-ada.2` is published, holding production L4 on `v0.10.0-ada.2` temporarily is pragmatic because:
1. Open Issue `#200` (2026-12-26) reports silent worker drops on `qwen4exp` under tight VRAM during prefill slot lending in `v0.11.0-ada.2`.
2. Major `sm_89` speedups are queued right behind it:
   - `#203`: table-free `__byte_perm` E2M1→FP16 decode (`+2–4%` bit-exact decode on Ada)
   - `#205`: L2 prefetch of the next layer while waiting on CPU experts (huge win for L4's **48 MB L2**)
   - `#206`: per-row INT8 `m16n8k32` Tensor-Core NVFP4 MoE prefill below `sm_100`
   - `#195` (from `Basalt-4090`): file-order loader (~2× faster cold load) + bounded host waits

Once those land in `v0.11.0-ada.3` and `#200` is resolved, upgrading becomes a one-line URL change (`COLAB_BASALT_ADA_URL`).

---

## 4. Upstream `main` Features to Watch (Expected `Basalt v0.12.0`)

- **PR `#4713` (multi-agent slot affinity without `session_id`)**: Stops short requests sharing a system prompt from evicting 100K+ agent slots (upstream benchmark: full rereads `3 → 0`, max latency `45.9s → 12.6s`, aggregate throughput `212 → 440 tok/s`).
- Additional `sm_120` decode fusions (`714ed48f`, `3ba8be06`, `e1f31a8a`) and SSE burst coalescing (`8dc45db3`).
