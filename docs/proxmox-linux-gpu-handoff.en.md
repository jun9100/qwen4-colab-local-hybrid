# Proxmox VE Automatic Single-GPU Handoff Guide (Headless Linux Basalt ↔ Windows 11 Gaming VM)

**English** · [简体中文](proxmox-linux-gpu-handoff.md)

If you pass a single discrete GPU (e.g. **RTX 5060 Ti 16 GB**) through to a **Windows 11 desktop/gaming VM** on Proxmox VE (PVE), running local LLM inference inside Windows pays unnecessary WDDM VRAM overhead (~1.0 GiB) and extra scheduling latency.

This guide pairs your Windows VM with a lightweight **headless Ubuntu 24.04 inference VM** on the same PVE host and uses native Proxmox `hookscript` hooks to automate **exclusive GPU + host RAM handoffs** with webhook alerts:
- **Windows boots** → gracefully stops the Linux inference VM (flushing its `.prof` expert hotness cache), waits for QEMU exit and PCI reservation release, hands over GPU + RAM cleanly (`5.5s` Linux stop, `13s` total `qm start`, zero Code 43), and sends a **webhook notification**.
- **While Windows runs** → any manual or scheduled attempt to start the Linux VM is blocked in `pre-start`, strictly enforcing Windows / gaming priority.
- **Windows shuts down** → skips host shutdown, Windows reboot, and backup/rollback lock edge cases, then asynchronously boots the Linux VM, polls `Basalt v0.12.0 /health` until `loaded: true` (`~52.5s` end-to-end), and sends a **webhook notification**.

---

## 1. Why Move a 16 GB GPU to a Headless Linux VM? (Same-Card Benchmarks)

Measured on the same PVE host (6C/12T CPU, 64 GiB DDR4-2666, PCIe Gen 4 x8, RTX 5060 Ti 16 GB) with the exact same `Qwen4-35B-A3B` NVFP4 pack and `Basalt v0.11.0` (`kv=nvfp4`, `262K`, `max-running=2`, `dflash2`, `T=0.2`):

| Metric | Windows 11 VM (`v0.11.0`) | Headless Ubuntu 24.04 VM (`v0.11.0`) | Delta / Notes |
| :--- | :--- | :--- | :--- |
| Service reload time | `22.7s` (`29.3 GiB`) | **`16.5s`** (`41.9 GiB`, `2,334 MB/s`) | `6.2s` faster; cold VM boot-to-ready `~51–54s` |
| Resident VRAM experts | `6,437 / 10,240` (`10,864 MiB`) | **`6,994 / 10,240`** (`11,804 MiB`) | No WDDM overhead: **`+1.0 GiB` VRAM** / **`+557` more experts** |
| VRAM usage / free | `12.8 GiB` / `856 MiB` free | `13.8 GiB` (`15,220 / 16,311 MiB`) / `630 MiB` free | Idle `37°C (24W)`, load `51°C (124W)` |
| **Python thread-safe LRU (`1,024 tok`)** | `253.2 tok/s` / TTFT `0.28s` / `4.32s` / hit `94.1%` | **`357.9 tok/s` (+41.4%)** / TTFT **`0.12s` (-57%)** / **`2.97s`** / hit **`97.8%`** | DFlash 2 accept `77.0%` (`dl=4.99`), `pcie=0.0%` |
| **NVFP4 comparison JSON (`512 tok`)** | `200.9 tok/s` / TTFT `0.42s` / `2.96s` / hit `97.0%` | `182.7 tok/s` / TTFT **`0.25s` (-40%)** / `3.02s` / hit `96.4%` | Lower draft accept on this `T=0.2` sample (`dl=2.26` vs `2.87`), TTFT `-40%` |
| **`io_uring` vs `epoll` (`1,024 tok`)** | *(not run)* | **`186.1 tok/s`** / TTFT **`0.15s`** / `5.63s` / hit **`98.6%`** | `dl=2.20`, `pcie=0.0%` |

### 44 GiB Guest RAM Math (`ple-io: "ram"` vs `"direct"`)

With `44 GiB` (`45056 MiB`) assigned to the headless Linux VM and `"ple-io": "ram"`:
- Cold experts in RAM (`17.4 GiB`) + `ple-io=ram` n-gram table (`10.7 GiB`) + OS/CUDA pinned pages (`~6 GiB`) = **`~34 GiB`**.
- Out of `43 GiB` guest-visible RAM, `~8.1 GiB` stays free. Accounting for Basalt's `2.5 GiB` safety floor (`conversation-cache-min-free-mib: 2560`), practical RAM conversation-cache capacity is **`~5.5–6 GiB`** (matched by `6144` in [`configs/basalt-rtx5060ti-16gb-linux.example.json`](../configs/basalt-rtx5060ti-16gb-linux.example.json)).
- **Trade-off**:
  - Keep **`"ple-io": "ram"`** for peak single-request latency and `~6 GiB` RAM conversation cache;
  - Switch to **`"ple-io": "direct"`** + `"ple-row-cache": 2097152` to reclaim `10.7 GiB` RAM if you need `14–16 GiB` of RAM conversation cache for heavy concurrent multi-agent workloads.

---

## 2. Lifecycle Architecture & Edge-Case Guards

```mermaid
sequenceDiagram
    participant U as PVE WebUI / CLI / Desktop
    participant H as hookscript (gpu-handoff-hook.sh)
    participant P as pve_gpu_handoff.py
    participant L as Linux VM (Basalt v0.12.0)
    participant W as Windows 11 VM
    participant WH as Webhook Target

    Note over L: Normally running with RTX 5060 Ti + 44 GiB RAM
    U->>W: Start Windows 11 (qm start)
    W->>H: pre-start hook (synchronous)
    H->>P: hook <WIN_VMID> pre-start
    P->>L: qm shutdown (60s graceful + .prof save; qm stop fallback)
    P->>P: Wait for PID / .cleanup / pci-id-reservations release
    P-->>W: Exit 0 -> QEMU starts with RTX 5060 Ti
    W->>H: post-start hook
    H->>P: systemd-run async webhook delivery
    P->>WH: Notify "Windows started & claimed GPU"

    Note over W: Any attempt to start Linux VM is blocked by Linux pre-start

    U->>W: Shut down Windows cleanly
    W->>H: post-stop hook (PVE 9.x vm_stop_cleanup)
    H->>P: Check not host-stopping / rebooting / locked / paused
    P->>P: systemd-run async return-to-linux (4s settle)
    P->>L: qm start Linux VM
    P->>L: Poll /health for loaded=true (lock released so Windows can preempt)
    P->>WH: Notify "Linux VM & Basalt ready"
```

### Five Production Pitfalls Solved

1. **Static `hostpci0` on both VMs (never mutate the starting VM's config inside its own hook)**:
   - Proxmox runs `pre-start` after `qm start` already loaded the VM config and acquired its config lock; calling `qm set` on the starting VM inside `pre-start` risks deadlocks or stale device lists.
   - Instead, keep `hostpci0` statically configured on both VMs (Windows with `x-vga=1`, Linux without) and rely on `pre-start` exclusive shutdown + `/run/qemu-server/pci-id-reservations` release checks.
2. **Async `post-stop` and webhook delivery via `systemd-run --no-block --collect`**:
   - Never block `qm cleanup` for 50s waiting on model load or remote webhook timeouts.
3. **Reboot, host-shutdown, and backup-lock guards**:
   - In-guest Windows reboots keep QEMU alive (no `post-stop`); Proxmox UI reboots write `/run/qemu-server/<WIN_VMID>.reboot`, which `pve_gpu_handoff.py` detects and respects.
   - Host shutdown/reboot is detected via `systemctl is-system-running == stopping` and `pve-guests.service == deactivating`.
   - Active `lock: backup / rollback / migrate` skips returning the GPU on `post-stop`. In addition, when `vzdump` starts a temporary paused KVM for a stopped Windows VM (`lock: backup`), `pre-start` refuses the start if the Linux VM is running (never interrupting inference), or allows it silently when Linux is stopped while `post-start` suppresses the false "Windows started" webhook.
4. **Preemptible model-load polling**:
   - The file lock is released right after `qm start <LINUX_VMID>`. If someone boots Windows again while Basalt is still loading, the health poller sees `win_wanted`, exits quietly, and suppresses stale alerts.
5. **No leaked lock FDs**:
   - All subprocesses use `close_fds=True` so QEMU never inherits the `flock` descriptor.

---

## 3. Installation

### Step 1: Build the Headless Linux GPU VM (Ubuntu 24.04)

1. Create a Linux VM on PVE (`q35`, `ovmf`, `cpu: host`, `balloon: 0`, `qemu-guest-agent`, `onboot: 0`, static LAN IP, `44 GiB` RAM, `120–160 GiB` disk).
2. Inside the VM, install the NVIDIA open driver (e.g. `nvidia-driver-595-open`), CUDA 13 cuBLAS (`libcublas-13-5`), and official Linux `Basalt v0.12.0`.
3. Install config and `systemd` unit:
   - Create runtime directories: `sudo mkdir -p /opt/llm/logs /opt/llm/secret && sudo chmod 700 /opt/llm/secret`
   - [`configs/basalt-rtx5060ti-16gb-linux.example.json`](../configs/basalt-rtx5060ti-16gb-linux.example.json) → `/opt/llm/basalt_config.json`
   - [`deploy/systemd/basalt-qwen4.service.example`](../deploy/systemd/basalt-qwen4.service.example) → `/etc/systemd/system/basalt-qwen4.service` (`ConditionPathExists=/dev/nvidia0` skips cleanly when booted without the GPU; `TimeoutStopSec=45` allows `.prof` flush on shutdown)
   - `/opt/llm/secret/apikey.txt` (`chmod 600`, no trailing `\r\n`).

### Step 2: Install the Proxmox Handoff Kit on the PVE Host

```sh
# 1) Enable snippets on `local` (inspect /etc/pve/storage.cfg first and append ,snippets to preserve existing types)
pvesm set local --content iso,vztmpl,backup,snippets
mkdir -p /var/lib/vz/snippets

# 2) Install engine, hookscript wrapper, CLI, and config
install -m 0755 scripts/proxmox/pve_gpu_handoff.py /usr/local/sbin/pve_gpu_handoff.py
install -m 0755 scripts/proxmox/gpu-handoff-hook.sh /var/lib/vz/snippets/gpu-handoff-hook.sh
install -m 0755 scripts/proxmox/switch-gpu.sh /usr/local/sbin/switch-gpu.sh
install -m 0600 scripts/proxmox/pve-gpu-handoff.env.example /etc/pve-gpu-handoff.env

# 3) Edit /etc/pve-gpu-handoff.env with your VMIDs, PCI address, health URL, and webhook settings
nano /etc/pve-gpu-handoff.env

# 4) Attach static hostpci0 + hookscript to both VMs (adjust VMIDs and PCI address)
qm set 103 --hostpci0 0000:01:00,pcie=1,x-vga=1 --hookscript local:snippets/gpu-handoff-hook.sh
qm set 107 --hostpci0 0000:01:00,pcie=1 --hookscript local:snippets/gpu-handoff-hook.sh
```

### Step 3: Wire the Orchestrator in Headless Linux Mode

No Windows `llm_ctl.py` daemon is required with this topology:
1. In the orchestrator `config.env`, set `BASALT_URL="http://192.0.2.20:8080"` (your Linux VM IP) and leave `LLM_CTL_URL=""`.
2. Update your gateway's (`Sub2API`) local GPU account `base_url` to `http://192.0.2.20:8080/v1`.
3. `qwen4_orchestrator.py` automatically runs in `headless-linux` mode: probing `BASALT_URL/health` directly, backing off to Colab L4 whenever Windows holds the GPU, and resuming local availability once Windows shuts down and the Linux VM returns.

---

## 4. Day-2 Operations

```sh
switch-gpu.sh status       # Show VM states, PCI reservations, handoff mode, and recent log
switch-gpu.sh pause        # Temporarily pause auto-return (resets on host reboot; handy for hardware maintenance)
switch-gpu.sh resume       # Re-enable auto-return
switch-gpu.sh disable      # Persistently disable auto-return across host reboots
switch-gpu.sh to-windows   # Manually switch to Windows (stops Linux VM + sends webhook)
switch-gpu.sh to-linux     # Manually switch to Linux (shuts down Windows + boots Linux + sends webhook)
```

---

## 5. Optional: Passing Through a Dedicated NVMe SSD to the Headless Linux VM

If you want to isolate 34–42 GiB model packs from your Proxmox host boot SSD, you can pass a spare M.2 NVMe SSD (in its own IOMMU group) directly to the headless Linux VM as `hostpci1`:

1. **Verify PCI Vendor:Device ID uniqueness before early `vfio-pci` binding**:
   - Before adding the NVMe controller ID (e.g. `126f:2263`) to `options vfio-pci ids=...` in `/etc/modprobe.d/` and running `update-initramfs -u`, run `lspci -nn -d <vendor:device>` to confirm no identical model is used as your PVE boot drive.
2. **Fixing the SM2263XT / DRAM-less NVMe `MSI-X` BAR0 overlap error**:
   - Some consumer NVMe controllers (notably Silicon Motion **SM2263XT / `126f:2263`**) advertise overlapping `MSI-X` Vector Table (`Count=22`, `0x2000..0x215F`) and `PBA` (`0x2100`) offsets inside their 16K BAR0. QEMU refuses to start with:
     ```text
     vfio 0000:05:00.0: failed to add PCI capability 0x11[0x50]@0xb0: table & pba overlap, or they don't fit in BARs, or don't align
     ```
   - **Fix**: Relocate MSI-X for `hostpci1` only (leaving `hostpci0` GPU untouched):
     ```sh
     qm set 107 --hostpci1 0000:05:00,pcie=1 --boot order=hostpci1 \
       --args "-set device.hostpci1.x-msix-relocation=bar2"
     ```
   - Always test at least one full **shutdown → cold boot** cycle afterward to confirm clean PCIe FLR (`vfio-pci ...: resetting -> reset done`) and zero guest kernel NVMe errors.
3. **Zero-secret SMART monitoring for passthrough NVMe drives**:
   - Once passed through, the PVE host's `smartd` can no longer see the drive. Install `nvme-cli` inside the Linux VM and poll SMART JSON from the PVE host over QEMU Guest Agent (no SSH or webhook secrets inside the VM; skip quietly whenever the VM is stopped):
     ```sh
     qm guest exec 107 -- nvme smart-log -o json /dev/nvme0
     ```
   - Alert via your host webhook if `critical_warning != 0` (e.g. Bit 3 `0x8` firmware read-only lock), `avail_spare` drops, `media_errors` increases, or temperature crosses your threshold.
