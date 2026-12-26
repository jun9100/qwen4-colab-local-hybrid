#!/usr/bin/env bash
# Proxmox VE VM hookscript wrapper (install into /var/lib/vz/snippets/gpu-handoff-hook.sh).
# Attach to BOTH the Windows VM and the headless Linux inference VM:
#   qm set <WIN_VMID>   --hookscript local:snippets/gpu-handoff-hook.sh
#   qm set <LINUX_VMID> --hookscript local:snippets/gpu-handoff-hook.sh
set -euo pipefail
CONFIG_PATH="${PVE_GPU_HANDOFF_CONFIG:-/etc/pve-gpu-handoff.env}"
exec /usr/bin/python3 /usr/local/sbin/pve_gpu_handoff.py --config "${CONFIG_PATH}" hook "${1:-}" "${2:-}"
