#!/usr/bin/env bash
# Companion CLI for Proxmox VE automatic single-GPU handoff.
# Install to /usr/local/sbin/switch-gpu.sh (chmod 755).
set -euo pipefail

CONFIG_PATH="${PVE_GPU_HANDOFF_CONFIG:-/etc/pve-gpu-handoff.env}"
WIN_VMID="103"
LINUX_VMID="107"
WIN_NAME="Windows11"
LINUX_NAME="qwen4-linux"
GPU_PCI_BASE="0000:01:00"
DISABLE_FILE="/etc/pve-gpu-handoff.disabled"
PAUSE_FILE="/run/pve-gpu-handoff.paused"
LOG_FILE="/var/log/pve-gpu-handoff.log"
HANDOFF_BIN="/usr/local/sbin/pve_gpu_handoff.py"

if [ -f "$CONFIG_PATH" ]; then
  while IFS='=' read -r raw_k raw_v; do
    k="${raw_k%%#*}"
    k="${k//[[:space:]]/}"
    [ -n "$k" ] || continue
    v="${raw_v#\"}"
    v="${v%\"}"
    v="${v#\'}"
    v="${v%\'}"
    case "$k" in
      WIN_VMID) WIN_VMID="$v" ;;
      LINUX_VMID) LINUX_VMID="$v" ;;
      WIN_NAME) WIN_NAME="$v" ;;
      LINUX_NAME) LINUX_NAME="$v" ;;
      GPU_PCI_BASE) GPU_PCI_BASE="$v" ;;
      DISABLE_FILE) DISABLE_FILE="$v" ;;
      PAUSE_FILE) PAUSE_FILE="$v" ;;
      LOG_FILE) LOG_FILE="$v" ;;
      HANDOFF_SCRIPT_PATH) HANDOFF_BIN="$v" ;;
    esac
  done < "$CONFIG_PATH"
fi

vm_status() { qm status "$1" | awk '{print $2}'; }
vm_mem() { qm config "$1" | awk '/^memory:/{print $2}'; }
vm_has_gpu() { qm config "$1" | grep -q "^hostpci0:.*${GPU_PCI_BASE}"; }
vm_hook() { qm config "$1" | awk '/^hookscript:/{print $2}' || true; }

handoff_mode() {
  if [ -f "$DISABLE_FILE" ]; then
    echo "disabled (persistent: $DISABLE_FILE)"
  elif [ -f "$PAUSE_FILE" ]; then
    echo "paused (until reboot: $PAUSE_FILE)"
  else
    echo "enabled"
  fi
}

cmd_status() {
  echo "Auto-handoff: $(handoff_mode)"
  echo "VM $WIN_VMID ($WIN_NAME):   status=$(vm_status "$WIN_VMID")  gpu=$(vm_has_gpu "$WIN_VMID" && echo yes || echo no)  mem=$(vm_mem "$WIN_VMID")MiB  hook=$(vm_hook "$WIN_VMID")"
  echo "VM $LINUX_VMID ($LINUX_NAME): status=$(vm_status "$LINUX_VMID")  gpu=$(vm_has_gpu "$LINUX_VMID" && echo yes || echo no)  mem=$(vm_mem "$LINUX_VMID")MiB  hook=$(vm_hook "$LINUX_VMID")"
  if [ -f /run/qemu-server/pci-id-reservations ]; then
    echo "PCI reservations:"
    grep "^${GPU_PCI_BASE}" /run/qemu-server/pci-id-reservations || echo "  (none for ${GPU_PCI_BASE})"
  fi
  if [ -f "$LOG_FILE" ]; then
    echo "Recent handoff log:"
    tail -n 6 "$LOG_FILE"
  fi
}

cmd_to_windows() {
  if [ "$(vm_status "$WIN_VMID")" = "running" ]; then
    echo "VM $WIN_VMID ($WIN_NAME) is already running."
    cmd_status
    return 0
  fi
  echo "Starting VM $WIN_VMID ($WIN_NAME) — hookscript will stop VM $LINUX_VMID and hand over GPU..."
  qm start "$WIN_VMID"
  cmd_status
}

cmd_to_linux() {
  if [ "$(vm_status "$WIN_VMID")" != "stopped" ]; then
    echo "Shutting down VM $WIN_VMID ($WIN_NAME) cleanly — post-stop hook will return GPU to VM $LINUX_VMID..."
    qm shutdown "$WIN_VMID" --timeout 120
    return 0
  fi
  echo "VM $WIN_VMID is already stopped; starting VM $LINUX_VMID ($LINUX_NAME) and waiting for readiness..."
  /usr/bin/python3 "$HANDOFF_BIN" --config "$CONFIG_PATH" return-to-linux --no-settle --manual
  cmd_status
}

case "${1:-status}" in
  status)     cmd_status ;;
  to-windows) cmd_to_windows ;;
  to-linux)   cmd_to_linux ;;
  pause)      touch "$PAUSE_FILE"; echo "Auto-handoff paused until reboot ($PAUSE_FILE)." ;;
  disable)    touch "$DISABLE_FILE"; echo "Auto-handoff persistently disabled ($DISABLE_FILE)." ;;
  resume|enable)
    rm -f "$PAUSE_FILE" "$DISABLE_FILE"
    echo "Auto-handoff enabled."
    ;;
  *)
    echo "Usage: $0 {status|to-windows|to-linux|pause|resume|disable|enable}" >&2
    exit 2
    ;;
esac
