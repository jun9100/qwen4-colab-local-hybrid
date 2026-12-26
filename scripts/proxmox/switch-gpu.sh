#!/usr/bin/env bash
# Companion CLI for Proxmox VE automatic single-GPU handoff.
# Install to /usr/local/sbin/switch-gpu.sh (chmod 755).
# Fails closed if /etc/pve-gpu-handoff.env (or $PVE_GPU_HANDOFF_CONFIG) is missing
# or omits WIN_VMID, LINUX_VMID, or GPU_PCI_BASE.
set -euo pipefail

CONFIG_PATH="${PVE_GPU_HANDOFF_CONFIG:-/etc/pve-gpu-handoff.env}"
WIN_VMID=""
LINUX_VMID=""
WIN_NAME="Windows11"
LINUX_NAME="qwen4-linux"
GPU_PCI_BASE=""
DISABLE_FILE="/etc/pve-gpu-handoff.disabled"
PAUSE_FILE="/run/pve-gpu-handoff.paused"
PCI_RESERVATION_FILE="/run/qemu-server/pci-id-reservations"
LOG_FILE="/var/log/pve-gpu-handoff.log"
HANDOFF_BIN="/usr/local/sbin/pve_gpu_handoff.py"

trim_ws() {
  local s="$1"
  s="${s%$'\r'}"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

strip_matching_quotes() {
  local s="$1"
  if [ "${#s}" -ge 2 ]; then
    if [ "${s:0:1}" = '"' ] && [ "${s: -1}" = '"' ]; then
      s="${s:1:${#s}-2}"
    elif [ "${s:0:1}" = "'" ] && [ "${s: -1}" = "'" ]; then
      s="${s:1:${#s}-2}"
    fi
  fi
  printf '%s' "$s"
}

if [ ! -f "$CONFIG_PATH" ]; then
  echo "ERROR: Config file not found: $CONFIG_PATH" >&2
  echo "Copy scripts/proxmox/pve-gpu-handoff.env.example to $CONFIG_PATH and set WIN_VMID, LINUX_VMID, and GPU_PCI_BASE." >&2
  exit 1
fi

while IFS='=' read -r raw_k raw_v || [ -n "${raw_k:-}" ]; do
  k="$(trim_ws "${raw_k:-}")"
  case "$k" in
    ""|\#*) continue ;;
  esac
  v="$(strip_matching_quotes "$(trim_ws "${raw_v:-}")")"
  [ -n "$v" ] || continue
  case "$k" in
    WIN_VMID) WIN_VMID="$v" ;;
    LINUX_VMID) LINUX_VMID="$v" ;;
    WIN_NAME) WIN_NAME="$v" ;;
    LINUX_NAME) LINUX_NAME="$v" ;;
    GPU_PCI_BASE) GPU_PCI_BASE="$v" ;;
    DISABLE_FILE) DISABLE_FILE="$v" ;;
    PAUSE_FILE) PAUSE_FILE="$v" ;;
    PCI_RESERVATION_FILE) PCI_RESERVATION_FILE="$v" ;;
    LOG_FILE) LOG_FILE="$v" ;;
    HANDOFF_SCRIPT_PATH) HANDOFF_BIN="$v" ;;
  esac
done < "$CONFIG_PATH"

if [ -z "$WIN_VMID" ] || [ -z "$LINUX_VMID" ] || [ -z "$GPU_PCI_BASE" ]; then
  echo "ERROR: WIN_VMID, LINUX_VMID, and GPU_PCI_BASE must all be set in $CONFIG_PATH" >&2
  exit 1
fi

vm_status() { qm status "$1" | awk '{print $2}'; }

# Consume stdin to EOF on all `qm config` helpers so `set -o pipefail` never trips on SIGPIPE,
# ignore [snapshot]/[PENDING] stanzas, and match PCI IDs literally (no regex metacharacters).
vm_mem() {
  qm config "$1" | awk '
    /^\[/ { in_extra = 1 }
    !in_extra && /^memory:/ { val = $2 }
    END { print val }
  '
}

vm_has_gpu() {
  qm config "$1" | awk -v pci="$GPU_PCI_BASE" '
    BEGIN { found = 0 }
    /^\[/ { in_extra = 1 }
    !in_extra && /^hostpci0:/ && index($0, pci) > 0 { found = 1 }
    END { exit(found ? 0 : 1) }
  '
}

vm_hook() {
  qm config "$1" | awk '
    /^\[/ { in_extra = 1 }
    !in_extra && /^hookscript:/ { val = $2 }
    END { print val }
  '
}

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
  if [ -f "$PCI_RESERVATION_FILE" ]; then
    echo "PCI reservations:"
    awk -v pci="$GPU_PCI_BASE" '
      index($1, pci) == 1 { print; found = 1 }
      END { if (!found) print "  (none for " pci ")" }
    ' "$PCI_RESERVATION_FILE"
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
    echo "Shutting down VM $WIN_VMID ($WIN_NAME) cleanly..."
    qm shutdown "$WIN_VMID" --timeout 120
    if [ "$(vm_status "$WIN_VMID")" != "stopped" ]; then
      echo "ERROR: VM $WIN_VMID ($WIN_NAME) did not stop cleanly; aborting switch to VM $LINUX_VMID." >&2
      return 1
    fi
    if [ ! -f "$PAUSE_FILE" ] && [ ! -f "$DISABLE_FILE" ]; then
      echo "VM $WIN_VMID stopped; post-stop hook is returning GPU to VM $LINUX_VMID ($LINUX_NAME)."
      return 0
    fi
    echo "Auto-handoff is paused/disabled; explicitly starting VM $LINUX_VMID ($LINUX_NAME) via manual override..."
  else
    echo "VM $WIN_VMID is already stopped; starting VM $LINUX_VMID ($LINUX_NAME) and waiting for readiness..."
  fi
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
