# Prevent Windows WDDM ~7% silent throughput drop triggered by display-idle timeout
# (Observed in Basalt community benchmark PR #4684 even under High Performance power plan)
# Run once in an elevated PowerShell prompt on your Windows GPU host/VM.

$ErrorActionPreference = 'Stop'

# Switch to High Performance power scheme if available
$highPerf = '8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c'
powercfg /setactive $highPerf 2>$null

# Disable monitor-off and sleep timeouts (AC & DC)
# Note: You may still turn off the physical monitor hardware button without triggering WDDM idle.
powercfg /change monitor-timeout-ac 0
powercfg /change monitor-timeout-dc 0
powercfg /change standby-timeout-ac 0
powercfg /change standby-timeout-dc 0

Write-Output "Active power scheme:"
powercfg /getactivescheme
Write-Output "`nMonitor idle timeout (expected 0x00000000):"
powercfg /query SCHEME_CURRENT SUB_VIDEO VIDEOIDLE | Select-String '0x00000000'
Write-Output "`nStandby idle timeout (expected 0x00000000):"
powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE | Select-String '0x00000000'
