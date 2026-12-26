# Desktop one-click "Game Mode" shortcut for Windows GPU hosts running llm_ctl.py
# Unloads Basalt from VRAM (~10s) and marks manual.by = "local" so the remote orchestrator
# yields to Google Colab without overriding your desktop session.

Add-Type -AssemblyName PresentationFramework
try {
  $r = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8081/local/stop -ContentType 'application/json' -Body '{}' -TimeoutSec 10
  [System.Windows.MessageBox]::Show("Local AI model is unloading to free the GPU (~10s).`nYielded until: $($r.manual.until)", 'Game Mode') | Out-Null
} catch {
  [System.Windows.MessageBox]::Show("Failed to switch to Game Mode: $($_.Exception.Message)", 'Game Mode') | Out-Null
}
