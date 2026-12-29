# Windows Scheduled Task launch script for Basalt v0.12.0 (RTX 5060 Ti 16GB example)
# Prerequisites:
#   1. Extract basalt-v0.12.0-windows-x64.zip to D:\llm\basalt\basalt-v0.12.0-windows-x64
#   2. Place cublas64_13.dll and cublasLt64_13.dll in .\bin\ (or install CUDA 13 Toolkit on PATH)
#   3. Run `uv sync --frozen --no-dev` once inside the Basalt folder
#   4. Put your random API key in D:\llm\secret\apikey.txt (restrict NTFS ACLs to SYSTEM/Admin)

Set-Location 'D:\llm\basalt\basalt-v0.12.0-windows-x64'
& .\bin\basalt.exe serve --config D:\llm\basalt_config.json --api-key-file D:\llm\secret\apikey.txt *> 'D:\llm\basalt.log'
