# One-command overnight run on Windows (PowerShell), from the repo root:
#   powershell -ExecutionPolicy Bypass -File .\run_overnight.ps1
# Creates a local venv on first use, installs deps, runs the resumable sweep, logs to runs\overnight.log.
# Safe to re-run: finished runs are skipped and partial runs resume from their last checkpoint.
param([string]$Config = "configs/overnight.yaml", [int]$Workers = 0)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv")) { py -3 -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --quiet --upgrade pip
& .\.venv\Scripts\python.exe -m pip install --quiet -r requirements.txt
New-Item -ItemType Directory -Force -Path runs | Out-Null
$args_ = @("-m", "rnn01.sweep", $Config)
if ($Workers -gt 0) { $args_ += @("--workers", "$Workers") }
& .\.venv\Scripts\python.exe @args_ 2>&1 | Tee-Object -FilePath "runs\overnight.log" -Append
