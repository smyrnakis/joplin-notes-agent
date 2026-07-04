# Run-anywhere launcher for the Joplin notes agent.
#
# It resolves its own location, so it works no matter which directory you
# call it from — it doesn't rely on your current working directory.
#
# One-time setup to type `joplin` from anywhere: see the "Run from anywhere"
# section in README.md.

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$VenvPython = Join-Path $ScriptDir ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "No virtual environment found at $VenvPython" -ForegroundColor Red
    Write-Host "Set it up first:" -ForegroundColor Yellow
    Write-Host "  cd `"$ScriptDir`"" -ForegroundColor Yellow
    Write-Host "  python -m venv .venv" -ForegroundColor Yellow
    Write-Host "  .venv\Scripts\Activate.ps1" -ForegroundColor Yellow
    Write-Host "  pip install -r requirements.txt" -ForegroundColor Yellow
    exit 1
}

# The agent loads .env itself, so no need to export anything here.
& $VenvPython (Join-Path $ScriptDir "agent.py") @args
