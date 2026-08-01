# Run-anywhere launcher for the Joplin notes agent.
#
# It resolves its own location, so it works no matter which directory you
# call it from — it doesn't rely on your current working directory.
#
#   joplin           voice interface (Enter to speak, Enter to stop)
#   joplin --text    text-only agent, no microphone or Deepgram key needed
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
    Write-Host "  pip install -r requirements-voice.txt" -ForegroundColor Yellow
    exit 1
}

# Voice is the default. `--text` / `-t` is consumed here rather than passed
# through, so it never reaches the agent as a stray argument; everything
# else forwards untouched.
$Target = "voice_mvp.py"
$Forward = @()
foreach ($Arg in $args) {
    if ($Arg -eq "--text" -or $Arg -eq "-t") {
        $Target = "agent.py"
    } else {
        $Forward += $Arg
    }
}

# The agent loads .env itself, so no need to export anything here.
& $VenvPython (Join-Path $ScriptDir $Target) @Forward
