param(
    [string]$ProjectRoot = (Get-Location).Path,
    [int]$Port = 8000,
    [string]$OpenAIKey,
    [switch]$InstallSystemDeps,
    [switch]$SetupOnly,
    [switch]$SkipPythonInstall,
    [switch]$SkipSystemChecks
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Info([string]$Message) {
    Write-Host "[INFO] $Message" -ForegroundColor Cyan
}

function Write-Warn([string]$Message) {
    Write-Host "[WARN] $Message" -ForegroundColor Yellow
}

function Ensure-Command([string]$Name) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    return $null -ne $cmd
}

Write-Info "Project root: $ProjectRoot"
Set-Location $ProjectRoot

if (-not (Test-Path "requirements.txt")) {
    throw "requirements.txt not found in $ProjectRoot"
}

if (-not (Test-Path "main.py")) {
    throw "main.py not found in $ProjectRoot"
}

if (-not (Test-Path ".venv")) {
    Write-Info "Creating virtual environment (.venv)"
    python -m venv .venv
}

Write-Info "Activating virtual environment"
. .\.venv\Scripts\Activate.ps1

if (-not $SkipPythonInstall) {
    Write-Info "Installing Python dependencies"
    python -m pip install --upgrade pip
    pip install -r requirements.txt
} else {
    Write-Info "Skipping Python dependency install"
}

if ($InstallSystemDeps) {
    if (-not (Ensure-Command "choco")) {
        throw "Chocolatey (choco) is not available. Install it first or rerun without -InstallSystemDeps"
    }
    Write-Info "Installing system dependencies via Chocolatey"
    choco install tesseract -y
    choco install ffmpeg -y
}

if (-not $SkipSystemChecks) {
    if (Ensure-Command "tesseract") {
        Write-Info "tesseract found"
        tesseract --version | Select-Object -First 1
    } else {
        Write-Warn "tesseract not found on PATH (OCR fallback may be limited)"
    }

    if (Ensure-Command "ffmpeg") {
        Write-Info "ffmpeg found"
        ffmpeg -version | Select-Object -First 1
    } else {
        Write-Warn "ffmpeg not found on PATH (audio conversion may fail for some formats)"
    }
} else {
    Write-Info "Skipping system dependency checks"
}

if ($OpenAIKey) {
    $env:OPENAI_API_KEY = $OpenAIKey
    Write-Info "OPENAI_API_KEY set for this session"
} elseif ($env:OPENAI_API_KEY) {
    Write-Info "OPENAI_API_KEY already present in current session"
} else {
    Write-Warn "OPENAI_API_KEY is not set. OpenAI voice/vision fallbacks will be unavailable."
}

if ($SetupOnly) {
    Write-Info "Setup complete. Server not started because -SetupOnly was provided."
    exit 0
}

Write-Info "Starting API server on http://127.0.0.1:$Port"
python -m uvicorn main:app --host 127.0.0.1 --port $Port
