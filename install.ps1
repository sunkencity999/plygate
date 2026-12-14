# PlyGate bootstrap installer for Windows (PowerShell 5.1 or later).
#
# Creates a local virtual environment (.venv) next to this script, installs
# PyTorch and PlyGate into it, and proves the install by running the published
# benchmarks, one design screen and one small drape solve.
#
# Usage, from the repository folder:
#
#   powershell -ExecutionPolicy Bypass -File install.ps1
#   powershell -ExecutionPolicy Bypass -File install.ps1 -TorchIndex <url>
#
# -TorchIndex installs torch from another wheel index, for example the CUDA
# index that https://pytorch.org/get-started/locally/ gives for your GPU and
# driver. Without it the default wheel is used, which is CPU-only on Windows.
#
# Everything stays local: no telemetry, no uploads. Your laminate configs and
# results never leave this machine.
param(
    [string]$TorchIndex = ""
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Say($text)  { Write-Host "[plygate] $text" -ForegroundColor Cyan }
function Warn($text) { Write-Host "[plygate] $text" -ForegroundColor Yellow }
function Die($text)  { Write-Host "[plygate] $text" -ForegroundColor Red; exit 1 }

# The script also runs under PowerShell 7 on Linux and macOS, where the
# virtual environment keeps its programs in bin/ and not in Scripts/.
$onWindows = ($PSVersionTable.PSVersion.Major -lt 6) -or $IsWindows

# ---- 1. Python 3.10+ ---------------------------------------------------------
$versionCheck = "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
$python = $null
foreach ($candidate in @(@("py", "-3"), @("python"), @("python3"))) {
    $exe = $candidate[0]
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
    $extra = @()
    if ($candidate.Count -gt 1) { $extra = $candidate[1..($candidate.Count - 1)] }
    & $exe @extra -c $versionCheck
    if ($LASTEXITCODE -eq 0) { $python = $candidate; break }
}
if (-not $python) {
    Die "Python 3.10 or later was not found. Install it from https://www.python.org/downloads/windows/ (tick 'Add python.exe to PATH') and run this script again."
}
$pythonExe = $python[0]
$pythonArgs = @()
if ($python.Count -gt 1) { $pythonArgs = $python[1..($python.Count - 1)] }
Say ("using " + (& $pythonExe @pythonArgs --version))

# ---- 2. Which torch ------------------------------------------------------------
$hasGpu = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    & nvidia-smi -L | Out-Null
    $hasGpu = ($LASTEXITCODE -eq 0)
}
if ($TorchIndex) {
    Say "installing torch from $TorchIndex"
} elseif ($hasGpu) {
    Warn "An NVIDIA GPU is present, but the default torch wheel for Windows is CPU-only."
    Warn "Installing that one. The design screen does not use the GPU. To run the"
    Warn "drape preview on the GPU, run this script again with -TorchIndex and the"
    Warn "CUDA index from https://pytorch.org/get-started/locally/ ."
    Warn "The drape preview has not been run on a GPU under Windows."
} else {
    Warn "No NVIDIA GPU detected: the drape preview will run on the CPU, which"
    Warn "takes minutes where a GPU takes seconds. The design screen is unaffected."
}

# ---- 3. Virtual environment ------------------------------------------------------
if (-not (Test-Path ".venv")) {
    Say "creating .venv ..."
    & $pythonExe @pythonArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { Die "could not create the virtual environment." }
}
if ($onWindows) { $bin = Join-Path ".venv" "Scripts" } else { $bin = Join-Path ".venv" "bin" }
$venvPython = Join-Path $bin "python"
$plygate = Join-Path $bin "plygate"

& $venvPython -m pip install --quiet --upgrade pip
if ($LASTEXITCODE -ne 0) { Die "could not upgrade pip." }

# ---- 4. Install --------------------------------------------------------------------
Say "installing torch (this is the big download) ..."
if ($TorchIndex) {
    & $venvPython -m pip install --index-url $TorchIndex torch
} else {
    & $venvPython -m pip install torch
}
if ($LASTEXITCODE -ne 0) { Die "torch did not install." }

Say "installing PlyGate and the remaining dependencies ..."
& $venvPython -m pip install .
if ($LASTEXITCODE -ne 0) { Die "PlyGate did not install." }

# ---- 5. Smoke tests ------------------------------------------------------------------
# A real run of each screen, not only --help.
$smoke = Join-Path ([System.IO.Path]::GetTempPath()) ("plygate-smoke-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $smoke | Out-Null
try {
    Say "smoke test 1/3: reproduce the published benchmarks (plygate validate)"
    & $plygate validate --summary
    if ($LASTEXITCODE -ne 0) { Die "the validation suite failed. Run 'plygate validate' for details." }

    Say "smoke test 2/3: design screen"
    & $plygate screen (Join-Path "configs" (Join-Path "screen" "skin-panel-pass.yaml")) --out $smoke | Out-Null
    if ($LASTEXITCODE -ne 0) { Die "the design screen returned exit code $LASTEXITCODE (expected 0, PASS)." }

    Say "smoke test 3/3: drape preview (small mesh; a minute or so on CPU)"
    & $plygate drape (Join-Path "configs" "smoke.yaml") --out $smoke --no-render | Out-Null
    # The smoke config is deliberately off the validated mesh, so MARGINAL (2)
    # is the expected verdict; 4 or 5 means the solver itself did not run.
    if (($LASTEXITCODE -ne 2) -and ($LASTEXITCODE -ne 0)) {
        Die "the drape preview returned exit code $LASTEXITCODE (expected 2, MARGINAL)."
    }
    Say "all smoke tests passed."
} finally {
    Remove-Item -Recurse -Force $smoke -ErrorAction SilentlyContinue
}

if ($onWindows) { $activate = ".venv\Scripts\Activate.ps1" } else { $activate = ". .venv/bin/Activate.ps1" }
Write-Host @"

  PlyGate installed. Next steps:

    $activate
    plygate screen configs/screen/skin-panel-pass.yaml --out results/
    plygate drape  configs/sane-laminate.yaml --out results/

  Exit codes: 0 PASS, 1 FAIL, 2 MARGINAL, 3 OUT_OF_ENVELOPE   (about the laminate)
              4 ERROR, 5 INVALID_CONFIG                       (about the run)
  Each run writes results/<name>/screening_report.json and a readable
  report.html next to it.

  Reminder: PlyGate output is never FAA certification evidence. It is a
  pre-screen that protects validated-FEA capacity.
"@
exit 0
