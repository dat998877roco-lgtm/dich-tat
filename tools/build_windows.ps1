# Build Dich Tat for Windows: PyInstaller folder + Inno Setup installer.
#
# Usage (from the repo folder, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1
#   powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1 -NoInstaller
#
# Output:
#   dist\DichTat\DichTat.exe              app folder (runs without Python)
#   dist\DichTat-Setup-<version>.exe      per-user installer (no admin needed)
#
# Needs: .venv with the app installed (pip install -e .[windows]).
# Installer step needs Inno Setup 6 or 7 (ISCC.exe). Per-user install:
#   winget install --id JRSoftware.InnoSetup -e --scope user
# ISCC.exe somewhere else (e.g. moved to a data drive): set the ISCC environment variable to its path.
# PyInstaller's cache goes to build\pyinstaller-cache inside the repo unless PYINSTALLER_CONFIG_DIR is set.
# This file is ASCII only on purpose: Windows PowerShell 5.1 misreads UTF-8 without BOM.

param(
    [switch]$NoInstaller,
    [string]$Python = ".venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
if (-not $env:PYINSTALLER_CONFIG_DIR) {
    # Keep PyInstaller's cache next to the build, not in %LOCALAPPDATA% on the system drive.
    $env:PYINSTALLER_CONFIG_DIR = Join-Path $Root "build\pyinstaller-cache"
}

function Step($text) { Write-Host "`n== $text ==" -ForegroundColor Cyan }

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path $Python)) {
    throw "Python not found at $Python. Create .venv first (see README)."
}

$Version = (& $Python -c "import sys; sys.path.insert(0, 'src'); from dichtat.version import __version__; print(__version__)").Trim()
if (-not $Version) { throw "Could not read version from src\dichtat\version.py" }
Write-Host "Dich Tat version $Version"

# Commit of this build, logged by the app at start (dichtat/_build.py is git-ignored).
# No git or not a git folder: build anyway, the app then logs only the version.
$Commit = ""
try {
    $ErrorActionPreference = "Continue"
    $Commit = "$(& git -C $Root rev-parse --short=7 HEAD 2>$null)".Trim()
    if ($LASTEXITCODE -ne 0) { $Commit = "" }
    $Dirty = "$(& git -C $Root status --porcelain --untracked-files=no 2>$null)".Trim()
    if ($Commit -and $Dirty) { $Commit = "$Commit+" }
} catch {
    $Commit = ""
} finally {
    $ErrorActionPreference = "Stop"
}
Set-Content -Path (Join-Path $Root "src\dichtat\_build.py") -Encoding ASCII -Value @(
    '"""Written by tools/build_windows.ps1 at build time; not in git."""',
    "",
    "COMMIT = `"$Commit`""
)
Write-Host "Commit: $Commit"

Step "Install PyInstaller"
Invoke-Checked $Python @("-m", "pip", "install", "--disable-pip-version-check", "-q", "pyinstaller>=6.22,<7")

Step "Build app folder (PyInstaller)"
Invoke-Checked $Python @("-m", "PyInstaller", "packaging\dichtat.spec", "--noconfirm", "--clean",
    "--distpath", "dist", "--workpath", "build\pyinstaller")

$AppDir = Join-Path $Root "dist\DichTat"
$CheckExe = Join-Path $AppDir "DichTat-kiemtra.exe"
foreach ($f in @("DichTat.exe", "DichTat-kiemtra.exe")) {
    if (-not (Test-Path (Join-Path $AppDir $f))) { throw "Missing $f in $AppDir" }
}

Step "Check the built app"
Invoke-Checked $CheckExe @("--version")
$SizeMB = [math]::Round(((Get-ChildItem $AppDir -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), 1)
Write-Host "App folder size: $SizeMB MB"

if ($NoInstaller) {
    Write-Host "`nDone (no installer). Run $AppDir\DichTat.exe" -ForegroundColor Green
    exit 0
}

Step "Build installer (Inno Setup)"
$Candidates = @(
    $env:ISCC,
    "$env:LOCALAPPDATA\Programs\Inno Setup 7\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 7\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 7\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
)
$Iscc = $Candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $Iscc) {
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { $Iscc = $cmd.Source }
}
if (-not $Iscc) {
    throw "ISCC.exe (Inno Setup) not found. Install it with: winget install --id JRSoftware.InnoSetup -e --scope user"
}
Write-Host "Using $Iscc"
Invoke-Checked $Iscc @("/Q", "/DAppVersion=$Version", "packaging\dichtat.iss")

$Setup = Join-Path $Root "dist\DichTat-Setup-$Version.exe"
if (-not (Test-Path $Setup)) { throw "Installer not found: $Setup" }
$SetupMB = [math]::Round((Get-Item $Setup).Length / 1MB, 1)
Write-Host "`nDone: $Setup ($SetupMB MB)" -ForegroundColor Green
