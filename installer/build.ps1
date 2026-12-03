<#
.SYNOPSIS
    Builds the Windows installer: <OutDir>\DeepLiveCam-Setup-<version>.exe

.DESCRIPTION
    1. Reads the version from modules\metadata.py (or checks -Version against it).
    2. Downloads the pinned standalone Python (python-build-standalone), checks
       its SHA-256 and stages it (cached in -BuildDir).
    3. Compiles installer\DeepLiveCam.iss with Inno Setup 6 (installed with
       winget if missing).

.PARAMETER Version
    Expected version. The build stops if modules\metadata.py says otherwise.

.PARAMETER BuildDir
    Cache and staging folder (default: installer\build). Use another drive
    when C: is short on space.

.PARAMETER OutDir
    Where the installer exe goes (default: dist).

.EXAMPLE
    .\installer\build.ps1 -BuildDir D:\DeepLiveCam-build -OutDir D:\DeepLiveCam-build\dist
#>
[CmdletBinding()]
param(
    [string]$Version,
    [string]$BuildDir,
    [string]$OutDir
)

$ErrorActionPreference = 'Stop'
$InstallerDir = $PSScriptRoot
$Root = Split-Path -Parent $InstallerDir
if (-not $BuildDir) { $BuildDir = Join-Path $InstallerDir 'build' }
if (-not $OutDir) { $OutDir = Join-Path $Root 'dist' }

# Pinned Python runtime shipped inside the installer. To upgrade, change these
# three values (hash from the release's SHA256SUMS file) and rebuild.
$PythonRelease = '20261110'
$PythonAsset = 'cpython-3.12.16+20261110-x86_64-pc-windows-msvc-install_only_stripped.tar.gz'
$PythonSha256 = '355ee61b8207b91574491b1c6dc9b0ebb4408fc56bfafe498f3ef439314b52dc'

function Get-AppVersion {
    $text = Get-Content -Raw (Join-Path $Root 'modules\metadata.py')
    if ($text -notmatch "(?m)^version\s*=\s*['""]([^'""]+)['""]") { throw 'No version in modules\metadata.py' }
    return $Matches[1]
}

function Find-ISCC {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe'),
        (Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'),
        (Join-Path $env:ProgramFiles 'Inno Setup 6\ISCC.exe')
    )
    foreach ($path in $candidates) { if ($path -and (Test-Path $path)) { return $path } }
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

$appVersion = Get-AppVersion
if (-not $Version) { $Version = $appVersion }
if ($Version -ne $appVersion) {
    throw "modules\metadata.py says $appVersion but -Version is $Version. Update metadata.py first (tools\release.ps1 does)."
}
Write-Host "Building Deep-Live-Cam $Version installer" -ForegroundColor Cyan

# ── Inno Setup ────────────────────────────────────────────────────────────
$iscc = Find-ISCC
if (-not $iscc) {
    Write-Host 'Inno Setup 6 not found, installing it with winget...'
    winget install --id JRSoftware.InnoSetup -e --source winget --scope user --silent --accept-package-agreements --accept-source-agreements | Out-Host
    $iscc = Find-ISCC
    if (-not $iscc) { throw 'Inno Setup 6 is required: https://jrsoftware.org/isdl.php' }
}

# ── Python runtime ────────────────────────────────────────────────────────
New-Item -ItemType Directory -Force $BuildDir, $OutDir | Out-Null
$cache = Join-Path $BuildDir 'cache'
New-Item -ItemType Directory -Force $cache | Out-Null
$tarball = Join-Path $cache $PythonAsset
if (-not (Test-Path $tarball) -or (Get-FileHash $tarball -Algorithm SHA256).Hash -ne $PythonSha256) {
    $url = "https://github.com/astral-sh/python-build-standalone/releases/download/$PythonRelease/" + [uri]::EscapeDataString($PythonAsset)
    Write-Host "Downloading $PythonAsset"
    $ProgressPreference = 'SilentlyContinue'
    Invoke-WebRequest -Uri $url -OutFile $tarball -UseBasicParsing
    $hash = (Get-FileHash $tarball -Algorithm SHA256).Hash
    if ($hash -ne $PythonSha256) {
        Remove-Item $tarball -Force
        throw "Python download checksum mismatch ($hash)"
    }
}
$stage = Join-Path $BuildDir 'stage'
$python = Join-Path $stage 'python'
$stamp = Join-Path $stage 'python.asset'
if (-not (Test-Path (Join-Path $python 'python.exe')) -or -not (Test-Path $stamp) -or (Get-Content $stamp) -ne $PythonAsset) {
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    New-Item -ItemType Directory -Force $stage | Out-Null
    Write-Host 'Unpacking Python'
    & "$env:SystemRoot\System32\tar.exe" -xzf $tarball -C $stage
    if ($LASTEXITCODE -ne 0) { throw 'Unpacking Python failed' }
    # Not needed at runtime; keeps the installer smaller.
    foreach ($sub in 'Lib\test', 'Lib\idlelib', 'Lib\tkinter\test', 'Lib\turtledemo') {
        $p = Join-Path $python $sub
        if (Test-Path $p) { Remove-Item -Recurse -Force $p }
    }
    Set-Content -Path $stamp -Value $PythonAsset
}

# ── compile ───────────────────────────────────────────────────────────────
$iss = Join-Path $InstallerDir 'DeepLiveCam.iss'
& $iscc /Q "/DAppVersion=$Version" "/DPythonDir=$python" "/DOutputDir=$OutDir" $iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed (exit code $LASTEXITCODE)" }

$exe = Join-Path $OutDir "DeepLiveCam-Setup-$Version.exe"
if (-not (Test-Path $exe)) { throw "Expected output not found: $exe" }
$info = Get-Item $exe
$sha = (Get-FileHash $exe -Algorithm SHA256).Hash.ToLower()
Write-Host ("Built {0} ({1:N1} MB)" -f $info.FullName, ($info.Length / 1MB)) -ForegroundColor Green
Write-Host "SHA-256 $sha"
# Last line is the path, for scripts that call this one.
Write-Output $info.FullName
