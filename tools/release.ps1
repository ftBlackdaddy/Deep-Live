<#
.SYNOPSIS
    Publishes a new Deep-Live-Cam version: installed copies then offer it as an update.

.DESCRIPTION
    1. Checks: GitHub CLI signed in, on branch main, tag is new, version is
       higher than the latest release.
    2. Runs the tests (skip with -SkipTests).
    3. Refreshes installer\constraints.txt from your venv when requirements
       changed since the last release (or with -RefreshConstraints).
    4. Sets the version in modules\metadata.py and builds the installer.
    5. Commits everything, tags v<version>, pushes, and creates the GitHub
       release with DeepLiveCam-Setup-<version>.exe attached.
    6. Confirms GitHub now reports it as the latest release.

    Nothing is pushed if the tests or the build fail; metadata.py is put back.

.PARAMETER Version
    New version, like 1.0.1. Must be higher than the latest release.

.PARAMETER Notes
    Release notes (Markdown). Shown on GitHub and in the app's update dialog.

.PARAMETER NotesFile
    Read the release notes from this file instead.

.PARAMETER BuildDir
    Build cache folder (installer output goes to <BuildDir>\dist). Default:
    installer\build and dist inside the repo.

.PARAMETER Yes
    Don't ask for confirmation before publishing.

.EXAMPLE
    .\tools\release.ps1 1.0.1 -Notes "- Fixed the mouth mask flicker" -BuildDir D:\DeepLiveCam-build
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Version,
    [string]$Notes,
    [string]$NotesFile,
    [string]$BuildDir,
    [switch]$RefreshConstraints,
    [switch]$SkipTests,
    [switch]$Yes
)

# Native tools (git, gh) write progress to stderr; check exit codes instead.
$ErrorActionPreference = 'Continue'
$Repo = 'ftBlackdaddy/Deep-Live'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Utf8 = New-Object System.Text.UTF8Encoding $false
$MetadataPath = Join-Path $Root 'modules\metadata.py'
$Python = Join-Path $Root 'venv\Scripts\python.exe'

function Step([string]$Text) { Write-Host "`n== $Text" -ForegroundColor Cyan }
function Fail([string]$Text) { Write-Host "`nRELEASE STOPPED: $Text" -ForegroundColor Red; exit 1 }
function Check([string]$What) { if ($LASTEXITCODE -ne 0) { Fail "$What failed (exit code $LASTEXITCODE)" } }

function Find-Gh {
    $cmd = Get-Command gh -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $paths = @(
        (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\gh.exe'),
        (Join-Path $env:ProgramFiles 'GitHub CLI\gh.exe')
    )
    $paths += Get-ChildItem (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages\GitHub.cli_*\bin\gh.exe') -ErrorAction SilentlyContinue | ForEach-Object FullName
    foreach ($p in $paths) { if ($p -and (Test-Path $p)) { return $p } }
    return $null
}

# ── preflight ─────────────────────────────────────────────────────────────
Step "Checking"
if ($Version -notmatch '^\d+\.\d+\.\d+$') { Fail "Version must look like 1.0.1 (got '$Version')" }
$Tag = "v$Version"

$gh = Find-Gh
if (-not $gh) { Fail 'GitHub CLI not found. Install it: winget install GitHub.cli' }
& $gh auth status *> $null
if ($LASTEXITCODE -ne 0) { Fail 'GitHub CLI is not signed in. Run: gh auth login' }
if (-not (Test-Path (Join-Path $Root '.git'))) { Fail "$Root is not a git repository" }
if (-not (Test-Path $Python)) { Fail "venv not found ($Python)" }

$branch = (git rev-parse --abbrev-ref HEAD).Trim()
if ($branch -ne 'main') { Fail "Releases are made from main (you are on '$branch')" }
$origin = (git remote get-url origin).Trim()
if ($origin -notmatch 'ftBlackdaddy/Deep-Live(\.git)?/?$') { Fail "origin points at $origin" }
git fetch origin --tags --quiet
Check 'git fetch'
if (git tag -l $Tag) { Fail "Tag $Tag already exists. Pick a higher version." }

$latest = (& $gh api "repos/$Repo/releases/latest" --jq .tag_name 2>$null)
if ($LASTEXITCODE -eq 0 -and $latest) {
    $latestVersion = $latest.Trim().TrimStart('v')
    if ([version]$Version -le [version]$latestVersion) { Fail "Version $Version is not higher than the latest release ($latest)" }
    Write-Host "Latest release: $latest -> new: $Tag"
} else {
    $latest = $null
    Write-Host "No release yet; $Tag will be the first."
}
$lastTag = (git describe --tags --abbrev=0 2>$null)
if ($LASTEXITCODE -ne 0) { $lastTag = $null }

# ── release notes ─────────────────────────────────────────────────────────
if ($NotesFile) {
    $NotesText = [IO.File]::ReadAllText((Resolve-Path $NotesFile))
} elseif ($Notes) {
    $NotesText = $Notes
} else {
    $range = if ($lastTag) { "$lastTag..HEAD" } else { 'HEAD' }
    $subjects = git log $range --pretty=format:'- %s' 2>$null | Where-Object { $_ -notmatch '^- Release v' }
    $NotesText = if ($subjects) { ($subjects -join "`n") } else { 'Maintenance release.' }
}
$NotesText = $NotesText.Trim()

# ── tests ─────────────────────────────────────────────────────────────────
if (-not $SkipTests) {
    Step 'Running tests'
    & $Python -m compileall -q run.py launcher.pyw modules installer
    Check 'compileall'
    $env:QT_QPA_PLATFORM = 'offscreen'
    $testOutput = @(& $Python -m unittest discover -s tests -q 2>&1 | ForEach-Object { "$_" })
    Remove-Item Env:QT_QPA_PLATFORM
    $testOutput | Select-Object -Last 6 | ForEach-Object { Write-Host $_ }
    # Judge by unittest's summary line: test_launcher's Qt objects can crash
    # the interpreter during shutdown, after all tests have passed.
    $passed = ($testOutput | Where-Object { $_ -match '^OK( \(.*\))?$' }).Count -gt 0
    $failed = ($testOutput | Where-Object { $_ -match '^FAILED \(' }).Count -gt 0
    if (-not $passed -or $failed) { Fail 'Unit tests failed (see output above)' }
}

# ── dependency pins ───────────────────────────────────────────────────────
if (-not $RefreshConstraints -and $lastTag) {
    git diff --quiet $lastTag -- requirements.txt installer/requirements-windows.txt
    if ($LASTEXITCODE -ne 0) { $RefreshConstraints = $true }
}
if ($RefreshConstraints) {
    Step 'Refreshing installer\constraints.txt from venv'
    $frozen = & $Python -m pip freeze --exclude pip --all | Where-Object { $_ -notmatch '^(setuptools|wheel)==' }
    Check 'pip freeze'
    $header = "# Exact package versions the Windows installer uses (pip -c). Generated from`n# the tested dev venv by tools/release.ps1 -RefreshConstraints; edit with care.`n"
    [IO.File]::WriteAllText((Join-Path $Root 'installer\constraints.txt'), $header + ($frozen -join "`n") + "`n", $Utf8)
}

# ── confirm ───────────────────────────────────────────────────────────────
$changes = @(git status --porcelain)
Step "Ready to publish $Tag to github.com/$Repo"
Write-Host "Changed files to commit: $($changes.Count)"
Write-Host "Release notes:`n$NotesText`n"
if (-not $Yes) {
    $answer = Read-Host 'Publish? This is public. [y/N]'
    if ($answer -notmatch '^(y|yes)$') { Fail 'Cancelled' }
}

# ── version + build ───────────────────────────────────────────────────────
$originalMetadata = [IO.File]::ReadAllText($MetadataPath)
$newMetadata = [regex]::Replace($originalMetadata, "(?m)^version\s*=\s*['""][^'""]*['""]", "version = '$Version'")
[IO.File]::WriteAllText($MetadataPath, $newMetadata, $Utf8)

Step 'Building the installer'
$buildArgs = @{ Version = $Version }
if ($BuildDir) { $buildArgs.BuildDir = $BuildDir; $buildArgs.OutDir = Join-Path $BuildDir 'dist' }
try {
    $exe = & (Join-Path $Root 'installer\build.ps1') @buildArgs | Select-Object -Last 1
} catch {
    [IO.File]::WriteAllText($MetadataPath, $originalMetadata, $Utf8)
    Fail "Build failed: $_"
}
if (-not $exe -or -not (Test-Path $exe)) {
    [IO.File]::WriteAllText($MetadataPath, $originalMetadata, $Utf8)
    Fail 'Build produced no installer'
}

# ── commit, tag, push ─────────────────────────────────────────────────────
Step 'Committing and pushing'
git add -A
Check 'git add'
git diff --cached --quiet
if ($LASTEXITCODE -ne 0) {
    git commit -q -m "Release $Tag"
    Check 'git commit'
}
git tag -a $Tag -m "Deep-Live-Cam $Version"
Check 'git tag'
git push origin main
Check 'git push'
git push origin $Tag
Check 'git push tag'

# ── GitHub release ────────────────────────────────────────────────────────
Step 'Creating the GitHub release'
$notesPath = Join-Path ([IO.Path]::GetTempPath()) "dlc-release-$Version.md"
[IO.File]::WriteAllText($notesPath, $NotesText + "`n", $Utf8)
& $gh release create $Tag $exe --repo $Repo --title "Deep-Live-Cam $Version" --notes-file $notesPath --latest --verify-tag
if ($LASTEXITCODE -ne 0) {
    Fail "The tag is pushed but creating the release failed. Retry with:`n  gh release create $Tag `"$exe`" --repo $Repo --title `"Deep-Live-Cam $Version`" --notes-file `"$notesPath`" --latest"
}
Remove-Item $notesPath -ErrorAction SilentlyContinue

# ── verify ────────────────────────────────────────────────────────────────
Step 'Verifying'
$check = (@(& $gh api "repos/$Repo/releases/latest" --jq '.tag_name, .assets[].name' 2>$null) -join ' ')
$expectedAsset = Split-Path $exe -Leaf
if ($check -notmatch [regex]::Escape($Tag) -or $check -notmatch [regex]::Escape($expectedAsset)) {
    Fail "GitHub's latest release doesn't look right: $check"
}
Write-Host "Latest release: $check" -ForegroundColor Green
Write-Host "https://github.com/$Repo/releases/tag/$Tag"
Write-Host "Installed copies will offer this update the next time they start." -ForegroundColor Green
