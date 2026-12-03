# Releasing an update

Every GitHub release on [ftBlackdaddy/Deep-Live](https://github.com/ftBlackdaddy/Deep-Live/releases)
carries the Windows installer, `DeepLiveCam-Setup-<version>.exe`. Installed
copies check the latest release a few seconds after they start. When it is
newer than their own version they show **Update to vX.Y.Z** in the header and
a dialog with the release notes. **Update now** downloads the installer,
verifies its SHA-256 against GitHub, closes the app, installs over it and
starts the new version. Faces, settings and models are kept.

## Publish a new version

With Claude Code, type:

```
/release 1.0.1
```

Claude reviews what changed, writes the release notes, asks you to confirm,
then runs the release script. To run it yourself:

```powershell
.\tools\release.ps1 1.0.1 -Notes "- Fixed the mouth mask flicker" -BuildDir D:\DeepLiveCam-build
```

The script stops before pushing anything if a check, a test or the build
fails. Here's what it does:

1. Checks that the GitHub CLI is signed in, you are on `main`, the tag is new,
   and the version is higher than the latest release.
2. Compiles everything and runs `tests/`.
3. If `requirements.txt` changed since the last release, it re-pins
   `installer/constraints.txt` from your `venv` (or pass `-RefreshConstraints`).
4. Writes the version into `modules/metadata.py` and builds the installer.
5. Commits all changes as `Release vX.Y.Z`, tags, pushes, and creates the
   GitHub release with the installer attached.
6. Confirms GitHub reports it as the latest release.

Use a higher number every time (`1.0.1`, `1.0.2`, `1.1.0` ...). The app only
offers an update when the release's version is higher than its own.

## One-time setup on a new PC

- GitHub CLI: `winget install GitHub.cli`, then `gh auth login` and `gh auth setup-git`
- Inno Setup 6 (`build.ps1` installs it with winget if it's missing)
- Python 3.12 and the dev `venv` (run `Start Deep-Live-Cam.bat` once)

## How it fits together

| Piece | What it does |
| --- | --- |
| `installer/DeepLiveCam.iss` | Inno Setup script. Per-user install (no admin) with a private Python 3.12 in `runtime\python` |
| `installer/setup_runtime.py` | Runs at the end of setup: creates `venv`, installs the pinned libraries (~2.3 GB), ffmpeg and the models. Skips what's already there, so updates are quick |
| `installer/requirements-windows.txt`, `constraints.txt` | What gets installed, pinned to the versions tested in the dev venv |
| `installer/wheels/` | Prebuilt wheels for packages PyPI only ships as source (`insightface`), so users don't need a C++ compiler |
| `installer/build.ps1` | Downloads the pinned Python, compiles the installer |
| `modules/updater.py`, `modules/ui_update.py` | Update check, verified download, and the in-app dialog |
| `tools/release.ps1` | The release script above |

### Testing an update without publishing

Serve a fake `releases/latest` document and point an installed copy at it:

```powershell
$env:DLC_UPDATE_URL = "http://127.0.0.1:8765/latest.json"
& "$env:LOCALAPPDATA\Programs\Deep-Live-Cam\venv\Scripts\pythonw.exe" "$env:LOCALAPPDATA\Programs\Deep-Live-Cam\launcher.pyw"
```

The JSON needs `tag_name` and an `assets` entry named
`DeepLiveCam-Setup-<version>.exe` with `size`, `browser_download_url` and
optionally `digest` (`sha256:<hex>`). Set `DLC_NO_UPDATE_CHECK=1` to turn the
check off.

### Changing dependencies

Edit `requirements.txt`, install the change into your dev `venv` and test.
The next `/release` re-pins `installer/constraints.txt` automatically. If a
new dependency only exists as a source package, build its wheel into
`installer/wheels/` (`venv\Scripts\python -m pip wheel <pkg>==<ver> --no-deps -w installer\wheels`).
