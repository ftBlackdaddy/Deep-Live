---
description: Publish a new Deep-Live-Cam version to GitHub (installer + in-app auto-update)
argument-hint: "[version, e.g. 1.0.1] [optional notes]"
---

Publish a new Deep-Live-Cam release to https://github.com/ftBlackdaddy/Deep-Live.
Installed copies offer every new release as an in-app update, so this is public:
follow the steps exactly. RELEASING.md describes the whole mechanism.

Arguments: `$ARGUMENTS`

1. **Version.** If the arguments start with a version (`X.Y.Z`), use it. Otherwise
   read the current version from `modules/metadata.py` and the latest release with
   `gh api repos/ftBlackdaddy/Deep-Live/releases/latest --jq .tag_name`, and propose
   the next patch version (minor if the changes add features). It must be higher
   than the latest release.

2. **What changed.** Find the last tag (`git describe --tags --abbrev=0`) and read
   `git log <tag>..HEAD`, `git status` and `git diff <tag> --stat` plus the
   diffs of the files that matter. Uncommitted changes are part of the release.
   Check that nothing private is about to be committed (logs, face_library.json,
   personal paths, tokens). `.gitignore` covers the usual ones.
   If the changes touch the live pipeline (models, sessions, CUDA graphs,
   threads, masks, `face_swapper.py`, the live worker in `ui.py`), run
   `venv\Scripts\python tools\check_footage.py` (the owner's recordings in
   `test-footage/`, ~10 min; run it in the background) and don't publish
   unless every line says OK. Report its lines in the confirmation.

3. **Release notes.** Write short, user-facing Markdown bullets: what users will
   notice, not file names. Include any extra text the user passed in the arguments.
   They appear on GitHub and in the app's update dialog. Save them to a temp file
   (e.g. in the scratchpad).

4. **Confirm.** Show the user the version, the notes and the list of files that
   will be committed, and ask them to confirm before publishing. Wait for a yes.

5. **Publish.** Run (it can take several minutes; run it in the background and
   wait for it to finish):

   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File tools\release.ps1 <version> -NotesFile <notes file> -BuildDir D:\DeepLiveCam-build -Yes
   ```

   Build files go to `D:\DeepLiveCam-build` to keep the build cache off C:. If the
   script stops, report its message. It pushes nothing until tests and the
   build have passed, and it prints a retry command if only the final
   release upload failed.

6. **Verify and report.** Confirm with
   `gh api repos/ftBlackdaddy/Deep-Live/releases/latest --jq '.tag_name, .assets[].name'`
   that the new tag is latest and `DeepLiveCam-Setup-<version>.exe` is attached.
   Give the user the release link and say that installed copies will offer the
   update the next time they start.
