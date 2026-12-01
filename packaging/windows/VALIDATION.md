# Vinyl Studio v1.0.0 Windows validation

Validation date: 1 December 2026. This record distinguishes observed behavior from untested targets.

## Environment and build

- Windows 11 Pro x64, version 10.0.26200; physical desktop 2560 × 1600 at 150% (144 DPI).
- Python 3.14.7, Tcl/Tk 9.0.4, CPU-only PyTorch 2.15.0+cpu, NumPy 2.5.3, Mido 1.3.3.
- PyInstaller 6.22.3 one-directory build; Inno Setup 7.1.1 installer, per user, without elevation.
- Exact Python package versions: `build-lock.txt`. No GPU runtime is required.
- One PyInstaller build. The initial Inno 6.7.4 compilation failed on a deeply nested PyTorch license path;
  Inno 7 was selected for long-path support. All third-party license files remain bundled.
- Unsigned application and installer. No signing certificate was provided.

## Automated and interactive checks

- Five release unit tests passed: frozen startup bypass, resource/data separation, working-directory
  independence, scaled canvas hit coordinates, and proportional whole-layout resizing without drift.
- Source and frozen executable smoke tests passed using real bundled models, with no Tk callback errors.
- Tests exercised note selection; baseline and experimental generation; tempo, duration and temperature;
  playback scheduling, pause/resume, seek and stop; regenerate and undo; circular and timeline views;
  MIDI export and reparse; session export, restore and autosave; preference saving; model switching;
  LoRA GUI browse/apply, inference and disable; window resizing, maximizing/restoring; clean shutdown.
- LoRA validation used a newly constructed **zero adapter**, without training or changing base weights.
  It validates loading/inference compatibility, not musical style improvement.
- File dialogs were supplied test paths by the smoke harness; actual file export and import code ran.
- Socket connections were blocked in-process during smoke tests. Physical network disconnection was
  not performed. Windows MIDI opened successfully; audible output quality was not assessed.
- The normal executable was separately opened and operated through the Windows UI. Note input generated
  a phrase; the circular view, timeline, smaller window and maximized layout were visually inspected.
  Screenshots are retained locally under `release/gui-150-*.png`.
- The complete local historical test suite ran 69 tests with three errors in obsolete launcher subtests
  (`--classic`, `--modern`, `--studio`) and one CUDA-only skip. The current launcher did not expose those
  flags before packaging. These ignored research-era tests were preserved; no all-tests-passed claim is made.
  The isolated minimal environment also lacked optional research dependencies; the full run used the host
  environment. Logs are retained under `release/`.

## Display validation

The compiled manifest was extracted and checked for `PerMonitorV2, PerMonitor`; runtime Windows API
reported per-monitor awareness (2), agreeing with `configure_windows_dpi`. No bitmap-stretching fallback
was introduced. Existing `display_config.py` was reused unchanged.

| Check | Result and scope |
| --- | --- |
| Actual Windows 150% | Passed on the available 2560 × 1600 desktop |
| 100%, 125%, 150%, 175%, 200%, 225%, 250% coordinate factors | Automated canvas and whole-layout tests passed; simulated, not physical Windows DPI tests |
| Window client sizes 1280 × 668, 1366 × 768, 1920 × 1080, 1920 × 1200, 2560 × 1440 | Applied and measured at the current desktop DPI; circular geometry and transport bounds passed |
| Requested 2560 × 1600 | Windows capped the client height at 1570; full requested size unverified |
| Requested 3840 × 2160 | Windows capped the client at 2564 × 1570; 4K unverified |
| Physical 200% and other physical DPI settings | Unavailable in this run; not simulated through system-setting changes |
| Moving between monitors with different DPI | Not available; unverified |

The current design shrinks typography with the entire layout at small window sizes. For larger text,
maximize the application. This record does not claim uniform readability at every resolution/DPI combination.

## Model integrity

Both bundled files are byte-identical to the original Git versions and workspace files:

| File | SHA-256 |
| --- | --- |
| `best_model_3x512.pt` | `99b1d17aa3e60bf80ae27b6fadcc8686c5e17159ebac35de185a23d1040102b0` |
| `best_model_4x768.pt` | `0e5941dc1002e7c722a0d3ddeee611139573720ab27a6a78db5dab97f6f4bab6` |

## Installation validation

The final installer installed successfully into a separate directory containing spaces (exit 0).
Start Menu and optional desktop shortcuts and standard uninstall registration were verified.
The installed executable passed the complete smoke test from an unrelated working directory with
Python and build tools removed from PATH and socket connections blocked in-process.
Uninstallation succeeded (exit 0), removing the executable, shortcuts and uninstall registration.
No Tk callback errors were reported by the installed application.

Installer: `VinylStudio-Setup-v1.0.0-x64.exe`, 217,458,260 bytes (207.38 MiB).
SHA-256: `5d2179a3a87a325ab5ab05b51f6bb9cdd49c990252b4e3863b669db4b27dfa08`.
Local evidence: `release/install-validation.json`, `release/install-test-*/installed-smoke.json`,
`release/frozen-smoke.json`, `release/model-integrity.json`, and `release/embedded.manifest`.

## Unverified environments

No clean Windows VM without Python, Windows 10 machine, ARM64 machine, or second physical monitor was
available. Removing Python from PATH tests runtime independence but is not equivalent to a clean OS.
CI configuration is provided; its execution status must be checked separately from local results.
