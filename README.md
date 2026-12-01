# Vinyl Studio

A desktop app for human-AI music co-creation. Choose a note and hear a trained LSTM generate a short continuation. Replay, regenerate and export your composition as MIDI.

![Vinyl Studio desktop interface with musical cue controls, vinyl-inspired composition view, and playback controls](UI.png)

## Windows download and installation

Get the installer and SHA-256 checksum from [GitHub Releases](https://github.com/parvghai/AI_and_arts/releases).
For v1.0.0, download `VinylStudio-Setup-v1.0.0-x64.exe`, run it, and follow the setup wizard.
Launch **Vinyl Studio** from the Start Menu or the optional desktop shortcut.
Uninstall through Windows Settings → Apps. Saved sessions are retained separately.

The installer includes Python, Tcl/Tk, CPU PyTorch, NumPy, Mido, and both trained models.
No Python installation, terminal, pip, GPU, account, or additional model download is needed.
Generation and playback run locally and require no network connection after installation.
Installation is per user and normally does not require administrator privileges.
The installer is **unsigned**; no code-signing certificate was available for this release.

Windows 10/11 x64 is the build target. See the [release validation record](packaging/windows/VALIDATION.md)
for the exact tested OS, limitations, and results; other Windows versions are not claimed as verified.
Allow approximately 1 GB of free storage and enough RAM for the bundled models.
Installed preferences and sessions are stored under `%LOCALAPPDATA%\Vinyl Studio\logs`.

The interface scales controls, spacing, fonts, and vinyl drawings together as the window changes size.
The executable declares Per-Monitor V2 DPI awareness, matching the existing application setup.
Physical DPI validation and simulated scale checks are listed separately in the validation record;
passing simulated 100–250% coordinate tests does not establish physical support at every scaling setting.

## Run from source (developers)

Use **Windows 10 or 11 with 64-bit Python 3.11 or newer**, including Tcl/Tk. Python from python.org includes Tcl/Tk in its standard Windows installation.

Clone this repository, open its folder, and run:

```powershell
python main.py
```

You can also double-click `main.py` when Windows associates `.py` files with Python.

On the first launch, a setup window automatically installs PyTorch and MIDI support into a private `.venv` folder if your current Python needs them. Keep an internet connection available until setup finishes. Later launches work offline. If setup is interrupted, run `main.py` again to retry. Details are saved in the local `setup.log`.

Both trained models are included in `models/runtime/` (about 96 MB combined). A GPU is optional. Playback uses the Windows MIDI synthesizer, with a local tone fallback.

## Use

- Click C, D, E, F, G, A or B to generate a phrase. The matching keyboard keys work too.
- Open **Generation Settings** to choose the model, response duration, tempo and temperature.
- Switch between circular and timeline views. Click a phrase card to replay it.
- Use **Regenerate**, **Undo**, playback controls and the seek bar to refine the composition.
- Export MIDI or a session log. **Restore session** opens a saved interaction log.

LoRA starts OFF. If you have a compatible adapter, enable LoRA, choose **Browse**, and apply its `.pt` file. Adapters are optional and are supplied separately. The compact models retain compatibility with adapters for their original training checkpoints.

## Included models

| Model | Architecture | Inference file |
| --- | --- | --- |
| Baseline | 3 LSTM layers, 512 hidden units | approximately 24 MB |
| Experimental | 4 LSTM layers, 768 hidden units | approximately 72 MB |

The inference files preserve every trained tensor and the model configuration. Optimizer and scheduler state used during training has been omitted. Random sampling means successive generated phrases can differ.

The models were trained using MIDI from the Artificial Audio Multitracks dataset. [Dataset record](https://doi.org/10.5281/zenodo.5794629)

This repository contains the application, its required Python modules, the inference models and dependency setup. Sessions, display preferences and setup files are created locally during use.

## Build the Windows installer

Use Windows x64, Python 3.14.7 with Tcl/Tk, and Inno Setup 7.1.1. The v1.0.0 build dependency
versions are recorded in `packaging/windows/build-lock.txt`.

```powershell
python -m venv .build-venv
.\.build-venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r packaging/windows/build-lock.txt
.\packaging\windows\build.ps1 -Python "$PWD\.build-venv\Scripts\python.exe"
.\packaging\windows\verify-install.ps1
```

Pass `-ISCC "C:\path\to\ISCC.exe"` if Inno Setup is installed elsewhere.
The build produces a one-directory app under `dist/VinylStudio`, then an installer and checksum under `release`.
The build script gates installer creation on the packaged smoke test. The installation verification script
performs a temporary installation and uninstall, exercising the installed binary with Python removed from PATH.
It uses the application's normal shortcut and uninstall registration, so run it on a build/test account
without an existing Vinyl Studio installation.
`.github/workflows/windows-release.yml` repeats these checks on Windows and publishes tag builds only
when a release does not already exist. Update version metadata before creating future version tags.
Pinned dependencies make the process repeatable; byte-for-byte identical binaries are not guaranteed.
