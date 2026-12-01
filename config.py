"""Shared musical defaults and scale helpers."""
from pathlib import Path
import os
import sys

APP_DIR = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
# Installed program files are read-only; source launches retain their local logs.
DATA_DIR = (Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local'))
            / 'Vinyl Studio') if getattr(sys, 'frozen', False) else APP_DIR
LOG_DIR = DATA_DIR / "logs"
NOTES = ("C", "D", "E", "F", "G", "A", "B")
MAJOR_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
DEFAULT_BPM = 100
DEFAULT_CONTINUATION = 1.0


def model_checkpoint(filename, app_dir=APP_DIR):
    """Use distributed inference weights, with legacy local paths supported."""
    compact = app_dir / 'models' / 'runtime' / filename
    return compact if compact.exists() else app_dir / 'models' / filename


def note_to_midi(name: str, octave: int = 4) -> int:
    """Convert a natural note name to MIDI pitch (C4 = 60)."""
    semitones = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    return 12 * (octave + 1) + semitones[name.upper()]


def midi_to_frequency(pitch: int) -> int:
    """Convert MIDI pitch to the nearest whole-number frequency in Hz."""
    return round(440 * (2 ** ((pitch - 69) / 12)))
