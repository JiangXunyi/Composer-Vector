#!/usr/bin/env python3
"""
Batch-convert MusicXML to MIDI and WAV (same folder as each score).

Usage:
  python xml2audio_batch.py --root /path/to/scores --sf2 /path/to/soundfont.sf2
  # Optional flags:
  #   --pattern "*.xml"        # only .xml files (default scans .xml/.musicxml/.mxl)
  #   --overwrite              # re-render even if outputs exist
  #   --sr 44100               # output WAV sample rate

Dependencies:
  pip install music21 midi2audio tqdm
System:
  macOS: brew install fluid-synth
  Ubuntu: sudo apt-get install fluidsynth
"""

import argparse
from pathlib import Path
import sys
import shutil
from typing import List
from music21 import converter
from midi2audio import FluidSynth

# ---------- Helpers ----------

def find_scores(root: Path, pattern: str | None) -> List[Path]:
    if pattern:
        return sorted(root.rglob(pattern))
    # Default: scan common MusicXML extensions
    exts = {".xml", ".musicxml", ".mxl"}
    return sorted([p for p in root.rglob("*") if p.suffix.lower() in exts])

def xml_to_midi(xml_path: Path, midi_out: Path) -> None:
    s = converter.parse(str(xml_path))
    midi_out.parent.mkdir(parents=True, exist_ok=True)
    s.write("midi", fp=str(midi_out))

def midi_to_wav(midi_path: Path, wav_out: Path, sf2_path: Path, sample_rate: int) -> None:
    fs = FluidSynth(sound_font=str(sf2_path), sample_rate=sample_rate)
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    fs.midi_to_audio(str(midi_path), str(wav_out))

def convert_one(xml_path: Path, sf2_path: Path, overwrite: bool, sample_rate: int) -> tuple[Path, Path]:
    stem = xml_path.with_suffix("")  # drop only the last suffix
    midi_out = stem.with_suffix(".mid")
    wav_out = stem.with_suffix(".wav")

    # MIDI
    if overwrite or not midi_out.exists():
        xml_to_midi(xml_path, midi_out)

    # WAV
    if overwrite or not wav_out.exists():
        midi_to_wav(midi_out, wav_out, sf2_path, sample_rate)

    return midi_out, wav_out

def check_fluidsynth_available() -> bool:
    # midi2audio wraps FluidSynth, but we also check the binary presence to help users.
    return shutil.which("fluidsynth") is not None

# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser(description="Convert MusicXML to MIDI and WAV in-place.")
    ap.add_argument("--root", required=True, type=Path, help="Root folder containing MusicXML files.")
    ap.add_argument("--sf2", required=True, type=Path, help="Path to a .sf2 SoundFont.")
    ap.add_argument("--pattern", type=str, default=None, help='Optional glob (e.g., "*.xml").')
    ap.add_argument("--overwrite", action="store_true", help="Re-create outputs even if they exist.")
    ap.add_argument("--sr", type=int, default=44100, help="WAV sample rate (e.g., 44100 or 48000).")
    args = ap.parse_args()

    if not args.root.exists():
        print(f"[error] --root not found: {args.root}", file=sys.stderr)
        sys.exit(1)
    if not args.sf2.exists():
        print(f"[error] --sf2 not found: {args.sf2}", file=sys.stderr)
        sys.exit(1)
    if not check_fluidsynth_available():
        print("[warning] 'fluidsynth' binary not found in PATH. "
              "Install it (e.g., 'brew install fluid-synth' or 'sudo apt-get install fluidsynth').",
              file=sys.stderr)

    files = find_scores(args.root, args.pattern)
    if not files:
        print("[info] No MusicXML files found. "
              "Use --pattern to narrow search or check extensions (.xml/.musicxml/.mxl).")
        return

    try:
        from tqdm import tqdm
        iterator = tqdm(files, desc="Converting")
    except Exception:
        iterator = files

    ok, fail = 0, 0
    for f in iterator:
        try:
            midi_out, wav_out = convert_one(f, args.sf2, args.overwrite, args.sr)
            ok += 1
        except Exception as e:
            fail += 1
            print(f"[fail] {f}: {e}", file=sys.stderr)

    print(f"[done] Success: {ok}, Failed: {fail}")

if __name__ == "__main__":
    main()
