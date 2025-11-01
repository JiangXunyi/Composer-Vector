from music21 import converter
from music21 import midi as m21midi
from music21 import tempo as m21tempo
import argparse
import os
import glob
from pathlib import Path
# from tqdm import tqdm  # removed to avoid progress bar
# from midi2audio import FluidSynth  # not used; we call fluidsynth CLI directly
import subprocess
import sys
import shutil
import re
import copy
import logging
import warnings
import traceback  # NEW
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
# NEW: safe tqdm import
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# ----------------- Silence everything -----------------
# Silence python warnings (including music21 deprecations)
warnings.filterwarnings("ignore")
try:
    from music21.exceptions21 import Music21DeprecationWarning
    warnings.filterwarnings("ignore", category=Music21DeprecationWarning)
except Exception:
    pass
# Silence music21 logger
logging.getLogger("music21").setLevel(logging.CRITICAL)

# ----------------- Debug toggle (do not print unless True) -----------------
DEBUG = False
def dprint(msg: str):
    if DEBUG:
        print(f"[DEBUG] {msg}")

# ----------------- SoundFont -----------------
def detect_default_soundfont():
    candidates = [
        os.environ.get("SF2"),
        os.environ.get("SOUNDFONT"),
        os.path.expanduser("~/.fluidsynth/default_sound_font.sf2"),
        "/usr/share/sounds/sf2/FluidR3_GM.sf2",
        "/usr/share/soundfonts/FluidR3_GM.sf2",
        "/usr/local/share/soundfonts/FluidR3_GM.sf2",
        "/opt/homebrew/share/soundfonts/FluidR3_GM.sf2",
    ]
    for p in candidates:
        if p:
            p_expanded = os.path.expanduser(p)
            if os.path.exists(p_expanded):
                return p_expanded
    return None

# ----------------- ABC helpers -----------------
HEADER_KEYS = ("X:", "T:", "C:", "M:", "L:", "Q:", "K:")

def _strip_inline_comment(line: str) -> str:
    if line.lstrip().startswith("%%"):
        return line
    pos = line.find('%')
    return line if pos < 0 else line[:pos]

def _split_header_body(text: str):
    lines = text.splitlines()
    head, body = [], []
    found_k = False
    for ln in lines:
        if (not found_k) and ln.strip().startswith("K:"):
            found_k = True
            head.append(ln)
            continue
        if found_k:
            body.append(ln)
        else:
            head.append(ln)
    return head, body

def _ensure_header(abc_text: str, default_length="1/8", default_meter="4/4", default_key="C"):
    lines = [ln.rstrip("\n") for ln in abc_text.splitlines()]
    fixed = []
    saw_M = saw_L = saw_K = False
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("K:"):
            saw_K = True
            if not saw_M:
                fixed.append(f"M: {default_meter}")
            if not saw_L:
                fixed.append(f"L: {default_length}")
            fixed.append(ln)
            i += 1
            break
        if ln.strip().startswith("M:"):
            saw_M = True
        if ln.strip().startswith("L:"):
            saw_L = True
        fixed.append(ln)
        i += 1
    if not saw_K:
        if not saw_M:
            fixed.append(f"M: {default_meter}")
        if not saw_L:
            fixed.append(f"L: {default_length}")
        fixed.append(f"K: {default_key}")
    fixed.extend(lines[i:])
    return "\n".join(fixed) + "\n"

def _body_sanitize_minimal(body_lines, keep_all_voices=True):
    cleaned = []
    seen_voice = set()
    for raw in body_lines:
        ln = _strip_inline_comment(raw).rstrip()
        if not ln:
            continue
        if re.match(r'^\s*(X|T|C|M|L|Q|K)\s*:', ln, flags=re.IGNORECASE):
            continue
        m = re.match(r'^\s*V\s*:\s*(\S+)\s*$', ln, flags=re.IGNORECASE)
        if m:
            v = m.group(1)
            if keep_all_voices:
                if v in seen_voice:
                    continue
                seen_voice.add(v)
                cleaned.append(f"V:{v}")
            else:
                if "1" in seen_voice:
                    continue
                cleaned.append("V:1")
                seen_voice = {"1"}
            continue
        cleaned.append(ln)
    return cleaned if cleaned else body_lines

def _body_sanitize_strong(body_lines):
    cleaned = []
    for raw in body_lines:
        ln = _strip_inline_comment(raw).strip()
        if not ln:
            continue
        if re.match(r'^\s*(X|T|C|M|L|Q|K)\s*:', ln, flags=re.IGNORECASE):
            continue
        ln = re.sub(r'![^!]*!', '', ln)
        ln = re.sub(r'\b[nNsS]([/0-9]*)\b', r'z\1', ln)
        ln = re.sub(r'[^A-Ga-gz\|\:\[\]\(\)/0-9\'\,\^_\=\s]', '', ln)
        ln = re.sub(r'\s+', ' ', ln).strip()
        if ln.count('[') > ln.count(']'):
            ln += ']' * (ln.count('[') - ln.count(']'))
        elif ln.count(']') > ln.count('['):
            ln = ln.replace(']', '', ln.count(']') - ln.count('['))
        if not ln:
            continue
        if not re.search(r'(\|\]|\|\||\|:|:\||\|)\s*$', ln):
            ln += '|'
        cleaned.append(ln)
    if not cleaned:
        cleaned = ["V:1", "z4|"]
    return cleaned

def _assemble_text(header_text: str, body_lines):
    return header_text + "\n".join(body_lines) + ("\n" if not header_text.endswith("\n") else "")

def _make_variant(text: str, level: int, keep_all_voices=True):
    header_fixed = _ensure_header(text)
    head, body = _split_header_body(header_fixed)
    header_text = "\n".join(head) + ("\n" if not head or not head[-1].endswith("\n") else "")
    if level == 0:
        return header_fixed
    elif level == 1:
        body1 = _body_sanitize_minimal(body, keep_all_voices=keep_all_voices)
        return _assemble_text(header_text, body1)
    else:
        body2 = _body_sanitize_strong(body)
        return _assemble_text(header_text, body2)

# -------- Tempo / truncation helpers --------
def _extract_quarter_bpm_from_abc(abc_text: str):
    for ln in abc_text.splitlines():
        s = ln.strip()
        if not s.startswith("Q:"):
            continue
        m1 = re.match(r'^Q:\s*([0-9]+(?:\.[0-9]+)?)\s*$', s)
        if m1:
            return float(m1.group(1))
        m2 = re.match(r'^Q:\s*([0-9]+)\s*/\s*([0-9]+)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*$', s)
        if m2:
            num = int(m2.group(1)); den = int(m2.group(2)); tempo = float(m2.group(3))
            beat_unit_ql = 4.0 * num / den
            return tempo / beat_unit_ql if beat_unit_ql > 0 else None
    return None

def _get_quarter_bpm_from_stream(sc):
    try:
        for mm in sc.recurse().getElementsByClass(m21tempo.MetronomeMark):
            qbpm = mm.getQuarterBPM()
            if qbpm and qbpm > 0:
                return float(qbpm)
    except Exception:
        pass
    return None

def _truncate_score_by_quarter_length(sc_in, ql_limit: float):
    sc_out = sc_in.__class__()
    try:
        sc_out.metadata = copy.deepcopy(getattr(sc_in, "metadata", None))
    except Exception:
        pass

    parts = list(getattr(sc_in, "parts", []))
    if len(parts) == 0:
        parts = [sc_in.flatten()]  # avoid .flat warning

    for p in parts:
        p2 = p.__class__()
        try:
            for el in p.recurse().getElementsByClass(['TimeSignature', 'KeySignature', 'Instrument', 'Clef']):
                if float(el.offset) < ql_limit:
                    p2.insert(el.offset, copy.deepcopy(el))
        except Exception:
            pass
        try:
            for mm in p.recurse().getElementsByClass(m21tempo.MetronomeMark):
                if float(mm.offset) < ql_limit:
                    p2.insert(mm.offset, copy.deepcopy(mm))
        except Exception:
            pass
        try:
            for el in p.flatten().notesAndRests:
                off = float(el.offset)
                dur = float(el.quarterLength)
                if off >= ql_limit:
                    continue
                new_el = copy.deepcopy(el)
                if off + dur > ql_limit:
                    new_el.quarterLength = max(0.0, ql_limit - off)
                    if new_el.quarterLength == 0.0:
                        continue
                p2.insert(off, new_el)
        except Exception:
            pass
        sc_out.insert(0.0, p2)

    try:
        sc_out.makeMeasures(inPlace=True)
    except Exception:
        pass
    return sc_out

# NEW: limit parts to avoid exceeding MIDI channel count (15 melodic channels)
def _limit_parts_for_midi(sc_in, max_channels: int = 15):
    try:
        parts = list(getattr(sc_in, "parts", []))
        if not parts or len(parts) <= max_channels:
            return sc_in
        sc_out = sc_in.__class__()
        try:
            sc_out.metadata = copy.deepcopy(getattr(sc_in, "metadata", None))
        except Exception:
            pass
        for i, p in enumerate(parts):
            if i >= max_channels:
                break
            sc_out.insert(0.0, copy.deepcopy(p))
        try:
            sc_out.makeMeasures(inPlace=True)
        except Exception:
            pass
        dprint(f"Trimmed parts from {len(parts)} to {max_channels} to fit MIDI channels")
        return sc_out
    except Exception:
        return sc_in

# ----------------- Parse & Write -----------------
def _parse_from_text(abc_text: str):
    return converter.parseData(abc_text, format='abc')

def _write_midi(score_obj, midi_path: str) -> bool:
    try:
        out = score_obj.write('midi', fp=str(midi_path))
    except Exception:
        out = None
    if os.path.exists(midi_path) and os.path.getsize(midi_path) > 0:
        return True
    if out and os.path.exists(str(out)) and os.path.getsize(str(out)) > 0:
        if os.path.abspath(str(out)) != os.path.abspath(midi_path):
            shutil.copyfile(str(out), midi_path)
        return True
    try:
        mf = m21midi.translate.streamToMidiFile(score_obj)
        mf.open(midi_path, 'wb'); mf.write(); mf.close()
        return os.path.exists(midi_path) and os.path.getsize(midi_path) > 0
    except Exception:
        return False

def _export_musicxml(score_obj, xml_path: str) -> bool:
    try:
        out = score_obj.write('musicxml', fp=str(xml_path))
        if os.path.exists(xml_path) and os.path.getsize(xml_path) > 0:
            return True
        if out and os.path.exists(str(out)) and os.path.getsize(str(out)) > 0:
            if os.path.abspath(str(out)) != os.path.abspath(xml_path):
                shutil.copyfile(str(out), xml_path)
            return True
    except Exception:
        pass
    return False

# ----------------- Converters -----------------
def abc2midi_pipeline(abc_path: str, midi_path: str, keep_all_voices=True,
                      inject_q: bool = False, export_xml: bool = False,
                      max_midi_sec: int | None = 60,
                      max_midi_channels: int = 15):
    try:
        with open(abc_path, "r", encoding="utf-8") as f:
            original = f.read()
    except Exception:
        return False, "read abc failed"

    def maybe_inject_q(text: str):
        if not inject_q:
            return text
        if any(ln.strip().startswith("Q:") for ln in text.splitlines()):
            return text
        return _insert_q_after_k(text, "120")

    def _insert_q_after_k(text: str, q_val: str):
        out = []
        inserted = False
        for ln in text.splitlines():
            out.append(ln)
            if (not inserted) and ln.strip().startswith("K:"):
                out.append(f"Q:{q_val}")
                inserted = True
        if not inserted:
            out.append(f"Q:{q_val}")
        return "\n".join(out) + "\n"

    last_error = None
    levels = [0, 1, 2]
    for lv in levels:
        try:
            txt = _make_variant(original, level=lv, keep_all_voices=keep_all_voices)
            txt = maybe_inject_q(txt)
            sc = _parse_from_text(txt)

            if max_midi_sec is not None and max_midi_sec > 0:
                qbpm = _get_quarter_bpm_from_stream(sc)
                if qbpm is None:
                    qbpm = _extract_quarter_bpm_from_abc(txt)
                if qbpm is None:
                    qbpm = 120.0
                secs_per_quarter = 60.0 / float(qbpm)
                ql_limit = float(max_midi_sec) / secs_per_quarter
                sc = _truncate_score_by_quarter_length(sc, ql_limit)

            # NEW: cap parts so we do not exceed MIDI channels
            if max_midi_channels and max_midi_channels > 0:
                sc = _limit_parts_for_midi(sc, max_channels=int(max_midi_channels))

            ok = _write_midi(sc, midi_path)
            if not ok:
                last_error = f"MIDI export failed after variant level={lv}"
                try:
                    sc.makeMeasures(inPlace=True)
                    ok = _write_midi(sc, midi_path)
                except Exception as exc:
                    last_error = f"MIDI export retry failed (level={lv}): {exc}"
                    if DEBUG:
                        traceback.print_exc()
                    ok = False
            if not ok:
                continue

            if export_xml:
                xml_path = os.path.splitext(midi_path)[0] + ".musicxml"
                _export_musicxml(sc, xml_path)
            return True, None
        except Exception as exc:
            last_error = f"Variant level={lv} failed: {exc}"
            if DEBUG:
                traceback.print_exc()
            continue
    return False, last_error

# ---- Silent fluidsynth CLI render ----
def midi2wav_silent_cli(midi_path: str, wav_path: str, sample_rate: int = 22050, soundfont: str | None = None) -> bool:
    try:
        if not os.path.exists(midi_path) or os.path.getsize(midi_path) == 0:
            return False
        sf2 = soundfont or detect_default_soundfont()
        if sf2 is not None:
            sf2 = os.path.expanduser(sf2)
        if not sf2 or not os.path.exists(sf2):
            return False
        cmd = [
            "fluidsynth",
            "-ni",
            "-F", wav_path,
            "-r", str(sample_rate),
            sf2,
            midi_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.exists(wav_path) and os.path.getsize(wav_path) > 0
    except Exception:
        return False

def _ffmpeg_trim_wav_inplace(wav_path: str, max_sec: int) -> bool:
    try:
        tmp = wav_path + ".trim.tmp.wav"
        cmd = ["ffmpeg", "-y", "-t", str(max_sec), "-i", wav_path, "-acodec", "pcm_s16le", tmp]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            return False
        os.replace(tmp, wav_path)
        return True
    except Exception:
        return False

def wav2mp3_silent(wav_path: str, mp3_path: str, bitrate: str = "128k", max_sec: int = 60) -> bool:
    try:
        if not (os.path.exists(wav_path) and os.path.getsize(wav_path) > 0):
            return False
        cmd = ["ffmpeg", "-y", "-t", str(max_sec), "-i", wav_path, "-ab", bitrate, mp3_path]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
            try:
                os.remove(wav_path)
            except Exception:
                pass
            return True
        return False
    except Exception:
        return False

# ----------------- Worker Function for ProcessPool -----------------
def process_one_worker(abc_file: str,
                       sample_rate: int, bitrate: str, soundfont: str | None,
                       export_xml: bool, keep_all_voices: bool, inject_q: bool,
                       max_sec: int, max_channels: int, debug: bool = False) -> tuple[str, bool, str]:
    """
    Process a single ABC file in a separate process.
    Returns: (abc_file, success, status_message)
    """
    # Set debug flag for this process
    global DEBUG
    DEBUG = debug
    
    midi_path = str(Path(abc_file).with_suffix(".mid"))
    wav_path  = str(Path(abc_file).with_suffix(".wav"))
    mp3_path  = str(Path(abc_file).with_suffix(".mp3"))

    try:
        # Step 1: ABC to MIDI
        ok_midi, err_msg = abc2midi_pipeline(
            abc_file, midi_path,
            keep_all_voices=keep_all_voices,
            inject_q=inject_q,
            export_xml=export_xml,
            max_midi_sec=max_sec,
            max_midi_channels=max_channels,
        )
        if not ok_midi:
            return abc_file, False, f"MIDI conversion failed: {err_msg or 'unknown error'}"

        # Step 2: MIDI to WAV
        sf2 = os.path.expanduser(soundfont) if soundfont else None
        ok_wav = midi2wav_silent_cli(midi_path, wav_path, sample_rate, soundfont=sf2)
        if not ok_wav:
            return abc_file, False, "WAV conversion failed"

        # Step 3: Trim and convert to MP3
        _ffmpeg_trim_wav_inplace(wav_path, max_sec)
        ok_mp3 = wav2mp3_silent(wav_path, mp3_path, bitrate, max_sec=max_sec)

        # Success if MP3 worked or at least WAV exists
        if ok_mp3 or (os.path.exists(wav_path) and os.path.getsize(wav_path) > 0):
            return abc_file, True, "Success"
        else:
            return abc_file, False, "MP3 conversion failed"

    except Exception as e:
        return abc_file, False, f"Exception: {str(e)}"

# ----------------- Batch & CLI -----------------
def find_abc_files(run_dir: str):
    patterns = [os.path.join(run_dir, "**/*.abc"), os.path.join(run_dir, "**/*.mtf")]
    candidates = []
    for pattern in patterns:
        candidates.extend(sorted(glob.glob(pattern, recursive=True)))
    seen = set()
    ordered = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            ordered.append(path)
    file_groups = {}
    for abc_file in ordered:
        abc_dir = os.path.dirname(abc_file)
        file_groups.setdefault(abc_dir, []).append(abc_file)
    selected = []
    for files in file_groups.values():
        processed = [f for f in files if "raw" not in os.path.basename(f)]
        selected.extend(processed if processed else files)
    return selected

def check_dependencies():
    try:
        import music21  # noqa
    except Exception:
        return False
    # fluidsynth and ffmpeg are invoked via CLI; assume present if which() finds them
    if shutil.which("fluidsynth") is None:
        return False
    if shutil.which("ffmpeg") is None:
        return False
    return True

def main():
    global DEBUG
    parser = argparse.ArgumentParser(description="Convert ABC files to MIDI and audio (silent logs; 60s truncation)")
    parser.add_argument("--run_dir", help="Directory containing ABC files")
    parser.add_argument("--sample_rate", type=int, default=22050, help="Sample rate for audio conversion (default: 22050)")
    parser.add_argument("--bitrate", type=str, default="128k", help="MP3 bitrate (default: 128k)")
    parser.add_argument("--single_file", type=str, help="Process single ABC file instead of directory")
    parser.add_argument("--soundfont", type=str, help="Path to a .sf2 SoundFont (overrides auto-detect)")
    parser.add_argument("--export_xml", action="store_true", help="Export MusicXML from the SAME score")
    parser.add_argument("--keep_all_voices", action="store_true", default=True, help="Keep all V: voices (default: True)")
    parser.add_argument("--inject_q", action="store_true", help="Inject Q: tempo ONLY if missing (default: False)")
    parser.add_argument("--debug", action="store_true", help="Enable debug logs (will show messages)")
    parser.add_argument("--max_sec", type=int, default=60, help="Max duration (seconds) for MIDI and final audio (default: 60)")
    # NEW: limit number of parts to available MIDI channels
    parser.add_argument("--max_channels", type=int, default=15, help="Max melodic MIDI channels to use (default: 15)")
    # NEW: progress bars
    parser.add_argument("--progress", action="store_true", help="Show tqdm progress bars")
    # NEW: multiprocessing
    parser.add_argument("--threads", type=int, default=0, help="Number of processes for parallel processing (default: 0 = auto-detect, max 4)")
    args = parser.parse_args()
    DEBUG = bool(args.debug)

    if not args.single_file and not args.run_dir:
        # no noisy error prints — just exit
        return

    if not check_dependencies():
        # keep silent per requirement
        return

    # Determine number of processes (limit to 4 by default)
    if args.threads <= 0:
        num_workers = min(4, multiprocessing.cpu_count() or 2)
    else:
        num_workers = args.threads
    
    if args.single_file:
        if os.path.exists(args.single_file):
            _, success, msg = process_one_worker(
                args.single_file,
                args.sample_rate, args.bitrate, args.soundfont,
                args.export_xml, args.keep_all_voices, args.inject_q,
                args.max_sec, args.max_channels, args.debug
            )
            print("Success" if success else f"Error: {msg}")
        else:
            print("Error: File not found")
    else:
        abc_files = find_abc_files(args.run_dir)
        if not abc_files:
            print("No ABC files found")
            return
        
        print(f"Processing {len(abc_files)} ABC files using {num_workers} processes...")
        
        # Use ProcessPoolExecutor for parallel processing
        success_count = 0
        error_count = 0
        
        # Progress bar
        pbar = None
        if args.progress and tqdm is not None:
            pbar = tqdm(total=len(abc_files), desc="ABC->Audio", unit="file")
        
        # Lock for thread-safe printing (progress bar updates)
        print_lock = threading.Lock()
        
        try:
            # Use spawn context for better cross-platform compatibility
            mp_context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=num_workers, mp_context=mp_context) as executor:
                # Submit all tasks
                futures = [
                    executor.submit(
                        process_one_worker, abc_file,
                        args.sample_rate, args.bitrate, args.soundfont,
                        args.export_xml, args.keep_all_voices, args.inject_q,
                        args.max_sec, args.max_channels, args.debug
                    ) for abc_file in abc_files
                ]
                
                # Process completed tasks
                for future in as_completed(futures):
                    try:
                        file_path, success, msg = future.result()
                        
                        with print_lock:
                            if success:
                                success_count += 1
                                if args.debug:
                                    print(f"✓ {os.path.basename(file_path)}: {msg}")
                            else:
                                error_count += 1
                                if args.debug:
                                    print(f"✗ {os.path.basename(file_path)}: {msg}")
                            
                            if pbar:
                                pbar.update(1)
                                
                    except Exception as e:
                        with print_lock:
                            error_count += 1
                            if args.debug:
                                print(f"✗ Future exception: {str(e)}")
                            if pbar:
                                pbar.update(1)
        
        finally:
            if pbar:
                pbar.close()
        
        # Final summary
        total = success_count + error_count
        print(f"\nCompleted: {success_count}/{total} files successfully converted ({success_count/total*100:.1f}%)")
        if error_count > 0:
            print(f"Errors: {error_count} files failed")
        print(f"Used {num_workers} processes for processing")

if __name__ == "__main__":
    main()
