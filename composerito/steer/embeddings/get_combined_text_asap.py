# -*- coding: utf-8 -*-
"""
ASAP Dataset ABC steering – sampling + prompt concatenation
Similar to get_combined_text.py but adapted for ASAP dataset structure.

Steps:
1) Load prompt_file.json
2) For each composer, find and sample ABC files from ASAP dataset
   - Files are located at: /deepfreeze/user_shares/xunyijiang/music/datasets/asap-dataset/.../xml_score.abc/xml_score.abc
   - Sample up to N ABC snippets per composer
   - Each snippet stores file_name, line_start, line_end, context (string)
   - Save to sample_abc_asap.json
3) Concatenate each composer's prompt with each sampled 'context' and save combined_prompts_asap.json
"""
import os, json, math, random, re, glob, pandas as pd
from typing import List, Dict, Tuple
from pathlib import Path
from collections import defaultdict

# ----------------------------
# 0) Configuration
# ----------------------------
ASAP_BASE_DIR = "/deepfreeze/user_shares/xunyijiang/music/datasets/asap-dataset"
PROMPT_JSON_PATH = "/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v4_prompt_context/composer_text_chatmusician.json"           # input
SAMPLE_JSON_PATH = "/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v4_prompt_context/sample_abc_asap.json"            # output (metadata + contexts)
COMBINED_JSON_PATH = "/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v4_prompt_context/combined_prompts_chatmusician_asap.json"    # output (prompt + context)

# Sampling hyperparameters
TARGET_SAMPLES_PER_COMPOSER = 50
WINDOW_LINES_DEFAULT = 500      # how many ABC lines per snippet block (adjust as needed)
SEED = 42

random.seed(SEED)

# ----------------------------
# 1) IO helpers
# ----------------------------
def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(obj: Dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def read_text_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().splitlines()

# ----------------------------
# 2) ABC parsing utilities (same as original)
# ----------------------------
ABC_HEADER_KEYS = ("X:", "T:", "C:", "M:", "L:", "K:", "Q:", "V:", "%%", "% ")

def split_header_body(lines: List[str]) -> Tuple[List[str], List[str]]:
    """
    Heuristic: header lines are at the top until the first 'music' line,
    or any line that contains bar '|' or note letters after 'K:' appears.
    We also treat lines starting with ABC header keys as header.
    """
    header = []
    body = []
    header_done = False
    for ln in lines:
        is_headerish = ln.startswith(ABC_HEADER_KEYS)
        looks_music = ("|" in ln) or bool(re.search(r"\b[ABCDEFGabcdefg][,']?", ln))
        if not header_done and is_headerish and not looks_music:
            header.append(ln)
            continue
        # Once we reach a likely music line, everything else is body
        header_done = True
        body.append(ln)
    return header, body

def get_music_line_indices(body_lines: List[str]) -> List[int]:
    """
    Return indices in body_lines that look like music (contain bar or note letters),
    skipping empty/comment-only lines.
    """
    idxs = []
    for i, ln in enumerate(body_lines):
        if not ln.strip():
            continue
        # ignore pure comments starting with %
        if ln.strip().startswith("%"):
            continue
        if ("|" in ln) or re.search(r"[ABCDEFGabcdefg]", ln):
            idxs.append(i)
    return idxs

def extract_window(body_lines: List[str], start_idx: int, window_lines: int) -> List[str]:
    """Return a contiguous window of lines from body_lines."""
    end_idx = min(start_idx + window_lines, len(body_lines))
    return body_lines[start_idx:end_idx]

def format_context(min_hdr: List[str], window_lines: List[str]) -> str:
    """
    Build the final context string:
    - minimal header
    - the chosen music lines
    """
    parts = []
    if min_hdr:
        parts.extend(min_hdr)
    parts.extend(window_lines)
    return "\n".join(parts).strip()

# ----------------------------
# 3) ASAP dataset file discovery
# ----------------------------
def find_asap_abc_files() -> List[Tuple[str, str, str]]:
    """
    Find all ABC files in the ASAP dataset.
    Returns list of (composer, piece_id, file_path) tuples.
    
    ASAP structure: /base/Composer/Genre/piece_folder/xml_score.abc/xml_score.abc
    """
    abc_files = []
    
    # Load metadata to get additional information
    metadata_path = os.path.join(ASAP_BASE_DIR, "metadata.csv")
    if os.path.exists(metadata_path):
        try:
            meta_data = pd.read_csv(metadata_path)
            print(f"Loaded metadata with {len(meta_data)} entries")
        except Exception as e:
            print(f"Warning: Could not load metadata: {e}")
            meta_data = None
    else:
        print("Warning: No metadata.csv found")
        meta_data = None
    
    # Search for xml_score.abc files
    pattern = os.path.join(ASAP_BASE_DIR, "**", "xml_score.abc", "xml_score.abc")
    print(f"Searching pattern: {pattern}")
    
    for file_path in glob.glob(pattern, recursive=True):
        # Extract composer and piece info from path
        path_parts = Path(file_path).parts
        
        # Find the part that contains the composer info
        # Path structure: .../asap-dataset/Composer/Genre/piece_folder/xml_score.abc/xml_score.abc
        composer = None
        piece_id = None
        
        # Look for asap-dataset in path and get composer from next level
        for i, part in enumerate(path_parts):
            if part == "asap-dataset" and i + 1 < len(path_parts):
                composer = path_parts[i + 1]
                # Get piece folder name (should be 3 levels down from composer)
                if i + 3 < len(path_parts):
                    piece_id = path_parts[i + 3]
                break
        
        if composer and piece_id:
            abc_files.append((composer, piece_id, file_path))
            
    print(f"Found {len(abc_files)} ABC files")
    
    # Group by composer for summary
    composer_counts = defaultdict(int)
    for composer, _, _ in abc_files:
        composer_counts[composer] += 1
    
    print("ABC files per composer:")
    for composer, count in sorted(composer_counts.items()):
        print(f"  {composer}: {count} files")
    
    return abc_files

# ----------------------------
# 4) Sampling logic (adapted for ASAP)
# ----------------------------
def choose_segments_from_file(file_path: str, segments_needed: int, window_lines: int = WINDOW_LINES_DEFAULT) -> List[Dict]:
    """
    Read ABC file, find music lines, and sample up to `segments_needed` windows.
    Returns a list of dicts: {file_name, line_start, line_end, context}
    """
    try:
        lines = read_text_lines(file_path)
    except Exception as e:
        print(f"    Error reading {file_path}: {e}")
        return []
    
    header, body = split_header_body(lines)
    music_idxs = get_music_line_indices(body)

    if not music_idxs:
        return []

    # Candidate start positions: ensure enough lines remain
    candidates = [i for i in music_idxs if i < len(body)]
    # If body is shorter than window, still return a single window from 0
    if not candidates:
        candidates = [0]

    # Spread sampling across the body: stratified picks
    segments = []
    if len(body) <= window_lines:
        win = extract_window(body, 0, window_lines)
        context = format_context(header, win)
        segments.append({
            "file_name": os.path.basename(file_path),
            "file_path": file_path,
            "line_start": 1,
            "line_end": len(win),
            "context": context
        })
        return segments[:segments_needed]

    # Create evenly spaced anchors to avoid overlapping too much
    step = max(1, (len(body) - window_lines) // max(1, segments_needed))
    starts = list(range(0, len(body) - window_lines + 1, step))
    # If too many anchors, sample
    if len(starts) > segments_needed:
        starts = random.sample(starts, segments_needed)

    for s in sorted(starts)[:segments_needed]:
        win = extract_window(body, s, window_lines)
        context = format_context(header, win)
        segments.append({
            "file_name": os.path.basename(file_path),
            "file_path": file_path,
            "line_start": s + 1,              # 1-based in original body
            "line_end": s + len(win),         # inclusive
            "context": context
        })
    return segments

def sample_for_composer_asap(composer: str, abc_files: List[Tuple[str, str, str]], target_n: int = TARGET_SAMPLES_PER_COMPOSER, window_lines: int = WINDOW_LINES_DEFAULT) -> List[Dict]:
    """
    For a composer, sample exactly target_n contexts from ASAP ABC files.
    Strategy:
    - If num_files >= target_n: pick target_n files randomly, 1 segment each.
    - Else: compute segments_per_file = ceil(target_n / num_files), extract that many per file,
            then trim to target_n.
    """
    # Filter files for this composer
    composer_files = [file_path for comp, piece_id, file_path in abc_files if comp == composer]
    
    if not composer_files:
        raise FileNotFoundError(f"No ABC files found for composer {composer} in ASAP dataset")

    outputs = []
    if len(composer_files) >= target_n:
        chosen = random.sample(composer_files, target_n)
        for fp in chosen:
            segs = choose_segments_from_file(fp, segments_needed=1, window_lines=window_lines)
            if segs:
                outputs.extend(segs[:1])
        # If some files produced no segments, keep trying others until we hit target_n
        if len(outputs) < target_n:
            remaining = [fp for fp in composer_files if fp not in chosen]
            for fp in remaining:
                if len(outputs) >= target_n:
                    break
                segs = choose_segments_from_file(fp, segments_needed=1, window_lines=window_lines)
                if segs:
                    outputs.extend(segs[:1])
        return outputs[:target_n]

    # Fewer files than needed
    segs_per = math.ceil(target_n / len(composer_files))
    for fp in composer_files:
        segs = choose_segments_from_file(fp, segments_needed=segs_per, window_lines=window_lines)
        outputs.extend(segs)
        if len(outputs) >= target_n:
            break
    # If still short (e.g., tiny files), cycle again randomly
    i = 0
    while len(outputs) < target_n and composer_files:
        fp = random.choice(composer_files)
        segs = choose_segments_from_file(fp, segments_needed=1, window_lines=window_lines)
        if segs:
            outputs.extend(segs[:1])
        i += 1
        if i > target_n * 3:  # safety stop
            break

    return outputs[:target_n]

# ----------------------------
# 5) Master orchestration functions
# ----------------------------
def build_sample_abc_json_asap(prompt_json_path: str = PROMPT_JSON_PATH,
                               target_n: int = TARGET_SAMPLES_PER_COMPOSER,
                               window_lines: int = WINDOW_LINES_DEFAULT,
                               out_path: str = SAMPLE_JSON_PATH) -> Dict[str, List[Dict]]:
    """
    Reads prompt_file.json to get composer keys.
    Samples contexts per composer from ASAP dataset.
    Saves to sample_abc_asap.json and returns the dict.
    """
    prompts = load_json(prompt_json_path)
    composers = list(prompts.keys())
    
    # Find all ASAP ABC files
    abc_files = find_asap_abc_files()
    
    # Get list of available composers in ASAP
    asap_composers = list(set(comp for comp, _, _ in abc_files))
    print(f"Available composers in ASAP: {sorted(asap_composers)}")
    print(f"Requested composers: {sorted(composers)}")
    
    # Find intersection
    available_composers = [comp for comp in composers if comp in asap_composers]
    missing_composers = [comp for comp in composers if comp not in asap_composers]
    
    print(f"Will process {len(available_composers)} composers: {available_composers}")
    if missing_composers:
        print(f"Missing composers (not in ASAP): {missing_composers}")
    
    result = {}
    for comp in available_composers:
        try:
            samples = sample_for_composer_asap(comp, abc_files, target_n=target_n, window_lines=window_lines)
        except Exception as e:
            print(f"[WARN] {comp}: {e}")
            samples = []
        result[comp] = samples
        print(f"[INFO] {comp}: {len(samples)} samples")
    
    # Add empty entries for missing composers
    for comp in missing_composers:
        result[comp] = []
        print(f"[INFO] {comp}: 0 samples (not available in ASAP)")
    
    save_json(result, out_path)
    print(f"[OK] Wrote {out_path}")
    return result

def concat_prompts_with_contexts_asap(prompt_json_path: str = PROMPT_JSON_PATH,
                                      samples_json_path: str = SAMPLE_JSON_PATH,
                                      out_path: str = COMBINED_JSON_PATH) -> Dict[str, List[str]]:
    """
    Load prompt_file.json and sample_abc_asap.json, produce a dict:
      { "Bach": ["<prompt>\n<context>", ... (N entries)] , ... }
    We take a random prompt string for each composer (if multiple available).
    """
    prompts = load_json(prompt_json_path)
    samples = load_json(samples_json_path)

    combined = {}
    for comp, plist in prompts.items():
        if isinstance(plist, list) and len(plist) > 0:
            base_prompt = random.choice(plist)
        else:
            base_prompt = ""
        comp_samples = samples.get(comp, [])
        merged = []
        for s in comp_samples:
            ctx = s.get("context", "").strip()
            merged.append(f"{base_prompt}{ctx}")
        combined[comp] = merged
        print(f"[INFO] {comp}: {len(merged)} combined samples")
    save_json(combined, out_path)
    print(f"[OK] Wrote {out_path}")
    return combined

if __name__ == "__main__": 
    print("=== ASAP Dataset ABC Text Generation ===")
    
    try:
        # Step A: build sample_abc_asap.json
        samples_dict = build_sample_abc_json_asap(
            prompt_json_path=PROMPT_JSON_PATH,
            target_n=TARGET_SAMPLES_PER_COMPOSER,
            window_lines=WINDOW_LINES_DEFAULT,
            out_path=SAMPLE_JSON_PATH
        )
        print(f"Step A completed. Sampled for {len(samples_dict)} composers.")
    except Exception as e:
        print(f"[ERROR] Step A failed: {e}")
        import traceback
        traceback.print_exc()

    try:
        # Step B: merge with prompt_file.json -> combined_prompts_asap.json
        combined = concat_prompts_with_contexts_asap(
            prompt_json_path=PROMPT_JSON_PATH,
            samples_json_path=SAMPLE_JSON_PATH,
            out_path=COMBINED_JSON_PATH
        )
        print(f"Step B completed. Combined prompts for {len(combined)} composers.")
    except Exception as e:
        print(f"[ERROR] Step B failed: {e}")
        import traceback
        traceback.print_exc()

    print("\n=== Summary ===")
    print(f"ASAP base directory: {ASAP_BASE_DIR}")
    print(f"Sample output: {SAMPLE_JSON_PATH}")
    print(f"Combined output: {COMBINED_JSON_PATH}")
    print("Ready for embedding extraction.")