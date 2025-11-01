# -*- coding: utf-8 -*-
"""
ABC steering – sampling + prompt concatenation notebook skeleton
Steps:
1) Load prompt_file.json
2) For each composer, sample up to 100 ABC snippets from /deepfreeze/.../composer_data/{composer}/
   - If files < 100, cut multiple snippets per file to reach exactly 100
   - Each snippet stores file_name, line_start, line_end, context (string)
   - Save to sample_abc.json
3) Concatenate each composer's prompt with each sampled 'context' and save combined_prompts.json

Notes:
- The code is modular: each step is a function.
- It assumes ABC files are UTF-8 (fallback to 'ignore' on decoding errors).
- "Context" includes minimal header (M:/L:/K:) if available + the sampled lines block.
"""
import os, json, math, random, re
from typing import List, Dict, Tuple

# ----------------------------
# 0) Configuration
# ----------------------------
BASE_DIR = "/deepfreeze/xunyijiang/data/musicdata/midi-classical-music/composer_data"
PROMPT_JSON_PATH = "/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v3_prompt_context/composer_text_notagen.json"           # input
SAMPLE_JSON_PATH = "/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v3_prompt_context/sample_abc.json"            # output (metadata + contexts)
COMBINED_JSON_PATH = "/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v3_prompt_context/combined_prompts_notagen.json"    # output (prompt + context)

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
# 2) ABC parsing utilities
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
# 3) Sampling logic
# ----------------------------
def choose_segments_from_file(file_path: str, segments_needed: int, window_lines: int = WINDOW_LINES_DEFAULT) -> List[Dict]:
    """
    Read ABC file, find music lines, and sample up to `segments_needed` windows.
    Returns a list of dicts: {file_name, line_start, line_end, context}
    """
    lines = read_text_lines(file_path)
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
    used_starts = set()
    if len(body) <= window_lines:
        win = extract_window(body, 0, window_lines)
        context = format_context(header, win)
        segments.append({
            "file_name": os.path.basename(file_path),
            "line_start": 1,  # 1-based within the final context is not meaningful; we store body indices instead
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
            "line_start": s + 1,              # 1-based in original body
            "line_end": s + len(win),         # inclusive
            "context": context
        })
    return segments

def sample_for_composer(composer: str, base_dir: str = BASE_DIR, target_n: int = TARGET_SAMPLES_PER_COMPOSER, window_lines: int = WINDOW_LINES_DEFAULT) -> List[Dict]:
    """
    For a composer directory, sample exactly target_n contexts.
    Strategy:
    - If num_files >= target_n: pick target_n files randomly, 1 segment each.
    - Else: compute segments_per_file = ceil(target_n / num_files), extract that many per file,
            then trim to target_n.
    """
    comp_dir = os.path.join(base_dir, composer)
    if not os.path.isdir(comp_dir):
        raise FileNotFoundError(f"Composer dir not found: {comp_dir}")

    # Gather .abc files (you can broaden if needed)
    files = []
    for root, _, fnames in os.walk(comp_dir):
        for fn in fnames:
            if fn.lower().endswith(".abc"):
                files.append(os.path.join(root, fn))
    files = sorted(files)

    if not files:
        raise FileNotFoundError(f"No .abc files found for composer {composer} in {comp_dir}")

    outputs = []
    if len(files) >= target_n:
        chosen = random.sample(files, target_n)
        for fp in chosen:
            segs = choose_segments_from_file(fp, segments_needed=1, window_lines=window_lines)
            if segs:
                outputs.extend(segs[:1])
        # If some files produced no segments, keep trying others until we hit target_n
        if len(outputs) < target_n:
            remaining = [fp for fp in files if fp not in chosen]
            for fp in remaining:
                if len(outputs) >= target_n:
                    break
                segs = choose_segments_from_file(fp, segments_needed=1, window_lines=window_lines)
                if segs:
                    outputs.extend(segs[:1])
        return outputs[:target_n]

    # Fewer files than needed
    segs_per = math.ceil(target_n / len(files))
    for fp in files:
        segs = choose_segments_from_file(fp, segments_needed=segs_per, window_lines=window_lines)
        outputs.extend(segs)
        if len(outputs) >= target_n:
            break
    # If still short (e.g., tiny files), cycle again randomly
    i = 0
    while len(outputs) < target_n and files:
        fp = random.choice(files)
        segs = choose_segments_from_file(fp, segments_needed=1, window_lines=window_lines)
        if segs:
            outputs.extend(segs[:1])
        i += 1
        if i > target_n * 3:  # safety stop
            break

    return outputs[:target_n]

# ----------------------------
# 4) Master orchestration functions
# ----------------------------
def build_sample_abc_json(prompt_json_path: str = PROMPT_JSON_PATH,
                          base_dir: str = BASE_DIR,
                          target_n: int = TARGET_SAMPLES_PER_COMPOSER,
                          window_lines: int = WINDOW_LINES_DEFAULT,
                          out_path: str = SAMPLE_JSON_PATH) -> Dict[str, List[Dict]]:
    """
    Reads prompt_file.json to get composer keys.
    Samples contexts per composer.
    Saves to sample_abc.json and returns the dict.
    """
    prompts = load_json(prompt_json_path)
    composers = list(prompts.keys())
    result = {}
    for comp in composers:
        try:
            samples = sample_for_composer(comp, base_dir=base_dir, target_n=target_n, window_lines=window_lines)
        except Exception as e:
            print(f"[WARN] {comp}: {e}")
            samples = []
        result[comp] = samples
        print(f"[INFO] {comp}: {len(samples)} samples")
    save_json(result, out_path)
    print(f"[OK] Wrote {out_path}")
    return result

def concat_prompts_with_contexts(prompt_json_path: str = PROMPT_JSON_PATH,
                                 samples_json_path: str = SAMPLE_JSON_PATH,
                                 out_path: str = COMBINED_JSON_PATH) -> Dict[str, List[str]]:
    """
    Load prompt_file.json and sample_abc.json, produce a dict:
      { "Bach": ["<prompt>\n<context>", ... (100 entries)] , ... }
    We take the first prompt string for each composer (if multiple, use index 0).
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
    try:
        # Step A: build sample_abc.json
        samples_dict = build_sample_abc_json(
            prompt_json_path=PROMPT_JSON_PATH,
            base_dir=BASE_DIR,
            target_n=TARGET_SAMPLES_PER_COMPOSER,
            window_lines=WINDOW_LINES_DEFAULT,
            out_path=SAMPLE_JSON_PATH
        )
    except Exception as e:
        print(f"[NOTE] Skipped sampling due to environment/path issue: {e}")

    try:
        # Step B: merge with prompt_file.json -> combined_prompts.json
        combined = concat_prompts_with_contexts(
            prompt_json_path=PROMPT_JSON_PATH,
            samples_json_path=SAMPLE_JSON_PATH,
            out_path=COMBINED_JSON_PATH
        )
    except Exception as e:
        print(f"[NOTE] Skipped concatenation due to missing files: {e}")

    print("\nReady. Use build_sample_abc_json() and concat_prompts_with_contexts() in your own environment.")
