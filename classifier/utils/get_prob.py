# start prediction and save the results as csv
# ==== CONFIG ====
EMB_ROOT   = "/deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_notagen/notagen_one"
OUTPUT_DIR = "/deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_notagen/prob_csv"  # where to save the CSV
MODEL_DIR  = "/home/xunyijiang/projects/music/Continues/classifier/saved_models"
MODEL_WEIGHTS = "mtf_model.pth"   # file inside MODEL_DIR
INPUT_DIM = 768                   # embedding dim
# ===============

import os, re, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ---- Your simple MLP ----
class ComposerMLP(nn.Module):
    """Single-layer MLP for composer classification"""
    def __init__(self, input_dim, num_classes, hidden_dim=768, dropout=0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    def forward(self, x):
        if len(x.shape) > 2:
            x = x.mean(dim=1)
        return self.classifier(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Canonical class order (11 classes) ----
CLASSES = [
    "Bach","Beethoven","Chopin","Debussy","Haydn","Liszt",
    "Mozart","Rachmaninoff","Ravel","Schubert","Schumann"
]
PROB_COLS = [f"prob_{c}" for c in CLASSES]

# ---- Load model ----
model = ComposerMLP(input_dim=INPUT_DIM, num_classes=len(CLASSES), hidden_dim=512).to(device)
state = torch.load(Path(MODEL_DIR) / MODEL_WEIGHTS, map_location=device)
model.load_state_dict(state)
model.eval()

# ---- Utilities ----
EMB_EXTS = {".npy"}


def load_embedding(fp: Path) -> torch.Tensor:
    """Robust loader for .pth (tensor/dict/ndarray) or .npy. Returns (1, D) float32."""
    # contains *mtf.npy files

    if "mtf.npy" in fp.name:
        t = torch.from_numpy(np.load(fp, allow_pickle=True))
    else:
        raise ValueError(f"Unsupported file ext: {fp.suffix}")
    t = t.float()
    if t.ndim == 1:
        t = t.unsqueeze(0)
    elif t.ndim > 2:
        t = t.view(t.shape[0], -1)
    return t

def normalize_composer(token: str):
    """Map tokens like 'Bach__Johann_Sebastian' or 'Bach' -> 'Bach' by substring match."""
    if not token: return None
    low = token.lower()
    for c in CLASSES:
        if c.lower() in low:
            return c
    return None

ALPHA_PAT = re.compile(r"^[-+]?\d*\.?\d+(?:e[-+]?\d+)?$", re.I)

def parse_from_path(fp: Path):
    """
    Expect path segments e.g.:
    .../composer=Bach__Johann_Sebastian/instrumental_Keyboard/steer_by_Bach/0.300/sample_000/mtf_generated_....pth
    Returns dict with prompt, steer, alpha(float), sample(str), file(stem).
    """
    prompt = steer = None
    alpha = None
    sample = None

    parts = [p.name for p in fp.parents]  # parents from immediate up to root
    # scan parents for composer=..., steer_by_..., numeric alpha, sample_XXX
    for name in parts:
        # prompt
        if name.startswith("composer="):
            prompt = normalize_composer(name.split("=",1)[1])
        # steer
        m = re.match(r"steer_by_(.+)", name, re.I)
        if m:
            steer = normalize_composer(m.group(1))
        # alpha as a naked numeric folder name (e.g., "0.300")
        if ALPHA_PAT.match(name):
            try:
                alpha = float(name)
            except Exception:
                pass
        # sample name folder
        if name.startswith("sample_"):
            sample = name

    # fallback: if filename contains composer, try prompt/steer from there
    if prompt is None:
        prompt = normalize_composer(fp.stem)
    if steer is None:
        steer = normalize_composer(fp.stem)

    return {
        "prompt": prompt,
        "steer": steer,
        "alpha": alpha,
        "sample": sample,
        "file": fp.stem
    }

# ---- Walk & infer ----
all_files = [p for p in Path(EMB_ROOT).rglob("*") if p.is_file() and p.suffix.lower() in EMB_EXTS]
print(f"Found {len(all_files)} embedding files under EMB_ROOT.")

rows = []
with torch.no_grad():
    for fp in sorted(all_files):
        try:
            emb = load_embedding(fp).to(device)          # (1, D)
            logits = model(emb)                          # (1, C)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()  # (C,)

            # build prob_* columns
            prob_map = {f"prob_{cls}": float(probs[i]) for i, cls in enumerate(CLASSES)}

            # ordering & ranks
            order = np.argsort(-probs)                          # descending
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order)+1)

            meta = parse_from_path(fp)

            # target/prompt probabilities
            prob_target = float(probs[CLASSES.index(meta["steer"])]) if meta["steer"] in CLASSES else np.nan
            prob_prompt = float(probs[CLASSES.index(meta["prompt"])]) if meta["prompt"] in CLASSES else np.nan

            # margin vs next best
            top1, top2 = probs[order[0]], (probs[order[1]] if len(order) > 1 else 0.0)
            margin_s_vs_next = (np.nan if math.isnan(prob_target)
                                else (top1 - top2) if prob_target == top1
                                else (prob_target - top1))

            rank_s = int(ranks[CLASSES.index(meta["steer"])]) if meta["steer"] in CLASSES else np.nan
            rank_c = int(ranks[CLASSES.index(meta["prompt"])]) if meta["prompt"] in CLASSES else np.nan

            row = {
                "prompt": meta["prompt"],
                "steer": meta["steer"],
                "alpha": meta["alpha"],
                "sample": meta["sample"],     # <- sample name kept
                "file": meta["file"],
                **prob_map,
                "prob_target": prob_target,
                "prob_prompt": prob_prompt,
                "delta_sc": (prob_target - prob_prompt) if (not math.isnan(prob_target) and not math.isnan(prob_prompt)) else np.nan,
                "margin_s_vs_next": float(margin_s_vs_next),
                "rank_s": rank_s,
                "rank_c": rank_c,
                "is_top1_s": int(rank_s == 1) if not pd.isna(rank_s) else np.nan,
                "path": str(fp)  # optional for traceability
            }
            rows.append(row)
        except Exception as e:
            print(f"[WARN] {fp}: {e}")

# ---- DataFrame & Save ----
cols = ["prompt","steer","alpha","sample","file", *PROB_COLS,
        "prob_target","prob_prompt","delta_sc","margin_s_vs_next","rank_s","rank_c","is_top1_s","path"]

df = pd.DataFrame(rows, columns=cols)

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
out_csv = Path(OUTPUT_DIR) / "classifier_probabilities.csv"
df.to_csv(out_csv, index=False)
print(f"Saved CSV: {out_csv}")
df.head(3)
