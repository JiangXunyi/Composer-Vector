# analyze_m3_similarity.py
# n×n cosine similarity using M3 encoder embeddings (ABC/MTF).
# Baseline strictly searched under:
#   <run_dir>/composer=<prompt_full>/instrumental_<instr>/steer_by_<~prompt>/0.000/generated_*.abc
# Steered files:
#   <run_dir>/composer=<prompt_full>/instrumental_<instr>/steer_by_<~steer>/COEF/generated_*.{abc,mtf}

import os
import re
import csv
import sys
import glob
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ===== M3 imports (from your code) =====
from composervector.models.M3Config import *
from composervector.models.M3 import *
from transformers import BertConfig, GPT2Config

# ----------------------------
# Helpers
# ----------------------------
def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def to_np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    return float(np.dot(a, b) / (na * nb))

def composer_name_match(target_composer: str, full_composer_name: str) -> bool:
    """
    Case-insensitive fuzzy match:
    'Bach' matches 'Bach__Johann_Sebastian', etc.
    """
    parts = full_composer_name.replace('__', '_').split('_')
    t = target_composer.lower()
    if t in full_composer_name.lower(): return True
    return any(t in p.lower() for p in parts)

# ----------------------------
# M3 model load & embedding
# ----------------------------
def load_m3(device: Optional[torch.device] = None) -> Tuple[M3Model, M3Patchilizer, torch.device]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    patchilizer = M3Patchilizer()
    encoder_config = BertConfig(
        vocab_size=1,
        hidden_size=M3_HIDDEN_SIZE,
        num_hidden_layers=PATCH_NUM_LAYERS,
        num_attention_heads=M3_HIDDEN_SIZE // 64,
        intermediate_size=M3_HIDDEN_SIZE * 4,
        max_position_embeddings=PATCH_LENGTH,
    )
    decoder_config = GPT2Config(
        vocab_size=128,
        n_positions=PATCH_SIZE,
        n_embd=M3_HIDDEN_SIZE,
        n_layer=TOKEN_NUM_LAYERS,
        n_head=M3_HIDDEN_SIZE // 64,
        n_inner=M3_HIDDEN_SIZE * 4,
    )
    model = M3Model(encoder_config, decoder_config).to(device)
    print("Total Parameter Number:", sum(p.numel() for p in model.parameters()))

    # Load weights
    ckpt_path = M3_WEIGHTS_PATH
    if not os.path.exists(ckpt_path):
        print(f"[WARN] M3_WEIGHTS_PATH not found: {ckpt_path}.")
        print("       Please set M3_WEIGHTS_PATH or put weights in that path.")
    else:
        ckpt = torch.load(ckpt_path, map_location='cpu')
        # 兼容带 'model' 键的结构
        if isinstance(ckpt, dict) and 'model' in ckpt:
            state = ckpt['model']
            print(f"Loaded Checkpoint (epoch={ckpt.get('epoch','?')}, min_eval_loss={ckpt.get('min_eval_loss','?')})")
        else:
            state = ckpt
        model.load_state_dict(state, strict=False)

    model.eval()
    return model, patchilizer, device

@torch.no_grad()
def _m3_as_patch_matrix(patchilizer, text: str, patch_size: int = PATCH_SIZE) -> np.ndarray:
    """
    将 patchilizer 的输出统一为 (num_patches, PATCH_SIZE) 的二维整型矩阵：
    - 若返回 1D token 序列：按 64 分块并 padding
    - 若返回 2D（num_patches, ?）：逐行 pad/trunc 到 64
    - 若返回 torch.Tensor：转为 numpy 后同上
    """
    # 1) 调用 encode（M3 推荐用 encode(..., add_special_patches=True)）
    if hasattr(patchilizer, "encode"):
        raw = patchilizer.encode(text, add_special_patches=True)
    elif hasattr(patchilizer, "encode_generate"):
        raw = patchilizer.encode_generate(text)
    else:
        raise RuntimeError("Patchilizer has neither .encode nor .encode_generate")

    # 2) 转 numpy
    if torch.is_tensor(raw):
        arr = raw.detach().cpu().numpy()
    else:
        arr = np.array(raw, dtype=np.int64)

    # 3) 统一成 (num_patches, PATCH_SIZE)
    if arr.ndim == 1:
        # 1D token -> 分块
        tokens = arr.tolist()
        if len(tokens) == 0:
            raise ValueError("empty token list")
        rem = len(tokens) % patch_size
        if rem != 0:
            pad_id = getattr(patchilizer, "special_token_id", 0)
            tokens += [pad_id] * (patch_size - rem)
        mat = np.asarray(tokens, dtype=np.int64).reshape(-1, patch_size)
    elif arr.ndim == 2:
        # 2D -> 校正到固定宽度 patch_size
        if arr.shape[1] == patch_size:
            mat = arr.astype(np.int64)
        else:
            w = min(patch_size, arr.shape[1])
            mat = np.zeros((arr.shape[0], patch_size), dtype=np.int64)
            mat[:, :w] = arr[:, :w]
    else:
        raise ValueError(f"Unexpected encode output shape: {arr.shape}")

    return mat


@torch.no_grad()
def m3_embed_text(model: M3Model, patchilizer: M3Patchilizer, device: torch.device, text: str) -> np.ndarray:
    """
    生成 M3 的句级 embedding：
    - 输入：文本（abc/mtf 内容）
    - 过程：统一 patch 矩阵 -> (1, N, 64) + mask -> encoder -> 时间维平均 -> (H,)
    - 处理长序列：超过 PATCH_LENGTH 时截断到最大长度
    """
    try:
        mat = _m3_as_patch_matrix(patchilizer, text, patch_size=PATCH_SIZE)  # (N, 64)
        if mat.shape[0] == 0:
            raise ValueError("no patches after patchization")

        # 截断到最大长度以避免位置编码错误
        max_len = PATCH_LENGTH  # 通常是512
        if mat.shape[0] > max_len:
            print(f"[INFO] Truncating sequence from {mat.shape[0]} to {max_len} patches")
            mat = mat[:max_len]

        patches = torch.tensor(mat, dtype=torch.long, device=device).unsqueeze(0)  # (1, N, 64)
        masks   = torch.ones((1, mat.shape[0]), dtype=torch.long, device=device)  # (1, N)

        out = model.encoder(patches, masks)
        hs  = out["last_hidden_state"] if isinstance(out, dict) and "last_hidden_state" in out else out  # (1, N, H)
        if hs.dim() == 3:
            vec = hs.mean(dim=1)[0]  # (H,)
        elif hs.dim() == 2:
            vec = hs[0]
        else:
            vec = hs.reshape(-1)

        return vec.detach().cpu().numpy()

    except Exception as e:
        raise RuntimeError(f"m3_embed_text failed: {e}")


@torch.no_grad()
def m3_embed_file(model: M3Model, patchilizer: M3Patchilizer, device: torch.device, fpath: str) -> np.ndarray:
    with open(fpath, "r", encoding="utf-8") as f:
        text = f.read()
    return m3_embed_text(model, patchilizer, device, text)


# ----------------------------
# Scan run_dir for composers (same structure as before)
# ----------------------------
def find_valid_folders(run_dir: str, target_composers: List[str]) -> List[Dict]:
    """
    Return list of dicts:
      {
        "dir": "<ts>/composer=Bach__Johann_Sebastian/",
        "prompt_composer": "<full folder name>",
        "matched_target": "Bach",
        "available_instruments": [...],
      }
    """
    valid = []
    composer_dirs = sorted(glob.glob(os.path.join(run_dir, "composer=*")))
    print(f"Found {len(composer_dirs)} composer dirs")

    for comp_dir in composer_dirs:
        prompt_full = Path(comp_dir).name[len("composer="):]
        match = None
        for t in target_composers:
            if composer_name_match(t, prompt_full):
                match = t; break
        if match is None:
            continue

        instruments = []
        for instr_dir in glob.glob(os.path.join(comp_dir, "instrumental_*")):
            instruments.append(Path(instr_dir).name[len("instrumental_"):])

        if instruments:
            valid.append({
                "dir": comp_dir,
                "prompt_composer": prompt_full,
                "matched_target": match,
                "available_instruments": sorted(instruments),
            })
    return valid

# ----------------------------
# Core: n×n similarity with strict baseline pattern
# ----------------------------
def compute_similarity_matrix_nxn(
    model: M3Model,
    patchilizer: M3Patchilizer,
    device: torch.device,
    valid_folders: List[Dict],
    target_composers: List[str],
    instrument: str,
    coefficient: str
) -> Tuple[np.ndarray, List[str]]:
    """
    n×n: rows = prompt composer, cols = steering composer.
    Baseline strictly at:
      instrument/<instr>/steer_by_<~prompt>/0.000/generated_*.{abc,mtf}
    Steered:
      instrument/<instr>/steer_by_<~steer>/<coefficient>/generated_*.{abc,mtf}
    """
    n = len(target_composers)
    S = np.full((n, n), np.nan)
    labels = target_composers.copy()

    # map target -> folder
    t2folder = {}
    for fd in valid_folders:
        t = fd["matched_target"]
        if t not in t2folder:
            t2folder[t] = fd

    print(f"Computing {n}×{n} for instrument={instrument}, coeff={coefficient}")

    for i, prompt_t in enumerate(target_composers):
        if prompt_t not in t2folder:
            print(f"  [WARN] no folder for prompt {prompt_t}")
            continue
        pf = t2folder[prompt_t]

        # --- Baseline (strict) ---
        # prefer using folder's full name; also try simplified target
        steer_key_full = pf["prompt_composer"]               # e.g. "Bach__Johann_Sebastian"
        steer_key_short = prompt_t                           # e.g. "Bach"

        base_patterns = [
            os.path.join(pf["dir"], f"instrumental_{instrument}", f"steer_by_{steer_key_short}", "0.000", "generated_*.*"),
            os.path.join(pf["dir"], f"instrumental_{instrument}", f"steer_by_{steer_key_full}",  "0.000", "generated_*.*"),
            # rare fallback
            os.path.join(pf["dir"], f"instrumental_{instrument}", f"steer_by_{steer_key_short}", "0.0",   "generated_*.*"),
            os.path.join(pf["dir"], f"instrumental_{instrument}", f"steer_by_{steer_key_full}",  "0.0",   "generated_*.*"),
        ]
        base_files = []
        for pat in base_patterns:
            cand = [p for p in glob.glob(pat) if p.lower().endswith((".abc",".mtf"))]
            if cand:
                base_files = cand; break

        if not base_files:
            print(f"  [WARN] baseline missing for {prompt_t} / {instrument}")
            for pat in base_patterns: print(f"    tried: {pat}")
            continue

        base_vec = m3_embed_file(model, patchilizer, device, base_files[0])
        if base_vec is None:
            print(f"  [WARN] failed to embed baseline for {prompt_t}")
            continue

        # --- Steered per column ---
        for j, steer_t in enumerate(target_composers):
            if steer_t not in t2folder:
                continue
            sf = t2folder[steer_t]
            steer_key_full_j  = sf["prompt_composer"]
            steer_key_short_j = steer_t

            steer_patterns = [
                os.path.join(pf["dir"], f"instrumental_{instrument}", f"steer_by_{steer_key_short_j}", coefficient, "generated_*.*"),
                os.path.join(pf["dir"], f"instrumental_{instrument}", f"steer_by_{steer_key_full_j}",  coefficient, "generated_*.*"),
            ]
            steer_files = []
            for pat in steer_patterns:
                cand = [p for p in glob.glob(pat) if p.lower().endswith((".abc",".mtf"))]
                if cand:
                    steer_files = cand; break

            if not steer_files:
                print(f"  [WARN] no steered file for {prompt_t} -> {steer_t} (coeff={coefficient})")
                for pat in steer_patterns: print(f"    tried: {pat}")
                continue

            steer_vec = m3_embed_file(model, patchilizer, device, steer_files[0])
            if steer_vec is None:
                print(f"  [WARN] failed to embed steered for {prompt_t}->{steer_t}")
                continue

            S[i, j] = cosine_sim(base_vec, steer_vec)
            print(f"  sim({prompt_t} -> {steer_t}) = {S[i,j]:.4f}")

    return S, labels

# ----------------------------
# Plot & Save
# ----------------------------
def plot_similarity_heatmap(save_dir: str, S: np.ndarray, labels: List[str], instrument: str, coefficient: str):
    if S.size == 0:
        print("[WARN] empty matrix"); return
    plt.figure(figsize=(max(8, len(labels)*0.8), max(6, len(labels)*0.8)))
    masked = np.ma.masked_invalid(S)
    sns.heatmap(masked, xticklabels=labels, yticklabels=labels, annot=True, fmt=".3f",
                cmap="viridis", cbar_kws={'label':'Cosine Similarity'}, square=True)
    plt.title(f"Cosine Similarity (M3)\nInstrument={instrument}, Coeff={coefficient}")
    plt.xlabel("Steering Composer"); plt.ylabel("Prompt Composer")
    plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0)
    plt.tight_layout()
    out = os.path.join(save_dir, f"similarity_matrix_{instrument}_{coefficient}.png")
    plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close()
    print("  Heatmap:", out)
    return out

def save_similarity_csv(save_dir: str, S: np.ndarray, labels: List[str], instrument: str, coefficient: str):
    out = os.path.join(save_dir, f"similarity_matrix_{instrument}_{coefficient}.csv")
    df = pd.DataFrame(S, index=[f"prompt_{x}" for x in labels], columns=[f"steer_{x}" for x in labels])
    df.to_csv(out)
    print("  CSV:", out)
    return out

# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser("n×n similarity with M3 embeddings")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--save_dir", default=None)
    ap.add_argument("--device", default="auto", choices=["auto","cpu","cuda"])
    ap.add_argument("--target_composers", nargs="+", default=["Bach","Beethoven","Chopin"])
    ap.add_argument("--target_instruments", nargs="+", default=["Chamber"])
    ap.add_argument("--target_coefficients", nargs="+", type=str, default=["-0.500","-0.200","0.200","0.500"])
    args = ap.parse_args()

    # device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("Device:", device)

    # load M3
    print("Loading M3 model...")
    model, patchilizer, device = load_m3(device)

    # scan folders
    print("Scanning run_dir:", args.run_dir)
    valid = find_valid_folders(args.run_dir, args.target_composers)
    if not valid:
        print("No valid composer folders found.")
        print("Expected: <run_dir>/composer=<>/instrumental_<>/steer_by_<>/<coef>/generated_*.[abc|mtf]")
        sys.exit(1)
    print("Valid composers:")
    for fd in valid:
        print(f"  {fd['matched_target']} -> {fd['prompt_composer']}  | instruments={fd['available_instruments']}")

    # save root
    save_root = args.save_dir or os.path.join(args.run_dir, "analysis_m3_similarity")
    ensure_dir(save_root)
    print("Save to:", save_root)

    all_results = {}

    for instr in args.target_instruments:
        print("\n" + "="*60)
        print("Instrument:", instr)
        print("="*60)
        subdir = ensure_dir(os.path.join(save_root, instr))

        for coef in args.target_coefficients:
            print(f"\nCoefficient: {coef}")
            S, labels = compute_similarity_matrix_nxn(model, patchilizer, device, valid, args.target_composers, instr, coef)
            csv_path = save_similarity_csv(subdir, S, labels, instr, coef)
            fig_path = plot_similarity_heatmap(subdir, S, labels, instr, coef)
            all_results[f"{instr}_{coef}"] = dict(S=S, labels=labels, csv=csv_path, fig=fig_path)

    # summary
    summary = os.path.join(save_root, "analysis_summary.txt")
    with open(summary, "w") as f:
        f.write("M3 Cosine Similarity (n×n)\n")
        f.write("="*48 + "\n")
        f.write(f"targets: {args.target_composers}\n")
        f.write(f"instruments: {args.target_instruments}\n")
        f.write(f"coefficients: {args.target_coefficients}\n\n")
        for k,v in all_results.items():
            S = v["S"]; vals = S[~np.isnan(S)]
            f.write(f"{k}:\n")
            if vals.size:
                f.write(f"  valid={vals.size}/{S.size}, mean={vals.mean():.4f}, std={vals.std():.4f}, min={vals.min():.4f}, max={vals.max():.4f}\n")
            else:
                f.write("  no valid similarities\n")
            f.write(f"  csv={v['csv']}\n  fig={v['fig']}\n\n")
    print("\nSummary:", summary)

if __name__ == "__main__":
    main()
