#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# steer_dual_similarity_baseline_only.py
#
# 目标：对每个系数 coef、每个乐器，计算两个 n×n 矩阵：
#   rows = prompt composer c
#   cols = steering composer s
#   A[c,s] = cos( z(G_{c,s,coef}), μ_c )    # μ_c = c 自己目录下 steer_by_c/0.000 的 baseline 向量均值
#   B[c,s] = cos( z(G_{c,s,coef}), μ_s )    # μ_s = s 自己目录下 steer_by_s/0.000 的 baseline 向量均值
#
# 目录假设（你已经生成了 m3 向量文件）：
#   baseline (μ_x)：<run_dir>/composer=<full_x>/instrumental_<instr>/steer_by_<x或full_x>/0.000/ m3*.pth|npy
#   steered z(G)：  <run_dir>/composer=<full_c>/instrumental_<instr>/steer_by_<s或full_s>/<coef>/ m3*.pth|npy
#
# 输出：两个矩阵的 CSV 与热力图 PNG。

import os, glob, argparse, sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- utils ----------
def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True); return p

def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x) + 1e-12
    return x / n

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    return float(np.dot(a, b) / (na * nb))

def short_name(full: str) -> str:
    return full.split("__", 1)[0] if "__" in full else full

# ---------- file loading (m3 vectors) ----------
def _to_vec(x):
    try:
        arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        return arr.reshape(-1).astype(np.float32)
    except Exception:
        return None

def load_vec_from_file(fp: str, layer: int) -> Optional[np.ndarray]:
    if fp.lower().endswith(".npy"):
        try:
            return np.load(fp).reshape(-1).astype(np.float32)
        except Exception:
            return None
    try:
        blob = torch.load(fp, map_location="cpu")
    except Exception as e:
        print(f"[WARN] torch.load failed: {fp} | {e}")
        return None

    layer_key = f"layer{layer}"
    if isinstance(blob, dict):
        if layer_key in blob:
            return _to_vec(blob[layer_key])
        if "layers" in blob and isinstance(blob["layers"], dict) and layer_key in blob["layers"]:
            return _to_vec(blob["layers"][layer_key])
        # fallback: 找第一个 tensor-like
        stack=[blob]; seen=set()
        while stack:
            x = stack.pop(); oid=id(x)
            if oid in seen: continue
            seen.add(oid)
            if torch.is_tensor(x) or isinstance(x, np.ndarray):
                v=_to_vec(x); 
                if v is not None: return v
            if isinstance(x, dict): stack.extend(x.values())
            elif isinstance(x, (list, tuple)): stack.extend(list(x))
        return None
    else:
        return _to_vec(blob)

def find_m3_files(dirpath: str) -> List[str]:
    pats = [
        os.path.join(dirpath, "m3*.pth"),
        os.path.join(dirpath, "m3", "*.pth"),
        os.path.join(dirpath, "m3.pth", "*.pth"),
        os.path.join(dirpath, "m3*.npy"),
        os.path.join(dirpath, "m3", "*.npy"),
        os.path.join(dirpath, "m3.pth", "*.npy"),
    ]
    out=[]
    for p in pats:
        out.extend(glob.glob(p))
    # 只保留文件名里有 m3 的
    out=[f for f in out if 'm3' in Path(f).name.lower()]
    return sorted(set(out))

def load_mean_vec_from_dir(dirpath: str, layer: int) -> Optional[np.ndarray]:
    files = find_m3_files(dirpath)
    if not files: return None
    vecs=[]
    for fp in files:
        v = load_vec_from_file(fp, layer)
        if v is not None and np.isfinite(v).all():
            vecs.append(l2norm(v))
    if not vecs: return None
    return l2norm(np.stack(vecs,0).mean(0))

# ---------- scan run_dir ----------
def find_prompt_folders(run_dir: str, targets: List[str]) -> Dict[str, Dict]:
    """
    返回 { short_name -> {'dir': composer_dir, 'full': full_folder_name} }
    """
    out={}
    for cdir in sorted(glob.glob(os.path.join(run_dir, "composer=*"))):
        full = Path(cdir).name[len("composer="):]
        sname = short_name(full)
        for t in targets:
            if sname.lower() == short_name(t).lower():
                out[short_name(t)] = {"dir": cdir, "full": full}
                break
    return out

# ---------- baselines μ_c / μ_s (都来自各自 0.000) ----------
def load_baselines_for_composers(run_dir: str, instrument: str, targets: List[str], layer: int) -> Dict[str, np.ndarray]:
    """
    对传入的 targets（如 Bach, Beethoven, ...），去各自 composer 目录下找：
      instrumental_<instrument>/steer_by_<short or full>/0.000/
    聚合 m3*.pth|npy 为均值，返回 { short_name -> vec }
    """
    pfolders = find_prompt_folders(run_dir, targets)
    out: Dict[str,np.ndarray] = {}
    for name in targets:
        key = short_name(name)
        if key not in pfolders:
            print(f"[WARN] no folder for composer '{name}'"); continue
        cdir = pfolders[key]["dir"]; cfull = pfolders[key]["full"]

        cand_dirs = [
            os.path.join(cdir, f"instrumental_{instrument}", f"steer_by_{key}",  "0.000"),
            os.path.join(cdir, f"instrumental_{instrument}", f"steer_by_{cfull}","0.000"),
            # 容错
            os.path.join(cdir, f"instrumental_{instrument}", f"steer_by_{key}",  "0.0"),
            os.path.join(cdir, f"instrumental_{instrument}", f"steer_by_{cfull}","0.0"),
        ]
        vec=None
        for d in cand_dirs:
            if os.path.isdir(d):
                v = load_mean_vec_from_dir(d, layer)
                if v is not None:
                    vec = v; break
        if vec is None:
            print(f"[WARN] baseline(0.000) missing for '{name}' @ instr={instrument}")
            continue
        out[key] = vec
    print(f"[info] loaded {len(out)}/{len(targets)} baselines for instrument={instrument}")
    return out

# ---------- core ----------
def compute_dual_matrices(
    run_dir: str,
    layer: int,
    instrument: str,
    targets: List[str],
    coef: str,
    mu_prompt_map: Dict[str,np.ndarray],   # μ_c：各行 prompt 的 baseline
    mu_steer_map: Dict[str,np.ndarray],    # μ_s：各列 steering 的 baseline
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    rows = list(targets); cols = list(targets)
    A = np.full((len(rows), len(cols)), np.nan, dtype=np.float32)  # cos(steered, μ_c)
    B = np.full_like(A, np.nan)                                    # cos(steered, μ_s)

    pfolders = find_prompt_folders(run_dir, targets)

    for i, c in enumerate(rows):
        c_short = short_name(c)
        if c_short not in pfolders:
            continue
        cdir = pfolders[c_short]["dir"]
        mu_c = mu_prompt_map.get(c_short, None)

        for j, s in enumerate(cols):
            # 在行作曲家 c 的目录下，找 steer_by_s/coef
            dirs = [
                os.path.join(cdir, f"instrumental_{instrument}", f"steer_by_{short_name(s)}", coef),
                os.path.join(cdir, f"instrumental_{instrument}", f"steer_by_{s}",          coef),
            ]
            steered_vec=None
            for d in dirs:
                if os.path.isdir(d):
                    v = load_mean_vec_from_dir(d, layer)
                    if v is not None:
                        steered_vec = v; break
            if steered_vec is None:
                # print(f"[MISS] steered vec: prompt={c}, steer={s}, coef={coef}")
                continue

            if mu_c is not None:
                A[i,j] = cosine(steered_vec, mu_c)

            mu_s = mu_steer_map.get(short_name(s), None)
            if mu_s is not None:
                B[i,j] = cosine(steered_vec, mu_s)

    return A, B, rows, cols

# ---------- plotting & save ----------
def save_csv(out_dir: str, M: np.ndarray, rows: List[str], cols: List[str], tag: str, instrument: str, coef: str, layer: int):
    ensure_dir(out_dir)
    df = pd.DataFrame(M, index=[f"prompt_{r}" for r in rows], columns=[f"steer_{c}" for c in cols])
    fp = os.path.join(out_dir, f"{tag}_layer{layer}_instr={instrument}_coef={coef}.csv")
    df.to_csv(fp); print("[csv]", fp); return fp

def plot_heatmap(out_dir: str, M: np.ndarray, rows: List[str], cols: List[str], title: str, tag: str, instrument: str, coef: str, layer: int):
    ensure_dir(out_dir)
    plt.figure(figsize=(max(8, len(cols)*0.8), max(6, len(rows)*0.8)))
    masked = np.ma.masked_invalid(M)
    sns.heatmap(masked, xticklabels=cols, yticklabels=rows, annot=True, fmt=".3f",
                cmap="viridis", cbar_kws={'label':'Cosine Similarity'}, square=True)
    plt.title(title + f"\nlayer={layer}, instr={instrument}, coef={coef}")
    plt.xlabel("Steering composer s"); plt.ylabel("Prompt composer c")
    plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0)
    plt.tight_layout()
    fp = os.path.join(out_dir, f"{tag}_layer{layer}_instr={instrument}_coef={coef}.png")
    plt.savefig(fp, dpi=300, bbox_inches="tight"); plt.close()
    print("[fig]", fp); return fp

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser("Similarity of steered piece vs (prompt baseline 0.000, steering baseline 0.000)")
    ap.add_argument("--run_dir",  required=True, help="Your steering run root (timestamp folder)")
    ap.add_argument("--layer", type=int, default=11, help="Layer id inside m3*.pth (e.g., 19)")
    ap.add_argument("--target_composers", nargs="+", required=True, help="e.g., Bach Beethoven ...")
    ap.add_argument("--target_instrument", required=True, help="e.g., Chamber / Keyboard / Orchestra")
    ap.add_argument("--target_coefficients", nargs="+", required=True, help="e.g., 0.200 0.500")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_root = args.out or os.path.join(args.run_dir, "analysis_dual_similarity_baseline_only")
    ensure_dir(out_root)

    # 两套 baseline：行用 c 的 baseline，列用 s 的 baseline（都来自各自 0.000）
    mu_prompt_map = load_baselines_for_composers(args.run_dir, args.target_instrument, args.target_composers, args.layer)
    mu_steer_map  = load_baselines_for_composers(args.run_dir, args.target_instrument, args.target_composers, args.layer)

    for coef in args.target_coefficients:
        print(f"\n=== coef {coef} | instr={args.target_instrument} | layer={args.layer} ===")
        A, B, rows, cols = compute_dual_matrices(
            run_dir=args.run_dir,
            layer=args.layer,
            instrument=args.target_instrument,
            targets=args.target_composers,
            coef=str(coef),
            mu_prompt_map=mu_prompt_map,
            mu_steer_map=mu_steer_map,
        )

        sub = ensure_dir(os.path.join(out_root, f"instr={args.target_instrument}", f"coef={coef}"))

        save_csv(sub, A, rows, cols, tag="sim_to_prompt_baseline", instrument=args.target_instrument, coef=str(coef), layer=args.layer)
        save_csv(sub, B, rows, cols, tag="sim_to_steer_baseline",  instrument=args.target_instrument, coef=str(coef), layer=args.layer)

        plot_heatmap(sub, A, rows, cols, title="cos( steered(c,s), μ_c = prompt baseline@0.000 )",
                     tag="sim_to_prompt_baseline", instrument=args.target_instrument, coef=str(coef), layer=args.layer)
        plot_heatmap(sub, B, rows, cols, title="cos( steered(c,s), μ_s = steer baseline@0.000 )",
                     tag="sim_to_steer_baseline", instrument=args.target_instrument, coef=str(coef), layer=args.layer)

if __name__ == "__main__":
    main()
