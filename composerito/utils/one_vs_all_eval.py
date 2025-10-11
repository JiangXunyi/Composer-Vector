#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# one_vs_all_eval.py

import os, glob, argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
import pandas as pd

# ---------- helpers ----------
def l2norm(x): 
    x = np.asarray(x, np.float32); n = np.linalg.norm(x) + 1e-12; return x / n
def cosine(a, b):
    a = np.asarray(a); b = np.asarray(b)
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    return 0.0 if na==0 or nb==0 else float(np.dot(a,b) / (na*nb))

def short_name(full: str) -> str:
    return full.split("__",1)[0] if "__" in full else full

def list_files(patterns: List[str], suffixes=(".pth",".npy")) -> List[str]:
    out=[]
    for pat in patterns:
        for p in glob.glob(pat):
            if p.lower().endswith(suffixes): out.append(p)
    return sorted(out)

def load_vec(fp: str, layer: Optional[int]) -> Optional[np.ndarray]:
    try:
        if fp.endswith(".npy"):
            v = np.load(fp).reshape(-1); return v
        blob = torch.load(fp, map_location="cpu")
        if isinstance(blob, dict):
            if layer is not None:
                lk = f"layer{layer}"
                if lk in blob: return np.asarray(blob[lk]).reshape(-1)
                if "layers" in blob and lk in blob["layers"]:
                    return np.asarray(blob["layers"][lk]).reshape(-1)
            # fallback: first tensor-like
            def walk(x):
                if torch.is_tensor(x): return x.detach().cpu().numpy().reshape(-1)
                if isinstance(x, np.ndarray): return x.reshape(-1)
                if isinstance(x, dict):
                    for k in x:
                        v = walk(x[k])
                        if v is not None: return v
                if isinstance(x, (list,tuple)):
                    for it in x:
                        v = walk(it)
                        if v is not None: return v
                return None
            return walk(blob)
        elif torch.is_tensor(blob) or isinstance(blob, np.ndarray):
            return np.asarray(blob).reshape(-1)
    except Exception as e:
        print(f"[WARN] load_vec failed: {fp} | {e}")
    return None

def find_prompt_folders(run_dir: str, targets: List[str]) -> Dict[str, Dict]:
    out={}
    for cdir in sorted(glob.glob(os.path.join(run_dir,"composer=*"))):
        full = Path(cdir).name[len("composer="):]
        sname = short_name(full)
        for t in targets:
            if sname.lower()==short_name(t).lower():
                instrs=[Path(p).name[len("instrumental_"):] for p in glob.glob(os.path.join(cdir,"instrumental_*"))]
                out[sname]={"dir":cdir,"full":full,"instruments":sorted(instrs)}; break
    return out

def load_mean_vec_from_dir(dirpath: str, layer: Optional[int], use_clap: bool = False) -> Optional[np.ndarray]:
    if use_clap:
        files = list_files([os.path.join(dirpath,"*.clap.pth")])
    else:
        files = list_files([os.path.join(dirpath,"m3*")])
    
    # Debug: print what we're looking for
    if not files:
        search_pattern = "*.clap.pth" if use_clap else "m3*"
        print(f"[DEBUG] No files matching '{search_pattern}' in {dirpath}")
        # List what IS in the directory
        if os.path.isdir(dirpath):
            actual_files = os.listdir(dirpath)
            print(f"[DEBUG] Directory contains: {actual_files[:5]}..." if len(actual_files) > 5 else f"[DEBUG] Directory contains: {actual_files}")
    
    vecs=[]
    for f in files:
        v = load_vec(f, layer)
        if v is not None and np.all(np.isfinite(v)):
            vecs.append(l2norm(v))
    if not vecs: return None
    return l2norm(np.stack(vecs,0).mean(0))

def load_baselines(run_dir: str, instrument: str, targets: List[str],
                   layer: Optional[int], strategy: str="any", use_clap: bool = False) -> Dict[str,np.ndarray]:
    pf = find_prompt_folders(run_dir, targets)
    out={}
    for name in targets:
        key = short_name(name)
        if key not in pf: 
            print(f"[WARN] no composer folder for '{name}'"); continue
        cdir=pf[key]["dir"]; cfull=pf[key]["full"]
        cand_dirs=[]
        if strategy=="self":
            cand_dirs += [
                os.path.join(cdir,f"instrumental_{instrument}",f"steer_by_{key}","0.000"),
                os.path.join(cdir,f"instrumental_{instrument}",f"steer_by_{cfull}","0.000"),
                os.path.join(cdir,f"instrumental_{instrument}",f"steer_by_{key}","0.0"),
                os.path.join(cdir,f"instrumental_{instrument}",f"steer_by_{cfull}","0.0"),
            ]
        else: # any
            cand_dirs += sorted(glob.glob(os.path.join(cdir,f"instrumental_{instrument}","steer_by_*","0.000")))
            cand_dirs += sorted(glob.glob(os.path.join(cdir,f"instrumental_{instrument}","steer_by_*","0.0")))
        vecs=[]
        for d in cand_dirs:
            if not os.path.isdir(d): continue
            v = load_mean_vec_from_dir(d, layer, use_clap=use_clap)
            if v is not None: 
                vecs.append(v); print(f"[baseline] {key} <- {d}")
        if not vecs:
            print(f"[WARN] baseline missing for '{key}' @ {instrument}")
            continue
        out[key]=l2norm(np.stack(vecs,0).mean(0))
    print(f"[info] baselines loaded: {list(out.keys())}")
    return out

# ---------- core one-vs-all ----------
def eval_one_vs_all(run_dir: str, instrument: str, targets: List[str], coefs: List[str],
                    layer: Optional[int], baseline_strategy: str, out_dir: str, use_clap: bool = False):
    os.makedirs(out_dir, exist_ok=True)
    basemap = load_baselines(run_dir, instrument, targets, layer, baseline_strategy, use_clap=use_clap)
    labels = sorted(basemap.keys())
    if not labels:
        raise RuntimeError("No baselines available. Check instrument/strategy.")
    rows = []
    # 遍历 (prompt=c, steer=s, coef=k)
    pf = find_prompt_folders(run_dir, targets)
    for c in targets:
        ckey = short_name(c)
        if ckey not in pf: continue
        cdir = pf[ckey]["dir"]
        for s in targets:
            skey = short_name(s)
            for k in coefs:
                gen_dirs = [
                    os.path.join(cdir, f"instrumental_{instrument}", f"steer_by_{skey}", str(k)),
                    os.path.join(cdir, f"instrumental_{instrument}", f"steer_by_{pf.get(skey,{}).get('full',skey)}", str(k)),
                ]
                gen_files=[]
                for gd in gen_dirs:
                    before_count = len(gen_files)
                    if use_clap:
                        new_files = list_files([os.path.join(gd,"*.clap.pth")])
                    else:
                        new_files = list_files([os.path.join(gd,"m3*")])
                    gen_files += new_files
                
                if not gen_files: 
                    # 静默跳过更干净
                    continue
                for f in gen_files:
                    v = load_vec(f, layer)
                    if v is None: continue
                    v = l2norm(v)
                    sims = [cosine(v, basemap[L]) for L in labels]
                    # 统计指标
                    label2sim = dict(zip(labels, sims))
                    sim_s = label2sim.get(skey, np.nan)
                    sim_c = label2sim.get(ckey, np.nan)
                    # 排名：相似度从大到小
                    order = np.argsort(-np.asarray(sims))
                    ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
                    rank_s = ranks.get(skey, np.nan)
                    rank_c = ranks.get(ckey, np.nan)
                    margin = sim_s - max([label2sim[L] for L in labels if L!=skey], default=np.nan)
                    is_top1_s = int(rank_s==1) if np.isfinite(rank_s) else 0
                    rows.append({
                        "prompt": ckey, "steer": skey, "coef": str(k),
                        "file": f,
                        **{f"sim_{L}": label2sim[L] for L in labels},
                        "sim_target": sim_s, "sim_prompt": sim_c,
                        "delta_sc": sim_s - sim_c,
                        "margin_s_vs_next": margin,
                        "rank_s": rank_s, "rank_c": rank_c,
                        "is_top1_s": is_top1_s,
                    })
    if not rows:
        print("[WARN] no generated files found for given settings.")
        print("[DEBUG] Check if:")
        print(f"  1. CLAP embeddings exist in coefficient folders (e.g., 0.200, 0.500)")
        print(f"  2. File naming pattern matches: *.clap.pth")
        print(f"  3. Directory structure: <run_dir>/composer=*/instrumental_{instrument}/steer_by_*/{{coef}}/")
        return None, None
    df = pd.DataFrame(rows)
    per_combo = (df
        .groupby(["prompt","steer","coef"])
        .agg(top1_rate=("is_top1_s","mean"),
             mean_rank_s=("rank_s","mean"),
             mean_rank_c=("rank_c","mean"),
             mean_delta_sc=("delta_sc","mean"),
             mean_margin=("margin_s_vs_next","mean"),
             n=("file","count"))
        .reset_index()
        .sort_values(["prompt","steer","coef"])
    )
    
    # Add suffix to output files to distinguish CLAP vs m3
    suffix = "_clap" if use_clap else ""
    csv_all = os.path.join(out_dir, f"one_vs_all_samples{suffix}.csv")
    csv_sum = os.path.join(out_dir, f"one_vs_all_summary{suffix}.csv")
    df.to_csv(csv_all, index=False); per_combo.to_csv(csv_sum, index=False)
    print("[done] samples csv:", csv_all)
    print("[done] summary csv:", csv_sum)
    return df, per_combo

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser("One-vs-All similarity eval using baseline(0.000) as prototypes")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--target_instrument", required=True)   # e.g., Keyboard / Chamber
    ap.add_argument("--target_composers", nargs="+", required=True)
    ap.add_argument("--target_coefficients", nargs="+", required=True) # e.g., 0.200 0.500
    ap.add_argument("--layer", type=int, default=None)      # layer id inside m3*.pth (ignored for CLAP)
    ap.add_argument("--baseline_strategy", choices=["any","self"], default="any")
    ap.add_argument("--out", default="/deepfreeze/xunyijiang/projects/composerito/results/all_runs_steering/merged/analysis_one_vs_all")
    ap.add_argument("--clap", action="store_true", help="Use CLAP embeddings (*.clap.pth) instead of m3 embeddings")
    args = ap.parse_args()

    # Append suffix to output directory if using CLAP
    out_dir = args.out
    if args.clap and not out_dir.endswith("_clap"):
        out_dir = out_dir + "_clap"
    
    os.makedirs(out_dir, exist_ok=True)
    eval_one_vs_all(args.run_dir, args.target_instrument, args.target_composers,
                    args.target_coefficients, args.layer, args.baseline_strategy, out_dir,
                    use_clap=args.clap)

if __name__ == "__main__":
    main()
