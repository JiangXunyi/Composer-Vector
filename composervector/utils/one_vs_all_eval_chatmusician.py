#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# one_vs_all_eval_chatmusician.py
# Adapted for ChatMusician directory structure (no instrumental_ layer)
# Supports combo steering evaluation

import os, glob, argparse
from pathlib import Path
from typing import List, Dict, Optional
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
        blob = torch.load(fp, map_location="cpu", weights_only=False)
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
    """Find composer folders (ChatMusician has no instrumental_ subdirs)."""
    out={}
    for cdir in sorted(glob.glob(os.path.join(run_dir,"composer=*"))):
        full = Path(cdir).name[len("composer="):]
        sname = short_name(full)
        for t in targets:
            if sname.lower()==short_name(t).lower():
                out[sname]={"dir":cdir,"full":full}
                break
    return out

def load_mean_vec_from_dir(dirpath: str, layer: Optional[int], use_clap: bool = False) -> Optional[np.ndarray]:
    """
    Load and average embeddings from a directory, supporting both:
    1. Direct files in dirpath
    2. Files in sample_* subdirectories
    """
    vecs = []
    
    # Check for sample_* subdirectories first
    sample_dirs = glob.glob(os.path.join(dirpath, "sample_*"))
    if sample_dirs:
        # NEW STRUCTURE: sample_* subdirectories
        for sample_dir in sample_dirs:
            if use_clap:
                files = list_files([os.path.join(sample_dir, "*.clap.pth")])
            else:
                files = list_files([os.path.join(sample_dir, "m3_*.pth")])
            
            for f in files:
                v = load_vec(f, layer)
                if v is not None and np.all(np.isfinite(v)):
                    vecs.append(l2norm(v))
    else:
        # OLD STRUCTURE: direct files in dirpath
        if use_clap:
            files = list_files([os.path.join(dirpath, "*.clap.pth")])
        else:
            files = list_files([os.path.join(dirpath, "m3_*.pth")])
        
        for f in files:
            v = load_vec(f, layer)
            if v is not None and np.all(np.isfinite(v)):
                vecs.append(l2norm(v))
    
    if not vecs: 
        return None
    return l2norm(np.stack(vecs, 0).mean(0))

def load_baselines(run_dir: str, targets: List[str],
                   layer: Optional[int], strategy: str="any", use_clap: bool = False) -> Dict[str,np.ndarray]:
    """Load baselines (ChatMusician structure: composer=/steer_by_*/L*_a0.0_*/)."""
    pf = find_prompt_folders(run_dir, targets)
    out={}
    for name in targets:
        key = short_name(name)
        if key not in pf: 
            print(f"[WARN] no composer folder for '{name}'"); continue
        cdir=pf[key]["dir"]; cfull=pf[key]["full"]
        cand_dirs=[]
        
        if strategy=="self":
            # Only look at self-steering with alpha=0.0
            for steer_name in [key, cfull]:
                steer_dir = os.path.join(cdir, f"steer_by_{steer_name}")
                if os.path.isdir(steer_dir):
                    # Pattern: L*_a0.0_*
                    cand_dirs.extend(glob.glob(os.path.join(steer_dir, "L*_a0.0_*")))
        else: # any
            # Look at any steering with alpha=0.0
            all_steer_dirs = glob.glob(os.path.join(cdir, "steer_by_*"))
            for sd in all_steer_dirs:
                cand_dirs.extend(glob.glob(os.path.join(sd, "L*_a0.0_*")))
        
        vecs=[]
        for d in cand_dirs:
            if not os.path.isdir(d): continue
            v = load_mean_vec_from_dir(d, layer, use_clap=use_clap)
            if v is not None: 
                vecs.append(v)
                print(f"[baseline] {key} <- {d}")
        
        if not vecs:
            print(f"[WARN] baseline missing for '{key}'")
            continue
        out[key]=l2norm(np.stack(vecs,0).mean(0))
    
    print(f"[info] baselines loaded: {list(out.keys())}")
    return out

def extract_steer_name(steer_dir_name: str) -> str:
    """Extract composer/combo name from 'steer_by_XXX' directory name."""
    if steer_dir_name.startswith("steer_by_"):
        return steer_dir_name[9:]  # Remove "steer_by_" prefix
    return steer_dir_name

def find_all_steer_composers(run_dir: str) -> List[str]:
    """
    Find ALL unique steering composer/combo names across ALL composer directories.
    Returns a list of unique steer names (including combos like 'Mozart-0.30__Debussy-0.70').
    This scans EVERY composer=* directory, not just targets.
    """
    steer_names = set()
    
    # Scan ALL composer directories unconditionally
    all_composer_dirs = glob.glob(os.path.join(run_dir, "composer=*"))
    print(f"[DEBUG] Scanning {len(all_composer_dirs)} composer directories for ALL steering names")
    
    for cdir in all_composer_dirs:
        # Find all steer_by_* directories
        steer_paths = glob.glob(os.path.join(cdir, "steer_by_*"))
        for steer_path in steer_paths:
            if os.path.isdir(steer_path):
                steer_dir_name = os.path.basename(steer_path)
                steer_name = extract_steer_name(steer_dir_name)
                steer_names.add(steer_name)
    
    print(f"[DEBUG] Found {len(steer_names)} unique steering names (expected: 30 combos)")
    return sorted(steer_names)

def eval_one_vs_all(run_dir: str, targets: Optional[List[str]], alphas: List[float],
                    layer: Optional[int], baseline_strategy: str, out_dir: str, 
                    use_clap: bool = False, baseline_dict: Optional[Dict[str, np.ndarray]] = None,
                    include_baseline_rows: bool = True):
    """
    Evaluate one-vs-all for ChatMusician (no instrumental layer).
    Supports combo steering by auto-discovering ALL steer_by_* names.
    
    Args:
        targets: Optional list of prompt composers to evaluate (None = all found)
        baseline_dict: Required dictionary of {composer: embedding_vector} for baselines.
        include_baseline_rows: If True, add rows for baseline (alpha=0.0) self-comparisons
    """
    os.makedirs(out_dir, exist_ok=True)
    
    # Use pre-loaded baselines (required for combo steering)
    if baseline_dict is None:
        raise ValueError("--baseline_dict is required for combo steering evaluation")
    
    print(f"[info] Using pre-loaded baseline dictionary with {len(baseline_dict)} composers")
    basemap = {k: l2norm(v) for k, v in baseline_dict.items()}
    labels = sorted(basemap.keys())
    
    if not labels:
        raise RuntimeError("No baselines available. Check baseline_dict.")
    
    rows = []
    
    # ===== Add baseline self-comparison rows =====
    if include_baseline_rows:
        print(f"\n[info] Adding baseline self-comparison rows for {len(labels)} composers")
        for prompt_comp in labels:
            prompt_vec = basemap[prompt_comp]
            sims = [cosine(prompt_vec, basemap[L]) for L in labels]
            label2sim = dict(zip(labels, sims))
            
            order = np.argsort(-np.asarray(sims))
            ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
            
            sim_target = label2sim[prompt_comp]
            sim_prompt = sim_target
            rank_target = ranks[prompt_comp]
            rank_prompt = rank_target
            
            other_sims = [label2sim[L] for L in labels if L != prompt_comp]
            margin = sim_target - max(other_sims) if other_sims else 0.0
            is_top1 = int(rank_target == 1)
            
            rows.append({
                "prompt": prompt_comp,
                "steer": prompt_comp,
                "alpha": "0.0",
                "file": f"baseline_{prompt_comp}",
                **{f"sim_{L}": label2sim[L] for L in labels},
                "sim_target": sim_target,
                "sim_prompt": sim_prompt,
                "delta_sc": 0.0,
                "margin_s_vs_next": margin,
                "rank_s": rank_target,
                "rank_c": rank_prompt,
                "is_top1_s": is_top1,
            })
    
    # ===== Auto-discover ALL steering names (unconditionally) =====
    steer_composers = find_all_steer_composers(run_dir)
    print(f"[info] Auto-discovered {len(steer_composers)} steering names")
    # Show first 10 samples
    for i, sc in enumerate(steer_composers[:10]):
        print(f"  - {sc}")
    if len(steer_composers) > 10:
        print(f"  ... and {len(steer_composers) - 10} more")
    
    # ===== Process all or filtered composer directories =====
    all_composer_dirs = glob.glob(os.path.join(run_dir, "composer=*"))
    
    # Filter by targets if provided (filter PROMPT composers, not steer composers)
    if targets:
        target_short_names = set(short_name(t) for t in targets)
        filtered_dirs = []
        for cdir in all_composer_dirs:
            comp_name = Path(cdir).name[len("composer="):]
            if short_name(comp_name) in target_short_names:
                filtered_dirs.append(cdir)
        all_composer_dirs = filtered_dirs
        print(f"\n[info] Filtering to {len(all_composer_dirs)} PROMPT composer directories")
    else:
        print(f"\n[info] Processing all {len(all_composer_dirs)} PROMPT composer directories")
    
    print(f"\n[DEBUG] Scanning for embeddings:")
    print(f"  - Alphas: {alphas}")
    print(f"  - File pattern: {'*.clap.pth' if use_clap else 'm3_*.pth'}")
    print(f"  - PROMPT composers: {len(all_composer_dirs)}")
    print(f"  - STEER names (combos): {len(steer_composers)}")
    print(f"  - Expected files per alpha: ~{len(all_composer_dirs)} * {len(steer_composers)} = {len(all_composer_dirs) * len(steer_composers)}")
    
    file_count = 0
    
    for cdir in all_composer_dirs:
        comp_name = Path(cdir).name[len("composer="):]
        prompt_comp = short_name(comp_name)
        
        for steer_name in steer_composers:
            steer_dir = os.path.join(cdir, f"steer_by_{steer_name}")
            
            if not os.path.isdir(steer_dir):
                continue
            
            for alpha in alphas:
                # Pattern: L*_a{alpha}_*
                alpha_dirs = glob.glob(os.path.join(steer_dir, f"L*_a{alpha}_*"))
                
                if not alpha_dirs:
                    continue
                
                # Process each alpha directory for sample_* support
                for alpha_dir in alpha_dirs:
                    if not os.path.isdir(alpha_dir):
                        continue
                    
                    # Check for sample_* subdirectories vs direct files
                    sample_dirs = glob.glob(os.path.join(alpha_dir, "sample_*"))
                    
                    if sample_dirs:
                        # NEW STRUCTURE: Process both individual samples and their average
                        print(f"[DEBUG] Found {len(sample_dirs)} sample subdirectories in {prompt_comp}/{steer_name}/{alpha}")
                        
                        # Collect all individual embeddings
                        all_embeddings = []
                        individual_files = []
                        
                        for sample_dir in sample_dirs:
                            if use_clap:
                                files = list_files([os.path.join(sample_dir, "*.clap.pth")])
                            else:
                                files = list_files([os.path.join(sample_dir, "m3_*.pth")])
                            
                            for f in files:
                                v = load_vec(f, layer)
                                if v is not None and np.all(np.isfinite(v)):
                                    all_embeddings.append(l2norm(v))
                                    individual_files.append(f)
                        
                        if not all_embeddings:
                            print(f"[DEBUG] {prompt_comp}/{steer_name}/{alpha}: no valid embeddings in sample subdirectories")
                            continue
                        
                        file_count += len(individual_files)
                        
                        # 1. Add individual sample records (preserving original behavior)
                        for i, (v, f) in enumerate(zip(all_embeddings, individual_files)):
                            sims = [cosine(v, basemap[L]) for L in labels]
                            label2sim = dict(zip(labels, sims))
                            sim_prompt = label2sim.get(prompt_comp, np.nan)
                            
                            # For combo steers: treat entire steer_name as a single entity
                            # Set sim_target and rank_s to NaN since combos aren't in baseline
                            sim_target = np.nan
                            rank_target = np.nan
                            margin = np.nan
                            is_top1 = 0
                            
                            # But we CAN rank the prompt composer
                            order = np.argsort(-np.asarray(sims))
                            ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
                            rank_prompt = ranks.get(prompt_comp, np.nan)
                            
                            rows.append({
                                "prompt": prompt_comp,
                                "steer": steer_name,
                                "alpha": str(alpha),
                                "file": os.path.basename(f),
                                **{f"sim_{L}": label2sim[L] for L in labels},
                                "sim_target": sim_target,
                                "sim_prompt": sim_prompt,
                                "delta_sc": np.nan,
                                "margin_s_vs_next": margin,
                                "rank_s": rank_target,
                                "rank_c": rank_prompt,
                                "is_top1_s": is_top1,
                            })
                        
                        # 2. Add averaged record (new functionality)
                        mean_vec = l2norm(np.stack(all_embeddings, 0).mean(0))
                        sims = [cosine(mean_vec, basemap[L]) for L in labels]
                        label2sim = dict(zip(labels, sims))
                        sim_prompt = label2sim.get(prompt_comp, np.nan)
                        
                        # For combo steers: treat entire steer_name as a single entity
                        sim_target = np.nan
                        rank_target = np.nan
                        margin = np.nan
                        is_top1 = 0
                        
                        # But we CAN rank the prompt composer
                        order = np.argsort(-np.asarray(sims))
                        ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
                        rank_prompt = ranks.get(prompt_comp, np.nan)
                        
                        rows.append({
                            "prompt": prompt_comp,
                            "steer": steer_name,
                            "alpha": str(alpha),
                            "file": f"AVERAGED_from_{len(all_embeddings)}_samples",
                            **{f"sim_{L}": label2sim[L] for L in labels},
                            "sim_target": sim_target,
                            "sim_prompt": sim_prompt,
                            "delta_sc": np.nan,
                            "margin_s_vs_next": margin,
                            "rank_s": rank_target,
                            "rank_c": rank_prompt,
                            "is_top1_s": is_top1,
                        })
                        
                    else:
                        # OLD STRUCTURE: Direct files in alpha directory
                        if use_clap:
                            gen_files = list_files([os.path.join(alpha_dir, "*.clap.pth")])
                        else:
                            gen_files = list_files([os.path.join(alpha_dir, "m3_*.pth")])
                        
                        if not gen_files:
                            continue
                        
                        file_count += len(gen_files)
                        print(f"[DEBUG] Found {len(gen_files)} files directly in {prompt_comp}/{steer_name}/{alpha}")
                        
                        # Process each file individually (original behavior)
                        for f in gen_files:
                            v = load_vec(f, layer)
                            if v is None:
                                continue
                            
                            v = l2norm(v)
                            sims = [cosine(v, basemap[L]) for L in labels]
                            label2sim = dict(zip(labels, sims))
                            sim_prompt = label2sim.get(prompt_comp, np.nan)
                            
                            # For combo steers: treat entire steer_name as a single entity
                            sim_target = np.nan
                            rank_target = np.nan
                            margin = np.nan
                            is_top1 = 0
                            
                            # But we CAN rank the prompt composer
                            order = np.argsort(-np.asarray(sims))
                            ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
                            rank_prompt = ranks.get(prompt_comp, np.nan)
                            
                            rows.append({
                                "prompt": prompt_comp,
                                "steer": steer_name,
                                "alpha": str(alpha),
                                "file": os.path.basename(f),
                                **{f"sim_{L}": label2sim[L] for L in labels},
                                "sim_target": sim_target,
                                "sim_prompt": sim_prompt,
                                "delta_sc": np.nan,
                                "margin_s_vs_next": margin,
                                "rank_s": rank_target,
                                "rank_c": rank_prompt,
                                "is_top1_s": is_top1,
                            })
    
    print(f"\n[info] Processed {file_count} embedding files")
    print(f"[info] Expected ~{len(all_composer_dirs)} * {len(steer_composers)} * {len(alphas)} = {len(all_composer_dirs) * len(steer_composers) * len(alphas)} files")
    
    if not rows:
        print("[WARN] no generated files found for given settings.")
        print("[DEBUG] ChatMusician structure: <run_dir>/composer=*/steer_by_*/L*_a{alpha}_*/")
        print(f"[DEBUG] Looking for: {'*.clap.pth' if use_clap else 'm3_*.pth'}")
        
        # Additional debugging: show what actually exists
        print("\n[DEBUG] Checking what exists in run_dir:")
        sample_composer_dir = all_composer_dirs[0] if all_composer_dirs else None
        if sample_composer_dir:
            print(f"  Sample composer dir: {sample_composer_dir}")
            steer_dirs = glob.glob(os.path.join(sample_composer_dir, "steer_by_*"))
            print(f"  Found {len(steer_dirs)} steer_by_* dirs")
            if steer_dirs:
                sample_steer = steer_dirs[0]
                print(f"  Sample steer dir: {sample_steer}")
                alpha_dirs = glob.glob(os.path.join(sample_steer, "L*"))
                print(f"  Found {len(alpha_dirs)} L* dirs: {[os.path.basename(d) for d in alpha_dirs[:3]]}")
        
        return None, None
    
    df = pd.DataFrame(rows)
    
    # Sort: baselines first, then by prompt, alpha, steer
    df['alpha_numeric'] = pd.to_numeric(df['alpha'], errors='coerce')
    df['is_baseline'] = (df['prompt'] == df['steer']) & (df['alpha'] == '0.0')
    df = df.sort_values(['is_baseline', 'prompt', 'alpha_numeric', 'steer'], 
                        ascending=[False, True, True, True])
    df = df.drop(columns=['alpha_numeric', 'is_baseline'])
    
    per_combo = (df
        .groupby(["prompt","steer","alpha"])
        .agg(top1_rate=("is_top1_s","mean"),
             mean_rank_s=("rank_s","mean"),
             mean_rank_c=("rank_c","mean"),
             mean_delta_sc=("delta_sc","mean"),
             mean_margin=("margin_s_vs_next","mean"),
             n=("file","count"))
        .reset_index()
        .sort_values(["prompt","steer","alpha"])
    )
    
    suffix = "_clap" if use_clap else ""
    csv_all = os.path.join(out_dir, f"one_vs_all_samples{suffix}.csv")
    csv_sum = os.path.join(out_dir, f"one_vs_all_summary{suffix}.csv")
    df.to_csv(csv_all, index=False)
    per_combo.to_csv(csv_sum, index=False)
    print("[done] samples csv:", csv_all)
    print("[done] summary csv:", csv_sum)
    print(f"  Total rows: {len(df)} (including {(df['file'].str.startswith('baseline_')).sum()} baseline rows)")
    return df, per_combo

def main():
    ap = argparse.ArgumentParser("One-vs-All eval for ChatMusician combo steering")
    ap.add_argument("--run_dir", required=True,
                    help="Path to combo steering results directory")
    ap.add_argument("--target_composers", nargs="+", default=None,
                    help="Optional: filter prompt composers (default: evaluate all)")
    ap.add_argument("--target_alphas", nargs="+", type=float, required=True,
                    help="Alpha values to evaluate, e.g., 0.2 0.5 0.8")
    ap.add_argument("--layer", type=int, default=None,
                    help="Layer index for embeddings")
    ap.add_argument("--baseline_dict", type=str, required=True,
                    help="Path to pre-extracted baseline embeddings .pth file (REQUIRED)")
    ap.add_argument("--out", required=True,
                    help="Output directory for CSV files")
    ap.add_argument("--clap", action="store_true", help="Use CLAP embeddings")
    ap.add_argument("--no-baseline-rows", action="store_true",
                    help="Disable adding baseline self-comparison rows")
    args = ap.parse_args()

    out_dir = args.out
    if args.clap and not out_dir.endswith("_clap"):
        out_dir = out_dir + "_clap"
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Load baseline dict (required)
    print(f"Loading baseline dictionary from {args.baseline_dict}")
    baseline_dict = torch.load(args.baseline_dict, map_location="cpu", weights_only=False)
    if not isinstance(baseline_dict, dict):
        raise ValueError(f"Baseline file must contain a dictionary, got {type(baseline_dict)}")
    print(f"Loaded {len(baseline_dict)} baseline embeddings")
    print(f"Baseline composers: {list(baseline_dict.keys())}")
    
    eval_one_vs_all(args.run_dir, args.target_composers,
                    args.target_alphas, args.layer, "any", out_dir,
                    use_clap=args.clap, baseline_dict=baseline_dict,
                    include_baseline_rows=not args.no_baseline_rows)

if __name__ == "__main__":
    main()
