#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# one_vs_all_eval_notagen.py
# NotaGen version with instrumental layer support and baseline dictionary option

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
    """Compute cosine similarity between two vectors, handling different tensor shapes"""
    # Convert to numpy if needed
    if hasattr(a, 'numpy'):
        a = a.numpy()
    if hasattr(b, 'numpy'):
        b = b.numpy()
    
    # Flatten to ensure 1D vectors
    a = a.flatten()
    b = b.flatten()
    
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    
    return 0.0 if na == 0 or nb == 0 else float(np.dot(a, b) / (na * nb))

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
    files = []
    
    # Check for sample_* subdirectories first
    sample_dirs = glob.glob(os.path.join(dirpath, "sample_*"))
    if sample_dirs:
        # Process each sample directory
        for sample_dir in sample_dirs:
            if use_clap:
                files.extend(list_files([os.path.join(sample_dir, "*.clap.pth")]))
            else:
                files.extend(list_files([os.path.join(sample_dir, "m3_*.pth")]))
    else:
        # Original logic: look directly in the given directory
        if use_clap:
            files = list_files([os.path.join(dirpath, "*.clap.pth")])
        else:
            files = list_files([os.path.join(dirpath, "m3_*.pth")])
    
    vecs = []
    for f in files:
        v = load_vec(f, layer)
        if v is not None and np.all(np.isfinite(v)):
            vecs.append(l2norm(v))
    
    if not vecs: 
        return None
    
    return l2norm(np.stack(vecs, 0).mean(0))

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

def extract_steer_name(steer_dir_name: str) -> str:
    """Extract composer/combo name from 'steer_by_XXX' directory name."""
    if steer_dir_name.startswith("steer_by_"):
        return steer_dir_name[9:]  # Remove "steer_by_" prefix
    return steer_dir_name

def find_all_steer_composers(run_dir: str, instrument: str, targets: List[str]) -> List[str]:
    """
    Find all unique steering composer/combo names across all prompt composers.
    Returns a list of unique steer names (including combos like 'Debussy-0.10__Mozart-0.90').
    """
    steer_names = set()
    
    # Scan all composer directories (not just targets)
    all_composer_dirs = glob.glob(os.path.join(run_dir, "composer=*"))
    print(f"[DEBUG] Scanning {len(all_composer_dirs)} composer directories")
    
    for cdir in all_composer_dirs:
        instr_dir = os.path.join(cdir, f"instrumental_{instrument}")
        if not os.path.isdir(instr_dir):
            continue
        
        # Find all steer_by_* directories
        steer_paths = glob.glob(os.path.join(instr_dir, "steer_by_*"))
        for steer_path in steer_paths:
            if os.path.isdir(steer_path):
                steer_dir_name = os.path.basename(steer_path)
                steer_name = extract_steer_name(steer_dir_name)
                steer_names.add(steer_name)
    
    print(f"[DEBUG] Found {len(steer_names)} unique steering names")
    return sorted(steer_names)

def eval_one_vs_all(run_dir: str, instrument: str, targets: Optional[List[str]], coefs: List[str],
                    layer: Optional[int], baseline_strategy: str, out_dir: str, 
                    use_clap: bool = False, baseline_dict: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
                    auto_discover_steers: bool = True, include_baseline_rows: bool = True):
    """
    Evaluate one-vs-all for NotaGen (with instrumental layer).
    
    Args:
        targets: Optional list of prompt composers to filter (None = evaluate all found)
        auto_discover_steers: If True, automatically discover all steer_by_* names in run_dir
        include_baseline_rows: If True, add rows for baseline (coef=0.0) self-comparisons
    """
    os.makedirs(out_dir, exist_ok=True)
    
    # Use pre-loaded baselines or load from run_dir
    if baseline_dict is not None:
        print(f"[info] Using pre-loaded baseline dictionary")
        if instrument not in next(iter(baseline_dict.values())):
            raise ValueError(f"Instrument '{instrument}' not found in baseline_dict")
        basemap = {comp: l2norm(instrs.get(instrument)) 
                  for comp, instrs in baseline_dict.items() 
                  if instrument in instrs}
        labels = sorted(basemap.keys())
        print(f"[info] Loaded {len(labels)} baselines for instrument '{instrument}'")
    else:
        if not targets:
            raise ValueError("Either provide --baseline_dict or --target_composers for baseline loading")
        basemap = load_baselines(run_dir, instrument, targets, layer, baseline_strategy, use_clap=use_clap)
        labels = sorted(basemap.keys())
    
    if not labels:
        raise RuntimeError("No baselines available. Check instrument/strategy/baseline_dict.")
    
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
                "coef": "0.0",
                "file": f"baseline_{prompt_comp}_{instrument}",
                **{f"sim_{L}": label2sim[L] for L in labels},
                "sim_target": sim_target,
                "sim_prompt": sim_prompt,
                "delta_sc": 0.0,
                "margin_s_vs_next": margin,
                "rank_s": rank_target,
                "rank_c": rank_prompt,
                "is_top1_s": is_top1,
            })
    
    # ===== Discover all steering composers/combos =====
    if auto_discover_steers:
        # For auto-discover, we need to know which prompt composers to scan
        # Use targets if provided, otherwise scan all composer=* directories
        scan_targets = targets if targets else []
        steer_composers = find_all_steer_composers(run_dir, instrument, scan_targets)
        print(f"[info] Auto-discovered {len(steer_composers)} steering names")
        # Show samples
        for i, sc in enumerate(steer_composers[:5]):
            print(f"  - {sc}")
        if len(steer_composers) > 5:
            print(f"  ... and {len(steer_composers) - 5} more")
    else:
        if not targets:
            raise ValueError("Must provide --target_composers when not using --auto-discover-steers")
        steer_composers = targets
    
    # ===== Process all or filtered composer directories =====
    all_composer_dirs = glob.glob(os.path.join(run_dir, "composer=*"))
    
    # Filter by targets if provided
    if targets:
        target_short_names = set(short_name(t) for t in targets)
        filtered_dirs = []
        for cdir in all_composer_dirs:
            comp_name = Path(cdir).name[len("composer="):]
            if short_name(comp_name) in target_short_names:
                filtered_dirs.append(cdir)
        all_composer_dirs = filtered_dirs
        print(f"\n[info] Filtering to {len(all_composer_dirs)} composer directories matching targets")
    else:
        print(f"\n[info] Processing all {len(all_composer_dirs)} composer directories")
    
    # DEBUG: Show what we're scanning
    print(f"\n[DEBUG] Scanning for embeddings:")
    print(f"  - Instrument: {instrument}")
    print(f"  - Coefficients: {coefs}")
    print(f"  - File pattern: {'*.clap.pth' if use_clap else 'm3*.pth'}")
    print(f"  - Steering composers: {len(steer_composers)}")
    
    file_count = 0
    dirs_with_files = 0
    
    for cdir in all_composer_dirs:
        comp_name = Path(cdir).name[len("composer="):]
        prompt_comp = short_name(comp_name)
        
        instr_dir = os.path.join(cdir, f"instrumental_{instrument}")
        if not os.path.isdir(instr_dir):
            print(f"[DEBUG] No instrumental_{instrument} in {comp_name}")
            continue
        
        # DEBUG: Check what steer_by_* directories exist
        steer_dirs = glob.glob(os.path.join(instr_dir, "steer_by_*"))
        if not steer_dirs:
            print(f"[DEBUG] No steer_by_* dirs in {comp_name}/instrumental_{instrument}")
            continue
        
        print(f"\n[DEBUG] {comp_name}: found {len(steer_dirs)} steer_by_* directories")
        
        for steer_name in steer_composers:
            steer_dir_name = f"steer_by_{steer_name}"
            steer_dir = os.path.join(instr_dir, steer_dir_name)
            
            if not os.path.isdir(steer_dir):
                continue
            
            # DEBUG: Check what coefficient directories exist
            coef_dirs_found = glob.glob(os.path.join(steer_dir, "*"))
            coef_dirs_found = [d for d in coef_dirs_found if os.path.isdir(d)]
            
            for k in coefs:
                coef_dir = os.path.join(steer_dir, str(k))
                
                if not os.path.isdir(coef_dir):
                    # DEBUG: Show what coef dirs actually exist
                    if coef_dirs_found:
                        actual_coefs = [os.path.basename(d) for d in coef_dirs_found]
                        print(f"[DEBUG] {comp_name}/{steer_dir_name}: coef {k} not found, have: {actual_coefs[:3]}")
                    continue
                
                # Check for sample_* subdirectories vs direct files
                sample_dirs = glob.glob(os.path.join(coef_dir, "sample_*"))
                
                if sample_dirs:
                    # NEW STRUCTURE: Process both individual samples and their average
                    print(f"[DEBUG] Found {len(sample_dirs)} sample subdirectories in {comp_name}/{steer_dir_name}/{k}")
                    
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
                        print(f"[DEBUG] {comp_name}/{steer_dir_name}/{k}: no valid embeddings in sample subdirectories")
                        continue
                    
                    file_count += len(individual_files)
                    dirs_with_files += 1
                    
                    # 1. Add individual sample records (preserving original behavior)
                    for i, (v, f) in enumerate(zip(all_embeddings, individual_files)):
                        sims = [cosine(v, basemap[L]) for L in labels]
                        label2sim = dict(zip(labels, sims))
                        
                        sim_target = np.nan
                        sim_prompt = label2sim.get(prompt_comp, np.nan)
                        
                        if "__" in steer_name or "-" in steer_name:
                            rank_target = np.nan
                            margin = np.nan
                            is_top1 = 0
                        else:
                            sim_target = label2sim.get(short_name(steer_name), np.nan)
                            order = np.argsort(-np.asarray(sims))
                            ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
                            rank_target = ranks.get(short_name(steer_name), np.nan)
                            skey = short_name(steer_name)
                            margin = sim_target - max([label2sim[L] for L in labels if L!=skey], default=np.nan)
                            is_top1 = int(rank_target==1) if np.isfinite(rank_target) else 0
                        
                        order = np.argsort(-np.asarray(sims))
                        ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
                        rank_prompt = ranks.get(prompt_comp, np.nan)
                        
                        rows.append({
                            "prompt": prompt_comp,
                            "steer": steer_name,
                            "coef": str(k),
                            "file": os.path.basename(f),
                            **{f"sim_{L}": label2sim[L] for L in labels},
                            "sim_target": sim_target,
                            "sim_prompt": sim_prompt,
                            "delta_sc": sim_target - sim_prompt,
                            "margin_s_vs_next": margin,
                            "rank_s": rank_target,
                            "rank_c": rank_prompt,
                            "is_top1_s": is_top1,
                        })
                    
                    # 2. Add averaged record (new functionality)
                    mean_vec = l2norm(np.stack(all_embeddings, 0).mean(0))
                    sims = [cosine(mean_vec, basemap[L]) for L in labels]
                    label2sim = dict(zip(labels, sims))
                    
                    sim_target = np.nan
                    sim_prompt = label2sim.get(prompt_comp, np.nan)
                    
                    if "__" in steer_name or "-" in steer_name:
                        rank_target = np.nan
                        margin = np.nan
                        is_top1 = 0
                    else:
                        sim_target = label2sim.get(short_name(steer_name), np.nan)
                        order = np.argsort(-np.asarray(sims))
                        ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
                        rank_target = ranks.get(short_name(steer_name), np.nan)
                        skey = short_name(steer_name)
                        margin = sim_target - max([label2sim[L] for L in labels if L!=skey], default=np.nan)
                        is_top1 = int(rank_target==1) if np.isfinite(rank_target) else 0
                    
                    order = np.argsort(-np.asarray(sims))
                    ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
                    rank_prompt = ranks.get(prompt_comp, np.nan)
                    
                    rows.append({
                        "prompt": prompt_comp,
                        "steer": steer_name,
                        "coef": str(k),
                        "file": f"AVERAGED_from_{len(all_embeddings)}_samples",
                        **{f"sim_{L}": label2sim[L] for L in labels},
                        "sim_target": sim_target,
                        "sim_prompt": sim_prompt,
                        "delta_sc": sim_target - sim_prompt,
                        "margin_s_vs_next": margin,
                        "rank_s": rank_target,
                        "rank_c": rank_prompt,
                        "is_top1_s": is_top1,
                    })
                    
                else:
                    # OLD STRUCTURE: Direct files in coefficient directory
                    if use_clap:
                        gen_files = list_files([os.path.join(coef_dir, "*.clap.pth")])
                    else:
                        gen_files = list_files([os.path.join(coef_dir, "m3_*.pth")])
                    
                    if not gen_files:
                        print(f"[DEBUG] {comp_name}/{steer_dir_name}/{k}: no embedding files found")
                        continue
                    
                    file_count += len(gen_files)
                    dirs_with_files += 1
                    print(f"[DEBUG] Found {len(gen_files)} files directly in {comp_name}/{steer_dir_name}/{k}")
                    
                    # Process each file individually (original behavior)
                    for f in gen_files:
                        v = load_vec(f, layer)
                        if v is None or not np.all(np.isfinite(v)):
                            continue
                        
                        v = l2norm(v)
                        sims = [cosine(v, basemap[L]) for L in labels]
                        label2sim = dict(zip(labels, sims))
                        
                        sim_target = np.nan
                        sim_prompt = label2sim.get(prompt_comp, np.nan)
                        
                        if "__" in steer_name or "-" in steer_name:
                            rank_target = np.nan
                            margin = np.nan
                            is_top1 = 0
                        else:
                            sim_target = label2sim.get(short_name(steer_name), np.nan)
                            order = np.argsort(-np.asarray(sims))
                            ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
                            rank_target = ranks.get(short_name(steer_name), np.nan)
                            skey = short_name(steer_name)
                            margin = sim_target - max([label2sim[L] for L in labels if L!=skey], default=np.nan)
                            is_top1 = int(rank_target==1) if np.isfinite(rank_target) else 0
                        
                        order = np.argsort(-np.asarray(sims))
                        ranks = {labels[i]: (r+1) for r,i in enumerate(order)}
                        rank_prompt = ranks.get(prompt_comp, np.nan)
                        
                        rows.append({
                            "prompt": prompt_comp,
                            "steer": steer_name,
                            "coef": str(k),
                            "file": os.path.basename(f),
                            **{f"sim_{L}": label2sim[L] for L in labels},
                            "sim_target": sim_target,
                            "sim_prompt": sim_prompt,
                            "delta_sc": sim_target - sim_prompt,
                            "margin_s_vs_next": margin,
                            "rank_s": rank_target,
                            "rank_c": rank_prompt,
                            "is_top1_s": is_top1,
                        })
    
    print(f"\n[info] Processed {file_count} embedding files from {dirs_with_files} directories")
    
    if not rows:
        print("[WARN] no generated files found for given settings.")
        print(f"[DEBUG] NotaGen structure: <run_dir>/composer=*/instrumental_{instrument}/steer_by_*/{{coef}}/")
        print(f"[DEBUG] Looking for: {'*.clap.pth' if use_clap else 'm3_*.pth'}")
        return None, None
    
    df = pd.DataFrame(rows)
    
    # Sort: baselines first, then by prompt, coef, steer
    df['coef_numeric'] = pd.to_numeric(df['coef'], errors='coerce')
    df['is_baseline'] = (df['prompt'] == df['steer']) & (df['coef'] == '0.0')
    df = df.sort_values(['is_baseline', 'prompt', 'coef_numeric', 'steer'], 
                        ascending=[False, True, True, True])
    df = df.drop(columns=['coef_numeric', 'is_baseline'])
    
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
    ap = argparse.ArgumentParser("One-vs-All eval for NotaGen (with instrumental layer)")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--target_instrument", required=True, help="e.g., Keyboard, Chamber")
    ap.add_argument("--target_composers", nargs="+", default=None,
                    help="Optional: filter prompt composers to evaluate (default: evaluate all)")
    ap.add_argument("--target_coefficients", nargs="+", required=True, 
                    help="e.g., 0.2 0.5 0.8")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--baseline_strategy", choices=["any","self"], default="any")
    ap.add_argument("--baseline_dict", type=str, required=True,
                    help="Path to pre-extracted baseline embeddings .pth file (REQUIRED for combo steering)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--clap", action="store_true", help="Use CLAP embeddings")
    ap.add_argument("--auto-discover-steers", action="store_true", default=True,
                    help="Auto-discover all steer_by_* names (including combos)")
    ap.add_argument("--no-baseline-rows", action="store_true",
                    help="Disable adding baseline self-comparison rows")
    args = ap.parse_args()

    out_dir = args.out
    if args.clap and not out_dir.endswith("_clap"):
        out_dir = out_dir + "_clap"
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Load baseline dict (now required)
    print(f"Loading baseline dictionary from {args.baseline_dict}")
    baseline_dict = torch.load(args.baseline_dict, map_location="cpu", weights_only=False)
    if not isinstance(baseline_dict, dict):
        raise ValueError(f"Baseline file must contain a dictionary, got {type(baseline_dict)}")
    first_comp = next(iter(baseline_dict.values()))
    if not isinstance(first_comp, dict):
        raise ValueError(f"Baseline dict must have structure {{composer: {{instrument: tensor}}}}")
    print(f"Loaded baselines for {len(baseline_dict)} composers")
    all_instruments = set()
    for instrs in baseline_dict.values():
        all_instruments.update(instrs.keys())
    print(f"Available instruments: {sorted(all_instruments)}")
    
    eval_one_vs_all(args.run_dir, args.target_instrument, args.target_composers,
                    args.target_coefficients, args.layer, args.baseline_strategy, out_dir,
                    use_clap=args.clap, baseline_dict=baseline_dict,
                    auto_discover_steers=args.auto_discover_steers,
                    include_baseline_rows=not args.no_baseline_rows)

if __name__ == "__main__":
    main()
