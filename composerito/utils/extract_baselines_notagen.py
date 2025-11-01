#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract baseline embeddings (coefficient=0.0/0.000) from a NotaGen run directory.
Saves a dictionary {composer_name: {instrument: embedding_tensor}} for use with one_vs_all_eval_notagen.py
"""

import os
import glob
import argparse
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List

def l2norm(x):
    x = np.asarray(x, np.float32)
    n = np.linalg.norm(x) + 1e-12
    return x / n

def short_name(full: str) -> str:
    return full.split("__", 1)[0] if "__" in full else full

def list_files(patterns: List[str], suffixes=(".pth", ".npy")) -> List[str]:
    out = []
    for pat in patterns:
        for p in glob.glob(pat):
            if p.lower().endswith(suffixes):
                out.append(p)
    return sorted(out)

def load_vec(fp: str, layer: Optional[int]) -> Optional[np.ndarray]:
    try:
        if fp.endswith(".npy"):
            v = np.load(fp).reshape(-1)
            return v
        blob = torch.load(fp, map_location="cpu", weights_only=False)
        if isinstance(blob, dict):
            if layer is not None:
                lk = f"layer{layer}"
                if lk in blob:
                    return np.asarray(blob[lk]).reshape(-1)
                if "layers" in blob and lk in blob["layers"]:
                    return np.asarray(blob["layers"][lk]).reshape(-1)
            # fallback: first tensor-like
            def walk(x):
                if torch.is_tensor(x):
                    return x.detach().cpu().numpy().reshape(-1)
                if isinstance(x, np.ndarray):
                    return x.reshape(-1)
                if isinstance(x, dict):
                    for k in x:
                        v = walk(x[k])
                        if v is not None:
                            return v
                if isinstance(x, (list, tuple)):
                    for it in x:
                        v = walk(it)
                        if v is not None:
                            return v
                return None
            return walk(blob)
        elif torch.is_tensor(blob) or isinstance(blob, np.ndarray):
            return np.asarray(blob).reshape(-1)
    except Exception as e:
        print(f"[WARN] load_vec failed: {fp} | {e}")
    return None

def find_composer_folders(run_dir: str) -> Dict[str, Dict]:
    """Find all composer folders and return {composer_name: {dir, full, instruments}}"""
    out = {}
    for cdir in sorted(glob.glob(os.path.join(run_dir, "composer=*"))):
        full = Path(cdir).name[len("composer="):]
        sname = short_name(full)
        instrs = [Path(p).name[len("instrumental_"):] 
                 for p in glob.glob(os.path.join(cdir, "instrumental_*"))]
        out[sname] = {"dir": cdir, "full": full, "instruments": sorted(instrs)}
    return out

def extract_baselines(
    run_dir: str,
    instruments: Optional[List[str]] = None,
    use_clap: bool = False,
    layer: Optional[int] = None,
    strategy: str = "any"
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Extract baseline embeddings (coeff=0.0/0.000) from run_dir.
    
    Args:
        run_dir: Root directory containing composer=* folders
        instruments: List of instruments to extract (None = all found)
        use_clap: If True, extract CLAP embeddings; else M3 embeddings
        layer: Layer index for M3 embeddings (ignored for CLAP)
        strategy: "any" = average all coeff=0 files for each composer+instrument
                 "self" = only use self-steering (steer_by_<composer>)
    
    Returns:
        Nested dictionary {composer_name: {instrument: embedding_vector}}
    """
    composer_folders = find_composer_folders(run_dir)
    baselines = {}
    
    print(f"Found {len(composer_folders)} composers in {run_dir}")
    print(f"Strategy: {strategy}, Use CLAP: {use_clap}")
    
    for composer, info in composer_folders.items():
        cdir = info["dir"]
        cfull = info["full"]
        available_instruments = info["instruments"]
        
        print(f"\nProcessing {composer}...")
        print(f"  Available instruments: {available_instruments}")
        
        baselines[composer] = {}
        
        # Filter instruments if specified
        target_instruments = instruments if instruments else available_instruments
        
        for instrument in target_instruments:
            if instrument not in available_instruments:
                print(f"  [SKIP] Instrument '{instrument}' not found for {composer}")
                continue
            
            print(f"  Processing instrument: {instrument}")
            
            # Find all coeff=0.0/0.000 directories
            cand_dirs = []
            
            if strategy == "self":
                # Only self-steering
                for steer_name in [composer, cfull]:
                    steer_dir = os.path.join(cdir, f"instrumental_{instrument}", f"steer_by_{steer_name}")
                    if os.path.isdir(steer_dir):
                        cand_dirs.extend(glob.glob(os.path.join(steer_dir, "0.000")))
                        cand_dirs.extend(glob.glob(os.path.join(steer_dir, "0.0")))
            else:  # any
                # All steering composers
                instr_dir = os.path.join(cdir, f"instrumental_{instrument}")
                if os.path.isdir(instr_dir):
                    cand_dirs.extend(glob.glob(os.path.join(instr_dir, "steer_by_*", "0.000")))
                    cand_dirs.extend(glob.glob(os.path.join(instr_dir, "steer_by_*", "0.0")))
            
            if not cand_dirs:
                print(f"    [WARN] No coeff=0 directories found for {composer}/{instrument}")
                continue
            
            print(f"    Found {len(cand_dirs)} coeff=0 directories")
            
            # Collect all embeddings
            vecs = []
            for d in cand_dirs:
                if not os.path.isdir(d):
                    continue
                
                # Check for sample subdirectories (sample_000, sample_001, etc.)
                sample_dirs = glob.glob(os.path.join(d, "sample_*"))
                if sample_dirs:
                    # Process each sample directory
                    for sample_dir in sample_dirs:
                        if use_clap:
                            files = list_files([os.path.join(sample_dir, "*.clap.pth")])
                        else:
                            files = list_files([os.path.join(sample_dir, "m3_*.pth")])
                        
                        for f in files:
                            v = load_vec(f, layer)
                            if v is not None and np.all(np.isfinite(v)):
                                vecs.append(l2norm(v))
                                print(f"      ✓ Loaded: {Path(sample_dir).name}/{Path(f).name}")
                else:
                    # Original logic: look directly in the coefficient directory
                    if use_clap:
                        files = list_files([os.path.join(d, "*.clap.pth")])
                    else:
                        files = list_files([os.path.join(d, "m3_*.pth")])
                    
                    for f in files:
                        v = load_vec(f, layer)
                        if v is not None and np.all(np.isfinite(v)):
                            vecs.append(l2norm(v))
                            print(f"      ✓ Loaded: {Path(f).name}")
            
            if not vecs:
                print(f"    [WARN] No valid embeddings found for {composer}/{instrument}")
                continue
            
            # Average and normalize
            mean_vec = l2norm(np.stack(vecs, 0).mean(0))
            baselines[composer][instrument] = mean_vec
            print(f"    ✓ Averaged {len(vecs)} embeddings, shape: {mean_vec.shape}")
    
    # Filter out composers with no instruments
    baselines = {k: v for k, v in baselines.items() if v}
    
    print(f"\n[Done] Extracted baselines for {len(baselines)} composers")
    for comp, instrs in baselines.items():
        print(f"  {comp}: {list(instrs.keys())}")
    
    return baselines

def main():
    parser = argparse.ArgumentParser(
        description="Extract baseline embeddings from NotaGen run directory"
    )
    parser.add_argument("--run_dir", required=True,
                       help="Path to run directory containing composer=* folders")
    parser.add_argument("--output", required=True,
                       help="Output path for baseline embeddings .pth file")
    parser.add_argument("--instruments", nargs="+", default=None,
                       help="Specific instruments to extract (default: all found)")
    parser.add_argument("--clap", action="store_true",
                       help="Extract CLAP embeddings (default: M3)")
    parser.add_argument("--layer", type=int, default=None,
                       help="Layer index for M3 embeddings (ignored for CLAP)")
    parser.add_argument("--strategy", choices=["any", "self"], default="any",
                       help="Baseline extraction strategy")
    
    args = parser.parse_args()
    
    # Extract baselines
    baselines = extract_baselines(
        run_dir=args.run_dir,
        instruments=args.instruments,
        use_clap=args.clap,
        layer=args.layer,
        strategy=args.strategy
    )
    
    if not baselines:
        print("[ERROR] No baselines extracted!")
        return
    
    # Save to file
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    
    # Convert numpy arrays to torch tensors for consistency
    baselines_torch = {}
    for composer, instruments in baselines.items():
        baselines_torch[composer] = {
            instr: torch.from_numpy(vec) 
            for instr, vec in instruments.items()
        }
    
    torch.save(baselines_torch, args.output)
    print(f"\n[Saved] Baseline embeddings to: {args.output}")
    print(f"  Composers: {list(baselines.keys())}")
    
    # Show structure
    for comp, instrs in baselines.items():
        for instr, vec in instrs.items():
            print(f"  {comp}/{instr}: shape {vec.shape}")

if __name__ == "__main__":
    main()
