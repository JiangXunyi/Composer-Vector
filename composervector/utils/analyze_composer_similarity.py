# analyze_composer_similarity.py
# Analyze cosine similarity between original and steered generations for target composers.
# For each target composer, find original generations and steered results, then compute
# cosine similarities using NotaGen encoder embeddings.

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

# ---- NotaGen imports (adjust path if needed)
from composervector.models.notagen_config import *
from composervector.models.notagen import NotaGenLMHeadModel, Patchilizer
from transformers import GPT2Config

# ----------------------------
# Helpers
# ----------------------------
def load_model(device: torch.device):
    patch_config = GPT2Config(
        num_hidden_layers=PATCH_NUM_LAYERS,
        max_length=PATCH_LENGTH,
        max_position_embeddings=PATCH_LENGTH,
        n_embd=HIDDEN_SIZE,
        num_attention_heads=HIDDEN_SIZE // 64,
        vocab_size=1,
    )
    byte_config = GPT2Config(
        num_hidden_layers=CHAR_NUM_LAYERS,
        max_length=PATCH_SIZE + 1,
        max_position_embeddings=PATCH_SIZE + 1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=HIDDEN_SIZE // 64,
        vocab_size=128,
    )
    model = NotaGenLMHeadModel(encoder_config=patch_config, decoder_config=byte_config)
    ckpt = torch.load(INFERENCE_WEIGHTS_PATH, map_location=device)
    model.load_state_dict(ckpt["model"])
    model = model.to(device)
    model.eval()
    patchilizer = Patchilizer()
    print(f"Model loaded with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters")
    return model, patchilizer

def to_np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def embed_abc_last_patch(model, patchilizer, abc_path: str, device: torch.device) -> Optional[torch.Tensor]:
    """Return last-patch vector (H,) for a single ABC file."""
    try:
        with open(abc_path, "r", encoding="utf-8") as f:
            abc = f.read()
        patches = patchilizer.encode_generate(abc)           # List[List[int]]
        flat = [t for seg in patches for t in seg]
        rem = len(flat) % PATCH_SIZE
        if rem != 0:
            pad = getattr(patchilizer, "special_token_id", 0)
            flat += [pad] * (PATCH_SIZE - rem)
        tens = torch.tensor(flat, dtype=torch.long, device=device).view(1, -1, PATCH_SIZE)
        with torch.no_grad():
            out = model.patch_level_decoder(tens)
            if isinstance(out, dict) and "last_hidden_state" in out:
                hid = out["last_hidden_state"]
            else:
                hid = out
            v = hid[0, -1, :].detach().cpu().float()  # (H,)
        return v
    except Exception as e:
        print(f"[WARN] embed failed for {abc_path}: {e}")
        return None

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    return float(np.dot(a, b) / (na * nb))

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def composer_name_match(target_composer: str, full_composer_name: str) -> bool:
    """
    Check if full_composer_name contains target_composer (case insensitive substring match).
    Handles formats like 'Bach__Johann_Sebastian' -> matches 'Bach'
    """
    # Split by underscores and check each part
    name_parts = full_composer_name.replace('__', '_').split('_')
    target_lower = target_composer.lower()
    
    for part in name_parts:
        if target_lower in part.lower():
            return True
    
    # Also check the full name for direct substring match
    return target_lower in full_composer_name.lower()

def find_valid_folders(run_dir: str, target_composers: List[str]) -> List[Dict]:
    """
    Find valid composer folders that match target composers.
    
    Returns:
    [
        {
            "dir": "<ts>/composer=Bach__Johann_Sebastian/",
            "prompt_composer": "Bach__Johann_Sebastian", 
            "matched_target": "Bach",
            "available_instruments": ["Keyboard", "Chamber", ...],
            "available_coefficients": ["-0.5", "-0.2", "0.0", "0.2", "0.5"]
        },
        ...
    ]
    """
    valid_folders = []
    composer_dirs = sorted(glob.glob(os.path.join(run_dir, "composer=*")))
    
    print(f"Found {len(composer_dirs)} composer directories")
    
    for comp_dir in composer_dirs:
        prompt_comp = Path(comp_dir).name[len("composer="):]
        
        # Check if this composer matches any target composer
        matched_target = None
        for target_composer in target_composers:
            if composer_name_match(target_composer, prompt_comp):
                matched_target = target_composer
                break
        
        if matched_target is None:
            continue
        
        print(f"Found valid composer: {prompt_comp} -> {matched_target}")
        
        # Find available instruments
        instruments = []
        for instr_dir in glob.glob(os.path.join(comp_dir, "instrumental_*")):
            instrument = Path(instr_dir).name[len("instrumental_"):]
            instruments.append(instrument)
        
        # Find available coefficients (from any instrument directory)
        coefficients = set()
        if instruments:
            sample_instr_dir = os.path.join(comp_dir, f"instrumental_{instruments[0]}")
            for coeff_dir in glob.glob(os.path.join(sample_instr_dir, "*")):
                if os.path.isdir(coeff_dir):
                    coeff_name = Path(coeff_dir).name
                    # Only include known coefficient values
                    if coeff_name in ["-0.5", "-0.2", "0.0", "0.000", "0.2", "0.5"]:
                        coefficients.add(coeff_name)
        
        if instruments:
            valid_folders.append({
                "dir": comp_dir,
                "prompt_composer": prompt_comp,
                "matched_target": matched_target,
                "available_instruments": sorted(instruments),
                "available_coefficients": sorted(list(coefficients))
            })
    
    return valid_folders

def compute_similarity_matrix_nxn(model, patchilizer, device: torch.device,
                                valid_folders: List[Dict], target_composers: List[str],
                                instrument: str, coefficient: str) -> Tuple[np.ndarray, List[str]]:
    """
    Compute n×n similarity matrix for target composers.
    
    Returns:
        similarity_matrix: shape (n, n) where n = len(target_composers)
        composer_labels: list of composer names corresponding to matrix indices
    """
    n = len(target_composers)
    similarity_matrix = np.full((n, n), np.nan)
    composer_labels = target_composers.copy()
    
    # Create mapping from target composer to valid folder
    composer_to_folder = {}
    for folder in valid_folders:
        target = folder["matched_target"]
        if target in composer_to_folder:
            print(f"[WARN] Multiple folders for {target}, using first one")
            continue
        composer_to_folder[target] = folder
    
    print(f"Computing {n}×{n} similarity matrix for instrument={instrument}, coefficient={coefficient}")
    
    # Compute similarities
    for i, prompt_composer in enumerate(target_composers):
        if prompt_composer not in composer_to_folder:
            print(f"  [WARN] No valid folder for prompt composer: {prompt_composer}")
            continue
            
        prompt_folder = composer_to_folder[prompt_composer]
        
        # Get baseline (coefficient 0) file for prompt composer
        # Try direct path first (original structure)
        baseline_pattern = os.path.join(
            prompt_folder["dir"], 
            f"instrumental_{instrument}",
            "0.000",
            "generated_*.abc"
        )
        baseline_files = glob.glob(baseline_pattern)
        
        # If not found, try with steer_by_<composer> structure using matched target name
        if not baseline_files:
            baseline_pattern_steer = os.path.join(
            prompt_folder["dir"], 
            f"instrumental_{instrument}",
            f"steer_by_{prompt_composer}",  # Use target composer name instead of full name
            "0.000",
            "generated_*.abc"
            )
            baseline_files = glob.glob(baseline_pattern_steer)
        
        # Try alternative coefficient naming with target composer name
        if not baseline_files:
            baseline_pattern_alt = os.path.join(
            prompt_folder["dir"], 
            f"instrumental_{instrument}",
            f"steer_by_{prompt_composer}",  # Use target composer name instead of full name
            "0.0",
            "generated_*.abc"
            )
            baseline_files = glob.glob(baseline_pattern_alt)
        
        # Try with full composer name as fallback
        if not baseline_files:
            baseline_pattern_full = os.path.join(
            prompt_folder["dir"], 
            f"instrumental_{instrument}",
            f"steer_by_{prompt_folder['prompt_composer']}",
            "0.000",
            "generated_*.abc"
            )
            baseline_files = glob.glob(baseline_pattern_full)
        
        if not baseline_files:
            print(f"  [WARN] No baseline file for {prompt_composer} / {instrument}")
            print(f"    Tried: {baseline_pattern}")
            print(f"    Tried: {baseline_pattern_steer}")
            print(f"    Tried: {baseline_pattern_alt}")
            if 'baseline_pattern_full' in locals():
                print(f"    Tried: {baseline_pattern_full}")
            continue
            
        baseline_file = baseline_files[0]  # Use first file if multiple
        baseline_embedding = embed_abc_last_patch(model, patchilizer, baseline_file, device)
        
        if baseline_embedding is None:
            print(f"  [WARN] Failed to embed baseline for {prompt_composer}")
            continue
        
        baseline_np = to_np(baseline_embedding)
        
        # Compare with steered versions for each target composer
        for j, steer_composer in enumerate(target_composers):
            if steer_composer not in composer_to_folder:
                continue
                
            steer_folder = composer_to_folder[steer_composer]
            
            # Find steered file: prompt_composer steered by steer_composer with given coefficient
            # Try multiple patterns for steered files
            steer_patterns = [
                # Direct coefficient folder
                os.path.join(
                    prompt_folder["dir"],
                    f"instrumental_{instrument}",
                    coefficient,
                    "generated_*.abc"
                ),
                # steer_by_<target_name>/coefficient/
                os.path.join(
                    prompt_folder["dir"],
                    f"instrumental_{instrument}",
                    f"steer_by_{steer_composer}",
                    coefficient,
                    "generated_*.abc"
                ),
                # steer_by_<full_name>/coefficient/
                os.path.join(
                    prompt_folder["dir"],
                    f"instrumental_{instrument}",
                    f"steer_by_{steer_folder['prompt_composer']}",
                    coefficient,
                    "generated_*.abc"
                )
            ]
            
            steer_files = []
            for pattern in steer_patterns:
                steer_files = glob.glob(pattern)
                if steer_files:
                    break
            
            if not steer_files:
                print(f"  [WARN] No steered file for {prompt_composer} -> {steer_composer} (coeff={coefficient})")
                print(f"    Tried patterns: {steer_patterns}")
                continue
            
            steer_file = steer_files[0]
            steer_embedding = embed_abc_last_patch(model, patchilizer, steer_file, device)
            
            if steer_embedding is None:
                print(f"  [WARN] Failed to embed steered file for {prompt_composer} -> {steer_composer}")
                continue
            
            steer_np = to_np(steer_embedding)
            similarity = cosine_sim(baseline_np, steer_np)
            similarity_matrix[i, j] = similarity
            
            print(f"  Similarity({prompt_composer} -> {steer_composer}): {similarity:.4f}")
    
    return similarity_matrix, composer_labels

def plot_similarity_heatmap(save_dir: str, similarity_matrix: np.ndarray, composer_labels: List[str],
                          instrument: str, coefficient: str):
    """Generate heatmap visualization for n×n similarity matrix"""
    
    if similarity_matrix.size == 0:
        print(f"  [WARN] Empty similarity matrix, skipping heatmap")
        return
    
    plt.figure(figsize=(max(8, len(composer_labels) * 0.8), max(6, len(composer_labels) * 0.8)))
    
    # Handle NaN values for visualization
    masked_matrix = np.ma.masked_invalid(similarity_matrix)
    
    sns.heatmap(
        masked_matrix,
        xticklabels=composer_labels,
        yticklabels=composer_labels,
        annot=True,
        fmt='.3f',
        cmap='viridis',
        cbar_kws={'label': 'Cosine Similarity'},
        square=True
    )
    
    plt.title(f'Cosine Similarity Matrix\nInstrument: {instrument}, Coefficient: {coefficient}')
    plt.xlabel('Steering Composer')
    plt.ylabel('Prompt Composer')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    heatmap_path = os.path.join(save_dir, f"similarity_matrix_{instrument}_{coefficient}.png")
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Heatmap saved to: {heatmap_path}")
    return heatmap_path

def save_similarity_csv(save_dir: str, similarity_matrix: np.ndarray, composer_labels: List[str],
                       instrument: str, coefficient: str):
    """Save similarity matrix to CSV"""
    csv_path = os.path.join(save_dir, f"similarity_matrix_{instrument}_{coefficient}.csv")
    
    # Create DataFrame for easier handling
    df = pd.DataFrame(similarity_matrix, 
                     index=[f"prompt_{label}" for label in composer_labels],
                     columns=[f"steer_{label}" for label in composer_labels])
    
    df.to_csv(csv_path)
    print(f"  CSV saved to: {csv_path}")
    return csv_path

def main():
    ap = argparse.ArgumentParser(description="Analyze n×n cosine similarity matrix between target composers")
    ap.add_argument("--run_dir", required=True,
                    help="Path to a run timestamp directory (the parent of composer=... folders)")
    ap.add_argument("--save_dir", default=None,
                    help="Where to save analysis outputs (default: <run_dir>/analysis_composer_similarity)")
    ap.add_argument("--device", default="auto", choices=["auto","cpu","cuda"], 
                    help="Device to embed output files")
    ap.add_argument("--target_composers", nargs='+', 
                    default=['Bach', 'Debussy', 'Mozart'],
                    help="List of target composers to analyze (will create n×n matrix)")
    ap.add_argument("--target_instruments", nargs='+', default=["Chamber"],
                    help="Target instruments to analyze")
    ap.add_argument("--target_coefficients", nargs='+', type=str, 
                    default=["-0.500", "-0.200", "0.200", "0.500"],
                    help="List of coefficients to analyze (as strings)")
    
    args = ap.parse_args()

    # Device setup
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    print(f"Using device: {device}")
    print(f"Target composers: {args.target_composers}")
    print(f"Target instruments: {args.target_instruments}")
    print(f"Target coefficients: {args.target_coefficients}")

    # Load model
    print("Loading NotaGen model...")
    model, patchilizer = load_model(device)

    # Find valid folders
    print(f"Scanning for valid composer folders in: {args.run_dir}")
    valid_folders = find_valid_folders(args.run_dir, args.target_composers)
    
    if not valid_folders:
        print("No valid composer folders found!")
        print(f"Expected structure: <run_dir>/composer=<>/instrumental_<>/<coefficient>/generated_*.abc")
        sys.exit(1)
    
    print(f"Found {len(valid_folders)} valid composer folders:")
    for folder in valid_folders:
        print(f"  {folder['matched_target']} -> {folder['prompt_composer']}")

    # Setup save directory
    save_root = args.save_dir or os.path.join(args.run_dir, "analysis_composer_similarity")
    ensure_dir(save_root)
    print(f"Saving results to: {save_root}")

    # Compute similarity matrices for each instrument and coefficient combination
    all_results = {}
    
    for instrument in args.target_instruments:
        print(f"\n{'='*50}")
        print(f"Processing instrument: {instrument}")
        print(f"{'='*50}")
        
        for coefficient in args.target_coefficients:
            print(f"\nProcessing coefficient: {coefficient}")
            
            # Compute n×n similarity matrix
            similarity_matrix, composer_labels = compute_similarity_matrix_nxn(
                model, patchilizer, device, valid_folders, args.target_composers,
                instrument, coefficient
            )
            
            # Save results
            matrix_dir = ensure_dir(os.path.join(save_root, f"{instrument}"))
            
            csv_path = save_similarity_csv(matrix_dir, similarity_matrix, composer_labels,
                                         instrument, coefficient)
            heatmap_path = plot_similarity_heatmap(matrix_dir, similarity_matrix, composer_labels,
                                                 instrument, coefficient)
            
            # Store results
            key = f"{instrument}_{coefficient}"
            all_results[key] = {
                "instrument": instrument,
                "coefficient": coefficient,
                "similarity_matrix": similarity_matrix,
                "composer_labels": composer_labels,
                "csv_path": csv_path,
                "heatmap_path": heatmap_path
            }
    
    # Generate summary report
    summary_path = os.path.join(save_root, "analysis_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Composer Similarity Analysis Summary (n×n matrices)\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Target composers: {args.target_composers}\n")
        f.write(f"Target instruments: {args.target_instruments}\n")
        f.write(f"Target coefficients: {args.target_coefficients}\n\n")
        
        f.write(f"Valid composer folders found: {len(valid_folders)}\n")
        for folder in valid_folders:
            f.write(f"  {folder['matched_target']} -> {folder['prompt_composer']}\n")
        f.write("\n")
        
        f.write("Results generated:\n")
        for key, result in all_results.items():
            similarity_matrix = result["similarity_matrix"]
            valid_similarities = similarity_matrix[~np.isnan(similarity_matrix)]
            
            f.write(f"  {key}:\n")
            if len(valid_similarities) > 0:
                f.write(f"    Valid similarities: {len(valid_similarities)}/{similarity_matrix.size}\n")
                f.write(f"    Mean: {np.mean(valid_similarities):.4f}\n")
                f.write(f"    Std:  {np.std(valid_similarities):.4f}\n")
                f.write(f"    Min:  {np.min(valid_similarities):.4f}\n")
                f.write(f"    Max:  {np.max(valid_similarities):.4f}\n")
            else:
                f.write(f"    No valid similarities computed\n")
            f.write(f"    CSV: {result['csv_path']}\n")
            f.write(f"    Heatmap: {result['heatmap_path']}\n\n")
    
    print(f"\nAnalysis complete! Results saved to: {save_root}")
    print(f"Generated {len(all_results)} similarity matrices")
    print(f"Summary report: {summary_path}")

if __name__ == "__main__":
    main()
