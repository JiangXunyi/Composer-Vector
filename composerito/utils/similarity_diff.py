#!/usr/bin/env python3
# make_heatmap_steer_gain.py
import os, re, glob, json, math, argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from collections import defaultdict
from typing import List, Dict, Tuple

def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, ord=2, axis=-1, keepdims=True) + 1e-12
    return x / n

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

# ------------------------ ASAP centroids (layer l*) ------------------------
def load_asap_centroids(asap_path: str, layer: int):
    result = torch.load(asap_path, map_location="cpu")
    layer_key = f"layer{layer}"
    layers = result.get("layers", {})
    layer_blob = layers.get(layer_key, {})
    centroids = {}
    for comp, pieces in layer_blob.items():
        vecs = []
        for _, emb in pieces.items():
            v = emb.detach().cpu().numpy().reshape(-1)
            vecs.append(v)
        if vecs:
            V = l2norm(np.stack(vecs, axis=0))
            mu = V.mean(axis=0)
            centroids[comp] = l2norm(mu)
    # stable composer order
    composers = sorted(centroids.keys())
    return centroids, composers

# ------------------------ Generated embeddings (prompt c, steer s) ---------
def load_generated_embeddings(run_dir: str, layer: int, target_composers: List[str], 
                            target_instruments: List[str], target_coefficients: List[str]):
    """
    Load M3 embeddings from structured directory:
    run_dir/composer=<>/instrumental_<>/steer_by_<>/<coef>/m3*.pth
    
    Returns:
      baseline_embeddings[(prompt_composer)] -> list[np.ndarray]  (coef=0.000 embeddings)
      steered_embeddings[(prompt_composer, steer_composer, coef)] -> list[np.ndarray]
      available_prompts, available_steers
    """
    baseline_embeddings = defaultdict(list)
    steered_embeddings = defaultdict(list)
    
    layer_key = f"layer{layer}"
    
    def _load_embedding(fp):
        """Load embedding from .pth file"""
        try:
            blob = torch.load(fp, map_location="cpu")
            if isinstance(blob, torch.Tensor):
                return blob.detach().cpu().numpy().reshape(-1)
            elif isinstance(blob, dict) and layer_key in blob:
                return np.asarray(blob[layer_key]).reshape(-1)
            elif isinstance(blob, dict):
                # Try to find any tensor-like value
                for v in blob.values():
                    if isinstance(v, torch.Tensor):
                        return v.detach().cpu().numpy().reshape(-1)
            return None
        except Exception as e:
            print(f"[WARN] Failed to load {fp}: {e}")
            return None
    
    def _normalize_composer_name(name: str) -> str:
        """Convert file-safe composer name back to readable format"""
        return name.replace("__", ", ").replace("_", " ")
    
    def _composer_name_match(target: str, full_name: str) -> bool:
        """Check if target composer matches the full folder name"""
        normalized = _normalize_composer_name(full_name)
        return target.lower() in normalized.lower()
    
    print(f"[INFO] Scanning {run_dir} for embeddings...")
    
    # Find all m3*.pth files recursively
    pattern = os.path.join(run_dir, "**", "m3*.pth")
    all_files = glob.glob(pattern, recursive=True)
    print(f"[INFO] Found {len(all_files)} m3*.pth files")
    
    processed_count = 0
    for fp in all_files:
        # Parse directory structure
        # Expected: .../composer=X/instrumental_Y/steer_by_Z/COEF/m3*.pth
        path_parts = fp.split(os.sep)
        
        composer_folder = None
        instrument = None
        steer_folder = None
        coef = None
        
        for i, part in enumerate(path_parts):
            if part.startswith("composer="):
                composer_folder = part[len("composer="):]
            elif part.startswith("instrumental_"):
                instrument = part[len("instrumental_"):]
            elif part.startswith("steer_by_"):
                steer_folder = part[len("steer_by_"):]
                # The next part should be the coefficient
                if i + 1 < len(path_parts):
                    coef = path_parts[i + 1]
        
        if not all([composer_folder, instrument, steer_folder, coef]):
            continue
            
        # Filter by target instruments
        if instrument not in target_instruments:
            continue
            
        # Match composer names
        prompt_composer = None
        for target in target_composers:
            if _composer_name_match(target, composer_folder):
                prompt_composer = target
                break
        
        if not prompt_composer:
            continue
            
        # Match steer composer
        steer_composer = None
        for target in target_composers:
            if _composer_name_match(target, steer_folder):
                steer_composer = target
                break
        
        if not steer_composer:
            continue
        
        # Load embedding
        embedding = _load_embedding(fp)
        if embedding is None:
            continue
            
        processed_count += 1
        
        # Check if this is baseline (coef=0.000) or steered
        try:
            coef_val = float(coef)
            if abs(coef_val) < 1e-9:  # baseline
                baseline_embeddings[prompt_composer].append(embedding)
                print(f"[DEBUG] Loaded baseline: {prompt_composer} -> {embedding.shape}")
            elif str(coef) in target_coefficients:  # steered
                key = (prompt_composer, steer_composer, coef)
                steered_embeddings[key].append(embedding)
                print(f"[DEBUG] Loaded steered: {prompt_composer} -> {steer_composer} (coef={coef}) -> {embedding.shape}")
        except ValueError:
            continue
    
    print(f"[INFO] Processed {processed_count} embedding files")
    print(f"[INFO] Found baselines for: {list(baseline_embeddings.keys())}")
    print(f"[INFO] Found steered embeddings: {len(steered_embeddings)} combinations")
    
    available_prompts = sorted(baseline_embeddings.keys())
    available_steers = sorted(set(key[1] for key in steered_embeddings.keys()))
    
    return baseline_embeddings, steered_embeddings, available_prompts, available_steers


# ------------------------ Bootstrap over samples to mark significance -------
def bootstrap_diff_of_means(a_list, b_list, iters=2000, rng=None):
    """
    Nonparametric bootstrap for mean(a) - mean(b).
    Returns (mean_diff, (lo, hi)) 95% CI.
    """
    rng = np.random.default_rng() if rng is None else rng
    a = np.asarray(a_list, dtype=np.float32)
    b = np.asarray(b_list, dtype=np.float32)
    if len(a) == 0 or len(b) == 0:
        return np.nan, (np.nan, np.nan)
    diffs = []
    nA, nB = len(a), len(b)
    for _ in range(iters):
        sa = a[rng.integers(0, nA, nA)]
        sb = b[rng.integers(0, nB, nB)]
        diffs.append(sa.mean() - sb.mean())
    diffs = np.sort(np.asarray(diffs))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(a.mean() - b.mean()), (float(lo), float(hi))

# ------------------------ Main pipeline ------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asap_path", type=str, required=True,
                    help="ASAP embeddings .pth path")
    ap.add_argument("--run_dir", type=str, required=True,
                    help="Directory holding generated embeddings")
    ap.add_argument("--target_composers", nargs="+", default=["Bach", "Chopin"],
                    help="Target composers to analyze")
    ap.add_argument("--target_coefficients", nargs="+", default=["0.200", "0.500"],
                    help="Coefficients to analyze (excluding 0.000 baseline)")
    ap.add_argument("--target_instruments", nargs="+", default=["Keyboard"],
                    help="Instruments to analyze")
    ap.add_argument("--layer", type=int, default=19)
    ap.add_argument("--out", type=str, default="./figs")
    ap.add_argument("--iters", type=int, default=2000,
                    help="bootstrap iters for CI")
    ap.add_argument("--dpi", type=int, default=220)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    layer_key = f"layer{args.layer}"

    # 1) ASAP centroids μ_s at layer l*
    centroids, composers = load_asap_centroids(args.asap_path, args.layer)
    print(f"[info] centroids loaded for {len(centroids)} composers at {layer_key}")
    
    # Filter centroids to only include target composers
    available_centroids = {c: centroids[c] for c in args.target_composers if c in centroids}
    print(f"[info] available centroids for targets: {list(available_centroids.keys())}")

    # 2) Load embeddings with new structure
    baseline_embeddings, steered_embeddings, available_prompts, available_steers = load_generated_embeddings(
        args.run_dir, args.layer, args.target_composers, args.target_instruments, args.target_coefficients
    )
    
    print(f"[info] found prompts={len(available_prompts)}, steers={len(available_steers)}")
    
    # Process each coefficient
    for coef in args.target_coefficients:
        print(f"\n[info] Processing coefficient: {coef}")
        
        # 3) Compute similarity differences for this coefficient
        n = len(args.target_composers)
        similarity_matrix = np.full((n, n), np.nan, dtype=np.float32)
        baseline_similarities = np.full((n, len(available_centroids)), np.nan, dtype=np.float32)
        steered_similarities = np.full((n, n, len(available_centroids)), np.nan, dtype=np.float32)
        
        for i, prompt_composer in enumerate(args.target_composers):
            if prompt_composer not in baseline_embeddings:
                print(f"[warn] no baseline embeddings for {prompt_composer}")
                continue
                
            # Calculate baseline similarities (prompt vs all centroids)
            baseline_vecs = baseline_embeddings[prompt_composer]
            for k, (centroid_name, centroid_vec) in enumerate(available_centroids.items()):
                sims = []
                for vec in baseline_vecs:
                    vec_norm = l2norm(vec)
                    sim = cosine(vec_norm, centroid_vec)
                    sims.append(sim)
                if sims:
                    baseline_similarities[i, k] = np.mean(sims)
                    
            for j, steer_composer in enumerate(args.target_composers):
                key = (prompt_composer, steer_composer, coef)
                if key not in steered_embeddings:
                    print(f"[warn] no steered embeddings for {prompt_composer} -> {steer_composer} (coef={coef})")
                    continue
                    
                # Calculate steered similarities vs all centroids
                steered_vecs = steered_embeddings[key]
                for k, (centroid_name, centroid_vec) in enumerate(available_centroids.items()):
                    sims = []
                    for vec in steered_vecs:
                        vec_norm = l2norm(vec)
                        sim = cosine(vec_norm, centroid_vec)
                        sims.append(sim)
                    if sims:
                        steered_similarities[i, j, k] = np.mean(sims)
                
                # Calculate difference: steered similarity - baseline similarity 
                # Focus on similarity to the target steer composer's centroid
                if steer_composer in available_centroids:
                    steer_idx = list(available_centroids.keys()).index(steer_composer)
                    baseline_sim = baseline_similarities[i, steer_idx]
                    steered_sim = steered_similarities[i, j, steer_idx]
                    
                    if not (np.isnan(baseline_sim) or np.isnan(steered_sim)):
                        similarity_matrix[i, j] = steered_sim - baseline_sim
                        print(f"[info] {prompt_composer} -> {steer_composer}: "
                              f"baseline={baseline_sim:.4f}, steered={steered_sim:.4f}, "
                              f"diff={similarity_matrix[i, j]:.4f}")

        # 4) Plot heatmap for this coefficient
        fig, ax = plt.subplots(figsize=(1.1*n + 2.5, 1.1*n + 1.8), dpi=args.dpi)
        
        # Use symmetric color scale around 0
        valid_values = similarity_matrix[np.isfinite(similarity_matrix)]
        if len(valid_values) > 0:
            vabs = np.max(np.abs(valid_values))
        else:
            vabs = 1.0
            
        norm = TwoSlopeNorm(vmin=-vabs, vcenter=0.0, vmax=vabs)
        im = ax.imshow(similarity_matrix, cmap="RdBu_r", norm=norm)
        
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(args.target_composers, rotation=45, ha="right")
        ax.set_yticklabels(args.target_composers)
        ax.set_xlabel("Steering composer s")
        ax.set_ylabel("Prompt composer c")
        ax.set_title(f"Similarity Difference (Steered - Baseline)\nCoefficient: {coef}, Instrument: {args.target_instruments[0]}")
        ax.grid(False)

        # Add text annotations
        for i in range(n):
            for j in range(n):
                if not np.isnan(similarity_matrix[i, j]):
                    ax.text(j, i, f'{similarity_matrix[i, j]:.3f}', 
                           ha='center', va='center', fontsize=10, color='black')

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Cosine similarity difference")

        # Highlight diagonal (self-steering)
        for k in range(n):
            ax.add_patch(plt.Rectangle((k-0.5, k-0.5), 1, 1, fill=False, 
                                     edgecolor="black", linewidth=2, alpha=0.8))

        fig.tight_layout()
        png = os.path.join(args.out, f"similarity_diff_coef_{coef}_layer{args.layer}.png")
        pdf = os.path.join(args.out, f"similarity_diff_coef_{coef}_layer{args.layer}.pdf")
        fig.savefig(png, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        print(f"[done] saved: {png}")
        print(f"[done] saved: {pdf}")
        plt.close()

if __name__ == "__main__":
    main()
