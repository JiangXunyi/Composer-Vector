# analyze_steering_effect.py
# Analyze whether steered generations move toward the steering vector.
# Folder layout (input):
#   <run_ts>/composer=<prompt_composer>/instrumental_<instrument>/steer_by_<steer_composer>/coef/<coefficient>/generated_<composer>_<instrumental>.abc/.xml
#
# We use the mean vector of the LAST encoder layer from the ASAP embedding file
# as the steering target for each <steer_composer>, then embed each output file
# and measure similarity to that target across coefficients using both NotaGen encoder and CLAMP3.

import os
import re
import csv
import sys
import glob
import json
import time
import math
import subprocess
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import numpy as np
import matplotlib.pyplot as plt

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

def last_layer_index_from_blob(blob: dict) -> int:
    layers = blob.get("layers", {})
    ids = sorted(int(k.replace("layer","")) for k in layers.keys() if k.startswith("layer"))
    if not ids:
        raise ValueError("No layers found in embeddings blob.")
    return ids[-1]

def load_steering_mean(blob: dict, composer: str, layer: Optional[int] = None) -> torch.Tensor:
    """Mean of all piece vectors for this composer at the specified (or last) layer."""
    if layer is None:
        layer = last_layer_index_from_blob(blob)
    lkey = f"layer{layer}"
    if lkey not in blob["layers"] or composer not in blob["layers"][lkey]:
        raise ValueError(f"No data for composer '{composer}' at {lkey}.")
    piece_map: Dict[str, torch.Tensor] = blob["layers"][lkey][composer]
    vecs = [v.detach().cpu().float().view(-1) for v in piece_map.values()]
    if not vecs:
        raise ValueError(f"Empty piece list for '{composer}' at {lkey}.")
    return torch.stack(vecs, 0).mean(0)  # 1D tensor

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

def calculate_clamp3_score(abc_path1: str, abc_path2: str, timeout: int = 60) -> Optional[float]:
    """
    Calculate CLAMP3 similarity score between two ABC files.
    Returns similarity score (0-1, higher = more similar) or None on error.
    """
    try:
        # Create temporary directories for CLAMP3
        import tempfile
        import shutil
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create query and reference directories
            query_dir = os.path.join(temp_dir, "query")
            ref_dir = os.path.join(temp_dir, "ref")
            os.makedirs(query_dir, exist_ok=True)
            os.makedirs(ref_dir, exist_ok=True)
            
            # Copy ABC files to temporary directories
            shutil.copy2(abc_path1, os.path.join(query_dir, "query.abc"))
            shutil.copy2(abc_path2, os.path.join(ref_dir, "ref.abc"))
            
            # Run CLAMP3 comparison
            # Adjust this path based on your CLAMP3 installation
            clamp3_script = "/path/to/clamp3/clamp3_score.py"  # Update this path
            
            cmd = [
                "python", clamp3_script,
                query_dir,
                ref_dir
            ]
            
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                timeout=timeout,
                cwd="/path/to/clamp3"  # Update this path to CLAMP3 root directory
            )
            
            if result.returncode == 0:
                # Parse CLAMP3 output to extract similarity score
                # The output format may vary - adjust based on actual CLAMP3 output
                output_lines = result.stdout.strip().split('\n')
                for line in output_lines:
                    # Look for similarity score in output
                    # This is a placeholder - adjust based on actual CLAMP3 output format
                    if "similarity" in line.lower() or "score" in line.lower():
                        # Extract numeric value
                        import re
                        numbers = re.findall(r'[-+]?(?:\d*\.*\d+)', line)
                        if numbers:
                            score = float(numbers[-1])  # Take last number as score
                            # Normalize to 0-1 range if needed
                            if score > 1.0:
                                score = score / 100.0  # Assume percentage
                            return max(0.0, min(1.0, score))
                
                # If no explicit similarity line found, try to parse the last line as score
                if output_lines:
                    try:
                        score = float(output_lines[-1].strip())
                        return max(0.0, min(1.0, score))
                    except ValueError:
                        pass
                
                print(f"[WARN] Could not parse CLAMP3 score from output: {result.stdout}")
                return None
            else:
                print(f"[WARN] CLAMP3 failed: {result.stderr}")
                return None
                
    except subprocess.TimeoutExpired:
        print(f"[WARN] CLAMP3 timeout for {abc_path1} vs {abc_path2}")
        return None
    except Exception as e:
        print(f"[WARN] CLAMP3 error for {abc_path1} vs {abc_path2}: {e}")
        return None

def get_reference_abc_for_composer(embeddings_blob: dict, composer: str, abc_dir: str = None) -> Optional[str]:
    """
    Get a reference ABC file for the given composer from the embeddings dataset.
    This would be used as the target for CLAMP3 comparison.
    You may need to adjust this based on your ASAP dataset structure.
    """
    # This is a placeholder implementation
    # You'll need to implement this based on your ASAP dataset structure
    # and how you want to select reference pieces for each composer
    
    if abc_dir and os.path.isdir(abc_dir):
        # Look for ABC files for this composer
        pattern = os.path.join(abc_dir, f"*{composer}*.abc")
        matches = glob.glob(pattern)
        if matches:
            return matches[0]  # Use first match as reference
    
    # Alternative: extract from embeddings blob if it contains file paths
    # This depends on your specific dataset structure
    # You could also look in the same directory as the embeddings file
    return None

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    return float(np.dot(a, b) / (na * nb))

def euclid(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def find_results(run_dir: str) -> List[Tuple[str, str, str, List[Tuple[float, str, str]]]]:
    """
    Traverse:
      run_dir/composer=<prompt>/instrumental_<instrument>/steer_by_<steer>/coef/<coeff>/generated_<composer>_<instrumental>.abc/.xml
    Return list of:
      (prompt_composer, instrument, steer_composer, [(coeff, abc_path, xml_path), ...sorted by coeff])
    """
    out = []
    for comp_dir in sorted(glob.glob(os.path.join(run_dir, "composer=*"))):
        prompt_comp = Path(comp_dir).name[len("composer="):]
        
        for instr_dir in sorted(glob.glob(os.path.join(comp_dir, "instrumental_*"))):
            instrument = Path(instr_dir).name[len("instrumental_"):]
            
            for steer_dir in sorted(glob.glob(os.path.join(instr_dir, "steer_by_*"))):
                steer_comp = Path(steer_dir).name[len("steer_by_"):]
                
                coef_dir = os.path.join(steer_dir, "coef")
                if not os.path.isdir(coef_dir):
                    continue
                    
                pairs = []
                for coeff_dir in sorted(glob.glob(os.path.join(coef_dir, "*"))):
                    coeff_name = Path(coeff_dir).name
                    try:
                        coeff = float(coeff_name)
                    except ValueError:
                        continue
                    
                    # Look for generated files
                    abc_pattern = os.path.join(coeff_dir, f"generated_{prompt_comp}_{instrument}.abc")
                    xml_pattern = os.path.join(coeff_dir, f"generated_{prompt_comp}_{instrument}.xml")
                    
                    abc_path = None
                    xml_path = None
                    
                    # Find ABC file (could have slight variations)
                    abc_matches = glob.glob(abc_pattern)
                    if not abc_matches:
                        abc_matches = glob.glob(os.path.join(coeff_dir, "generated_*.abc"))
                    if abc_matches:
                        abc_path = abc_matches[0]
                    
                    # Find XML file
                    xml_matches = glob.glob(xml_pattern)
                    if not xml_matches:
                        xml_matches = glob.glob(os.path.join(coeff_dir, "generated_*.xml"))
                    if xml_matches:
                        xml_path = xml_matches[0]
                    
                    if abc_path and xml_path and os.path.isfile(abc_path) and os.path.isfile(xml_path):
                        pairs.append((coeff, abc_path, xml_path))
                
                if pairs:
                    pairs.sort(key=lambda x: x[0])
                    out.append((prompt_comp, instrument, steer_comp, pairs))
    return out

def short_name(name: str) -> str:
    return name.replace("_", " ")

# ----------------------------
# Plotting
# ----------------------------
def plot_similarity_curve(save_dir: str,
                          prompt_comp: str,
                          instrument: str,
                          steer_comp: str,
                          coeffs: List[float],
                          coss: List[float],
                          dists: List[float],
                          clamp3_scores: List[float] = None) -> None:
    fig, ax1 = plt.subplots(figsize=(8.5, 5.5), dpi=160)
    
    # NotaGen encoder similarity
    line1 = ax1.plot(coeffs, coss, marker="o", label="NotaGen cosine sim", color="blue")
    ax1.set_xlabel("Steering coefficient")
    ax1.set_ylabel("Cosine similarity ↑", color="blue")
    ax1.tick_params(axis='y', labelcolor="blue")
    ax1.set_ylim(0, 1.0)
    ax1.grid(True, alpha=0.25)
    
    # Euclidean distance on secondary y-axis
    ax2 = ax1.twinx()
    line2 = ax2.plot(coeffs, dists, marker="s", label="Euclidean dist", color="red", alpha=0.7)
    ax2.set_ylabel("Euclidean distance ↓", color="red")
    ax2.tick_params(axis='y', labelcolor="red")
    
    # CLAMP3 scores if available
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    
    if clamp3_scores and any(s is not None for s in clamp3_scores):
        ax3 = ax1.twinx()
        ax3.spines['right'].set_position(('outward', 60))
        valid_clamp3 = [(c, s) for c, s in zip(coeffs, clamp3_scores) if s is not None]
        if valid_clamp3:
            c_vals, s_vals = zip(*valid_clamp3)
            line3 = ax3.plot(c_vals, s_vals, marker="^", label="CLAMP3 score", color="green")
            ax3.set_ylabel("CLAMP3 similarity ↑", color="green")
            ax3.tick_params(axis='y', labelcolor="green")
            ax3.set_ylim(0, 1.0)
            lines += line3
            labels += [l.get_label() for l in line3]
    
    ax1.set_title(f"Similarity vs. Coefficient\nprompt={short_name(prompt_comp)}, instr={instrument}, steer={short_name(steer_comp)}")
    ax1.legend(lines, labels, loc='upper left')
    
    fig.tight_layout()
    fp = os.path.join(save_dir, f"curve__{prompt_comp}__{instrument}__steer_{steer_comp}.png")
    fig.savefig(fp)
    plt.close(fig)

def plot_pca_2d(save_dir: str,
                prompt_comp: str,
                instrument: str,
                steer_comp: str,
                target_vec: np.ndarray,
                gen_vecs: List[np.ndarray],
                coeffs: List[float],
                clamp3_scores: List[float] = None) -> None:
    # Simple PCA on [target, gens...]
    X = np.vstack([target_vec[None, :]] + [g[None, :] for g in gen_vecs])  # (1+N, H)
    # center
    Xc = X - X.mean(0, keepdims=True)
    # SVD 2D
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = U[:, :2] * S[:2]  # (1+N, 2)

    fig, ax = plt.subplots(figsize=(7.2, 6.6), dpi=160)
    
    # Target vector
    ax.scatter(Z[0,0], Z[0,1], marker="*", s=200, edgecolors="k", linewidths=1.0, 
               color="red", label="Steering target", zorder=10)
    
    # Generated points colored by CLAMP3 if available
    if clamp3_scores and any(s is not None for s in clamp3_scores):
        # Use CLAMP3 scores for coloring
        colors = []
        for score in clamp3_scores:
            if score is not None:
                colors.append(score)
            else:
                colors.append(0.0)  # Default for missing scores
        
        scatter = ax.scatter(Z[1:,0], Z[1:,1], s=50, alpha=0.8, c=colors, 
                           cmap='viridis', label="Generated (CLAMP3 colored)", zorder=5)
        plt.colorbar(scatter, ax=ax, label="CLAMP3 Score")
    else:
        # Default coloring
        ax.scatter(Z[1:,0], Z[1:,1], s=50, alpha=0.8, 
                  label="Generated", zorder=5)

    # Annotate coefficients near their points
    for i, c in enumerate(coeffs):
        clamp_str = ""
        if clamp3_scores and clamp3_scores[i] is not None:
            clamp_str = f" (C3:{clamp3_scores[i]:.2f})"
        ax.text(Z[1+i,0], Z[1+i,1], f" {c:.2f}{clamp_str}", fontsize=7, 
               bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7))

    ax.set_title(f"PCA of vectors\nprompt={short_name(prompt_comp)}, instr={instrument}, steer={short_name(steer_comp)}")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fp = os.path.join(save_dir, f"pca__{prompt_comp}__{instrument}__steer_{steer_comp}.png")
    fig.savefig(fp)
    plt.close(fig)

# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Analyze steering effect: do generations move toward the steering vector?")
    ap.add_argument("--run_dir", required=True,
                    help="Path to a run timestamp directory (the parent of composer=... folders).")
    ap.add_argument("--embedding_path", required=True,
                    help="Path to ASAP embeddings .pth (from extract_activations_asap.py).")
    ap.add_argument("--save_dir", default=None,
                    help="Where to save analysis outputs (default: <run_dir>/analysis_steering).")
    ap.add_argument("--device", default="auto", choices=["auto","cpu","cuda"], help="Device to embed output files")
    ap.add_argument("--reference_abc_dir", default=None,
                    help="Directory containing reference ABC files for CLAMP3 comparison")
    ap.add_argument("--skip_clamp3", action="store_true",
                    help="Skip CLAMP3 score calculation (faster)")
    ap.add_argument("--clamp3_timeout", type=int, default=60,
                    help="Timeout for CLAMP3 calculations in seconds")
    args = ap.parse_args()

    # device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # load blobs and model
    print("Loading embeddings:", args.embedding_path)
    blob = torch.load(args.embedding_path, map_location="cpu")
    last_layer = last_layer_index_from_blob(blob)
    print(f"Using LAST encoder layer: {last_layer}")

    print("Loading model…")
    model, patchilizer = load_model(device)

    # discover results
    groups = find_results(args.run_dir)
    if not groups:
        print("No generated files found under:", args.run_dir)
        print("Expected structure: <run_dir>/composer=<>/instrumental_<>/steer_by_<>/coef/<coeff>/generated_*.abc/.xml")
        sys.exit(0)

    save_root = args.save_dir or os.path.join(args.run_dir, "analysis_steering")
    ensure_dir(save_root)

    # CSV summary
    csv_path = os.path.join(save_root, "summary.csv")
    headers = ["prompt_composer", "instrument", "steer_composer", "coeff", 
               "cosine_similarity", "euclidean_distance"]
    if not args.skip_clamp3:
        headers.append("clamp3_score")
    
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(headers)

        for prompt_comp, instrument, steer_comp, coeff_triples in groups:
            print(f"Processing: {prompt_comp} / {instrument} / steer_by_{steer_comp}")
            
            try:
                target_vec_t = load_steering_mean(blob, composer=steer_comp, layer=last_layer)  # (H,)
            except Exception as e:
                print(f"[WARN] skip '{steer_comp}' (no mean vector): {e}")
                continue

            target_np = to_np(target_vec_t).astype(np.float32)

            # Get reference ABC for CLAMP3 if needed
            reference_abc = None
            if not args.skip_clamp3 and args.reference_abc_dir:
                reference_abc = get_reference_abc_for_composer(blob, steer_comp, args.reference_abc_dir)
                if not reference_abc:
                    print(f"[WARN] No reference ABC found for {steer_comp}, skipping CLAMP3")

            coeffs, sims, dists, gen_vecs, clamp3_scores = [], [], [], [], []

            for coeff, abc_path, xml_path in coeff_triples:
                print(f"  Processing coefficient {coeff}")
                
                # NotaGen encoder similarity
                vec_t = embed_abc_last_patch(model, patchilizer, abc_path, device)
                if vec_t is None:
                    print(f"    [WARN] Failed to embed {abc_path}")
                    continue
                vec_np = to_np(vec_t).astype(np.float32)

                c = cosine_sim(vec_np, target_np)
                d = euclid(vec_np, target_np)

                # CLAMP3 score
                clamp3_score = None
                if not args.skip_clamp3 and reference_abc and os.path.isfile(abc_path):
                    clamp3_score = calculate_clamp3_score(abc_path, reference_abc, args.clamp3_timeout)

                coeffs.append(coeff)
                sims.append(c)
                dists.append(d)
                gen_vecs.append(vec_np)
                clamp3_scores.append(clamp3_score)

                # Write to CSV
                row = [prompt_comp, instrument, steer_comp, coeff, f"{c:.6f}", f"{d:.6f}"]
                if not args.skip_clamp3:
                    row.append(f"{clamp3_score:.6f}" if clamp3_score is not None else "N/A")
                writer.writerow(row)

            if coeffs:
                # per-group plots
                group_dir = ensure_dir(os.path.join(save_root, f"{prompt_comp}__{instrument}__steer_{steer_comp}"))
                plot_similarity_curve(group_dir, prompt_comp, instrument, steer_comp, 
                                    coeffs, sims, dists, clamp3_scores if not args.skip_clamp3 else None)
                plot_pca_2d(group_dir, prompt_comp, instrument, steer_comp, target_np, gen_vecs, 
                           coeffs, clamp3_scores if not args.skip_clamp3 else None)

    print("Done. Outputs in:", save_root)
    print(f"Summary CSV: {csv_path}")

if __name__ == "__main__":
    main()
