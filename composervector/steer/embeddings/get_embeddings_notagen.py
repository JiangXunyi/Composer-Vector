#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
NotaGen Composer Embedding Analysis Script
Similar to get_embeddings_chatmusician.py but adapted for NotaGen model.
"""
import argparse, json, os, csv
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from contextlib import contextmanager

# Import NotaGen specific modules
from composervector.models.notagen_config import *
from composervector.models.notagen import NotaGenLMHeadModel, Patchilizer
from transformers import GPT2Config

# ---------- 指标计算 ----------
def _unit(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n = np.where(n==0, 1.0, n)
    return X / n

def loo_1nn_acc(X: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Leave-One-Out 1-Nearest Neighbor accuracy."""
    unique, counts = np.unique(y, return_counts=True)
    if (counts < 2).any():
        return None
    Xn = _unit(X)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    nn = S.argmax(axis=1)
    return float((y[nn] == y).mean())

def inter_intra_ratio(X: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Inter-class distance / Intra-class distance ratio."""
    unique, counts = np.unique(y, return_counts=True)
    if (counts < 2).any():
        return None
    classes = np.unique(y)
    cents = np.stack([X[y==c].mean(axis=0) for c in classes], axis=0)
    intra = []
    for c in classes:
        xc = X[y==c]
        mc = xc.mean(axis=0, keepdims=True)
        intra.append(np.linalg.norm(xc - mc, axis=1).mean())
    intra = float(np.mean(intra)) if len(intra)>0 else 0.0
    inter = []
    for i in range(len(classes)):
        for j in range(i+1, len(classes)):
            inter.append(np.linalg.norm(cents[i]-cents[j]))
    inter = float(np.mean(inter)) if len(inter)>0 else 0.0
    return inter / (intra + 1e-12)

def centroid_mpd_cos(X: np.ndarray, y: np.ndarray) -> float:
    """Mean pairwise cosine distance between class centroids."""
    classes = np.unique(y)
    C = np.stack([X[y==c].mean(axis=0) for c in classes], axis=0)
    C = _unit(C)
    if C.shape[0] < 2: return 0.0
    S = C @ C.T
    n = S.shape[0]
    tril = S[np.tril_indices(n, k=-1)]
    dist = 1.0 - tril
    return float(np.nan_to_num(dist, nan=0.0).mean())

def centroid_margin_cos(X: np.ndarray, y: np.ndarray) -> float:
    """Margin to nearest other-class centroid (cosine-based)."""
    classes = np.unique(y)
    C = np.stack([X[y==c].mean(axis=0) for c in classes], axis=0)
    C = _unit(C)
    if C.shape[0] < 2: return 0.0
    S = C @ C.T
    for i in range(S.shape[0]):
        S[i, i] = -np.inf
    max_other = np.max(S, axis=1)
    margin = 1.0 - max_other
    return float(np.nan_to_num(margin, nan=0.0).mean())

# ---------- NotaGen Model Loading ----------
def load_notagen_model(device_id: int = 0):
    """Load NotaGen model and patchilizer."""
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading NotaGen model on {device}...")
    
    # Initialize patchilizer
    patchilizer = Patchilizer()
    
    # Create configs
    patch_config = GPT2Config(
        num_hidden_layers=PATCH_NUM_LAYERS,
        max_position_embeddings=PATCH_LENGTH,
        n_embd=HIDDEN_SIZE,
        num_attention_heads=HIDDEN_SIZE // 64,
        vocab_size=1,
    )
    byte_config = GPT2Config(
        num_hidden_layers=CHAR_NUM_LAYERS,
        max_position_embeddings=PATCH_SIZE + 1,
        n_embd=HIDDEN_SIZE,
        num_attention_heads=HIDDEN_SIZE // 64,
        vocab_size=128,
    )
    
    # Load model
    model = NotaGenLMHeadModel(encoder_config=patch_config, decoder_config=byte_config)
    ckpt = torch.load(INFERENCE_WEIGHTS_PATH, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    
    for p in model.parameters():
        p.requires_grad_(False)
    
    print(f"Model loaded successfully on {device}")
    return model, patchilizer, device

# ---------- Hook for Activation Capture ----------
class NotaGenCaptureController:
    """Capture activations from specific NotaGen layer."""
    def __init__(self, layer_idx: int):
        self.layer_idx = layer_idx
        self.handle = None
        self.cache: List[torch.Tensor] = []
    
    def install(self, model):
        """Install hook on the specified layer of patch_level_decoder."""
        if not hasattr(model, 'patch_level_decoder'):
            raise RuntimeError("Model doesn't have 'patch_level_decoder' attribute")
        
        patch_decoder = model.patch_level_decoder
        if not hasattr(patch_decoder, 'base') or not hasattr(patch_decoder.base, 'h'):
            raise RuntimeError("Cannot locate transformer blocks in patch_level_decoder")
        
        blocks = patch_decoder.base.h
        if not (0 <= self.layer_idx < len(blocks)):
            raise IndexError(f"layer_idx out of range: {self.layer_idx} / {len(blocks)}")
        
        block = blocks[self.layer_idx]
        
        def hook_fn(module, inputs, output):
            if isinstance(output, dict) and 'last_hidden_state' in output:
                hs = output['last_hidden_state']
            elif isinstance(output, (tuple, list)) and isinstance(output[0], torch.Tensor):
                hs = output[0]
            else:
                hs = output
            
            # Convert to float32 and move to CPU
            self.cache.append(hs.detach().to("cpu", dtype=torch.float32))
            return output
        
        self.handle = block.register_forward_hook(hook_fn)
    
    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

# ---------- Data Loading ----------
def load_composer_prompts(json_path: str) -> Dict[str, List[str]]:
    """Load composer prompts from JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for comp, pieces in data.items():
        out[comp] = pieces if isinstance(pieces, list) else [pieces]
    return out

# ---------- Main Analysis ----------
@torch.no_grad()
def score_layers(
    composer_prompts_json: str,
    layers: List[int],
    device_id: int = 0,
    max_prompts_per_class: int = 100,
    debug: bool = False
) -> Tuple[List[dict], Dict[str, Dict[str, torch.Tensor]]]:
    """
    Analyze multiple layers and compute clustering metrics.
    Returns (scores, layer_vectors).
    """
    model, patchilizer, device = load_notagen_model(device_id)
    comp2prompts = load_composer_prompts(composer_prompts_json)
    composers = sorted(comp2prompts.keys())
    
    layer_vectors: Dict[str, Dict[str, torch.Tensor]] = {}
    layer_individual_vectors: Dict[str, Dict[str, List[torch.Tensor]]] = {}  # {"layer20":{"Bach":[tensor1,tensor2,...]}}
    results = []
    
    for L in layers:
        print(f"\n--- Analyzing Layer {L} ---")
        capt = NotaGenCaptureController(L)
        capt.install(model)
        
        vecs, labels = [], []
        per_comp_vec = {}
        per_comp_individual_vecs = {}  # 本层每作曲家所有单独向量（torch.float32）
        
        for ci, comp in enumerate(composers):
            texts = comp2prompts[comp][:max_prompts_per_class]
            comp_vecs = []
            comp_individual_vecs = []  # 存储该作曲家的所有单独向量
            
            print(f"  Processing {comp}: {len(texts)} prompts")
            
            for idx, txt in enumerate(texts):
                if debug and idx == 0:
                    print(f"    Sample text for {comp}: {repr(txt[:100])}")
                
                # Clean text first - ensure only ASCII characters
                clean_txt = ''.join(char for char in txt if ord(char) < 128)
                if not clean_txt.strip():
                    print(f"    Skipping empty text after cleaning for {comp}")
                    continue
                
                # Convert prompt to patches
                try:
                    prompt_patches = patchilizer.encode_generate(clean_txt)
                    prompt_patches = [item for sublist in prompt_patches for item in sublist]
                except Exception as e:
                    print(f"    Error encoding text for {comp}: {e}")
                    continue
                
                # Validate token range (must be 0-127 for NotaGen)
                invalid_tokens = [t for t in prompt_patches if t < 0 or t >= 128]
                if invalid_tokens:
                    print(f"    Found {len(invalid_tokens)} invalid tokens for {comp}, filtering...")
                    prompt_patches = [t for t in prompt_patches if 0 <= t < 128]
                
                if not prompt_patches:
                    print(f"    No valid tokens after filtering for {comp}")
                    continue
                
                # Pad to patch size if needed
                remainder = len(prompt_patches) % PATCH_SIZE
                if remainder != 0:
                    padding_needed = PATCH_SIZE - remainder
                    pad_token = getattr(patchilizer, 'special_token_id', 0)
                    # Ensure pad token is also valid
                    pad_token = max(0, min(127, pad_token))
                    prompt_patches.extend([pad_token] * padding_needed)
                
                # Final validation before creating tensor
                prompt_patches = [max(0, min(127, t)) for t in prompt_patches]
                
                # Debug: check token range
                min_token = min(prompt_patches)
                max_token = max(prompt_patches)
                if min_token < 0 or max_token >= 128:
                    print(f"    WARNING: Token range [{min_token}, {max_token}] for {comp}")
                    continue
                
                prompt_tensor = torch.tensor([prompt_patches], device=device, dtype=torch.long)
                prompt_tensor = prompt_tensor.reshape(1, -1, PATCH_SIZE)
                
                # Forward pass
                capt.cache.clear()
                try:
                    _ = model.patch_level_decoder(prompt_tensor)
                except RuntimeError as e:
                    print(f"    RuntimeError for {comp}: {e}")
                    print(f"    Token range: [{min_token}, {max_token}], tensor shape: {prompt_tensor.shape}")
                    continue
                
                if len(capt.cache) == 0:
                    raise RuntimeError(f"[layer {L}] captured nothing")
                
                H = capt.cache[-1]  # [B, T, H] float32 on CPU
                if H.dim() == 2:
                    H = H.unsqueeze(1)
                
                # Use last token as representative vector
                token_h = H[0, :, :].float()  # [T, H]
                v = token_h[-1]  # [H] - last token
                
                v_np = v.cpu().numpy()
                v_np = np.nan_to_num(v_np, nan=0.0, posinf=0.0, neginf=0.0)
                vecs.append(v_np)
                labels.append(ci)
                comp_vecs.append(v_np)
                comp_individual_vecs.append(torch.from_numpy(v_np.astype(np.float32)))  # 存储单独向量
            
            # Compute composer mean vector for steering
            if len(comp_vecs) > 0:
                if len(comp_vecs) > 1:
                    comp_mean = np.mean(np.stack(comp_vecs, axis=0), axis=0)
                else:
                    comp_mean = comp_vecs[0]
                per_comp_vec[comp] = torch.from_numpy(comp_mean.astype(np.float32))
                per_comp_individual_vecs[comp] = comp_individual_vecs  # 存储所有单独向量
            else:
                print(f"  WARNING: No valid vectors for {comp}, skipping...")
                # Create dummy vector to maintain structure
                dummy_vec = np.zeros(HIDDEN_SIZE, dtype=np.float32)
                per_comp_vec[comp] = torch.from_numpy(dummy_vec)
                per_comp_individual_vecs[comp] = []
        
        # Save layer vectors
        layer_vectors[f"layer{L}"] = per_comp_vec
        # Save layer individual vectors
        layer_individual_vectors[f"layer{L}"] = per_comp_individual_vecs
        
        # Compute metrics on all samples
        X = np.stack(vecs, axis=0)
        y = np.array(labels, dtype=np.int64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        acc = loo_1nn_acc(X, y)
        ratio = inter_intra_ratio(X, y)
        mpd = centroid_mpd_cos(X, y)
        margin = centroid_margin_cos(X, y)
        
        unique, counts = np.unique(y, return_counts=True)
        
        results.append({
            "layer": L,
            "loo1nn_acc": (None if acc is None else float(acc)),
            "inter_intra": (None if ratio is None else float(ratio)),
            "centroid_mpd": float(mpd),
            "centroid_margin": float(margin),
            "num_classes": int(len(composers)),
            "total_samples": int(len(vecs)),
            "samples_per_class_min": int(counts.min()),
            "samples_per_class_max": int(counts.max()),
            "samples_per_class_mean": float(counts.mean())
        })
        
        print(f"  1-NN Acc: {acc if acc is not None else 'N/A'}")
        print(f"  Inter/Intra: {ratio if ratio is not None else 'N/A'}")
        print(f"  MPD: {mpd:.3f}, Margin: {margin:.3f}")
        
        capt.remove()
    
    # Sort results by metrics
    def sort_key(r):
        loo = r["loo1nn_acc"]
        loo = -1.0 if loo is None else loo
        return (loo, r["centroid_margin"], r["centroid_mpd"])
    
    results.sort(key=sort_key, reverse=True)
    return results, layer_vectors, layer_individual_vectors

# ---------- Save Outputs ----------
def save_outputs(
    out_dir: str,
    scores: List[dict],
    layer_vectors: Dict[str, Dict[str, torch.Tensor]],
    layer_individual_vectors: Dict[str, Dict[str, List[torch.Tensor]]]
) -> None:
    """Save analysis results to files."""
    os.makedirs(out_dir, exist_ok=True)
    
    # 1) JSON
    json_path = os.path.join(out_dir, "layer_scores.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)
    
    # 2) CSV
    csv_path = os.path.join(out_dir, "layer_scores.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer", "loo1nn_acc", "inter_intra", "centroid_mpd", "centroid_margin",
                    "num_classes", "total_samples", "samples_per_class_min", 
                    "samples_per_class_max", "samples_per_class_mean"])
        for r in scores:
            w.writerow([
                r["layer"], r["loo1nn_acc"], r["inter_intra"], r["centroid_mpd"], 
                r["centroid_margin"], r["num_classes"], r["total_samples"],
                r["samples_per_class_min"], r["samples_per_class_max"], r["samples_per_class_mean"]
            ])
    
    # 3) Vectors for steering
    vec_blob = {"layers": layer_vectors}
    torch.save(vec_blob, os.path.join(out_dir, "vectors_by_layer.pt"))
    
    # 4) Individual vectors for analysis
    individual_vec_blob = {"layers": layer_individual_vectors}
    torch.save(individual_vec_blob, os.path.join(out_dir, "individual_vectors_by_layer.pt"))
    
    # 5) Summary text
    txt_path = os.path.join(out_dir, "summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("NotaGen Layer Ranking (descending):\n")
        f.write("=" * 80 + "\n")
        for r in scores:
            loo = "n/a" if r["loo1nn_acc"] is None else f"{r['loo1nn_acc']:.3f}"
            intra = "n/a" if r["inter_intra"] is None else f"{r['inter_intra']:.2f}"
            f.write(f"  L{r['layer']:>2} | 1-NN={loo}  Inter/Intra={intra}  "
                    f"MPD={r['centroid_mpd']:.3f}  Margin={r['centroid_margin']:.3f}  "
                    f"Samples={r['total_samples']} ({r['samples_per_class_mean']:.1f}/class)\n")
        
        f.write("\n" + "=" * 80 + "\n")
        best = scores[0]
        loo = "n/a" if best["loo1nn_acc"] is None else f"{best['loo1nn_acc']:.3f}"
        intra = "n/a" if best["inter_intra"] is None else f"{best['inter_intra']:.2f}"
        f.write(f"Recommended layer: L{best['layer']}\n")
        f.write(f"  1-NN Accuracy: {loo}\n")
        f.write(f"  Inter/Intra Ratio: {intra}\n")
        f.write(f"  Centroid MPD: {best['centroid_mpd']:.3f}\n")
        f.write(f"  Centroid Margin: {best['centroid_margin']:.3f}\n")
        f.write(f"  Total Samples: {best['total_samples']}\n")
    
    print(f"\nResults saved to: {os.path.abspath(out_dir)}")

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(
        description="Analyze NotaGen layers for composer steering vectors"
    )
    ap.add_argument("--composer-prompts", type=str, required=True,
                    help="JSON file with composer prompts: {composer: [prompt1, prompt2, ...]}")
    ap.add_argument("--layers", nargs="+", type=int, default=None,
                    help="Layer indices to analyze")
    ap.add_argument("--all-layers", action="store_true",
                    help="Analyze all layers (0..PATCH_NUM_LAYERS-1)")
    ap.add_argument("--device-id", type=int, default=0,
                    help="CUDA device ID")
    ap.add_argument("--max-prompts-per-class", type=int, default=100,
                    help="Maximum prompts per composer")
    ap.add_argument("--out-dir", type=str, required=True,
                    help="Output directory for results")
    ap.add_argument("--debug", action="store_true",
                    help="Enable debug output")
    args = ap.parse_args()
    
    # Determine layers to analyze
    if args.all_layers:
        # Use all patch-level decoder layers
        try:
            total_layers = PATCH_NUM_LAYERS
        except NameError:
            raise RuntimeError("PATCH_NUM_LAYERS not found in notagen_config")
        layers = list(range(total_layers))
    else:
        # Default to a reasonable spread of layers if not provided
        layers = args.layers if args.layers is not None else [6, 8, 10, 12, 14, 16, 18, 20, 22]
    
    scores, layer_vectors, layer_individual_vectors = score_layers(
        composer_prompts_json=args.composer_prompts,
        layers=layers,
        device_id=args.device_id,
        max_prompts_per_class=args.max_prompts_per_class,
        debug=args.debug
    )
    
    save_outputs(args.out_dir, scores, layer_vectors, layer_individual_vectors)
    
    print("\n" + "=" * 80)
    print("Success! Analysis complete.")
    print("=" * 80)

if __name__ == "__main__":
    main()
