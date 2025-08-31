#!/usr/bin/env python3
# combo_column_gain.py
# Usage example:
# python -m composerito.utils.combo_steering_gain \
#   --asap_path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/asap-dataset/asap_embeddings_m3.pth \
#   --run_dir   /deepfreeze/xunyijiang/projects/composerito/combo_analysis/2025-08-27_08-56-20 \
#   --layer 11 \
#   --target_composers Bach Beethoven Chopin Mozart Rachmaninoff \
#   --target_instrument Keyboard \
#   --target_coefficients -0.500 -0.400 -0.300 -0.200 -0.100 0.000 0.100 0.200 0.300 0.400 0.500 \
#   --combo_name Bach+Beethoven \
#   --weights 0.5 0.5 \
#   --out /deepfreeze/xunyijiang/projects/composerito/combo_analysis/2025-08-27_08-56-20/steer_gain

import os, glob, argparse, fnmatch
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import pandas as pd

EMBED_NAME_GLOBS = ("notagen_embedding*.pth", "m3*.pth", "*.npy")

# ------------------ small utils ------------------
def short_name(full: str) -> str:
    return full.split("__", 1)[0] if "__" in full else full

def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, ord=2, axis=-1, keepdims=True) + 1e-12
    return x / n

def resolve_centroid_key(name: str, centroids: Dict[str, np.ndarray]) -> Optional[str]:
    if name in centroids:
        return name
    low = name.lower()
    for k in centroids.keys():
        if k.lower() == low:
            return k
    for k in centroids.keys():
        if k.lower().startswith(low):
            return k
    if "__" in name:
        head = name.split("__", 1)[0]
        for k in centroids.keys():
            if k.lower().startswith(head.lower()):
                return k
    return None

def parse_combo_parts(combo_name: str) -> List[str]:
    return [short_name(p.strip()) for p in combo_name.split("+") if p.strip()]

# ------------------ filesystem helpers ------------------
def resolve_coef_dir(base_dir: str, coef: str, tol: float = 5e-3) -> Optional[str]:
    """Find subdir under base_dir matching coef (exact/format/nearest within tol)."""
    exact = os.path.join(base_dir, coef)
    if os.path.isdir(exact):
        return exact
    try:
        x = float(coef)
    except Exception:
        x = None
    if x is not None:
        for fmt in ("{:+.3f}", "{:+.2f}", "{:+.1f}", "{:+.0f}", "{:.3f}", "{:.2f}", "{:.1f}", "{:.0f}"):
            cand = os.path.join(base_dir, fmt.format(x))
            if os.path.isdir(cand):
                return cand
        subs = [d for d in glob.glob(os.path.join(base_dir, "*")) if os.path.isdir(d)]
        pairs = []
        for d in subs:
            try:
                v = float(os.path.basename(d))
                pairs.append((abs(v - x), d))
            except Exception:
                pass
        if pairs:
            pairs.sort(key=lambda t: t[0])
            if pairs[0][0] <= tol:
                return pairs[0][1]
    return None

def list_embedding_files_in_dirs(dir_globs) -> List[str]:
    """Expand dir globs; collect embedding-looking files inside them."""
    dirs = []
    for g in dir_globs:
        dirs.extend(glob.glob(g))
    files = []
    for d in dirs:
        if os.path.isdir(d):
            for p in EMBED_NAME_GLOBS:
                files.extend(glob.glob(os.path.join(d, p)))
        else:
            for p in EMBED_NAME_GLOBS:
                if fnmatch.fnmatch(os.path.basename(d), p):
                    files.append(d)
                    break
    return sorted(set(files))

def load_vec_from_file(fp: str, layer: int, expected_dim: Optional[int] = None) -> Optional[np.ndarray]:
    def _to_vec(x):
        try:
            arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
            v = arr.reshape(-1)
            if expected_dim is not None and v.size != expected_dim:
                # dimension mismatch -> skip
                return None
            return v
        except Exception:
            return None

    if fp.endswith(".npy"):
        v = np.load(fp).reshape(-1)
        if expected_dim is not None and v.size != expected_dim:
            return None
        return v

    blob = torch.load(fp, map_location="cpu")
    layer_key = f"layer{layer}"

    if isinstance(blob, dict):
        if layer_key in blob:
            return _to_vec(blob[layer_key])
        if "layers" in blob and isinstance(blob["layers"], dict) and layer_key in blob["layers"]:
            return _to_vec(blob["layers"][layer_key])
    elif isinstance(blob, (torch.Tensor, np.ndarray)):
        return _to_vec(blob)

    # fallback walk
    seen = set()
    def walk(x):
        oid = id(x)
        if oid in seen: return None
        seen.add(oid)
        if torch.is_tensor(x) or isinstance(x, np.ndarray):
            return _to_vec(x)
        if isinstance(x, dict):
            for k in list(x.keys()):
                v = walk(x[k])
                if v is not None: return v
        if isinstance(x, (list, tuple)):
            for it in x:
                v = walk(it)
                if v is not None: return v
        return None
    return walk(blob)

# ------------------ prototypes (ASAP) ------------------
def load_asap_centroids(asap_path: str, layer: int, restrict_to: List[str]) -> Tuple[Dict[str, np.ndarray], List[str]]:
    blob = torch.load(asap_path, map_location="cpu")
    layer_key = f"layer{layer}"
    layer_blob = blob.get("layers", {}).get(layer_key, {})

    centroids = {}
    for comp, piece_dict in layer_blob.items():
        vecs = []
        for _, emb in piece_dict.items():
            v = emb.detach().cpu().numpy().reshape(-1)
            vecs.append(v)
        if vecs:
            V = l2norm(np.stack(vecs, axis=0))
            mu = l2norm(V.mean(axis=0))
            centroids[short_name(comp)] = mu

    kept, resolved = [], {}
    for t in restrict_to:
        k = resolve_centroid_key(t, centroids)
        if k is None:
            print(f"[WARN] prototype '{t}' not found in ASAP at layer{layer}; skipping.")
            continue
        resolved[short_name(t)] = centroids[k]
        kept.append(short_name(t))
    print(f"[info] prototypes ready for {len(kept)} targets at layer{layer}: {kept}")
    return resolved, kept

# ------------------ prompt discovery ------------------
def find_prompt_folders(run_dir: str, targets: List[str]) -> Dict[str, Dict]:
    """Map short prompt name -> {'dir','full','instruments'} present in run_dir."""
    out = {}
    comp_dirs = sorted(glob.glob(os.path.join(run_dir, "composer=*")))
    for cdir in comp_dirs:
        full = Path(cdir).name[len("composer="):]
        sname = short_name(full)
        for t in targets:
            if sname.lower() == short_name(t).lower():
                instrs = [Path(p).name[len("instrumental_"):] for p in glob.glob(os.path.join(cdir, "instrumental_*"))]
                out[short_name(t)] = {"dir": cdir, "full": full, "instruments": sorted(instrs)}
                break
    return out

# ------------------ collectors ------------------
def collect_baseline_vecs(pinfo: Dict, instrument: str, layer: int, expected_dim: int) -> Optional[np.ndarray]:
    dir_globs = [
        os.path.join(pinfo["dir"], f"instrumental_{instrument}", "steer_by_*", "0.000"),
        os.path.join(pinfo["dir"], f"instrumental_{instrument}", "steer_by_*", "0.0"),
        os.path.join(pinfo["dir"], f"instrumental_{instrument}", "steer_by_*", "0"),
    ]
    files = list_embedding_files_in_dirs(dir_globs)
    if not files:
        return None
    vecs = []
    for fp in files:
        v = load_vec_from_file(fp, layer, expected_dim=expected_dim)
        if v is not None:
            vecs.append(l2norm(v))
    return np.stack(vecs, axis=0) if vecs else None

def collect_combo_vecs(pinfo: Dict, instrument: str, combo_name: str, coef: str, layer: int, expected_dim: int) -> Optional[np.ndarray]:
    base_dir = os.path.join(pinfo["dir"], f"instrumental_{instrument}", f"steer_by_{combo_name}")
    coef_dir = resolve_coef_dir(base_dir, coef)
    if coef_dir is None:
        return None
    files = list_embedding_files_in_dirs([coef_dir])
    if not files:
        return None
    vecs = []
    for fp in files:
        v = load_vec_from_file(fp, layer, expected_dim=expected_dim)
        if v is not None:
            vecs.append(l2norm(v))
    return np.stack(vecs, axis=0) if vecs else None

# ------------------ core computation ------------------
def compute_combo_column(
    run_dir: str,
    layer: int,
    instrument: str,
    prompts: List[str],
    prototypes: Dict[str, np.ndarray],
    combo_parts: List[str],
    weights: np.ndarray,
    coef: str,
    combo_name: str,
) -> Tuple[pd.DataFrame, List[str]]:
    """Return a 2-column DataFrame:
       - SG_blend_{combo_name}: sum_i w_i * SG wrt each prototype (your original behavior)
       - SG_combo_true_{combo_name}: SG wrt the single normalized mixed prototype s_mix_hat
       Also return the list of prompts actually computed.
    """
    pfolders = find_prompt_folders(run_dir, prompts)
    expected_dim = prototypes[combo_parts[0]].shape[0]

    col_blend = f"SG_blend_{combo_name}"
    col_true  = f"SG_combo_true_{combo_name}"

    rows = []
    vals_blend = []
    vals_true  = []

    # stack prototypes (K, D); assumed L2-normalized already
    mu_stack = np.stack([prototypes[p] for p in combo_parts], axis=0)  # (K, D)
    # build normalized mixed prototype s_mix_hat (D,)
    s_mix = weights @ mu_stack  # linear combo in R^D
    s_mix_norm = np.linalg.norm(s_mix) + 1e-12
    s_mix_hat = s_mix / s_mix_norm

    for c in prompts:
        c_short = short_name(c)
        if c_short not in pfolders:
            print(f"[warn] missing composer folder for prompt='{c}'")
            continue
        pinfo = pfolders[c_short]
        if instrument not in pinfo["instruments"]:
            print(f"[warn] prompt {c}: instrument '{instrument}' not found")
            continue

        Vbase  = collect_baseline_vecs(pinfo, instrument, layer, expected_dim)
        Vsteer = collect_combo_vecs(pinfo, instrument, combo_name, coef, layer, expected_dim)

        rows.append(f"prompt_{c_short}")

        if Vbase is None or Vsteer is None:
            print(f"[warn] prompt {c}: missing baseline or combo-steered vectors; writing NaN.")
            vals_blend.append(np.nan)
            vals_true.append(np.nan)
            continue

        # ============== (A) Your original: weighted-sum over prototypes (BLEND) ==============
        # baseline weighted average
        base_scores  = Vbase  @ mu_stack.T   # (#B, K)
        steer_scores = Vsteer @ mu_stack.T   # (#S, K)
        B_w = float((base_scores  * weights).sum(axis=1).mean())
        S_w = float((steer_scores * weights).sum(axis=1).mean())
        sg_blend = S_w - B_w
        vals_blend.append(sg_blend)

        # ============== (B) True mixed-prototype cosine (COMBO-TRUE) ==============
        base_mix  = float((Vbase  @ s_mix_hat).mean())
        steer_mix = float((Vsteer @ s_mix_hat).mean())
        sg_true = steer_mix - base_mix
        vals_true.append(sg_true)

    df = pd.DataFrame({
        col_blend: vals_blend,
        col_true:  vals_true,
    }, index=rows)
    return df, rows


# ------------------ main CLI ------------------
def main():
    ap = argparse.ArgumentParser("Produce a single-column CSV: Δ_combo per prompt (combo = weighted sum over its prototypes).")
    ap.add_argument("--asap_path", required=True)
    ap.add_argument("--run_dir",  required=True)
    ap.add_argument("--layer", type=int, default=11)
    ap.add_argument("--target_composers", nargs="+", required=True, help="prompts (rows), e.g., Bach Beethoven Chopin Mozart Rachmaninoff")
    ap.add_argument("--target_instrument", required=True, help="e.g., Keyboard / Chamber")
    ap.add_argument("--target_coefficients", nargs="+", required=True, help="e.g., -0.400 (one or more; 1 CSV per coef)")
    ap.add_argument("--combo_name", required=True, help="e.g., 'Bach+Beethoven' (column name)")
    ap.add_argument("--weights", nargs="*", type=float, default=None, help="weights for the combo parts; defaults to uniform")
    ap.add_argument("--out", default="./figs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    combo_parts = parse_combo_parts(args.combo_name)
    if not combo_parts:
        print("[fatal] combo_name parsed to empty list.")
        return

    # Load prototypes for union of prompts and combo parts (ensures dims & availability)
    want_protos = sorted(set([short_name(x) for x in (args.target_composers + combo_parts)]))
    prototypes, kept = load_asap_centroids(args.asap_path, args.layer, restrict_to=want_protos)

    # Ensure combo parts exist
    for p in combo_parts:
        if p not in prototypes:
            print(f"[fatal] missing prototype for combo part '{p}' at layer{args.layer}.")
            return

    # Weights
    if args.weights is None:
        w = np.ones((len(combo_parts),), dtype=np.float64) / float(len(combo_parts))
    else:
        if len(args.weights) != len(combo_parts):
            print(f"[fatal] --weights must have length {len(combo_parts)} (for combo parts: {combo_parts})")
            return
        w = np.asarray(args.weights, dtype=np.float64)
        s = float(w.sum())
        if s <= 0:
            print("[fatal] weights must sum to a positive value")
            return
        w = w / s

    # Process each coefficient -> one CSV (single column)
    for coef in args.target_coefficients:
        df, used_rows = compute_combo_column(
            run_dir=args.run_dir,
            layer=args.layer,
            instrument=args.target_instrument,
            prompts=[short_name(x) for x in args.target_composers],
            prototypes=prototypes,
            combo_parts=combo_parts,
            weights=w,
            coef=str(coef),
            combo_name=args.combo_name,
        )

        wtag = "_".join(f"{x:.3f}" for x in w.tolist())
        out_name = f"steer_gain_column_layer{args.layer}_instr={args.target_instrument}_coef={coef}_combo={args.combo_name}_w={wtag}.csv"
        out_path = os.path.join(args.out, out_name)
        df.to_csv(out_path)
        print("[done] csv:", out_path)

if __name__ == "__main__":
    main()
