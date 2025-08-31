#!/usr/bin/env python3
# steer_gain_proto.py
#  python -m composerito.utils.steer_gain_proto   --asap_path /deepfreeze/xunyijiang/projects/composerito/embedding_composer/asap-dataset/asap_embeddings_m3.pth   --run_dir   /deepfreeze/xunyijiang/projects/composerito/2025-08-25_11-12-18   --layer     11   --target_composers Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann Scriabin   --target_instrument Keyboard   --target_coefficients 0.200 0.500   --out /deepfreeze/xunyijiang/projects/composerito/2025-08-25_11-12-18/steer_gain

import os, glob, argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import pandas as pd

# ------------------ math helpers ------------------
def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, ord=2, axis=-1, keepdims=True) + 1e-12
    return x / n

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

# ------------------ name helpers ------------------
def short_name(full: str) -> str:
    return full.split("__", 1)[0] if "__" in full else full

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
            centroids[comp] = mu

    kept, resolved = [], {}
    for t in restrict_to:
        k = resolve_centroid_key(t, centroids)
        if k is None:
            print(f"[WARN] target '{t}' not found in ASAP centroids; skipping prototype.")
            continue
        resolved[t] = centroids[k]
        kept.append(t)

    print(f"[info] prototypes ready for {len(kept)} targets at layer{layer}: {kept}")
    return resolved, kept

# ------------------ scan generated embeddings ------------------
def list_files(patterns: List[str], suffixes=(".pth", ".npy")) -> List[str]:
    out = []
    for pat in patterns:
        out.extend([p for p in glob.glob(pat) if p.lower().endswith(suffixes)])
    return sorted(out)

def load_vec_from_file(fp: str, layer: int) -> Optional[np.ndarray]:
    """Robust loader: supports dict['layer{L}'], dict['layers']['layer{L}'], raw tensor/ndarray,
       or the first tensor-like leaf found recursively."""
    def _to_vec(x):
        try:
            arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
            return arr.reshape(-1)
        except Exception:
            return None

    if fp.endswith(".npy"):
        return np.load(fp).reshape(-1)

    blob = torch.load(fp, map_location="cpu")
    layer_key = f"layer{layer}"

    if isinstance(blob, dict):
        if layer_key in blob:
            v = _to_vec(blob[layer_key]);  return v
        if "layers" in blob and isinstance(blob["layers"], dict) and layer_key in blob["layers"]:
            v = _to_vec(blob["layers"][layer_key]);  return v
    elif isinstance(blob, (torch.Tensor, np.ndarray)):
        return _to_vec(blob)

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

def find_prompt_folders(run_dir: str, targets: List[str]) -> Dict[str, Dict]:
    """Map short target name -> {'dir','full','instruments'}."""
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

# ------------------ core: build three matrices ------------------
def compute_matrices(
    run_dir: str,
    layer: int,
    instrument: str,
    targets: List[str],             # in desired order
    prototypes: Dict[str, np.ndarray],
    coef: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """Return (baseline_matrix, steered_matrix, delta_matrix, rows, cols)."""
    pfolders = find_prompt_folders(run_dir, targets)

    # enforce square shape aligned to targets order
    rows = list(targets)                         # prompts in requested order
    cols = [t for t in targets if t in prototypes]  # steers that have μ_s

    C, S = len(rows), len(cols)
    B = np.full((C, S), np.nan, dtype=np.float32)  # baseline sims
    S_m = np.full((C, S), np.nan, dtype=np.float32)  # steered sims

    print(f"[info] building matrices for instr={instrument}, coef={coef}: {C} prompts × {S} steers")

    for i, c in enumerate(rows):
        # find prompt folder
        c_short = short_name(c)
        if c_short not in pfolders:
            print(f"[warn] missing composer folder for prompt='{c}'; row left as NaN.")
            continue
        pinfo = pfolders[c_short]
        if instrument not in pinfo["instruments"]:
            print(f"[warn] prompt {c}: instrument '{instrument}' not found; row left as NaN.")
            continue

        # ---- baseline: ANY steer_by_*/0.* under this prompt ----
        base_patterns = [
            os.path.join(pinfo["dir"], f"instrumental_{instrument}", "steer_by_*", "0.000", "m3*"),
            os.path.join(pinfo["dir"], f"instrumental_{instrument}", "steer_by_*", "0.0",   "m3*"),
            os.path.join(pinfo["dir"], f"instrumental_{instrument}", "steer_by_*", "0",     "m3*"),
        ]
        base_files = list_files(base_patterns)
        if not base_files:
            print(f"[warn] baseline missing for prompt={c} (searched ANY steer_by_*/0.*).")
            continue

        base_vecs = []
        for fp in base_files:
            v = load_vec_from_file(fp, layer)
            if v is not None:
                base_vecs.append(l2norm(v))
        if not base_vecs:
            print(f"[warn] no usable baseline vectors for prompt={c}")
            continue
        base_vecs = np.stack(base_vecs, axis=0)  # (#B, D)

        # ---- per steer j ----
        for j, s in enumerate(cols):
            mu = prototypes[s]  # μ_s is L2-normalized

            # baseline similarity for this (c,s): mean over baseline vecs vs μ_s
            B[i, j] = float(np.dot(base_vecs, mu).mean())

            # steered files: steer_by_<s>/<coef>
            s_short = short_name(s)
            steer_patterns = [
                os.path.join(pinfo["dir"], f"instrumental_{instrument}", f"steer_by_{s_short}", coef, "*"),
                os.path.join(pinfo["dir"], f"instrumental_{instrument}", f"steer_by_{s}",      coef, "*"),
            ]
            steer_files = list_files(steer_patterns)
            if not steer_files:
                # keep NaN, but show debug once per cell
                # print(f"[warn] no steered files for prompt={c} -> steer={s} (coef={coef})")
                continue

            steered_vecs = []
            for fp in steer_files:
                v = load_vec_from_file(fp, layer)
                if v is not None:
                    steered_vecs.append(l2norm(v))
            if not steered_vecs:
                continue
            steered_vecs = np.stack(steered_vecs, axis=0)
            S_m[i, j] = float(np.dot(steered_vecs, mu).mean())

    # Δ = S - B (respect NaNs)
    D = np.where(np.isfinite(S_m) & np.isfinite(B), S_m - B, np.nan)
    return B, S_m, D, rows, cols

# ------------------ save: CSVs & heatmaps ------------------
def save_matrix_csv(out_dir: str, M: np.ndarray, rows: List[str], cols: List[str],
                    layer: int, instrument: str, coef: str, tag: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(M, index=[f"prompt_{r}" for r in rows], columns=[f"steer_{c}" for c in cols])
    fp = os.path.join(out_dir, f"{tag}_layer{layer}_instr={instrument}_coef={coef}.csv")
    df.to_csv(fp)
    print("[done] csv:", fp)
    return fp

def plot_sim_heatmap(out_dir: str, M: np.ndarray, rows: List[str], cols: List[str],
                     layer: int, instrument: str, coef: str, title_prefix: str, dpi=300) -> Tuple[str, str]:
    """
    Pretty similarity heatmap with larger typography.
    Scale fixed to [0, 1]. Uses a smooth perceptual colormap.
    """
    C, S = M.shape
    # typography
    title_fs = 22
    label_fs = 18
    tick_fs  = 16
    cbar_fs  = 16

    # figure sizing: slightly denser but readable
    fig_w = 0.9 * S + 3.0
    fig_h = 0.9 * C + 2.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)

    vmin, vmax = 0.0, 1.0
    # "magma" is smooth + high contrast; you can switch to "plasma" or "viridis"
    im = ax.imshow(M, cmap="magma", vmin=vmin, vmax=vmax, interpolation="nearest")

    ax.set_xticks(range(S)); ax.set_yticks(range(C))
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=tick_fs)
    ax.set_yticklabels(rows, fontsize=tick_fs)

    ax.set_xlabel("Steering composer s", fontsize=label_fs)
    ax.set_ylabel("Prompt composer c",  fontsize=label_fs)
    ax.set_title(f"{title_prefix} cosine similarity\nlayer={layer}, instr={instrument}, coef={coef}",
                 fontsize=title_fs, pad=12)

    # cleaner look
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine similarity", fontsize=cbar_fs)
    cbar.ax.tick_params(labelsize=tick_fs)

    # diagonal box (where s=c)
    cols_short = [short_name(x) for x in cols]
    for i, r in enumerate([short_name(x) for x in rows]):
        if r in cols_short:
            j = cols_short.index(r)
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                                       fill=False, edgecolor="white", linewidth=1.4, alpha=0.95))

    fig.tight_layout()
    tag = "sim_baseline" if "Baseline" in title_prefix else "sim_steered"
    png = os.path.join(out_dir, f"{tag}_layer{layer}_instr={instrument}_coef={coef}.png")
    pdf = os.path.join(out_dir, f"{tag}_layer{layer}_instr={instrument}_coef={coef}.pdf")
    fig.savefig(png, bbox_inches="tight"); fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print("[done] fig:", png, "|", pdf)
    return png, pdf

def plot_diff_heatmap(out_dir: str, D: np.ndarray, rows: List[str], cols: List[str],
                      layer: int, instrument: str, coef: str, dpi=300) -> Tuple[str, str]:
    """
    Positive-only gain map:
      - Only values > 0 are colored (Reds); <= 0 are shown on a light background.
      - Color scale adapts to the 98th percentile of positive values to avoid outlier washout.
    """
    C, S = D.shape
    # typography
    title_fs = 22
    label_fs = 18
    tick_fs  = 16
    cbar_fs  = 16

    fig_w = 0.9 * S + 3.0
    fig_h = 0.9 * C + 2.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)

    # mask non-positive values
    Dpos = np.ma.masked_less_equal(D, 0)

    # robust vmax: 98th percentile of positives (fallback to max if too few)
    if np.isfinite(Dpos).any():
        flat_pos = D[np.isfinite(D) & (D > 0)]
        vmax = float(np.percentile(flat_pos, 98)) if flat_pos.size >= 5 else float(np.max(flat_pos))
        vmax = max(vmax, 1e-6)  # avoid zero range
    else:
        vmax = 1.0

    # light background for non-positives
    ax.set_facecolor("#f3f3f3")

    # plot positives only; masked cells are transparent over the light facecolor
    im = ax.imshow(Dpos, cmap="Reds", vmin=0.0, vmax=vmax, interpolation="nearest")

    ax.set_xticks(range(S)); ax.set_yticks(range(C))
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=tick_fs)
    ax.set_yticklabels(rows, fontsize=tick_fs)

    ax.set_xlabel("Steering composer s", fontsize=label_fs)
    ax.set_ylabel("Prompt composer c",  fontsize=label_fs)
    ax.set_title(rf"$\Delta_{{\mathrm{{steer}}}}[c,s]=\cos(z(G_{{c,s}}),\mu_s)-\cos(z(G_{{c,\mathrm{{none}}}}),\mu_s)$"
                 + f"\nlayer={layer}, instr={instrument}, coef={coef}", fontsize=title_fs, pad=12)

    # tidy aesthetics
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Positive gain (vs baseline)", fontsize=cbar_fs)
    cbar.ax.tick_params(labelsize=tick_fs)

    # diagonal outline
    cols_short = [short_name(x) for x in cols]
    for i, r in enumerate([short_name(x) for x in rows]):
        if r in cols_short:
            j = cols_short.index(r)
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                                       fill=False, edgecolor="#333333", linewidth=1.2, alpha=0.95))

    fig.tight_layout()
    png = os.path.join(out_dir, f"steer_gain_layer{layer}_instr={instrument}_coef={coef}.png")
    pdf = os.path.join(out_dir, f"steer_gain_layer{layer}_instr={instrument}_coef={coef}.pdf")
    fig.savefig(png, bbox_inches="tight"); fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print("[done] fig:", png, "|", pdf)
    return png, pdf


# ------------------ CLI ------------------
def main():
    ap = argparse.ArgumentParser("Δ_steer vs dataset prototypes (ASAP): save baseline & steered similarities and their difference")
    ap.add_argument("--asap_path", required=True)
    ap.add_argument("--run_dir",  required=True)
    ap.add_argument("--layer", type=int, default=11)
    ap.add_argument("--target_composers", nargs="+", required=True)   # e.g., Bach Chopin Beethoven
    ap.add_argument("--target_instrument", required=True)             # e.g., Keyboard / Chamber
    ap.add_argument("--target_coefficients", nargs="+", required=True) # e.g., 0.200 0.500
    ap.add_argument("--out", default="./figs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # 1) prototypes μ_s
    protos, kept = load_asap_centroids(args.asap_path, args.layer, restrict_to=args.target_composers)
    if not kept:
        print("[fatal] none of target composers were found in ASAP; abort.")
        return

    # 2) per coef, compute all three matrices and save 3 CSV + 3 figs
    for coef in args.target_coefficients:
        B, S_m, D, rows, cols = compute_matrices(
            run_dir=args.run_dir,
            layer=args.layer,
            instrument=args.target_instrument,
            targets=kept,            # enforce square using targets order
            prototypes=protos,
            coef=str(coef),
        )
        # CSVs
        save_matrix_csv(args.out, B,   rows, cols, args.layer, args.target_instrument, str(coef), tag="sim_baseline")
        save_matrix_csv(args.out, S_m, rows, cols, args.layer, args.target_instrument, str(coef), tag="sim_steered")
        save_matrix_csv(args.out, D,   rows, cols, args.layer, args.target_instrument, str(coef), tag="steer_gain")

        # Figures
        plot_sim_heatmap(args.out, B,   rows, cols, args.layer, args.target_instrument, str(coef), title_prefix="Baseline")
        plot_sim_heatmap(args.out, S_m, rows, cols, args.layer, args.target_instrument, str(coef), title_prefix="Steered")
        plot_diff_heatmap(args.out, D,  rows, cols, args.layer, args.target_instrument, str(coef))

if __name__ == "__main__":
    main()
