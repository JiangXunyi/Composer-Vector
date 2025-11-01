# analysis_asap_embeddings.py
# Analyze whether composer_prompt and piece activations separate by composer.
# Produces 20 images per visualization method (PCA / t-SNE / UMAP), one per layer.

import os
import time
import math
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
from matplotlib.patches import Ellipse

from typing import Dict, List, Tuple
from collections import defaultdict

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, confusion_matrix, accuracy_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression

# Optional imports for advanced metrics
try:
    from sklearn.neighbors import NearestNeighbors
    from scipy.spatial.distance import pdist, squareform
    from scipy.stats import entropy
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False
    print("Warning: scipy not available, some advanced metrics will be skipped")

# ----------------------------
# Paths & config
# ----------------------------
RESULT_PATH = "/deepfreeze/xunyijiang/projects/composerito/embedding_composer/asap-dataset/asap_embeddings.pth"
OUT_ROOT = "/deepfreeze/xunyijiang/projects/composerito/embedding_composer/asap-dataset/analysis5"

RANDOM_STATE = 42
# MAX_LAYERS = 20  # generate 20 images per visualization method
DPI = 160

# ----------------------------
# Visual style & helpers
# ----------------------------
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fbfbfc",
    "axes.edgecolor": "#d0d4da",
    "axes.grid": True,
    "grid.color": "#e6e8ef",
    "grid.alpha": 0.5,
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "axes.titleweight": 600,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.facecolor": "white",
    "legend.edgecolor": "#d0d4da",
    "savefig.bbox": "tight",
})

def _make_palette(names: List[str]) -> Dict[str, Tuple[float,float,float]]:
    """Stable color assignment across plots with beautiful, consistent colors."""
    # Beautiful color palette inspired by the reference image
    beautiful_colors = [
        '#8E7CC3',  # Purple (like "Execution Thoughts")
        '#C7A2C4',  # Pink-purple (like "Transition Thoughts") 
        '#9BB5D4',  # Blue (like "Reflection Thoughts")
        '#E76F51',  # Red-orange
        '#2A9D8F',  # Teal
        '#264653',  # Dark green
        '#E9C46A',  # Yellow
        '#F77F00',  # Bright orange
        '#FCBF49',  # Golden yellow
        '#003049',  # Navy
        '#669BBC',  # Steel blue
        '#C1121F',  # Red
        '#FDF0D5',  # Cream
        '#780000',  # Dark red
        '#6F1D1B',  # Burgundy
        '#BB9457',  # Brown
        '#432818',  # Dark brown
        '#99582A',  # Medium brown
        '#FFE6A7',  # Light yellow
    ]
    
    # Convert hex to RGB tuples
    def hex_to_rgb(hex_color):
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16)/255.0 for i in (0, 2, 4))
    
    rgb_colors = [hex_to_rgb(color) for color in beautiful_colors]
    
    # If we need more colors, extend with tab20 palette
    if len(names) > len(rgb_colors):
        extra_needed = len(names) - len(rgb_colors)
        tab20_colors = [plt.get_cmap("tab20")(i) for i in range(min(20, extra_needed))]
        rgb_colors.extend(tab20_colors[:extra_needed])
    
    return {n: rgb_colors[i % len(rgb_colors)] for i, n in enumerate(names)}

def _cov_ellipse_params(points: np.ndarray, scale: float = 2.0):
    """Return (width, height, angle_deg, center) for a covariance ellipse; None if degenerate."""
    if points.shape[0] < 8:
        return None
    cov = np.cov(points.T)
    if not np.isfinite(cov).all():
        return None
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    # width/height are 2*scale*sqrt(eigenvalues)
    width, height = 2*scale*np.sqrt(np.maximum(vals, 1e-8))
    angle = np.degrees(np.arctan2(vecs[1,0], vecs[0,0]))
    center = points.mean(axis=0)
    return width, height, angle, center

def _save_fig(fig, out_png: str):
    fig.tight_layout()
    # Save as PNG
    fig.savefig(out_png, dpi=DPI, bbox_inches='tight')
    # Save as PDF (vector format for publication)
    root, _ = os.path.splitext(out_png)
    fig.savefig(root + ".pdf", bbox_inches='tight')


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Analyze ASAP dataset embeddings')
    parser.add_argument('--result_path', type=str, default=RESULT_PATH,
                        help='Path to the embeddings .pth file')
    parser.add_argument('--output_dir', type=str, default=OUT_ROOT,
                        help='Directory to save analysis results')
    parser.add_argument('--composer_prompts', action='store_false',
                        help='Skip displaying composer prompt embeddings in visualizations')
    parser.add_argument('--max_layers', type=int, default=20,
                        help='Maximum number of layers to analyze')
    parser.add_argument('--skip_pca', action='store_true',
                        help='Skip PCA visualization')
    parser.add_argument('--skip_tsne', action='store_true',
                        help='Skip t-SNE visualization')
    parser.add_argument('--skip_umap', action='store_true',
                        help='Skip UMAP visualization')
    parser.add_argument('--skip_linear_probe', action='store_true',
                        help='Skip linear probing analysis')
    parser.add_argument('--skip_silhouette', action='store_true',
                        help='Skip silhouette analysis')
    parser.add_argument('--skip_comprehensive', action='store_true',
                        help='Skip comprehensive layer evaluation')
    parser.add_argument('--dpi', type=int, default=DPI,
                        help='DPI for output figures')
    parser.add_argument('--min_samples', type=int, default=2,
                        help='Minimum samples per composer to include in analysis')
    parser.add_argument('--analyze_dataset', action='store_true',
                        help='Show dataset composition analysis')
    parser.add_argument('--composers', nargs='+', type=str, default=None,
                        help='Only analyze specified composers (subset filtering)')
    parser.add_argument('--target_layers', nargs='+', type=int, default=[0, 4, 9, 14, 19],
                        help='Specify target layers for analysis')
    return parser.parse_args()

# optional UMAP
HAVE_UMAP = True
try:
    import umap
except Exception:
    HAVE_UMAP = False
    print("UMAP not available; will skip UMAP plots.")

# ----------------------------
# Utilities
# ----------------------------
def to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float32)
    return np.asarray(x, dtype=np.float32)

def unique_preserve(seq):
    seen = set()
    out = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out

def collect_layer_data(result: Dict, layer_key: str, min_samples_per_composer: int = 2, filter_composers: List[str] = None) -> Tuple[np.ndarray, List[str], List[str], Dict[str, np.ndarray]]:
    """
    Return:
      X         : (N, H) piece embeddings for this layer
      y         : list[str] N composer labels
      ids       : list[str] N piece ids
      prompts   : dict[composer] -> (H,) composer prompt embedding for this layer
    
    Filters out composers with fewer than min_samples_per_composer samples.
    If filter_composers is provided, only includes those composers.
    """
    layers = result.get("layers", {})
    layer_blob = layers.get(layer_key, {})
    
    # First pass: count samples per composer
    composer_counts = defaultdict(int)
    all_data = []
    
    for composer, pieces in layer_blob.items():
        # Filter by specified composers if provided
        if filter_composers is not None and composer not in filter_composers:
            continue
            
        # Handle both old format (dict) and new format (list)
        if isinstance(pieces, list):
            # New format: pieces is a list of tensors
            for idx, emb in enumerate(pieces):
                vec = to_numpy(emb).reshape(-1)
                piece_id = f"{composer}_{idx}"  # Generate synthetic piece ID
                all_data.append((vec, composer, piece_id))
                composer_counts[composer] += 1
        elif isinstance(pieces, dict):
            # Old format: pieces is a dict mapping piece_id -> tensor
            for piece_id, emb in pieces.items():
                vec = to_numpy(emb).reshape(-1)
                all_data.append((vec, composer, piece_id))
                composer_counts[composer] += 1
    
    # Filter out composers with insufficient samples
    valid_composers = {comp for comp, count in composer_counts.items() 
                      if count >= min_samples_per_composer}
    
    if len(valid_composers) < 2:
        print(f"[{layer_key}] Warning: Only {len(valid_composers)} composers with >= {min_samples_per_composer} samples")
    
    # Second pass: collect data only from valid composers
    X, y, ids = [], [], []
    for vec, composer, piece_id in all_data:
        if composer in valid_composers:
            X.append(vec)
            y.append(composer)
            ids.append(piece_id)

    X = np.stack(X, axis=0) if X else np.zeros((0, 0), dtype=np.float32)

    # Extract layer-specific composer prompt embeddings (only for valid composers)
    prompts_src = result.get("composer_prompt", {})
    prompts = {}
    for composer, layer_dict in prompts_src.items():
        if composer not in valid_composers:
            continue
        if isinstance(layer_dict, dict) and layer_key in layer_dict:
            # Extract the specific layer embedding for this composer
            vec = to_numpy(layer_dict[layer_key]).reshape(-1)
            prompts[composer] = vec
        elif not isinstance(layer_dict, dict):
            # Fallback for old format (single tensor per composer)
            vec = to_numpy(layer_dict).reshape(-1)
            prompts[composer] = vec

    return X, y, ids, prompts

def ensure_dir(*parts) -> str:
    path = os.path.join(*parts)
    os.makedirs(path, exist_ok=True)
    return path

def analyze_dataset_composition(result: Dict):
    """Analyze and print dataset composition across layers."""
    print("\n" + "="*60)
    print("DATASET COMPOSITION ANALYSIS")
    print("="*60)
    
    layers = sorted([k for k in result.get("layers", {}).keys()], key=lambda s: int(s.replace("layer","")))
    
    # Analyze first few layers to understand the data distribution
    for lk in layers[:5]:  # Check first 5 layers
        layer_blob = result.get("layers", {}).get(lk, {})
        composer_counts = defaultdict(int)
        
        for composer, pieces in layer_blob.items():
            composer_counts[composer] = len(pieces)
        
        print(f"\n{lk}:")
        total_pieces = sum(composer_counts.values())
        print(f"  Total pieces: {total_pieces}")
        print(f"  Composers: {len(composer_counts)}")
        
        # Show composer distribution
        for composer, count in sorted(composer_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"    {composer}: {count} pieces")
        
        # Count valid composers (>=2 samples)
        valid_composers = sum(1 for count in composer_counts.values() if count >= 2)
        print(f"  Valid composers (>=2 samples): {valid_composers}")
        
        if lk == layers[0]:  # Only show recommendation once
            if valid_composers < 2:
                print(f"  ⚠️  Not enough valid composers for analysis!")
            elif min(composer_counts.values()) == 1:
                print(f"  💡 Recommendation: Some composers have only 1 sample.")
                print(f"     Consider collecting more data or using min_samples_per_composer=1")
    
    print("="*60)

def _scatter_2d(
    ax,
    Z: np.ndarray,
    labels: List[str],
    composers: List[str],
    title: str,
    *,
    prompts_2d: Dict[str, np.ndarray] = None,
    show_prompts: bool = False,
    silhouette_score: float = None,
):
    """Beautiful 2D scatter with consistent palette, centroids, and readable prompt stars."""
    palette = _make_palette(composers)

    # Draw per-composer cloud
    for comp in composers:
        idx = [i for i, l in enumerate(labels) if l == comp]
        if not idx:
            continue
        pts = Z[idx, :]
        # Beautiful scatter points with opacity and edge
        ax.scatter(
            pts[:, 0], pts[:, 1],
            s=60, alpha=0.8,
            linewidths=0.3, edgecolors="white",
            c=[palette[comp]],
            label=comp,
        )

        # Centroid (small solid dot with black outline)
        centroid = pts.mean(axis=0)
        ax.scatter(
            [centroid[0]], [centroid[1]],
            s=60, c=[palette[comp]],
            edgecolors="black", linewidths=0.8, alpha=0.95, zorder=5,
        )

    # Prompt stars
    if show_prompts and prompts_2d:
        for comp, pxy in prompts_2d.items():
            color = palette.get(comp, "#444")
            ax.scatter(
                [pxy[0]], [pxy[1]],
                s=180, marker="*", c=[color],
                edgecolors="black", linewidths=1.0, alpha=0.98, zorder=6,
            )
            ax.annotate(
                f"%{comp}",
                xy=(pxy[0], pxy[1]),
                xytext=(8, 6),
                textcoords="offset points",
                fontsize=9,
                weight=600,
                color="#222",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d0d4da", alpha=0.9),
            )

    # Add silhouette score to title if provided
    if silhouette_score is not None:
        title += f" (Silhouette: {silhouette_score:.3f})"

    # Axes cosmetics
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.set_xlabel("Dim 1", fontweight='bold')
    ax.set_ylabel("Dim 2", fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Compact legend outside if many classes
    if len(composers) <= 12:
        ax.legend(loc="best", fontsize=9, frameon=True)
    else:
        # outside right
        ax.legend(
            loc="center left", bbox_to_anchor=(1.02, 0.5),
            fontsize=9, frameon=True, ncol=1,
            title="Composers", title_fontsize=10
        )


def _prepare_prompts_2d(fitted_transformer, prompts: Dict[str, np.ndarray], composers_order: List[str]) -> Dict[str, np.ndarray]:
    # Project prompt vectors to 2D using the fitted reducer (PCA) or re-fit (t-SNE/UMAP)
    # For PCA: use transform()
    # For t-SNE/UMAP: re-fit on prompt vectors alone to get a placement; not ideal, but gives a rough anchor
    prompts_2d = {}
    if hasattr(fitted_transformer, "transform"):
        # PCA path
        P = np.stack([prompts[c] for c in composers_order if c in prompts], axis=0) if prompts else None
        if P is None or P.shape[0] == 0:
            return {}
        z = fitted_transformer.transform(P)
        for i, c in enumerate([c for c in composers_order if c in prompts]):
            prompts_2d[c] = z[i]
    else:
        # t-SNE / UMAP: fit on prompts alone for a rough position
        if prompts:
            PC = [prompts[c] for c in composers_order if c in prompts]
            if not PC:
                return {}
            P = np.stack(PC, axis=0)
            if isinstance(fitted_transformer, TSNE):
                # Fit a tiny t-SNE just for prompts (2D)
                perplexity = min(5, max(2, (P.shape[0]-1)//2))  # very small set; keep perplexity tiny
                tmp_tsne = TSNE(n_components=2, perplexity=perplexity, learning_rate="auto", init="pca",
                                random_state=RANDOM_STATE, n_iter_without_progress=1000)
                z = tmp_tsne.fit_transform(P)
            else:
                # UMAP
                tmp_umap = umap.UMAP(n_components=2, random_state=RANDOM_STATE, n_neighbors=min(5, P.shape[0]-1))
                z = tmp_umap.fit_transform(P)
            j = 0
            for c in composers_order:
                if c in prompts:
                    prompts_2d[c] = z[j]
                    j += 1
    return prompts_2d

# ----------------------------
# Comprehensive layer evaluation metrics
# ----------------------------

def compute_intra_inter_cluster_distances(X: np.ndarray, y: List[str]) -> Tuple[float, float, float]:
    """
    Compute intra-cluster (within) and inter-cluster (between) distances.
    Returns: (avg_intra_distance, avg_inter_distance, separation_ratio)
    """
    if not HAVE_SCIPY:
        # Fallback implementation without scipy
        composers = list(set(y))
        intra_distances = []
        inter_distances = []
        
        # Compute intra-cluster distances (within each composer)
        for comp in composers:
            comp_indices = [i for i, label in enumerate(y) if label == comp]
            if len(comp_indices) < 2:
                continue
            comp_points = X[comp_indices]
            # Pairwise distances within this composer's pieces
            for i in range(len(comp_points)):
                for j in range(i+1, len(comp_points)):
                    dist = np.linalg.norm(comp_points[i] - comp_points[j])
                    intra_distances.append(dist)
        
        # Compute inter-cluster distances (between different composers)
        for i, comp1 in enumerate(composers):
            for j, comp2 in enumerate(composers[i+1:], i+1):
                comp1_indices = [k for k, label in enumerate(y) if label == comp1]
                comp2_indices = [k for k, label in enumerate(y) if label == comp2]
                
                comp1_points = X[comp1_indices]
                comp2_points = X[comp2_indices]
                
                # Distances between all pairs from different composers
                for p1 in comp1_points:
                    for p2 in comp2_points:
                        inter_distances.append(np.linalg.norm(p1 - p2))
        
        avg_intra = np.mean(intra_distances) if intra_distances else 0
        avg_inter = np.mean(inter_distances) if inter_distances else 0
        separation_ratio = avg_inter / avg_intra if avg_intra > 0 else 0
        
        return avg_intra, avg_inter, separation_ratio
    
    # Original scipy implementation
    composers = list(set(y))
    intra_distances = []
    inter_distances = []
    
    # Compute intra-cluster distances (within each composer)
    for comp in composers:
        comp_indices = [i for i, label in enumerate(y) if label == comp]
        if len(comp_indices) < 2:
            continue
        comp_points = X[comp_indices]
        # Pairwise distances within this composer's pieces
        distances = pdist(comp_points, metric='euclidean')
        intra_distances.extend(distances)
    
    # Compute inter-cluster distances (between different composers)
    for i, comp1 in enumerate(composers):
        for j, comp2 in enumerate(composers[i+1:], i+1):
            comp1_indices = [k for k, label in enumerate(y) if label == comp1]
            comp2_indices = [k for k, label in enumerate(y) if label == comp2]
            
            comp1_points = X[comp1_indices]
            comp2_points = X[comp2_indices]
            
            # Distances between all pairs from different composers
            for p1 in comp1_points:
                for p2 in comp2_points:
                    inter_distances.append(np.linalg.norm(p1 - p2))
    
    avg_intra = np.mean(intra_distances) if intra_distances else 0
    avg_inter = np.mean(inter_distances) if inter_distances else 0
    separation_ratio = avg_inter / avg_intra if avg_intra > 0 else 0
    
    return avg_intra, avg_inter, separation_ratio

def compute_composer_purity_score(X: np.ndarray, y: List[str], k: int = 5) -> float:
    """
    Compute k-nearest neighbor purity: for each point, what fraction of its k nearest 
    neighbors belong to the same composer? Higher = better composer clustering.
    """
    if not HAVE_SCIPY or len(X) < k + 1:
        # Fallback: simple purity based on closest points
        if len(X) < 2:
            return 0.0
        
        purity_scores = []
        for i, point in enumerate(X):
            # Find k closest points (excluding self)
            distances = []
            for j, other_point in enumerate(X):
                if i != j:
                    dist = np.linalg.norm(point - other_point)
                    distances.append((dist, j))
            
            # Sort by distance and take k closest
            distances.sort(key=lambda x: x[0])
            closest_k = distances[:min(k, len(distances))]
            
            # Count how many have same label
            same_composer_count = sum(1 for _, idx in closest_k if y[idx] == y[i])
            purity = same_composer_count / len(closest_k)
            purity_scores.append(purity)
        
        return np.mean(purity_scores)
        
    # Original sklearn implementation
    nbrs = NearestNeighbors(n_neighbors=k+1, metric='euclidean').fit(X)
    distances, indices = nbrs.kneighbors(X)
    
    purity_scores = []
    for i, point_indices in enumerate(indices):
        # Exclude self (index 0)
        neighbor_indices = point_indices[1:k+1]
        neighbor_labels = [y[idx] for idx in neighbor_indices]
        same_composer_count = sum(1 for label in neighbor_labels if label == y[i])
        purity = same_composer_count / k
        purity_scores.append(purity)
    
    return np.mean(purity_scores)

def compute_centroid_separability(X: np.ndarray, y: List[str]) -> float:
    """
    Compute how well separated the composer centroids are relative to within-composer spread.
    Returns average ratio of inter-centroid distance to average intra-composer variance.
    """
    composers = list(set(y))
    if len(composers) < 2:
        return 0.0
    
    # Compute centroids and intra-composer variances
    centroids = {}
    variances = {}
    
    for comp in composers:
        comp_indices = [i for i, label in enumerate(y) if label == comp]
        if len(comp_indices) < 2:
            continue
        comp_points = X[comp_indices]
        centroids[comp] = np.mean(comp_points, axis=0)
        # Average distance from centroid
        distances_to_centroid = [np.linalg.norm(point - centroids[comp]) for point in comp_points]
        variances[comp] = np.mean(distances_to_centroid)
    
    if len(centroids) < 2:
        return 0.0
    
    # Compute pairwise centroid distances
    centroid_distances = []
    avg_variance = np.mean(list(variances.values()))
    
    comp_list = list(centroids.keys())
    for i in range(len(comp_list)):
        for j in range(i+1, len(comp_list)):
            dist = np.linalg.norm(centroids[comp_list[i]] - centroids[comp_list[j]])
            centroid_distances.append(dist)
    
    avg_centroid_distance = np.mean(centroid_distances)
    separability = avg_centroid_distance / avg_variance if avg_variance > 0 else 0
    
    return separability

def comprehensive_layer_evaluation(result: Dict, out_root: str, min_samples: int = 2, filter_composers: List[str] = None, max_layers: int = 20):
    """
    Comprehensive evaluation of all layers using multiple metrics.
    Produces a summary comparing all layers.
    """
    out_dir = ensure_dir(out_root, "LayerEvaluation")
    layers = sorted([k for k in result.get("layers", {}).keys()], key=lambda s: int(s.replace("layer","")))
    
    metrics_data = []
    
    print("Computing comprehensive layer evaluation...")
    
    for lk in layers[:max_layers]:
        print(f"  Evaluating {lk}...")
        X, y, ids, _ = collect_layer_data(result, lk, min_samples_per_composer=min_samples, filter_composers=filter_composers)
        if X.size == 0 or len(set(y)) < 2:
            print(f"    Skip {lk}: insufficient data")
            continue
        
        layer_num = int(lk.replace("layer", ""))
        metrics = {"layer": layer_num, "layer_name": lk}
        
        # 1. Linear probe accuracy (existing)
        try:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)
            clf = LogisticRegression(max_iter=2000, multi_class="auto", solver="lbfgs")
            clf.fit(Xtr, ytr)
            ypred = clf.predict(Xte)
            metrics["linear_probe_accuracy"] = accuracy_score(yte, ypred)
        except:
            metrics["linear_probe_accuracy"] = 0.0
        
        # 2. Silhouette score (existing)
        try:
            cls_counts = defaultdict(int)
            for c in y: cls_counts[c] += 1
            if all(n >= 2 for n in cls_counts.values()):
                metrics["silhouette_score"] = silhouette_score(X, y)
            else:
                metrics["silhouette_score"] = 0.0
        except:
            metrics["silhouette_score"] = 0.0
        
        # 3. Calinski-Harabasz Index (higher = better)
        try:
            metrics["calinski_harabasz"] = calinski_harabasz_score(X, y)
        except:
            metrics["calinski_harabasz"] = 0.0
        
        # 4. Davies-Bouldin Index (lower = better, we'll take negative for consistency)
        try:
            metrics["davies_bouldin"] = -davies_bouldin_score(X, y)  # Negative so higher is better
        except:
            metrics["davies_bouldin"] = 0.0
        
        # 5. Intra/Inter cluster distances
        try:
            intra, inter, sep_ratio = compute_intra_inter_cluster_distances(X, y)
            metrics["intra_cluster_distance"] = intra
            metrics["inter_cluster_distance"] = inter
            metrics["separation_ratio"] = sep_ratio
        except:
            metrics["intra_cluster_distance"] = 0.0
            metrics["inter_cluster_distance"] = 0.0
            metrics["separation_ratio"] = 0.0
        
        # 6. K-NN Purity (higher = better)
        try:
            metrics["knn_purity"] = compute_composer_purity_score(X, y, k=5)
        except:
            metrics["knn_purity"] = 0.0
        
        # 7. Centroid Separability (higher = better)
        try:
            metrics["centroid_separability"] = compute_centroid_separability(X, y)
        except:
            metrics["centroid_separability"] = 0.0
        
        metrics_data.append(metrics)
    
    if not metrics_data:
        print("No valid layers found for evaluation")
        return
    
    # Create comprehensive comparison plots
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=DPI)
    axes = axes.flatten()
    
    layer_nums = [m["layer"] for m in metrics_data]
    
    # Plot each metric
    metrics_to_plot = [
        ("linear_probe_accuracy", "Linear Probe Accuracy", "Accuracy"),
        ("silhouette_score", "Silhouette Score", "Score"),
        ("calinski_harabasz", "Calinski-Harabasz Index", "Score"),
        ("davies_bouldin", "Davies-Bouldin Index (neg)", "Score"),
        ("separation_ratio", "Inter/Intra Distance Ratio", "Ratio"),
        ("knn_purity", "K-NN Purity (k=5)", "Purity"),
        ("centroid_separability", "Centroid Separability", "Separability"),
    ]
    
    for i, (metric_key, title, ylabel) in enumerate(metrics_to_plot):
        if i < len(axes):
            ax = axes[i]
            values = [m[metric_key] for m in metrics_data]
            ax.plot(layer_nums, values, marker='o', linewidth=2, markersize=6)
            ax.set_title(title, fontsize=11, weight=600)
            ax.set_xlabel("Layer")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            
            # Highlight the best layer
            if values:
                best_idx = np.argmax(values)
                best_layer = layer_nums[best_idx]
                best_value = values[best_idx]
                ax.scatter([best_layer], [best_value], color='red', s=100, zorder=5)
                ax.annotate(f'Best: L{best_layer}', 
                           xy=(best_layer, best_value), 
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=9, weight=600, color='red')
    
    # Remove unused subplots
    for i in range(len(metrics_to_plot), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "comprehensive_evaluation.png"))
    plt.close()
    
    # Create summary ranking
    # Normalize all metrics to 0-1 range and compute composite score
    normalized_metrics = []
    metric_keys = ["linear_probe_accuracy", "silhouette_score", "calinski_harabasz", 
                   "davies_bouldin", "separation_ratio", "knn_purity", "centroid_separability"]
    
    for metric_key in metric_keys:
        values = [m[metric_key] for m in metrics_data]
        if max(values) > min(values):
            normalized = [(v - min(values)) / (max(values) - min(values)) for v in values]
        else:
            normalized = [0.5] * len(values)  # All same, assign neutral score
        
        for i, m in enumerate(metrics_data):
            if metric_key not in m:
                m[f"{metric_key}_normalized"] = 0
            else:
                m[f"{metric_key}_normalized"] = normalized[i]
    
    # Compute composite score (weighted average)
    weights = {
        "linear_probe_accuracy": 0.25,  # Most important: can we classify?
        "silhouette_score": 0.20,
        "separation_ratio": 0.15,
        "knn_purity": 0.15,
        "centroid_separability": 0.10,
        "calinski_harabasz": 0.10,
        "davies_bouldin": 0.05,
    }
    
    for m in metrics_data:
        composite = sum(weights[key] * m[f"{key}_normalized"] for key in weights.keys())
        m["composite_score"] = composite
    
    # Sort by composite score
    metrics_data.sort(key=lambda m: m["composite_score"], reverse=True)
    
    # Save detailed results (convert numpy types to Python types)
    json_data = []
    for m in metrics_data:
        json_item = {}
        for key, value in m.items():
            if isinstance(value, (np.integer, np.floating, np.float32, np.float64, np.int32, np.int64)):
                json_item[key] = float(value)
            elif isinstance(value, np.ndarray):
                json_item[key] = value.tolist()
            elif hasattr(value, 'item'):  # numpy scalar
                json_item[key] = value.item()
            else:
                json_item[key] = value
        json_data.append(json_item)
    
    with open(os.path.join(out_dir, "detailed_results.json"), "w") as f:
        json.dump(json_data, f, indent=2)
    
    # Print summary
    print("\n" + "="*60)
    print("LAYER EVALUATION SUMMARY")
    print("="*60)
    print(f"{'Rank':<4} {'Layer':<6} {'Composite':<10} {'LinProbe':<9} {'Silhou.':<8} {'SepRatio':<9}")
    print("-" * 60)
    
    for rank, m in enumerate(metrics_data[:10], 1):  # Top 10
        print(f"{rank:<4} {m['layer_name']:<6} {m['composite_score']:.3f}      "
              f"{m['linear_probe_accuracy']:.3f}     {m['silhouette_score']:.3f}    "
              f"{m['separation_ratio']:.3f}")
    
    print("="*60)
    best_layer = metrics_data[0]
    print(f"🏆 BEST LAYER: {best_layer['layer_name']} (composite score: {best_layer['composite_score']:.3f})")
    print("="*60)
    
    return metrics_data

# ----------------------------
# Visualization per layer
# ----------------------------
def visualize_pca_per_layer(result: Dict, out_root: str, show_prompts: bool = True, dpi: int = DPI, min_samples: int = 2, filter_composers: List[str] = None, max_layers: int = 20):
    out_dir = ensure_dir(out_root, "PCA")
    layers = sorted([k for k in result.get("layers", {}).keys()], key=lambda s: int(s.replace("layer","")))
    layers = layers[:max_layers]

    for lk in layers:
        X, y, ids, prompts = collect_layer_data(result, lk, min_samples_per_composer=min_samples, filter_composers=filter_composers)
        if X.size == 0:
            print(f"[PCA] skip {lk}: no data")
            continue

        composers = unique_preserve(y)
        
        # Compute silhouette score for this layer
        silhouette_score_val = None
        if len(set(y)) >= 2:
            try:
                cls_counts = defaultdict(int)
                for c in y: cls_counts[c] += 1
                if all(n >= 2 for n in cls_counts.values()):
                    silhouette_score_val = silhouette_score(X, y)
            except:
                pass

        scaler = StandardScaler(with_mean=True, with_std=True)
        Xs = scaler.fit_transform(X)

        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        Z = pca.fit_transform(Xs)

        # project prompts with the same scaler+pca
        prompts_2d = {}
        if show_prompts and prompts:
            P = []
            keep = []
            for c in composers:
                if c in prompts:
                    P.append(prompts[c])
                    keep.append(c)
            if P:
                P = np.stack(P, axis=0)
                P = scaler.transform(P)
                P2 = pca.transform(P)
                prompts_2d = {c: P2[i] for i, c in enumerate(keep)}

        fig, ax = plt.subplots(figsize=(10, 7), dpi=dpi)
        _scatter_2d(ax, Z, y, composers, title=f"PCA — {lk}", 
                   prompts_2d=prompts_2d, show_prompts=show_prompts, 
                   silhouette_score=silhouette_score_val)
        
        _save_fig(fig, os.path.join(out_dir, f"{lk}.png"))
        plt.close(fig)

def visualize_tsne_per_layer(result: Dict, out_root: str, show_prompts: bool = True, dpi: int = DPI, min_samples: int = 2, filter_composers: List[str] = None, max_layers: int = 20):
    out_dir = ensure_dir(out_root, "TSNE")
    layers = sorted([k for k in result.get("layers", {}).keys()], key=lambda s: int(s.replace("layer","")))
    layers = layers[:max_layers]

    for lk in layers:
        X, y, ids, prompts = collect_layer_data(result, lk, min_samples_per_composer=min_samples, filter_composers=filter_composers)
        if X.size == 0 or X.shape[0] < 5:
            print(f"[t-SNE] skip {lk}: insufficient samples")
            continue

        composers = unique_preserve(y)
        
        # Compute silhouette score for this layer
        silhouette_score_val = None
        if len(set(y)) >= 2:
            try:
                cls_counts = defaultdict(int)
                for c in y: cls_counts[c] += 1
                if all(n >= 2 for n in cls_counts.values()):
                    silhouette_score_val = silhouette_score(X, y)
            except:
                pass

        # modest preprocessing
        Xp = StandardScaler().fit_transform(X)

        perplexity = min(30, max(5, Xp.shape[0] // 10))
        tsne = TSNE(n_components=2, perplexity=perplexity, learning_rate="auto", init="pca",
                    random_state=RANDOM_STATE, n_iter_without_progress=1500)
        Z = tsne.fit_transform(Xp)

        # prompts rough placement for visualization only
        prompts_2d = _prepare_prompts_2d(tsne, prompts, composers) if show_prompts else {}

        fig, ax = plt.subplots(figsize=(10, 7), dpi=dpi)
        _scatter_2d(ax, Z, y, composers, title=f"t-SNE (perp={perplexity}) — {lk}", 
                   prompts_2d=prompts_2d, show_prompts=show_prompts,
                   silhouette_score=silhouette_score_val)
        
        _save_fig(fig, os.path.join(out_dir, f"{lk}.png"))
        plt.close(fig)

def visualize_umap_per_layer(result: Dict, out_root: str, show_prompts: bool = True, dpi: int = DPI, min_samples: int = 2, filter_composers: List[str] = None, max_layers: int = 20):
    if not HAVE_UMAP:
        return
    out_dir = ensure_dir(out_root, "UMAP")
    layers = sorted([k for k in result.get("layers", {}).keys()], key=lambda s: int(s.replace("layer","")))
    layers = layers[:max_layers]

    for lk in layers:
        X, y, ids, prompts = collect_layer_data(result, lk, min_samples_per_composer=min_samples, filter_composers=filter_composers)
        if X.size == 0 or X.shape[0] < 5:
            print(f"[UMAP] skip {lk}: insufficient samples")
            continue

        composers = unique_preserve(y)
        
        # Compute silhouette score for this layer
        silhouette_score_val = None
        if len(set(y)) >= 2:
            try:
                cls_counts = defaultdict(int)
                for c in y: cls_counts[c] += 1
                if all(n >= 2 for n in cls_counts.values()):
                    silhouette_score_val = silhouette_score(X, y)
            except:
                pass

        # neighbor choice: sqrt(N) heuristic
        n_neighbors = int(np.clip(int(np.sqrt(X.shape[0])), 5, 50))
        reducer = umap.UMAP(n_components=2, random_state=RANDOM_STATE, n_neighbors=n_neighbors, min_dist=0.1)
        Z = reducer.fit_transform(X)

        prompts_2d = _prepare_prompts_2d(reducer, prompts, composers) if show_prompts else {}

        fig, ax = plt.subplots(figsize=(10, 7), dpi=dpi)
        _scatter_2d(ax, Z, y, composers, title=f"UMAP (n_neighbors={n_neighbors}) — {lk}", 
                   prompts_2d=prompts_2d, show_prompts=show_prompts,
                   silhouette_score=silhouette_score_val)
        
        _save_fig(fig, os.path.join(out_dir, f"{lk}.png"))
        plt.close(fig)

def _scatter_2d_no_legend(
    ax,
    Z: np.ndarray,
    labels: List[str],
    composers: List[str],
    title: str,
    palette: Dict[str, Tuple[float,float,float]],
    *,
    prompts_2d: Dict[str, np.ndarray] = None,
    show_prompts: bool = False,
    silhouette_score: float = None,
):
    """2D scatter without legend for multi-panel plots."""
    
    # Draw per-composer cloud
    for comp in composers:
        idx = [i for i, l in enumerate(labels) if l == comp]
        if not idx:
            continue
        pts = Z[idx, :]
        # Beautiful scatter points with opacity and edge
        ax.scatter(
            pts[:, 0], pts[:, 1],
            s=70, alpha=0.8,
            linewidths=0.3, edgecolors="none",
            c=[palette[comp]],
        )

        # Centroid (small solid dot with black outline)
        centroid = pts.mean(axis=0)
        ax.scatter(
            [centroid[0]], [centroid[1]],
            s=60, c=[palette[comp]],
            edgecolors="black", linewidths=0.8, alpha=0.95, zorder=5,
        )

    # Prompt stars
    if show_prompts and prompts_2d:
        for comp, pxy in prompts_2d.items():
            color = palette.get(comp, "#444")
            ax.scatter(
                [pxy[0]], [pxy[1]],
                s=180, marker="*", c=[color],
                edgecolors="black", linewidths=1.0, alpha=0.98, zorder=6,
            )
            ax.annotate(
                f"%{comp}",
                xy=(pxy[0], pxy[1]),
                xytext=(8, 6),
                textcoords="offset points",
                fontsize=9,
                weight=600,
                color="#222",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d0d4da", alpha=0.9),
            )

    # Add silhouette score to title if provided
    # if silhouette_score is not None:
    #     title += f"\n(Silhouette: {silhouette_score:.3f})"

    # Axes cosmetics
    ax.set_title(title, fontweight='bold', fontsize=18)
    # ax.set_xlabel("Dim 1", fontweight='bold', fontsize=10)
    # ax.set_ylabel("Dim 2", fontweight='bold', fontsize=10)
    ax.grid(True, alpha=0.3)

def visualize_multi_layer_comparison(result: Dict, out_root: str, show_prompts: bool = True, dpi: int = DPI, min_samples: int = 2, filter_composers: List[str] = None, target_layers: List[int] = [0, 4, 9, 14, 19]):
    """Create multi-panel plots showing layers 1, 5, 10, 15, 20 for PCA and t-SNE."""
    out_dir = ensure_dir(out_root, "MultiLayer")
    
    # Target layers to show
    target_layers = target_layers
    available_layers = sorted([k for k in result.get("layers", {}).keys()], key=lambda s: int(s.replace("layer","")))
    
    # Filter to only available target layers
    layer_keys = []
    for target in target_layers:
        layer_key = f"layer{target}"
        if layer_key in available_layers:
            layer_keys.append(layer_key)
    
    if len(layer_keys) < 2:
        print("Not enough target layers available for multi-layer comparison")
        return
    
    # Get all composers from first available layer to establish consistent palette
    X_sample, y_sample, _, _ = collect_layer_data(result, layer_keys[0], min_samples_per_composer=min_samples, filter_composers=filter_composers)
    composers = unique_preserve(y_sample)
    palette = _make_palette(composers)
    
    # PCA Multi-layer plot
    fig, axes = plt.subplots(1, len(layer_keys), figsize=(4*len(layer_keys), 4), dpi=dpi)
    if len(layer_keys) == 1:
        axes = [axes]
    
    for i, lk in enumerate(layer_keys):
        X, y, ids, prompts = collect_layer_data(result, lk, min_samples_per_composer=min_samples, filter_composers=filter_composers)
        if X.size == 0:
            print(f"[PCA Multi] skip {lk}: no data")
            continue

        scaler = StandardScaler(with_mean=True, with_std=True)
        Xs = scaler.fit_transform(X)

        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        Z = pca.fit_transform(Xs)

        # project prompts
        prompts_2d = {}
        if show_prompts and prompts:
            P = []
            keep = []
            for c in composers:
                if c in prompts:
                    P.append(prompts[c])
                    keep.append(c)
            if P:
                P = np.stack(P, axis=0)
                P = scaler.transform(P)
                P2 = pca.transform(P)
                prompts_2d = {c: P2[j] for j, c in enumerate(keep)}

        layer_num = int(lk.replace("layer", ""))
        _scatter_2d_no_legend(axes[i], Z, y, composers, f"Layer {layer_num + 1}", palette,
                             prompts_2d=prompts_2d, show_prompts=show_prompts,)
        
        # Remove ticks
        axes[i].set_xticks([])
        axes[i].set_yticks([])
    
    # Add shared legend with larger font
    handles = []
    for comp in composers:
        handles.append(plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=palette[comp], 
                                markersize=10, label=comp, alpha=0.8))
    
    fig.legend(handles, composers, loc='center', bbox_to_anchor=(0.5, -0.1), 
              ncol=min(len(composers), 6), fontsize=15, title="Composers", title_fontsize=15)
    
    plt.tight_layout()
    _save_fig(fig, os.path.join(out_dir, "PCA_comparison.png"))
    plt.close(fig)

    # t-SNE Multi-layer plot
    fig, axes = plt.subplots(1, len(layer_keys), figsize=(4*len(layer_keys), 4), dpi=dpi)
    if len(layer_keys) == 1:
        axes = [axes]
    
    for i, lk in enumerate(layer_keys):
        X, y, ids, prompts = collect_layer_data(result, lk, min_samples_per_composer=min_samples, filter_composers=filter_composers)
        if X.size == 0 or X.shape[0] < 5:
            print(f"[t-SNE Multi] skip {lk}: insufficient samples")
            continue

        # modest preprocessing
        Xp = StandardScaler().fit_transform(X)

        perplexity = min(30, max(5, Xp.shape[0] // 10))
        tsne = TSNE(n_components=2, perplexity=perplexity, learning_rate="auto", init="pca",
                    random_state=RANDOM_STATE, n_iter_without_progress=1500)
        Z = tsne.fit_transform(Xp)

        # prompts rough placement
        prompts_2d = _prepare_prompts_2d(tsne, prompts, composers) if show_prompts else {}

        layer_num = int(lk.replace("layer", ""))
        _scatter_2d_no_legend(axes[i], Z, y, composers, f"Layer {layer_num + 1}", palette,
                             prompts_2d=prompts_2d, show_prompts=show_prompts,)
        
        # Remove ticks
        axes[i].set_xticks([])
        axes[i].set_yticks([])
    
    # Add shared legend with larger font
    fig.legend(handles, composers, loc='center', bbox_to_anchor=(0.5, -0.1), 
              ncol=min(len(composers), 6), fontsize=15, title="Composers", title_fontsize=15)
    
    plt.tight_layout()
    _save_fig(fig, os.path.join(out_dir, "TSNE_comparison.png"))
    plt.close(fig)

# ----------------------------
# Linear probing & silhouette
# ----------------------------
def linear_probe_and_confusions(result: Dict, out_root: str, min_samples: int = 2, filter_composers: List[str] = None, max_layers: int = 20):
    """Train a simple multinomial Logistic Regression per layer; save confusion matrix per layer."""
    out_dir = ensure_dir(out_root, "LinearProbe")
    layers = sorted([k for k in result.get("layers", {}).keys()], key=lambda s: int(s.replace("layer","")))
    accs = []

    for lk in layers[:max_layers]:
        X, y, ids, _ = collect_layer_data(result, lk, min_samples_per_composer=min_samples, filter_composers=filter_composers)
        if X.size == 0 or len(set(y)) < 2:
            print(f"[LinearProbe] skip {lk}: insufficient classes")
            continue

        # train/test split stratified
        try:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)
        except Exception as e:
            print(f"[LinearProbe] skip {lk}: stratified split failed - {e}")
            continue

        clf = LogisticRegression(max_iter=2000, multi_class="auto", n_jobs=None, solver="lbfgs")
        clf.fit(Xtr, ytr)
        ypred = clf.predict(Xte)
        acc = accuracy_score(yte, ypred)
        accs.append((lk, acc))

        # confusion matrix per layer
        labels = sorted(list(set(y)))
        cm = confusion_matrix(yte, ypred, labels=labels)
        fig, ax = plt.subplots(figsize=(8, 6), dpi=DPI)
        im = ax.imshow(cm, interpolation='nearest')
        ax.set_title(f"Confusion Matrix — {lk} (acc={acc:.3f})")
        ax.set_xticks(np.arange(len(labels))); ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{lk}_confusion.png"))
        plt.close(fig)

    # summary accuracy plot
    if accs:
        accs.sort(key=lambda kv: int(kv[0].replace("layer","")))
        fig, ax = plt.subplots(figsize=(9, 4), dpi=DPI)
        ax.plot([int(k.replace("layer","")) for k, _ in accs], [a for _, a in accs], marker="o")
        ax.set_title("Linear Probe Accuracy by Layer")
        ax.set_xlabel("Layer"); ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.0); ax.grid(True, alpha=0.2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "accuracy_summary.png"))
        plt.close(fig)

def silhouette_per_layer(result: Dict, out_root: str, min_samples: int = 2, filter_composers: List[str] = None, max_layers: int = 20):
    """Compute silhouette score per layer and save per-layer bar (or skip if invalid)."""
    out_dir = ensure_dir(out_root, "Silhouette")
    layers = sorted([k for k in result.get("layers", {}).keys()], key=lambda s: int(s.replace("layer","")))
    scores = []

    for lk in layers[:max_layers]:
        X, y, ids, _ = collect_layer_data(result, lk, min_samples_per_composer=min_samples, filter_composers=filter_composers)
        if X.size == 0 or len(set(y)) < 2:
            print(f"[Silhouette] skip {lk}: insufficient classes/data")
            continue

        # each class must have >1 sample for silhouette_score to be defined
        cls_counts = defaultdict(int)
        for c in y: cls_counts[c] += 1
        if any(n < 2 for n in cls_counts.values()):
            print(f"[Silhouette] skip {lk}: some classes have <2 samples")
            continue

        try:
            score = silhouette_score(X, y, metric="euclidean")
            scores.append((lk, score))
        except Exception:
            print(f"[Silhouette] skip {lk}: silhouette_score failed")
            continue

        # per-layer bar (single value)
        fig, ax = plt.subplots(figsize=(5, 3), dpi=DPI)
        ax.bar([lk], [score], width=0.6)
        ax.set_ylim(0, 1.0)
        ax.set_title(f"Silhouette Score — {lk}: {score:.3f}")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{lk}.png"))
        plt.close(fig)

    # summary plot
    if scores:
        scores.sort(key=lambda kv: int(kv[0].replace("layer","")))
        fig, ax = plt.subplots(figsize=(9, 4), dpi=DPI)
        ax.plot([int(k.replace("layer","")) for k, _ in scores], [s for _, s in scores], marker="o")
        ax.set_title("Silhouette Score by Layer")
        ax.set_xlabel("Layer"); ax.set_ylabel("Silhouette")
        ax.set_ylim(0, 1.0); ax.grid(True, alpha=0.2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "silhouette_summary.png"))
        plt.close(fig)

# ----------------------------
# Main
# ----------------------------
def main():
    args = parse_args()
    
    print("Loading embeddings:", args.result_path)
    result = torch.load(args.result_path, map_location="cpu")

    # # Dataset composition analysis
    # if args.analyze_dataset:
    #     analyze_dataset_composition(result)
        
    # Multi-layer comparison plots 
    print("Creating multi-layer comparison plots …")
    visualize_multi_layer_comparison(result, args.output_dir, show_prompts=not args.composer_prompts, dpi=args.dpi, min_samples=args.min_samples, filter_composers=args.composers, target_layers=args.target_layers)

    # Comprehensive layer evaluation 
    if not args.skip_comprehensive:
        print("Running comprehensive layer evaluation …")
        comprehensive_layer_evaluation(result, args.output_dir, min_samples=args.min_samples, filter_composers=args.composers, max_layers=args.max_layers)
            
    # # 1) PCA (32 images, one per layer)
    # if not args.skip_pca:
    #     print("Plotting PCA per layer …")
    #     visualize_pca_per_layer(result, args.output_dir, show_prompts=not args.composer_prompts, dpi=args.dpi, min_samples=args.min_samples, filter_composers=args.composers, max_layers=args.max_layers)

    # # 2) t-SNE (32 images, one per layer)
    # if not args.skip_tsne:
    #     print("Plotting t-SNE per layer …")
    #     visualize_tsne_per_layer(result, args.output_dir, show_prompts=not args.composer_prompts, dpi=args.dpi, min_samples=args.min_samples, filter_composers=args.composers, max_layers=args.max_layers)

    # # 3) UMAP (32 images, one per layer) if available
    # if not args.skip_umap:
    #     if HAVE_UMAP:
    #         print("Plotting UMAP per layer …")
    #         visualize_umap_per_layer(result, args.output_dir, show_prompts=not args.composer_prompts, dpi=args.dpi, min_samples=args.min_samples, filter_composers=args.composers, max_layers=args.max_layers)
    #     else:
    #         print("UMAP not installed; skipped.")

    # # Linear classifier probing (confusion matrix per layer + summary)
    # if not args.skip_linear_probe:
    #     print("Running linear probing …")
    #     linear_probe_and_confusions(result, args.output_dir, min_samples=args.min_samples, filter_composers=args.composers, max_layers=args.max_layers)

    # # Silhouette scores (per layer + summary)
    # if not args.skip_silhouette:
    #     print("Computing silhouette scores …")
    #     silhouette_per_layer(result, args.output_dir, min_samples=args.min_samples, filter_composers=args.composers, max_layers=args.max_layers)

    # print("Done. Figures under:", args.output_dir)

if __name__ == "__main__":
    main()
