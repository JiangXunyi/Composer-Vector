"""
Analysis tools for dimensionality reduction and clustering of activation vectors.
"""
import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.preprocessing import StandardScaler
from composervector.utils.paths import get_base_dir, analysis_root, dataset_file, vectors_file, analysis_plot_file
import glob
import re


def gather_activations() -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Walk all timestamp/composer=*/layer.npy files and build dataset.
    
    Returns:
        dataset: DataFrame with columns [timestamp, composer, layer, path, dim]
        vectors: 2D array where each row corresponds to a row in dataset
    """
    base_dir = get_base_dir()
    pattern = os.path.join(base_dir, "*", "composer=*", "*.npy")
    
    records = []
    vector_list = []
    
    print(f"Gathering activations from: {pattern}")
    
    for npy_path in glob.glob(pattern):
        try:
            # Parse path components
            path_parts = Path(npy_path).parts
            
            # Find timestamp and composer parts
            timestamp = None
            composer = None
            for part in path_parts:
                if re.match(r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}', part):
                    timestamp = part
                elif part.startswith('composer='):
                    composer = part.replace('composer=', '')
                    
            if not timestamp or not composer:
                print(f"Warning: Could not parse path {npy_path}")
                continue
                
            # Load vector
            vector = np.load(npy_path)
            if vector.ndim != 1:
                print(f"Warning: Expected 1D vector, got shape {vector.shape} for {npy_path}")
                continue
                
            # Extract layer name from filename
            layer_name = Path(npy_path).stem
            
            # Add to records
            records.append({
                'timestamp': timestamp,
                'composer': composer,
                'layer': layer_name,
                'path': npy_path,
                'dim': len(vector)
            })
            
            vector_list.append(vector)
            
        except Exception as e:
            print(f"Error processing {npy_path}: {e}")
            continue
    
    if not records:
        print("No activation files found!")
        return pd.DataFrame(), np.array([])
        
    dataset = pd.DataFrame(records)
    
    # Ensure all vectors have the same dimension
    if len(set(dataset['dim'])) > 1:
        print("Warning: Found vectors with different dimensions")
        print(dataset.groupby(['layer', 'dim']).size())
        
        # Filter to most common dimension per layer
        common_dims = dataset.groupby('layer')['dim'].agg(lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0])
        mask = dataset.apply(lambda row: row['dim'] == common_dims[row['layer']], axis=1)
        dataset = dataset[mask].copy()
        vector_list = [vector_list[i] for i in dataset.index]
        dataset.reset_index(drop=True, inplace=True)
    
    vectors = np.stack(vector_list) if vector_list else np.array([])
    
    print(f"Gathered {len(dataset)} activation vectors from {dataset['composer'].nunique()} composers")
    print(f"Layers found: {sorted(dataset['layer'].unique())}")
    print(f"Composers found: {sorted(dataset['composer'].unique())}")
    
    return dataset, vectors


def save_dataset(dataset: pd.DataFrame, vectors: np.ndarray) -> None:
    """Save dataset and vectors to files."""
    os.makedirs(analysis_root(), exist_ok=True)
    
    # Save CSV
    csv_path = dataset_file()
    dataset.to_csv(csv_path, index=False)
    print(f"Dataset saved: {csv_path}")
    
    # Save vectors as NPZ
    if len(vectors) > 0:
        npz_path = vectors_file()
        np.savez_compressed(npz_path, vectors=vectors, index=dataset.index.values)
        print(f"Vectors saved: {npz_path}")


def load_dataset() -> Tuple[pd.DataFrame, np.ndarray]:
    """Load dataset and vectors from files."""
    csv_path = dataset_file()
    npz_path = vectors_file()
    
    if not os.path.exists(csv_path) or not os.path.exists(npz_path):
        print("Dataset files not found, gathering from scratch...")
        return gather_activations()
    
    dataset = pd.read_csv(csv_path)
    data = np.load(npz_path)
    vectors = data['vectors']
    
    print(f"Loaded dataset: {len(dataset)} samples, {vectors.shape[1]} dimensions")
    return dataset, vectors


def plot_pca_all_layers(dataset: pd.DataFrame, vectors: np.ndarray) -> None:
    """Plot PCA for all layers combined."""
    if len(vectors) == 0:
        print("No vectors to plot")
        return
        
    print("Computing PCA for all layers combined...")
    
    # Standardize features
    scaler = StandardScaler()
    vectors_scaled = scaler.fit_transform(vectors)
    
    # Compute PCA
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(vectors_scaled)
    
    # Plot
    plt.figure(figsize=(12, 8))
    
    composers = dataset['composer'].unique()
    colors = plt.cm.Set3(np.linspace(0, 1, len(composers)))
    
    for composer, color in zip(composers, colors):
        mask = dataset['composer'] == composer
        plt.scatter(pca_result[mask, 0], pca_result[mask, 1], 
                   label=composer, alpha=0.7, c=[color], s=50)
    
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    plt.title('PCA: All Layers Combined')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    plot_path = analysis_plot_file('all_layers_pca')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"All-layers PCA plot saved: {plot_path}")
    print(f"Explained variance: PC1={pca.explained_variance_ratio_[0]:.1%}, PC2={pca.explained_variance_ratio_[1]:.1%}")


def plot_pca_per_layer(dataset: pd.DataFrame, vectors: np.ndarray) -> None:
    """Plot PCA for each layer separately."""
    if len(vectors) == 0:
        print("No vectors to plot")
        return
        
    layers = dataset['layer'].unique()
    composers = dataset['composer'].unique()
    colors = plt.cm.Set3(np.linspace(0, 1, len(composers)))
    color_map = dict(zip(composers, colors))
    
    for layer in sorted(layers):
        layer_mask = dataset['layer'] == layer
        layer_data = dataset[layer_mask]
        layer_vectors = vectors[layer_mask]
        
        # Skip layers with too few samples
        if len(layer_vectors) < 3:
            print(f"Skipping layer {layer}: only {len(layer_vectors)} samples")
            continue
            
        print(f"Computing PCA for layer: {layer}")
        
        # Standardize features
        scaler = StandardScaler()
        vectors_scaled = scaler.fit_transform(layer_vectors)
        
        # Compute PCA
        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(vectors_scaled)
        
        # Plot
        plt.figure(figsize=(10, 8))
        
        for composer in composers:
            composer_mask = layer_data['composer'] == composer
            if not composer_mask.any():
                continue
                
            plt.scatter(pca_result[composer_mask, 0], pca_result[composer_mask, 1],
                       label=composer, alpha=0.7, c=[color_map[composer]], s=50)
        
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        plt.title(f'PCA: {layer}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_path = analysis_plot_file(f'{layer}_pca')
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Layer {layer} PCA plot saved: {plot_path}")


def perform_clustering(dataset: pd.DataFrame, vectors: np.ndarray, method: str = 'kmeans') -> pd.DataFrame:
    """Perform clustering on the vectors."""
    if len(vectors) == 0:
        print("No vectors for clustering")
        return dataset.copy()
        
    print(f"Performing {method} clustering...")
    
    # Standardize features
    scaler = StandardScaler()
    vectors_scaled = scaler.fit_transform(vectors)
    
    # Cluster
    if method == 'kmeans':
        n_clusters = min(len(dataset['composer'].unique()) * 2, len(vectors))  # At most 2x composers
        clusterer = KMeans(n_clusters=n_clusters, random_state=42)
    elif method == 'hdbscan':
        clusterer = HDBSCAN(min_cluster_size=max(2, len(vectors) // 10))
    else:
        raise ValueError(f"Unknown clustering method: {method}")
        
    cluster_labels = clusterer.fit_predict(vectors_scaled)
    
    # Add cluster labels to dataset
    dataset_with_clusters = dataset.copy()
    dataset_with_clusters['cluster'] = cluster_labels
    
    print(f"Clustering complete: {len(np.unique(cluster_labels))} clusters")
    print("Cluster distribution:")
    print(pd.crosstab(dataset_with_clusters['composer'], dataset_with_clusters['cluster']))
    
    return dataset_with_clusters


def save_clustering_results(dataset_with_clusters: pd.DataFrame) -> None:
    """Save clustering results to CSV."""
    clusters_path = os.path.join(analysis_root(), 'clusters.csv')
    dataset_with_clusters.to_csv(clusters_path, index=False)
    print(f"Clustering results saved: {clusters_path}")


def run_analysis_pipeline(force_regather: bool = False) -> None:
    """Run the complete analysis pipeline."""
    print("=== Running Analysis Pipeline ===")
    
    # Step 1: Gather or load data
    if force_regather:
        dataset, vectors = gather_activations()
        save_dataset(dataset, vectors)
    else:
        dataset, vectors = load_dataset()
    
    if len(dataset) == 0:
        print("No data found for analysis!")
        return
    
    # Step 2: Create plots
    os.makedirs(analysis_root(), exist_ok=True)
    
    plot_pca_all_layers(dataset, vectors)
    plot_pca_per_layer(dataset, vectors)
    
    # Step 3: Clustering (optional)
    try:
        dataset_with_clusters = perform_clustering(dataset, vectors, method='kmeans')
        save_clustering_results(dataset_with_clusters)
        
        # Also try HDBSCAN if we have enough data
        if len(vectors) >= 10:
            dataset_with_hdbscan = perform_clustering(dataset, vectors, method='hdbscan')
            hdbscan_path = os.path.join(analysis_root(), 'hdbscan_clusters.csv')
            dataset_with_hdbscan.to_csv(hdbscan_path, index=False)
            print(f"HDBSCAN results saved: {hdbscan_path}")
            
    except Exception as e:
        print(f"Clustering failed: {e}")
    
    print("=== Analysis Pipeline Complete ===")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Run activation analysis")
    parser.add_argument('--regather', action='store_true', 
                       help='Force regathering data from scratch')
    
    args = parser.parse_args()
    run_analysis_pipeline(force_regather=args.regather)
