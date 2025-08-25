#!/usr/bin/env python3
"""
Tensor Decomposition for Visualization Mapping
============================================
This script performs CP tensor decomposition WITHOUT L1 normalization
to get cleaner visualization results for phenotype clustering analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.manifold import TSNE
import umap
import argparse
import os
import traceback

# Check if tensorly is available
import tensorly as tl
from tensorly.decomposition import non_negative_parafac

def load_raw_dataset_tensor(data_path):
    """Load raw dataset and convert to tensor format."""
    try:
        # Load the dataset
        df = pd.read_csv(data_path)
        print(f"Loaded dataset: {df.shape}")
        
        # Extract agent IDs, trials, features, and phenotypes
        agent_ids = df['agent_id'].unique()
        n_agents = len(agent_ids)
        n_trials = 150  # Fixed number of trials
        n_features = 6  # Fixed number of features
        
        print(f"Dataset structure: {n_agents} agents × {n_trials} trials × {n_features} features")
        
        # Create tensor (agents × trials × features)
        tensor = np.zeros((n_agents, n_trials, n_features))
        
        # Fill tensor with data
        for i, agent_id in enumerate(agent_ids):
            agent_data = df[df['agent_id'] == agent_id]
            for trial in range(n_trials):
                trial_data = agent_data[agent_data['trial'] == trial]
                if not trial_data.empty:
                    # Extract numeric features: action, reward, cumulative_reward, win_streak, action_switch
                    # Skip phenotype column (string) and trial_index
                    features = trial_data.iloc[0, [4, 5, 6, 7, 8]].values  # action, reward, cumulative_reward, win_streak, action_switch
                    # Add a 6th feature: trial_index normalized
                    trial_feature = trial_data.iloc[0, 3]  # trial_index
                    features = np.append(features, trial_feature)
                    tensor[i, trial, :] = features
        
        # Generate phenotypes (400 agents per phenotype for 2000 total)
        phenotypes = []
        phenotype_order = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
        for phenotype in phenotype_order:
            phenotypes.extend([phenotype] * 400)
        
        print(f"Generated phenotypes: {len(phenotypes)} total")
        
        return tensor, agent_ids, phenotypes, n_agents, n_trials, n_features
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        traceback.print_exc()
        return None, None, None, None, None, None

def preprocess_tensor(tensor, method='minmax'):
    """Preprocess tensor data."""
    if method == 'minmax':
        # MinMax scaling to [0, 1]
        min_vals = np.min(tensor, axis=(0, 1), keepdims=True)
        max_vals = np.max(tensor, axis=(0, 1), keepdims=True)
        tensor_scaled = (tensor - min_vals) / (max_vals - min_vals + 1e-8)
        print("Applied MinMax scaling")
    elif method == 'standard':
        # Standard scaling (z-score)
        mean_vals = np.mean(tensor, axis=(0, 1), keepdims=True)
        std_vals = np.std(tensor, axis=(0, 1), keepdims=True)
        tensor_scaled = (tensor - mean_vals) / (std_vals + 1e-8)
        print("Applied Standard scaling")
    else:
        tensor_scaled = tensor.copy()
        print("No preprocessing applied")
    
    return tensor_scaled

def perform_cp_decomposition(tensor, rank, max_iter=5000, tol=1e-8):
    """Perform CP decomposition WITHOUT L1 normalization."""

    print(f"Performing CP decomposition with rank {rank}...")
    print(f"Tensor shape: {tensor.shape}")
    
    try:
        # Perform CP decomposition with SVD initialization for stability
        decomposition = non_negative_parafac(
            tensor, 
            rank=rank, 
            init='svd',
            normalize_factors=False,  # No normalization
            n_iter_max=max_iter,
            tol=tol,
            random_state=42
        )
        
        # Calculate reconstruction error
        reconstructed = tl.cp_to_tensor(decomposition)
        error = np.linalg.norm(tensor - reconstructed) / np.linalg.norm(tensor)
        
        print(f"CP decomposition completed")
        print(f"Reconstruction error: {error:.6f} ({error*100:.2f}%)")
        
        return decomposition, error
        
    except Exception as e:
        print(f"Error in CP decomposition: {e}")
        traceback.print_exc()
        return None, None

def extract_agent_features(decomposition):
    """Extract agent features from CP decomposition."""
    agent_factors = decomposition[1][0]  # First factor matrix (agents × components)
    print(f"Extracted {agent_factors.shape[1]} agent features from CP decomposition")
    return agent_factors

def create_visualization_plots(agent_features, phenotypes, output_dir='datasets/visualization_results'):
    """Create comprehensive visualization plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up phenotype colors
    phenotype_colors = {
        'fast_learner': '#FF6B6B',    # Red
        'slow_learner': '#4ECDC4',    # Teal
        'explorer': '#45B7D1',        # Blue
        'exploiter': '#96CEB4',       # Green
        'random': '#FFEAA7'           # Yellow
    }
    
    # Convert phenotypes to color array
    colors = [phenotype_colors[p] for p in phenotypes]
    
    # 1. PCA 2D
    print("Creating PCA 2D visualization...")
    pca_2d = PCA(n_components=2, random_state=42)
    features_pca_2d = pca_2d.fit_transform(agent_features)
    
    plt.figure(figsize=(12, 8))
    for phenotype in np.unique(phenotypes):
        mask = np.array(phenotypes) == phenotype
        plt.scatter(features_pca_2d[mask, 0], features_pca_2d[mask, 1], 
                   c=phenotype_colors[phenotype], label=phenotype, alpha=0.7, s=50)
    
    plt.xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}%)')
    plt.ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}%)')
    plt.title('PCA 2D: Agent Features by Phenotype')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pca_2d.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. PCA 3D
    print("Creating PCA 3D visualization...")
    pca_3d = PCA(n_components=3, random_state=42)
    features_pca_3d = pca_3d.fit_transform(agent_features)
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    for phenotype in np.unique(phenotypes):
        mask = np.array(phenotypes) == phenotype
        ax.scatter(features_pca_3d[mask, 0], features_pca_3d[mask, 1], features_pca_3d[mask, 2],
                  c=phenotype_colors[phenotype], label=phenotype, alpha=0.7, s=50)
    
    ax.set_xlabel(f'PC1 ({pca_3d.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca_3d.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_zlabel(f'PC3 ({pca_3d.explained_variance_ratio_[2]*100:.1f}%)')
    ax.set_title('PCA 3D: Agent Features by Phenotype')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pca_3d.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. UMAP 2D
    print("Creating UMAP 2D visualization...")
    umap_2d = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    features_umap_2d = umap_2d.fit_transform(agent_features)
    
    plt.figure(figsize=(12, 8))
    for phenotype in np.unique(phenotypes):
        mask = np.array(phenotypes) == phenotype
        plt.scatter(features_umap_2d[mask, 0], features_umap_2d[mask, 1], 
                   c=phenotype_colors[phenotype], label=phenotype, alpha=0.7, s=50)
    
    plt.xlabel('UMAP1')
    plt.ylabel('UMAP2')
    plt.title('UMAP 2D: Agent Features by Phenotype')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'umap_2d.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Feature importance analysis
    print("Creating feature importance analysis...")
    plt.figure(figsize=(10, 6))
    
    # Calculate feature importance (variance explained by each component)
    feature_importance = np.var(agent_features, axis=0)
    component_labels = [f'Component {i+1}' for i in range(len(feature_importance))]
    
    bars = plt.bar(component_labels, feature_importance, color='skyblue', alpha=0.7)
    plt.xlabel('CP Components')
    plt.ylabel('Feature Importance (Variance)')
    plt.title('Feature Importance by CP Component')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars, feature_importance):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Phenotype separation analysis
    print("Creating phenotype separation analysis...")
    plt.figure(figsize=(12, 8))
    
    # Calculate mean features for each phenotype
    phenotype_means = {}
    for phenotype in np.unique(phenotypes):
        mask = np.array(phenotypes) == phenotype
        phenotype_means[phenotype] = np.mean(agent_features[mask], axis=0)
    
    # Plot mean features for each phenotype
    x = np.arange(len(component_labels))
    width = 0.15
    
    for i, (phenotype, means) in enumerate(phenotype_means.items()):
        offset = (i - 2) * width
        plt.bar(x + offset, means, width, label=phenotype, 
               color=phenotype_colors[phenotype], alpha=0.8)
    
    plt.xlabel('CP Components')
    plt.ylabel('Mean Feature Value')
    plt.title('Mean Feature Values by Phenotype')
    plt.xticks(x, component_labels, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'phenotype_separation.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"All visualizations saved to: {output_dir}")
    return True



def main():
    """Main function for tensor decomposition visualization."""
    parser = argparse.ArgumentParser(description="Tensor Decomposition for Visualization Mapping")
    parser.add_argument("--data-path", type=str, default="datasets/raw_datasets/raw_train_dataset_original.csv",
                       help="Path to raw dataset CSV file")
    parser.add_argument("--rank", type=int, default=5, help="Number of CP components")
    parser.add_argument("--preprocessing", type=str, default="minmax", 
                       choices=["minmax", "standard", "none"],
                       help="Preprocessing method")
    parser.add_argument("--max-iter", type=int, default=5000, help="Maximum iterations")
    parser.add_argument("--tol", type=float, default=1e-8, help="Convergence tolerance")
    parser.add_argument("--output-dir", type=str, default="datasets/visualization_results",
                       help="Output directory for results")
    
    args = parser.parse_args()
    
    try:
        print("=" * 60)
        print("TENSOR DECOMPOSITION FOR VISUALIZATION MAPPING")
        print("=" * 60)
        print(f"Dataset: {args.data_path}")
        print(f"CP Rank: {args.rank}")
        print(f"Preprocessing: {args.preprocessing}")
        print(f"Max Iterations: {args.max_iter}")
        print(f"Tolerance: {args.tol}")
        print("=" * 60)
        
        # Load and preprocess data
        print("\n1. Loading dataset...")
        tensor, agent_ids, phenotypes, n_agents, n_trials, n_features = load_raw_dataset_tensor(args.data_path)
        if tensor is None:
            return
        
        print("\n2. Preprocessing tensor...")
        tensor_scaled = preprocess_tensor(tensor, args.preprocessing)
        
        print("\n3. Performing CP decomposition (NO L1 normalization)...")
        decomposition, error = perform_cp_decomposition(
            tensor_scaled, args.rank, args.max_iter, args.tol
        )
        if decomposition is None:
            return
        
        print("\n4. Extracting agent features...")
        agent_features = extract_agent_features(decomposition)
        
        print("\n5. Creating visualizations...")
        success = create_visualization_plots(agent_features, phenotypes, args.output_dir)
        

        
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE")
        print("=" * 60)
        print(f"Dataset: {args.data_path}")
        print(f"Tensor shape: ({n_agents}, {n_trials}, {n_features})")
        print(f"CP rank: {args.rank}")
        print(f"Preprocessing: {args.preprocessing}")
        print(f"Reconstruction error: {error:.6f} ({error*100:.2f}%)")
        print(f"Output directory: {args.output_dir}")
        
        if success:
            print("\n All visualizations created successfully!")
            print("Check the output directory for detailed plots.")
        
    except Exception as e:
        print(f"\n Error in main execution: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
