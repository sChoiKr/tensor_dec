#!/usr/bin/env python3
"""
UMAP Visualization of CP Decomposition Results with Phenotype Coloring
Shows how well CP decomposition captures phenotype differences
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import umap

def create_phenotype_colors():
    """Create consistent color scheme for phenotypes"""
    phenotype_colors = {
        'fast_learner': '#FF0000',    # Bright Red
        'slow_learner': '#00FF00',    # Bright Green
        'explorer': '#0000FF',        # Bright Blue
        'exploiter': '#FF00FF',       # Magenta
        'random': '#FFA500'           # Orange
    }
    return phenotype_colors

def load_cp_factors():
    """Load CP decomposition agent factors"""
    # Try different agent factors datasets
    possible_files = [
        "datasets/decomposition_results/cp_agent_factors_rank5.csv",
        "datasets/decomposition_results/cp_agent_factors_rank5_l1_normalized.csv",
        "datasets/decomposition_results/cp_agent_factors_rank6.csv",
        "datasets/decomposition_results/cp_agent_factors_rank6_l1_normalized.csv"
    ]
    
    for filepath in possible_files:
        if os.path.exists(filepath):
            print(f"Using agent factors from: {filepath}")
            cp_data = pd.read_csv(filepath)
            return cp_data
    
    print("No agent factors files found. Please run CP decomposition first.")
    return None

def load_phenotype_data():
    """Load phenotype information from enhanced dataset"""
    filepath = "datasets/raw_datasets/raw_train_dataset_enhanced.csv"
    if not os.path.exists(filepath):
        return None
    phenotype_data = pd.read_csv(filepath, usecols=['agent_id', 'phenotype'])
    # Get unique agent-phenotype pairs
    phenotype_data = phenotype_data.drop_duplicates(subset=['agent_id'])
 
    return phenotype_data

def merge_cp_with_phenotype(cp_data, phenotype_data):
    """Merge CP decomposition factors with phenotype information"""
    # Merge on agent_id
    merged_data = cp_data.merge(phenotype_data, on='agent_id', how='left')
   # Check phenotype distribution
    if 'phenotype' in merged_data.columns:
        phenotype_counts = merged_data['phenotype'].value_counts()
        print(f"Phenotype distribution:")
        for phenotype, count in phenotype_counts.items():
            print(f"  {phenotype}: {count}")
    
    return merged_data

def prepare_cp_features(data):
    """Extract CP component features for UMAP"""
    # Get component columns
    component_cols = [col for col in data.columns if col.startswith('component_')]
    print(f"CP component features: {component_cols}")
    
    # Extract features
    features = data[component_cols].values
    print(f"CP features shape: {features.shape}")
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    return features_scaled, component_cols

def create_umap_visualization(embedding, data, output_dir='datasets/decomposition_results'):
    """Create UMAP visualization of CP decomposition results with phenotype coloring"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Create phenotype colors
    phenotype_colors = create_phenotype_colors()
    
    # Create single plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    # UMAP colored by phenotype
    if 'phenotype' in data.columns:
        phenotypes = data['phenotype'].unique()
        
        for phenotype in phenotypes:
            if phenotype in phenotype_colors:
                mask = data['phenotype'] == phenotype
                ax.scatter(
                    embedding[mask, 0], 
                    embedding[mask, 1], 
                    c=phenotype_colors[phenotype], 
                    label=phenotype, 
                    alpha=0.8, 
                    s=50,
                    edgecolors='white',
                    linewidth=0.5
                )
        
        ax.set_xlabel('UMAP Component 1', fontsize=12, fontweight='bold')
        ax.set_ylabel('UMAP Component 2', fontsize=12, fontweight='bold')
        ax.set_title('CP Factors UMAP Colored by Phenotype', fontsize=14, fontweight='bold', pad=20)
        ax.legend(fontsize=11, frameon=True, fancybox=True, shadow=True, loc='upper right')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    else:
        # If no phenotype, show density
        hexbin = ax.hexbin(embedding[:, 0], embedding[:, 1], gridsize=25, cmap='viridis', alpha=0.8)
        ax.set_xlabel('UMAP Component 1', fontsize=12, fontweight='bold')
        ax.set_ylabel('UMAP Component 2', fontsize=12, fontweight='bold')
        ax.set_title('CP Factors UMAP Density Plot', fontsize=14, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add colorbar for density plot
        cbar = plt.colorbar(hexbin, ax=ax, shrink=0.8)
        cbar.set_label('Density', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    # Save plot
    #output_file = os.path.join(output_dir, 'umap_cp_decomposition_phenotype.png')
    #plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    #print(f"CP decomposition UMAP visualization saved to: {output_file}")
    
    plt.show()
    return fig

def main():
    """Main function"""
    # Load CP decomposition factors    
    cp_data = load_cp_factors()
    if cp_data is None:
        return   
    # Load phenotype data    
    phenotype_data = load_phenotype_data()
    if phenotype_data is None:
        return   
    # Merge data   
    merged_data = merge_cp_with_phenotype(cp_data, phenotype_data)    
    # Prepare CP features for UMAP
    features, feature_cols = prepare_cp_features(merged_data)
    
    # Create UMAP    
    print("Creating UMAP embedding from CP decomposition factors...")
    umap_reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        random_state=42,
        metric='euclidean'
    )    
    embedding = umap_reducer.fit_transform(features)
    print(f"UMAP embedding shape: {embedding.shape}")    
    # Create visualization
    create_umap_visualization(embedding, merged_data)

    
    # Print statistics
    print(f"\n" + "="*60)
    print("CP DECOMPOSITION UMAP ANALYSIS STATISTICS")
    print("="*60)
    print(f"  UMAP 1 range: {embedding[:, 0].min():.3f} to {embedding[:, 0].max():.3f}")
    print(f"  UMAP 2 range: {embedding[:, 1].min():.3f} to {embedding[:, 1].max():.3f}")
    print(f"  Number of agents: {len(embedding)}")
    print(f"  CP components used: {len(feature_cols)}")
    print(f"  CP components: {feature_cols}")

if __name__ == "__main__":
    main()
