#!/usr/bin/env python3
"""
Simple UMAP Visualization Script for CP Agent Factors
Creates UMAP plots from the agent factor matrix dataset.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import umap

# Set matplotlib style for professional plots
plt.style.use('default')
sns.set_palette("husl")

def create_phenotype_colors():
    """Create consistent color scheme for phenotypes"""
    phenotype_colors = {
        'fast_learner': '#FF6B6B',    # Red
        'slow_learner': '#4ECDC4',    # Teal
        'explorer': '#45B7D1',        # Blue
        'exploiter': '#96CEB4',       # Green
        'random': '#FFEAA7'           # Yellow
    }
    return phenotype_colors

def load_agent_factors(filepath):
    """Load agent factors from CSV file"""
    print(f"Loading agent factors from: {filepath}")
    data = pd.read_csv(filepath)
    print(f"Dataset shape: {data.shape}")
    print(f"Columns: {data.columns.tolist()}")
    return data

def prepare_features(data):
    """Extract and prepare features for UMAP"""
    # Get feature columns (exclude non-feature columns)
    exclude_cols = ['agent_id', 'trial', 'phenotype', 'initial_alpha', 'learning_rate', 'temperature']
    feature_cols = [col for col in data.columns if col not in exclude_cols]
    print(f"Feature columns: {feature_cols}")
    
    # Extract features
    features = data[feature_cols].values
    print(f"Feature matrix shape: {features.shape}")
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    return features_scaled, feature_cols

def create_umap_visualization(features, n_neighbors=15, min_dist=0.1, random_state=42):
    """Create UMAP embedding"""
    print(f"Creating UMAP with n_neighbors={n_neighbors}, min_dist={min_dist}")
    
    # Fit UMAP
    umap_reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=random_state,
        metric='euclidean'
    )
    
    embedding = umap_reducer.fit_transform(features)
    print(f"UMAP embedding shape: {embedding.shape}")
    
    return embedding, umap_reducer

def plot_umap(embedding, data, output_dir='datasets/decomposition_results'):
    """Create UMAP visualization plots"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Create phenotype colors
    phenotype_colors = create_phenotype_colors()
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # Plot 1: Basic UMAP scatter plot
    ax1 = axes[0]
    scatter1 = ax1.scatter(embedding[:, 0], embedding[:, 1], 
                           alpha=0.7, s=40, c='#2E86AB', edgecolors='white', linewidth=0.5)
    ax1.set_xlabel('UMAP Component 1', fontsize=12, fontweight='bold')
    ax1.set_ylabel('UMAP Component 2', fontsize=12, fontweight='bold')
    ax1.set_title('UMAP Visualization of Agent Factors', fontsize=14, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Plot 2: UMAP colored by phenotype (if available)
    ax2 = axes[1]
    if 'phenotype' in data.columns:
        # Get unique phenotypes
        phenotypes = data['phenotype'].unique()
        
        for phenotype in phenotypes:
            if phenotype in phenotype_colors:
                mask = data['phenotype'] == phenotype
                ax2.scatter(
                    embedding[mask, 0], 
                    embedding[mask, 1], 
                    c=phenotype_colors[phenotype], 
                    label=phenotype, 
                    alpha=0.8, 
                    s=50,
                    edgecolors='white',
                    linewidth=0.5
                )
        
        ax2.set_xlabel('UMAP Component 1', fontsize=12, fontweight='bold')
        ax2.set_ylabel('UMAP Component 2', fontsize=12, fontweight='bold')
        ax2.set_title('UMAP Colored by Phenotype', fontsize=14, fontweight='bold', pad=20)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=11, frameon=True, 
                  fancybox=True, shadow=True)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
    else:
        # If no phenotype, show density
        hexbin = ax2.hexbin(embedding[:, 0], embedding[:, 1], gridsize=25, cmap='viridis', alpha=0.8)
        ax2.set_xlabel('UMAP Component 1', fontsize=12, fontweight='bold')
        ax2.set_ylabel('UMAP Component 2', fontsize=12, fontweight='bold')
        ax2.set_title('UMAP Density Plot', fontsize=14, fontweight='bold', pad=20)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
        # Add colorbar for density plot
        cbar = plt.colorbar(hexbin, ax=ax2, shrink=0.8)
        cbar.set_label('Density', fontsize=11, fontweight='bold')
    
    # Adjust layout and save
    plt.tight_layout()
    
    # Save plot
    output_file = os.path.join(output_dir, 'umap_visualization_2000_agents.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"UMAP visualization saved to: {output_file}")
    
    plt.show()
    return fig

def create_additional_plots(embedding, data, output_dir='datasets/decomposition_results'):
    """Create additional visualization plots"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Create phenotype colors
    phenotype_colors = create_phenotype_colors()
    
    # Plot 3: UMAP with different styling
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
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
                    s=60,
                    edgecolors='white',
                    linewidth=0.8
                )
        
        ax.set_xlabel('UMAP Component 1', fontsize=14, fontweight='bold')
        ax.set_ylabel('UMAP Component 2', fontsize=14, fontweight='bold')
        ax.set_title('UMAP Clustering of Agent Behavioral Patterns', fontsize=16, fontweight='bold', pad=25)
        ax.legend(fontsize=12, frameon=True, fancybox=True, shadow=True, loc='upper right')
    else:
        ax.scatter(embedding[:, 0], embedding[:, 1], alpha=0.7, s=50, c='#2E86AB', 
                  edgecolors='white', linewidth=0.5)
        ax.set_xlabel('UMAP Component 1', fontsize=14, fontweight='bold')
        ax.set_ylabel('UMAP Component 2', fontsize=14, fontweight='bold')
        ax.set_title('UMAP Clustering of Agent Behavioral Patterns', fontsize=16, fontweight='bold', pad=25)
    
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    # Save additional plot
    additional_file = os.path.join(output_dir, 'umap_clustering_analysis.png')
    plt.savefig(additional_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Additional UMAP plot saved to: {additional_file}")
    
    plt.show()
    return fig

def main():
    """Main function"""
    print("=== UMAP Visualization for CP Agent Factors ===\n")
    # File paths
    agent_factors_file = "datasets/raw_datasets/raw_train_dataset_enhanced.csv"
    
    # Check if file exists
    if not os.path.exists(agent_factors_file):
        print(f"Error: File not found: {agent_factors_file}")
        print("Please run the CP decomposition first.")
        return
    
    try:
        # Load data
        data = load_agent_factors(agent_factors_file)
        
        # Prepare features
        features, feature_cols = prepare_features(data)
        
        # Create UMAP
        embedding, umap_reducer = create_umap_visualization(features)
        
        # Create main plots
        main_fig = plot_umap(embedding, data)
        additional_fig = create_additional_plots(embedding, data)
        
        # Print statistics
        print(f"\n" + "="*60)
        print("UMAP ANALYSIS STATISTICS")
        print("="*60)
        print(f"  UMAP 1 range: {embedding[:, 0].min():.3f} to {embedding[:, 0].max():.3f}")
        print(f"  UMAP 2 range: {embedding[:, 1].min():.3f} to {embedding[:, 1].max():.3f}")
        print(f"  Number of agents: {len(embedding)}")
        print(f"  Number of features: {len(feature_cols)}")
        
        if 'phenotype' in data.columns:
            print(f"\nPhenotype distribution:")
            phenotype_counts = data['phenotype'].value_counts()
            for phenotype, count in phenotype_counts.items():
                print(f"  {phenotype}: {count}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
