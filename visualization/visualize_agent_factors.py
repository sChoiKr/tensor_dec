#!/usr/bin/env python3
"""
Visualize CP Decomposition Agent Factors using PCA and UMAP
===========================================================

This script creates dimensionality reduction visualizations of the CP decomposition
agent factors to analyze behavioral phenotype clustering patterns.

Author: AI Assistant
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import umap
import argparse
import os

def load_agent_factors(filepath):
    """Load agent factors from CP decomposition CSV file."""
    df = pd.read_csv(filepath, index_col=0)
    print(f"Loaded agent factors: {df.shape[0]} agents × {df.shape[1]} components")
    return df

def load_phenotypes(filepath):
    """Load phenotype labels for agents."""
    # Extract phenotype for each agent (assuming 400 agents per phenotype for 2000 total)
    phenotypes = []
    phenotype_order = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
    
    for phenotype in phenotype_order:
        phenotypes.extend([phenotype] * 400)
    
    print(f"Generated phenotypes: {len(phenotypes)} total")
    return np.array(phenotypes)

def create_pca_visualization(agent_factors, phenotypes, output_dir):
    """Create PCA visualization of agent factors."""
    print("Creating PCA visualization...")
    
    # Standardize the features
    scaler = StandardScaler()
    scaled_factors = scaler.fit_transform(agent_factors)
    
    # Apply PCA
    pca = PCA(n_components=2, random_state=42)
    pca_result = pca.fit_transform(scaled_factors)
    
    # Calculate explained variance
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    
    print(f"PCA explained variance: PC1={explained_variance[0]:.3f}, PC2={explained_variance[1]:.3f}")
    print(f"Cumulative variance: {cumulative_variance[1]:.3f}")
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: PCA scatter plot
    phenotype_order = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    
    for i, phenotype in enumerate(phenotype_order):
        mask = phenotypes == phenotype
        ax1.scatter(pca_result[mask, 0], pca_result[mask, 1], 
                   c=colors[i], label=phenotype, alpha=0.7, s=50)
    
    ax1.set_xlabel(f'PC1 ({explained_variance[0]:.1%} variance)')
    ax1.set_ylabel(f'PC2 ({explained_variance[1]:.1%} variance)')
    ax1.set_title('PCA Visualization of Agent Behavioral Factors')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Explained variance plot
    components = range(1, min(6, len(explained_variance) + 1))
    ax2.bar(components, explained_variance[:5], alpha=0.7, color='skyblue')
    ax2.plot(components, cumulative_variance[:5], 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Principal Components')
    ax2.set_ylabel('Explained Variance Ratio')
    ax2.set_title('PCA Explained Variance')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(components)
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'pca_visualization.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"PCA visualization saved to: {output_file}")
    return pca_result, explained_variance

def create_umap_visualization(agent_factors, phenotypes, output_dir):
    """Create UMAP visualization of agent factors."""
    print("Creating UMAP visualization...")
    
    # Standardize the features
    scaler = StandardScaler()
    scaled_factors = scaler.fit_transform(agent_factors)
    
    # Apply UMAP
    umap_reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        random_state=42,
        metric='euclidean'
    )
    umap_result = umap_reducer.fit_transform(scaled_factors)
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: UMAP scatter plot
    phenotype_order = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    
    for i, phenotype in enumerate(phenotype_order):
        mask = phenotypes == phenotype
        ax1.scatter(umap_result[mask, 0], umap_result[mask, 1], 
                   c=colors[i], label=phenotype, alpha=0.7, s=50)
    
    ax1.set_xlabel('UMAP1')
    ax1.set_ylabel('UMAP2')
    ax1.set_title('UMAP Visualization of Agent Behavioral Factors')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Component importance heatmap
    component_importance = np.abs(scaled_factors).mean(axis=0)
    component_names = [f'Comp_{i+1}' for i in range(len(component_importance))]
    
    im = ax2.barh(component_names, component_importance, color='lightcoral', alpha=0.7)
    ax2.set_xlabel('Average Absolute Value')
    ax2.set_title('Component Importance in UMAP Projection')
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Add value labels on bars
    for i, v in enumerate(component_importance):
        ax2.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'umap_visualization.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"UMAP visualization saved to: {output_file}")
    return umap_result

def create_tsne_visualization(agent_factors, phenotypes, output_dir):
    """Create t-SNE visualization of agent factors."""
    print("Creating t-SNE visualization...")
    
    # Standardize the features
    scaler = StandardScaler()
    scaled_factors = scaler.fit_transform(agent_factors)
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    tsne_result = tsne.fit_transform(scaled_factors)
    
    # Create visualization
    plt.figure(figsize=(10, 8))
    
    phenotype_order = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    
    for i, phenotype in enumerate(phenotype_order):
        mask = phenotypes == phenotype
        plt.scatter(tsne_result[mask, 0], tsne_result[mask, 1], 
                   c=colors[i], label=phenotype, alpha=0.7, s=50)
    
    plt.xlabel('t-SNE1')
    plt.ylabel('t-SNE2')
    plt.title('t-SNE Visualization of Agent Behavioral Factors')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_file = os.path.join(output_dir, 'tsne_visualization.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"t-SNE visualization saved to: {output_file}")
    return tsne_result

def create_comparison_plot(pca_result, umap_result, tsne_result, phenotypes, output_dir):
    """Create comparison plot of all three dimensionality reduction methods."""
    print("Creating comparison plot...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    phenotype_order = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    
    # PCA
    for i, phenotype in enumerate(phenotype_order):
        mask = phenotypes == phenotype
        axes[0, 0].scatter(pca_result[mask, 0], pca_result[mask, 1], 
                           c=colors[i], label=phenotype, alpha=0.7, s=40)
    axes[0, 0].set_title('PCA')
    axes[0, 0].set_xlabel('PC1')
    axes[0, 0].set_ylabel('PC2')
    axes[0, 0].grid(True, alpha=0.3)
    
    # UMAP
    for i, phenotype in enumerate(phenotype_order):
        mask = phenotypes == phenotype
        axes[0, 1].scatter(umap_result[mask, 0], umap_result[mask, 1], 
                           c=colors[i], label=phenotype, alpha=0.7, s=40)
    axes[0, 1].set_title('UMAP')
    axes[0, 1].set_xlabel('UMAP1')
    axes[0, 1].set_ylabel('UMAP2')
    axes[0, 1].grid(True, alpha=0.3)
    
    # t-SNE
    for i, phenotype in enumerate(phenotype_order):
        mask = phenotypes == phenotype
        axes[1, 0].scatter(tsne_result[mask, 0], tsne_result[mask, 1], 
                           c=colors[i], label=phenotype, alpha=0.7, s=40)
    axes[1, 0].set_title('t-SNE')
    axes[1, 0].set_xlabel('t-SNE1')
    axes[1, 0].set_ylabel('t-SNE2')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Legend (shared across all plots)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 1].legend(handles, labels, loc='center', fontsize=12)
    axes[1, 1].set_title('Phenotype Legend')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'dimensionality_reduction_comparison.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison plot saved to: {output_file}")

def analyze_clustering_quality(pca_result, umap_result, tsne_result, phenotypes):
    """Analyze the quality of clustering in each visualization."""
    print("\n" + "="*60)
    print("CLUSTERING QUALITY ANALYSIS")
    print("="*60)
    
    from sklearn.metrics import silhouette_score, calinski_harabasz_score
    
    methods = {
        'PCA': pca_result,
        'UMAP': umap_result,
        't-SNE': tsne_result
    }
    
    for method_name, coords in methods.items():
        # Calculate clustering metrics
        silhouette = silhouette_score(coords, phenotypes)
        calinski_harabasz = calinski_harabasz_score(coords, phenotypes)
        
        print(f"\n{method_name}:")
        print(f"  Silhouette Score: {silhouette:.4f}")
        print(f"  Calinski-Harabasz Score: {calinski_harabasz:.2f}")
        
        # Interpret scores
        if silhouette > 0.5:
            print("  → Strong clustering structure")
        elif silhouette > 0.25:
            print("  → Moderate clustering structure")
        else:
            print("  → Weak clustering structure")

def main():
    parser = argparse.ArgumentParser(description='Visualize CP decomposition agent factors')
    parser.add_argument('--agent-factors', type=str, 
                       default='datasets/decomposition_results/cp_agent_factors_rank5.csv',
                       help='Path to agent factors CSV file')
    parser.add_argument('--output-dir', type=str, 
                       default='datasets/visualizations',
                       help='Output directory for visualizations')
    parser.add_argument('--no-pca', action='store_true', help='Skip PCA visualization')
    parser.add_argument('--no-umap', action='store_true', help='Skip UMAP visualization')
    parser.add_argument('--no-tsne', action='store_true', help='Skip t-SNE visualization')
    parser.add_argument('--no-comparison', action='store_true', help='Skip comparison plot')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*60)
    print("CP DECOMPOSITION AGENT FACTORS VISUALIZATION")
    print("="*60)
    
    # Load data
    print(f"\nLoading agent factors from: {args.agent_factors}")
    agent_factors = load_agent_factors(args.agent_factors)
    
    print(f"Generating phenotypes for {len(agent_factors)} agents...")
    phenotypes = load_phenotypes(args.agent_factors)
    
    # Create visualizations
    results = {}
    
    if not args.no_pca:
        pca_result, pca_variance = create_pca_visualization(agent_factors, phenotypes, args.output_dir)
        results['pca'] = pca_result
        results['pca_variance'] = pca_variance
    
    if not args.no_umap:
        umap_result = create_umap_visualization(agent_factors, phenotypes, args.output_dir)
        results['umap'] = umap_result
    
    if not args.no_tsne:
        tsne_result = create_tsne_visualization(agent_factors, phenotypes, args.output_dir)
        results['tsne'] = tsne_result
    
    # Create comparison plot if we have at least 2 methods
    if not args.no_comparison and len(results) >= 2:
        create_comparison_plot(
            results.get('pca', np.zeros((len(agent_factors), 2))),
            results.get('umap', np.zeros((len(agent_factors), 2))),
            results.get('tsne', np.zeros((len(agent_factors), 2))),
            phenotypes, args.output_dir
        )
    
    # Analyze clustering quality
    if len(results) >= 2:
        analyze_clustering_quality(
            results.get('pca', np.zeros((len(agent_factors), 2))),
            results.get('umap', np.zeros((len(agent_factors), 2))),
            results.get('tsne', np.zeros((len(agent_factors), 2))),
            phenotypes
        )
    
    print(f"\n" + "="*60)
    print("VISUALIZATION COMPLETE!")
    print(f"Output directory: {args.output_dir}")
    print("="*60)

if __name__ == "__main__":
    main()
