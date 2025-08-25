#!/usr/bin/env python3
"""
Agent Feature Engineering Script
Creates agent-level features from trial-level data for UMAP visualization
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import umap

def load_enhanced_dataset():
    """Load the enhanced trial-level dataset"""
    filepath = "datasets/raw_datasets/raw_train_dataset_enhanced.csv"
    if not os.path.exists(filepath):
        print(f"Error: Enhanced dataset not found at {filepath}")
        return None
    
    print(f"Loading enhanced dataset from: {filepath}")
    data = pd.read_csv(filepath)
    print(f"Dataset shape: {data.shape}")
    print(f"Columns: {data.columns.tolist()}")
    return data

def calculate_learning_speed(agent_data):
    """Calculate learning speed as slope of cumulative reward over trials"""
    if len(agent_data) < 2:
        return 0.0
    
    # Get trial indices and cumulative rewards
    trial_indices = agent_data['trial_index'].values
    cumulative_rewards = agent_data['cumulative_reward'].values
    
    # Ensure we have valid data
    if len(trial_indices) != len(cumulative_rewards):
        return 0.0
    
    # Perform linear regression
    try:
        X = trial_indices.reshape(-1, 1)
        y = cumulative_rewards
        
        reg = LinearRegression()
        reg.fit(X, y)
        slope = reg.coef_[0]
        
        return slope
    except:
        return 0.0

def calculate_performance_consistency(agent_data):
    """Calculate performance consistency (variance of rewards)"""
    rewards = agent_data['reward'].values
    if len(rewards) < 2:
        return 0.0
    
    return np.std(rewards)

def calculate_exploration_rate(agent_data):
    """Calculate exploration rate (how often agent switches actions)"""
    actions = agent_data['action'].values
    if len(actions) < 2:
        return 0.0
    
    # Count action switches
    switches = np.sum(np.diff(actions) != 0)
    return switches / (len(actions) - 1)

def calculate_risk_tolerance(agent_data):
    """Calculate risk tolerance (proportion of negative rewards)"""
    rewards = agent_data['reward'].values
    if len(rewards) == 0:
        return 0.0
    
    negative_rewards = np.sum(rewards < 0)
    return negative_rewards / len(rewards)

def calculate_adaptation_speed(agent_data):
    """Calculate adaptation speed (trials to first positive streak)"""
    rewards = agent_data['reward'].values
    trial_indices = agent_data['trial_index'].values
    
    if len(rewards) < 3:
        return 0.0
    
    # Find first streak of 3 positive rewards
    for i in range(len(rewards) - 2):
        if rewards[i] > 0 and rewards[i+1] > 0 and rewards[i+2] > 0:
            return trial_indices[i] if i < len(trial_indices) else i
    
    return 1.0  # Never adapted

def engineer_agent_features(trial_data):
    """Engineer agent-level features from trial-level data"""
    print("Engineering agent-level features...")
    
    # Get unique agents
    agent_ids = trial_data['agent_id'].unique()
    print(f"Processing {len(agent_ids)} agents...")
    
    # Initialize results
    agent_features = []
    
    for agent_id in agent_ids:
        # Get data for this agent
        agent_data = trial_data[trial_data['agent_id'] == agent_id]
        
        # Get phenotype (should be the same for all trials of an agent)
        phenotype = agent_data['phenotype'].iloc[0]
        
        # Calculate engineered features
        learning_speed = calculate_learning_speed(agent_data)
        performance_consistency = calculate_performance_consistency(agent_data)
        exploration_rate = calculate_exploration_rate(agent_data)
        risk_tolerance = calculate_risk_tolerance(agent_data)
        adaptation_speed = calculate_adaptation_speed(agent_data)
        
        # Get final cumulative reward
        final_cumulative_reward = agent_data['cumulative_reward'].iloc[-1]
        
        # Store features
        agent_features.append({
            'agent_id': agent_id,
            'phenotype': phenotype,
            'learning_speed': learning_speed,
            'performance_consistency': performance_consistency,
            'exploration_rate': exploration_rate,
            'risk_tolerance': risk_tolerance,
            'adaptation_speed': adaptation_speed,
            'final_cumulative_reward': final_cumulative_reward
        })
    
    # Convert to DataFrame
    agent_df = pd.DataFrame(agent_features)
    print(f"Engineered features shape: {agent_df.shape}")
    
    return agent_df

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

def plot_feature_distributions(agent_df, output_dir='datasets/decomposition_results'):
    """Plot distributions of engineered features by phenotype"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Create phenotype colors
    phenotype_colors = create_phenotype_colors()
    
    # Select numeric features for plotting
    numeric_features = ['learning_speed', 'performance_consistency', 'exploration_rate', 
                       'risk_tolerance', 'adaptation_speed', 'final_cumulative_reward']
    
    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()
    
    for i, feature in enumerate(numeric_features):
        ax = axes[i]
        
        # Plot boxplot by phenotype
        for phenotype in agent_df['phenotype'].unique():
            if phenotype in phenotype_colors:
                data = agent_df[agent_df['phenotype'] == feature][feature]
                ax.boxplot(data, positions=[list(agent_df['phenotype'].unique()).index(phenotype)], 
                          patch_artist=True, boxprops=dict(facecolor=phenotype_colors[phenotype], alpha=0.7))
        
        ax.set_title(f'{feature.replace("_", " ").title()}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Phenotype', fontsize=10)
        ax.set_ylabel(feature.replace("_", " ").title(), fontsize=10)
        ax.set_xticks(range(len(agent_df['phenotype'].unique())))
        ax.set_xticklabels(agent_df['phenotype'].unique(), rotation=45)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    output_file = os.path.join(output_dir, 'engineered_features_distributions.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Feature distributions plot saved to: {output_file}")
    
    plt.show()
    return fig

def create_umap_visualization(agent_df, output_dir='datasets/decomposition_results'):
    """Create UMAP visualization with engineered features"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Create phenotype colors
    phenotype_colors = create_phenotype_colors()
    
    # Prepare features for UMAP
    feature_cols = ['learning_speed', 'performance_consistency', 'exploration_rate', 
                   'risk_tolerance', 'adaptation_speed', 'final_cumulative_reward']
    
    features = agent_df[feature_cols].values
    
    # Scale features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    print(f"Features shape: {features_scaled.shape}")
    print(f"Features used: {feature_cols}")
    
    # Create UMAP
    print("Creating UMAP embedding...")
    umap_reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        random_state=42,
        metric='euclidean'
    )
    
    embedding = umap_reducer.fit_transform(features_scaled)
    print(f"UMAP embedding shape: {embedding.shape}")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # Plot 1: Basic UMAP
    ax1 = axes[0]
    ax1.scatter(embedding[:, 0], embedding[:, 1], alpha=0.7, s=40, c='#2E86AB', 
                edgecolors='white', linewidth=0.5)
    ax1.set_xlabel('UMAP Component 1', fontsize=12, fontweight='bold')
    ax1.set_ylabel('UMAP Component 2', fontsize=12, fontweight='bold')
    ax1.set_title('UMAP of Engineered Agent Features', fontsize=14, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Plot 2: UMAP colored by phenotype
    ax2 = axes[1]
    for phenotype in agent_df['phenotype'].unique():
        if phenotype in phenotype_colors:
            mask = agent_df['phenotype'] == phenotype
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
    ax2.legend(fontsize=11, frameon=True, fancybox=True, shadow=True, loc='upper right')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    # Save plot
    output_file = os.path.join(output_dir, 'umap_engineered_features.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"UMAP visualization saved to: {output_file}")
    
    plt.show()
    return fig

def save_agent_features(agent_df, output_dir='datasets/decomposition_results'):
    """Save engineered agent features to CSV"""
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, 'engineered_agent_features.csv')
    agent_df.to_csv(output_file, index=False)
    print(f"Engineered agent features saved to: {output_file}")
    
    return output_file

def main():
    """Main function"""
    print("="*80)
    print("AGENT FEATURE ENGINEERING PIPELINE")
    print("="*80)
    
    # Load enhanced dataset
    trial_data = load_enhanced_dataset()
    if trial_data is None:
        return
    
    # Engineer agent-level features
    print("\n" + "="*60)
    print("ENGINEERING AGENT-LEVEL FEATURES")
    print("="*60)
    
    agent_df = engineer_agent_features(trial_data)
    
    # Display feature summary
    print(f"\nFeature summary:")
    print(agent_df.describe())
    
    # Plot feature distributions
    print("\n" + "="*60)
    print("CREATING FEATURE DISTRIBUTION PLOTS")
    print("="*60)
    
    plot_feature_distributions(agent_df)
    
    # Create UMAP visualization
    print("\n" + "="*60)
    print("CREATING UMAP VISUALIZATION")
    print("="*60)
    
    create_umap_visualization(agent_df)
    
    # Save results
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    
    save_agent_features(agent_df)
    
    print("\n" + "="*80)
    print("FEATURE ENGINEERING PIPELINE COMPLETED!")
    print("="*80)
    print("Check datasets/decomposition_results/ folder for results")

if __name__ == "__main__":
    main()
