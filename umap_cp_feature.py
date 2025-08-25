#!/usr/bin/env python3
"""
Simple CP Tensor Decomposition Analysis with UMAP Visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorly.decomposition import non_negative_parafac
from sklearn.preprocessing import StandardScaler
import umap
from sklearn.metrics import silhouette_score, calinski_harabasz_score

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

class CPDecomposition:
    def __init__(self, rank=5):
        self.rank = rank
        
    def load_existing_data(self):
        """Load existing CP decomposition results and phenotype data"""
        # Load CP factors
        agent_factors = pd.read_csv("datasets/decomposition_results/cp_agent_factors_rank5.csv")
        trial_factors = pd.read_csv("datasets/decomposition_results/cp_trial_factors_rank5.csv")
        feature_factors = pd.read_csv("datasets/decomposition_results/cp_feature_factors_rank5.csv")
        
        # Extract component columns
        agent_cols = [col for col in agent_factors.columns if col.startswith('component_')]
        self.agent_factors = agent_factors[agent_cols].values
        
        # Load phenotypes
        phenotype_data = pd.read_csv("datasets/raw_datasets/raw_train_dataset_enhanced.csv")
        self.phenotype_labels = agent_factors.merge(
            phenotype_data[['agent_id', 'phenotype']].drop_duplicates(), 
            on='agent_id', how='left'
        )['phenotype'].fillna('unknown').values
        
        print(f"Loaded {len(self.agent_factors)} agents with {len(agent_cols)} components")
        return True
    
    def rerun_decomposition(self):
        """Re-run CP decomposition on raw data with better preprocessing"""
        # Load raw data
        dataset = pd.read_csv("datasets/raw_datasets/raw_train_dataset_enhanced.csv")
        
        # Select only the most discriminative features for phenotype separation
        features = ['action', 'reward', 'cumulative_reward', 'win_streak', 'action_switch', 
                   'action_consistency', 'win_stay_prob', 'recent_action_preference',
                   'learning_speed', 'performance_consistency', 'exploration_rate', 'risk_tolerance']
        available_features = [col for col in features if col in dataset.columns]
        
        # Create tensor with feature engineering
        unique_agents = dataset['agent_id'].unique()
        unique_trials = dataset['trial_index'].unique()
        tensor = np.zeros((len(unique_agents), len(unique_trials), len(available_features)))
        
        # Fill tensor with engineered features and preprocessing
        for i, agent_id in enumerate(unique_agents):
            agent_data = dataset[dataset['agent_id'] == agent_id]
            
            # Calculate learning speed (slope of cumulative reward)
            if len(agent_data) > 1:
                x = agent_data['trial_index'].values
                y = agent_data['cumulative_reward'].values
                if len(x) > 1 and not np.all(np.diff(x) == 0):
                    learning_slope = np.polyfit(x, y, 1)[0]
                else:
                    learning_slope = 0.0
            else:
                learning_slope = 0.0
            
            for j, trial_idx in enumerate(unique_trials):
                trial_data = agent_data[agent_data['trial_index'] == trial_idx]
                if len(trial_data) > 0:
                    for k, feature in enumerate(available_features):
                        if feature == 'learning_speed':
                            tensor[i, j, k] = learning_slope
                        else:
                            value = trial_data[feature].iloc[0] if feature in trial_data.columns else 0.0
                            tensor[i, j, k] = value if not pd.isna(value) else 0.0
        
        # Run CP decomposition (no preprocessing to preserve structure)
        factors = non_negative_parafac(
            tensor, 
            rank=self.rank, 
            n_iter_max=1000, 
            random_state=456,
            init='random',
            normalize_factors=True,
            verbose=1)
        
        # Apply L1 normalization to preserve structure and make factors interpretable
        weights, normalized_factors = self.manual_l1_normalize_cp(factors)
        
        # Extract agent factors (first factor matrix)
        self.new_agent_factors = normalized_factors[0]
        self.new_weights = weights
        
        # Get phenotypes for new factors
        self.new_phenotype_labels = pd.DataFrame({'agent_id': unique_agents}).merge(
            dataset[['agent_id', 'phenotype']].drop_duplicates(), 
            on='agent_id', how='left'
        )['phenotype'].fillna('unknown').values
        
        print(f"New decomposition: {self.new_agent_factors.shape}")
        print(f"Component weights: {self.new_weights}")
        return True
    
    def manual_l1_normalize_cp(self, cp_decomposition, min_norm=1e-12):
        """
        Manually normalize CP factors using L1 norm.
        Each factor column sums to 1
        The scaling is absorbed into the weights lambda_i
        Factors can be interpreted as probability distributions
        """
        # Extract weights and factors
        if hasattr(cp_decomposition, 'factors'):
            # CPTensor object
            weights = cp_decomposition.weights.copy()
            factors = [f.copy() for f in cp_decomposition.factors]
        else:
            # Tuple format (weights, factors)
            weights = cp_decomposition[0].copy()
            factors = [f.copy() for f in cp_decomposition[1]]
        
        # Store normalization constants
        all_norms = []
        factor_names = ['Agents', 'Trials', 'Features']
        
        # Normalize each factor matrix
        for idx, factor in enumerate(factors):
            factor_name = factor_names[idx] if idx < len(factor_names) else f'Factor{idx}'
            
            # Compute L1 norm for each column (sum of absolute values)
            l1_norms = np.sum(np.abs(factor), axis=0)
            
            # Avoid division by zero
            zero_norm_mask = l1_norms < min_norm
            l1_norms[zero_norm_mask] = 1.0
            
            # Normalize: divide each column by its L1 norm
            factors[idx] = factor / l1_norms[np.newaxis, :]
            
            # Accumulate the normalization constants
            all_norms.append(l1_norms)
            
            # Verify normalization
            col_sums = np.sum(factors[idx], axis=0)
            print(f"{factor_name}: column sums = {col_sums[:3]}... should all be 1.0")
        
        # Update weights to include all normalization constants
        # New weight = original weight x product of all L1 norms
        for r in range(len(weights)):
            for norms in all_norms:
                weights[r] *= norms[r]
        
        # L1 normalize the weights themselves (sum to 1)
        total_weight = np.sum(weights)
        if total_weight > 0:
            weights = weights / total_weight
        
        return weights, factors
    
    def analyze_results(self):
        """Compare original vs new decomposition"""
        print("\n=== ANALYSIS RESULTS ===")
        
        # Original factors
        silhouette_orig = silhouette_score(self.agent_factors, self.phenotype_labels)
        calinski_orig = calinski_harabasz_score(self.agent_factors, self.phenotype_labels)
        
        # New factors
        silhouette_new = silhouette_score(self.new_agent_factors, self.new_phenotype_labels)
        calinski_new = calinski_harabasz_score(self.new_agent_factors, self.new_phenotype_labels)
        
        print(f"Original - Silhouette: {silhouette_orig:.4f}, Calinski-Harabasz: {calinski_orig:.1f}")
        print(f"New     - Silhouette: {silhouette_new:.4f}, Calinski-Harabasz: {calinski_new:.1f}")
        print(f"Improvement - Silhouette: {silhouette_new/silhouette_orig:.1f}x, Calinski-Harabasz: {calinski_new/calinski_orig:.1f}x")
    
    def create_umap(self):
        """Create UMAP visualization of new factors (2D and 3D)"""
        # Run UMAP for 2D
        umap_2d = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
        embedding_2d = umap_2d.fit_transform(self.new_agent_factors)
        
        # Run UMAP for 3D
        umap_3d = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=3, random_state=42)
        embedding_3d = umap_3d.fit_transform(self.new_agent_factors)
        
        # Define phenotype order and use husl palette for colors
        phenotype_order = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
        # Get colors from husl palette and convert to hex strings
        husl_colors = sns.color_palette("husl", len(phenotype_order))
        phenotype_colors = {phenotype: color for phenotype, color in zip(phenotype_order, husl_colors)}
        
        # Create 2D plot
        plt.figure(figsize=(12, 5))
        
        # 2D UMAP
        plt.subplot(1, 2, 1)
        for phenotype in phenotype_order:
            mask = [p == phenotype for p in self.new_phenotype_labels]
            if any(mask):
                plt.scatter(
                    embedding_2d[mask, 0], 
                    embedding_2d[mask, 1], 
                    color=phenotype_colors[phenotype], 
                    label=phenotype, 
                    alpha=0.8, 
                    s=15,
                    edgecolors='white',
                    linewidth=0.2
                )
        
        plt.title(f'2D UMAP of Rank {self.rank} CP Factors', fontsize=12, fontweight='bold', pad=15)
        plt.xlabel('UMAP 1', fontsize=10, fontweight='bold')
        plt.ylabel('UMAP 2', fontsize=10, fontweight='bold')
        plt.legend(title='Phenotype', fontsize=9, frameon=True, fancybox=True, shadow=True)
        plt.grid(True, alpha=0.2, linestyle='--')
        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)
        
        # 3D UMAP
        ax = plt.subplot(1, 2, 2, projection='3d')
        for phenotype in phenotype_order:
            mask = [p == phenotype for p in self.new_phenotype_labels]
            if any(mask):
                ax.scatter(
                    embedding_3d[mask, 0], 
                    embedding_3d[mask, 1], 
                    embedding_3d[mask, 2], 
                    c=phenotype_colors[phenotype], 
                    label=phenotype, 
                    alpha=0.8, 
                    s=12,
                    edgecolors='white',
                    linewidth=0.2
                )
        
        ax.set_title(f'3D UMAP of Rank {self.rank} CP Factors', fontsize=12, fontweight='bold', pad=15)
        ax.set_xlabel('UMAP 1', fontsize=10, fontweight='bold')
        ax.set_ylabel('UMAP 2', fontsize=10, fontweight='bold')
        ax.set_zlabel('UMAP 3', fontsize=10, fontweight='bold')
        ax.legend(title='Phenotype', fontsize=9, frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.tick_params(axis='x', labelsize=9)
        ax.tick_params(axis='y', labelsize=9)
        ax.tick_params(axis='z', labelsize=9)
        
        plt.tight_layout()
        plt.savefig(f'rank{self.rank}_umap_2d_3d.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"2D and 3D UMAP saved as 'rank{self.rank}_umap_2d_3d.png'")
        
        # Print 3D coordinates for better analysis
        print(f"\n3D UMAP Coordinates:")
        print(f"UMAP 1 range: {embedding_3d[:, 0].min():.3f} to {embedding_3d[:, 0].max():.3f}")
        print(f"UMAP 2 range: {embedding_3d[:, 1].min():.3f} to {embedding_3d[:, 1].max():.3f}")
        print(f"UMAP 3 range: {embedding_3d[:, 2].min():.3f} to {embedding_3d[:, 2].max():.3f}")

def main():
    cp = CPDecomposition(rank=5)
    
    print("1. Loading existing data...")
    cp.load_existing_data()
    
    print("2. Re-running decomposition...")
    cp.rerun_decomposition()
    
    print("3. Analyzing results...")
    cp.analyze_results()
    
    print("4. Creating UMAP...")
    cp.create_umap()

if __name__ == "__main__":
    main()
