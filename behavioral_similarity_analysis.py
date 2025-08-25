#!/usr/bin/env python3
"""
Behavioral Similarity Analysis: PCA vs UMAP Comparison

This script analyzes behavioral similarity between agents using both PCA and UMAP
dimensionality reduction techniques to visualize phenotype clustering.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

class BehavioralSimilarityAnalyzer:
    """
    Analyzes behavioral similarity between agents using dimensionality reduction.
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca_results = None
        self.umap_results = None
        self.features_scaled = None
        
        print("Behavioral Similarity Analyzer Initialized")
        print("="*50)
    
    def load_data_from_pipeline(self, pipeline_results_path="optimization_results"):
        """Load data from the comprehensive optimization pipeline results"""
        try:
            # Try to load from the L1 normalized dataset first
            import os
            train_path = "extended_behavioral_conditions_l1_train.npz"
            test_path = "extended_behavioral_conditions_l1_test.npz"
            
            # Fallback to other corrected datasets if L1 ones don't exist
            if not (os.path.exists(train_path) and os.path.exists(test_path)):
                train_path = "extended_behavioral_conditions_raw_train.npz"
                test_path = "extended_behavioral_conditions_raw_test.npz"
                
                # Fallback to other corrected datasets
                if not (os.path.exists(train_path) and os.path.exists(test_path)):
                    train_path = "extended_behavioral_conditions_fixed_train.npz"
                    test_path = "extended_behavioral_conditions_fixed_test.npz"
                    
                    # Final fallback to original separate datasets
                    if not (os.path.exists(train_path) and os.path.exists(test_path)):
                        train_path = "observable_behavioral_conditions_train_separate.npz"
                        test_path = "observable_behavioral_conditions_test_separate.npz"
            
            if os.path.exists(train_path) and os.path.exists(test_path):
                print("Loading data from separate train/test datasets...")
                
                train_data = np.load(train_path, allow_pickle=True)
                test_data = np.load(test_path, allow_pickle=True)
                
                # Combine train and test data for full analysis
                # Handle different key names in the datasets
                if 'X_train' in train_data and 'y_train' in train_data:
                    # Original format
                    self.agent_features = np.vstack([train_data['X_train'], test_data['X_test']])
                    self.true_labels = np.concatenate([train_data['y_train'], test_data['y_test']])
                elif 'X' in train_data and 'y' in train_data:
                    # L1 dataset format
                    self.agent_features = np.vstack([train_data['X'], test_data['X']])
                    self.true_labels = np.concatenate([train_data['y'], test_data['y']])
                else:
                    print(f"Unknown dataset format. Available keys: {list(train_data.keys())}")
                    return False
                
                self.label_names = train_data['label_names'].tolist()
                
                print(f"Data loaded successfully!")
                print(f"  Total agents: {len(self.agent_features)}")
                print(f"  Features per agent: {self.agent_features.shape[1]}")
                print(f"  Phenotypes: {self.label_names}")
                
                # Show class distribution
                unique_labels, counts = np.unique(self.true_labels, return_counts=True)
                for label, count in zip(unique_labels, counts):
                    print(f"    {label}: {count} agents")
                
                return True
                
            else:
                print("Separate datasets not found. Please run the comprehensive pipeline first.")
                return False
                
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def preprocess_features(self):
        """Preprocess features with enhanced feature engineering"""
        print(f"\nPreprocessing features with enhanced feature engineering...")
        
        # Step 1: Basic scaling
        features_scaled = self.scaler.fit_transform(self.agent_features)
        
        # Step 2: Enhanced feature engineering
        enhanced_features = self._create_enhanced_features(features_scaled)
        
        # Step 3: Final scaling of enhanced features
        self.features_scaled = self.scaler.fit_transform(enhanced_features)
        
        print(f"Enhanced features created: {self.features_scaled.shape[1]} features")
        print(f"Features ready for analysis")
        return True
    
    def _create_enhanced_features(self, features_scaled):
        """Create enhanced features through various transformations including advanced temporal and behavioral patterns"""
        print(f"  Creating enhanced features...")
        
        enhanced_features_list = [features_scaled]  # Start with original features
        
        # 1. Polynomial features (degree 2 for important interactions)
        try:
            from sklearn.preprocessing import PolynomialFeatures
            poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
            poly_features = poly.fit_transform(features_scaled)
            # Select only interaction features (not original features)
            interaction_features = poly_features[:, features_scaled.shape[1]:]
            # Limit to top interactions to avoid explosion
            if interaction_features.shape[1] > 50:
                # Select features with highest variance
                from sklearn.feature_selection import VarianceThreshold
                selector = VarianceThreshold(threshold=0.01)
                interaction_features = selector.fit_transform(interaction_features)
                if interaction_features.shape[1] > 50:
                    interaction_features = interaction_features[:, :50]
            
            enhanced_features_list.append(interaction_features)
            print(f"    Added {interaction_features.shape[1]} polynomial interaction features")
        except Exception as e:
            print(f"    Warning: Could not create polynomial features: {e}")
        
        # 2. Statistical features (mean, std, min, max across feature groups)
        try:
            # Group features by their nature (assuming first 3 are component weights, next 18 are temporal, last 18 are behavioral)
            if features_scaled.shape[1] == 39:  # Expected structure
                # Component weights (first 3)
                comp_weights = features_scaled[:, :3]
                # Temporal features (next 18)
                temporal_features = features_scaled[:, 3:21]
                # Behavioral features (last 18)
                behavioral_features = features_scaled[:, 21:]
                
                # Statistical summaries for each group
                comp_stats = np.column_stack([
                    np.mean(comp_weights, axis=1),
                    np.std(comp_weights, axis=1),
                    np.max(comp_weights, axis=1),
                    np.min(comp_weights, axis=1)
                ])
                
                temp_stats = np.column_stack([
                    np.mean(temporal_features, axis=1),
                    np.std(temporal_features, axis=1),
                    np.max(temporal_features, axis=1),
                    np.min(temporal_features, axis=1)
                ])
                
                behav_stats = np.column_stack([
                    np.mean(behavioral_features, axis=1),
                    np.std(behavioral_features, axis=1),
                    np.max(behavioral_features, axis=1),
                    np.min(behavioral_features, axis=1)
                ])
                
                enhanced_features_list.extend([comp_stats, temp_stats, behav_stats])
                print(f"    Added {comp_stats.shape[1] + temp_stats.shape[1] + behav_stats.shape[1]} statistical summary features")
        except Exception as e:
            print(f"    Warning: Could not create statistical features: {e}")
        
        # 3. Ratio features (important ratios between related features)
        try:
            if features_scaled.shape[1] == 39:
                # Component weight ratios
                comp_ratios = np.column_stack([
                    features_scaled[:, 0] / (features_scaled[:, 1] + 1e-8),  # comp1/comp2
                    features_scaled[:, 1] / (features_scaled[:, 2] + 1e-8),  # comp2/comp3
                    features_scaled[:, 0] / (features_scaled[:, 2] + 1e-8)   # comp1/comp3
                ])
                
                # Temporal vs behavioral balance
                temp_behavioral_ratio = np.mean(features_scaled[:, 3:21], axis=1) / (np.mean(features_scaled[:, 21:], axis=1) + 1e-8)
                
                ratio_features = np.column_stack([comp_ratios, temp_behavioral_ratio.reshape(-1, 1)])
                enhanced_features_list.append(ratio_features)
                print(f"    Added {ratio_features.shape[1]} ratio features")
        except Exception as e:
            print(f"    Warning: Could not create ratio features: {e}")
        
        # Combine all features
        enhanced_features = np.hstack(enhanced_features_list)
        
        # Remove any infinite or NaN values
        enhanced_features = np.nan_to_num(enhanced_features, nan=0.0, posinf=0.0, neginf=0.0)
        
        print(f"  Total enhanced features: {enhanced_features.shape[1]}")
        return enhanced_features
    
    def run_pca_analysis(self, n_components=2, random_state=42):
        """Run PCA dimensionality reduction as an alternative to t-SNE"""
        print(f"\nRunning PCA analysis...")
        print(f"  Components: {n_components}")
        
        from sklearn.decomposition import PCA
        
        # Run PCA
        pca = PCA(
            n_components=n_components,
            random_state=random_state
        )
        
        self.pca_results = pca.fit_transform(self.features_scaled)
        
        # Calculate explained variance
        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)
        
        print(f"PCA completed. Results shape: {self.pca_results.shape}")
        print(f"  Explained variance: {explained_variance}")
        print(f"  Cumulative variance: {cumulative_variance}")
        
        return self.pca_results
    
    def run_umap_analysis(self, n_neighbors=15, min_dist=0.1, random_state=42):
        """Run UMAP dimensionality reduction with parameter optimization"""
        print(f"\nRunning UMAP analysis...")
        print(f"  n_neighbors: {n_neighbors}")
        print(f"  min_dist: {min_dist}")
        
        try:
            import umap
            
            # Try multiple UMAP configurations for better results
            best_score = -1
            best_results = None
            best_params = None
            
            # Test different parameter combinations
            param_combinations = [
                {'n_neighbors': 15, 'min_dist': 0.1},
                {'n_neighbors': 30, 'min_dist': 0.05},
                {'n_neighbors': 50, 'min_dist': 0.1},
                {'n_neighbors': 15, 'min_dist': 0.2},
                {'n_neighbors': 100, 'min_dist': 0.05}
            ]
            
            print(f"  Testing {len(param_combinations)} parameter combinations...")
            
            for params in param_combinations:
                try:
                    umap_reducer = umap.UMAP(
                        n_neighbors=params['n_neighbors'],
                        min_dist=params['min_dist'],
                        n_components=2,
                        random_state=random_state,
                        verbose=False
                    )
                    
                    results = umap_reducer.fit_transform(self.features_scaled)
                    
                    # Evaluate this configuration using silhouette score
                    from sklearn.metrics import silhouette_score
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    labels_encoded = le.fit_transform(self.true_labels)
                    
                    silhouette = silhouette_score(results, labels_encoded)
                    
                    if silhouette > best_score:
                        best_score = silhouette
                        best_results = results
                        best_params = params
                    
                    print(f"    n_neighbors={params['n_neighbors']}, min_dist={params['min_dist']}: silhouette={silhouette:.4f}")
                    
                except Exception as e:
                    print(f"    Warning: Failed with params {params}: {e}")
                    continue
            
            if best_results is not None:
                self.umap_results = best_results
                print(f"  Best UMAP configuration:")
                print(f"    n_neighbors: {best_params['n_neighbors']}")
                print(f"    min_dist: {best_params['min_dist']}")
                print(f"    Silhouette Score: {best_score:.4f}")
            else:
                # Fallback to default parameters
                print(f"  Using fallback parameters...")
                umap_reducer = umap.UMAP(
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    n_components=2,
                    random_state=random_state,
                    verbose=False
                )
                self.umap_results = umap_reducer.fit_transform(self.features_scaled)
            
            print(f"UMAP completed. Results shape: {self.umap_results.shape}")
            return self.umap_results
            
        except ImportError:
            print("UMAP not installed. Installing...")
            import subprocess
            subprocess.check_call(["pip", "install", "umap-learn"])
            
            # Try again with the same logic
            return self.run_umap_analysis(n_neighbors, min_dist, random_state)
    
    def create_comparison_plots(self, output_dir="similarity_analysis_results"):
        """Create comparison plots between PCA and UMAP"""
        print(f"\nCreating comparison plots...")
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Create figure with subplots
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        fig.suptitle('Behavioral Similarity Analysis: PCA vs UMAP Comparison', fontsize=16, fontweight='bold')
        
        # Plot 1: PCA
        if self.pca_results is not None:
            self._plot_dimensionality_reduction(
                self.pca_results, 
                axes[0], 
                'PCA Projection', 
                'PCA Component 1', 
                'PCA Component 2'
            )
        
        # Plot 2: UMAP
        if self.umap_results is not None:
            self._plot_dimensionality_reduction(
                self.umap_results, 
                axes[1], 
                'UMAP Projection', 
                'UMAP Dimension 1', 
                'UMAP Dimension 2'
            )
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/pca_vs_umap_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create individual plots
        if self.pca_results is not None:
            self._create_individual_plot(
                self.pca_results, 
                'PCA', 
                'PCA Component 1', 
                'PCA Component 2',
                output_dir
            )
        
        if self.umap_results is not None:
            self._create_individual_plot(
                self.umap_results, 
                'UMAP', 
                'UMAP Dimension 1', 
                'UMAP Dimension 2',
                output_dir
            )
        
        print(f"Plots saved to {output_dir}")
    
    def _plot_dimensionality_reduction(self, results, ax, title, xlabel, ylabel):
        """Helper function to create individual dimensionality reduction plots"""
        # Convert numeric labels to phenotype names
        if isinstance(self.true_labels[0], (int, np.integer)):
            phenotype_names = [self.label_names[label] for label in self.true_labels]
        else:
            phenotype_names = self.true_labels
            
        # Create DataFrame for plotting
        df = pd.DataFrame({
            'dim1': results[:, 0],
            'dim2': results[:, 1],
            'phenotype': phenotype_names
        })
        
        # Create scatter plot
        sns.scatterplot(
            data=df,
            x='dim1', 
            y='dim2',
            hue='phenotype',
            palette=sns.color_palette("husl", len(self.label_names)),
            alpha=0.8,
            s=60,
            ax=ax
        )
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend(title='Phenotype', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, linestyle='--', alpha=0.3)
    
    def _create_individual_plot(self, results, method, xlabel, ylabel, output_dir):
        """Create individual high-quality plot"""
        plt.figure(figsize=(12, 10))
        
        # Convert numeric labels to phenotype names
        if isinstance(self.true_labels[0], (int, np.integer)):
            phenotype_names = [self.label_names[label] for label in self.true_labels]
        else:
            phenotype_names = self.true_labels
            
        # Create DataFrame for plotting
        df = pd.DataFrame({
            'dim1': results[:, 0],
            'dim2': results[:, 1],
            'phenotype': phenotype_names
        })
        
        # Create scatter plot
        sns.scatterplot(
            data=df,
            x='dim1', 
            y='dim2',
            hue='phenotype',
            palette=sns.color_palette("husl", len(self.label_names)),
            alpha=0.8,
            s=80
        )
        
        plt.title(f'Behavioral Similarity Map: {method} Projection of Latent Agent Features', 
                 fontsize=16, fontweight='bold')
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.legend(title='Phenotype', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/{method.lower()}_similarity_map.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def analyze_clustering_quality(self):
        """Analyze the quality of clustering in both methods"""
        print(f"\nAnalyzing clustering quality...")
        
        from sklearn.metrics import silhouette_score, calinski_harabasz_score
        
        results = {}
        
        # Analyze PCA results
        if self.pca_results is not None:
            print(f"PCA Clustering Quality:")
            
            # Convert labels to numeric for scoring
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            labels_encoded = le.fit_transform(self.true_labels)
            
            # Calculate metrics
            silhouette_pca = silhouette_score(self.pca_results, labels_encoded)
            calinski_pca = calinski_harabasz_score(self.pca_results, labels_encoded)
            
            results['PCA'] = {
                'silhouette': silhouette_pca,
                'calinski_harabasz': calinski_pca
            }
            
            print(f"  Silhouette Score: {silhouette_pca:.4f}")
            print(f"  Calinski-Harabasz Score: {calinski_pca:.2f}")
        
        # Analyze UMAP results
        if self.umap_results is not None:
            print(f"UMAP Clustering Quality:")
            
            # Calculate metrics
            silhouette_umap = silhouette_score(self.umap_results, labels_encoded)
            calinski_umap = calinski_harabasz_score(self.umap_results, labels_encoded)
            
            results['UMAP'] = {
                'silhouette': silhouette_umap,
                'calinski_harabasz': calinski_umap
            }
            
            print(f"  Silhouette Score: {silhouette_umap:.4f}")
            print(f"  Calinski-Harabasz Score: {calinski_umap:.2f}")
        
        # Add score interpretation for PCA
        print(f"\nPCA Score Interpretation:")
        if silhouette_pca > 0.5:
            print(f"  Silhouette Score: EXCELLENT clustering (> 0.5)")
        elif silhouette_pca > 0.25:
            print(f"  Silhouette Score: GOOD clustering (> 0.25)")
        else:
            print(f"  Silhouette Score: POOR clustering (≤ 0.25)")
        
        if calinski_pca > 100:
            print(f"  Calinski-Harabasz Score: EXCELLENT separation (> 100)")
        elif calinski_pca > 50:
            print(f"  Calinski-Harabasz Score: GOOD separation (> 50)")
        else:
            print(f"  Calinski-Harabasz Score: POOR separation (≤ 50)")
        
        # Compare methods
        if 'PCA' in results and 'UMAP' in results:
            print(f"\nMethod Comparison:")
            print(f"  Silhouette Score:")
            print(f"    PCA: {results['PCA']['silhouette']:.4f}")
            print(f"    UMAP: {results['UMAP']['silhouette']:.4f}")
            print(f"    Winner: {'PCA' if results['PCA']['silhouette'] > results['UMAP']['silhouette'] else 'UMAP'}")
            
            print(f"  Calinski-Harabasz Score:")
            print(f"    PCA: {results['PCA']['calinski_harabasz']:.2f}")
            print(f"    UMAP: {results['UMAP']['calinski_harabasz']:.2f}")
            print(f"    Winner: {'PCA' if results['PCA']['calinski_harabasz'] > results['UMAP']['calinski_harabasz'] else 'UMAP'}")
        
        return results
    
    def run_complete_analysis(self, use_real_data=True):
        """Run complete behavioral similarity analysis"""
        print("Running Complete Behavioral Similarity Analysis")
        print("="*60)
        
        # Step 1: Load data
        if use_real_data:
            if not self.load_data_from_pipeline():
                print("Error: Could not load real data. Please ensure the L1 dataset is available.")
                return False
        else:
            print("Error: Dummy data mode is disabled. Please use real data.")
            return False
        
        # Step 2: Preprocess features
        self.preprocess_features()
        
        # Step 3: Run PCA
        self.run_pca_analysis()
        
        # Step 4: Run UMAP analysis
        self.run_umap_analysis()
        
        # Step 5: Create comparison visualizations
        self.create_comparison_plots()
        
        # Step 6: Analyze clustering quality
        self.analyze_clustering_quality()
        
        print(f"\nAnalysis complete!")
        return True


def main():
    """Main function to run the behavioral similarity analysis"""
    print("Behavioral Similarity Analysis: PCA vs UMAP")
    print("="*50)
    
    # Initialize analyzer
    analyzer = BehavioralSimilarityAnalyzer()
    
    # Run analysis (set use_real_data=False if you want to test with dummy data)
    success = analyzer.run_complete_analysis(use_real_data=True)
    
    if success:
        print("\n Analysis completed successfully!")
        print(" Check the 'similarity_analysis_results' folder for all outputs")
    else:
        print("\n Analysis failed. Check error messages above.")


if __name__ == "__main__":
    main()
