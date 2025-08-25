#!/usr/bin/env python3
"""
Raw Dataset Nonnegative CP Tensor Decomposition
Performs nonnegative Canonical Polyadic (CP) decomposition on the raw dataset
to extract latent factors for agent phenotypes.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import tensorly as tl
from tensorly.decomposition import non_negative_parafac
from tensorly.cp_tensor import cp_normalize


def load_raw_dataset_tensor(data_path='datasets/raw_datasets/raw_train_dataset.csv'):
    """Load raw dataset and create 3D tensor for decomposition."""
    print(f"Loading raw dataset from: {data_path}")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    
    data = pd.read_csv(data_path)
    
    # Define features for tensor (using the 6 core features from raw dataset)
    features = [
        'trial_index', 'action', 'reward', 'cumulative_reward', 
        'win_streak', 'action_switch'
    ]
    
    features = [col for col in features if col in data.columns]
    print(f"Using features: {features}")
    
    agent_ids = np.sort(data['agent_id'].unique())
    trial_ids = np.sort(data['trial'].unique())
    n_agents, n_trials, n_features = len(agent_ids), len(trial_ids), len(features)
    
    print(f"Dataset shape: {n_agents} agents × {n_trials} trials × {n_features} features")
    
    agent_index = pd.Series(range(n_agents), index=agent_ids)
    trial_index = pd.Series(range(n_trials), index=trial_ids)
    
    tensor = np.zeros((n_agents, n_trials, n_features))
    
    for agent_id in agent_ids:
        agent_data = data[data['agent_id'] == agent_id]
        agent_idx = agent_index[agent_id]
        
        for _, row in agent_data.iterrows():
            trial_idx = trial_index[row['trial']]
            for f_idx, feature in enumerate(features):
                tensor[agent_idx, trial_idx, f_idx] = row[feature]
    
    phenotypes = data.groupby('agent_id')['phenotype'].first().loc[agent_ids].values
    
    return tensor, features, phenotypes, agent_ids, trial_ids

def preprocess_tensor(tensor, method='minmax'):
    """Preprocess tensor for decomposition."""
    print(f"Preprocessing tensor using {method} method...")
    
    if method == 'none':
        return tensor, None
    elif method == 'minmax':
        T_min = tensor.min(axis=(0, 1), keepdims=True)
        T_max = tensor.max(axis=(0, 1), keepdims=True)
        T_range = T_max - T_min
        T_range[T_range == 0] = 1.0
        tensor_scaled = (tensor - T_min) / T_range
        return tensor_scaled, {'min': T_min, 'max': T_max, 'method': 'minmax'}
    elif method == 'standard':
        n_agents, n_trials, n_features = tensor.shape
        tensor_2d = tensor.reshape(-1, n_features)
        scaler = StandardScaler()
        tensor_2d_scaled = scaler.fit_transform(tensor_2d)
        tensor_scaled = tensor_2d_scaled.reshape(n_agents, n_trials, n_features)
        return tensor_scaled, {'scaler': scaler, 'method': 'standard'}
    else:
        raise ValueError(f"Unknown preprocessing method: {method}")

def perform_cp_decomposition(tensor, rank=5, random_state=42, max_iter=5000, tol=1e-8, apply_l1_normalize=True):
    """Perform nonnegative CP decomposition."""
    decomp = non_negative_parafac(
        tensor, rank=rank, init="svd", n_iter_max=max_iter, 
        tol=tol, random_state=random_state, verbose=1, normalize_factors=False
    )
    
    # Apply L1 normalization only if requested
    if apply_l1_normalize:
        decomp_normalized = manual_l1_normalize_cp(decomp)
        print("Applied L1 normalization to CP factors")
    else:
        decomp_normalized = decomp
        print("Skipped L1 normalization - using raw CP decomposition")
    
    # Calculate reconstruction error
    tensor_reconstructed = tl.cp_to_tensor(decomp_normalized)
    reconstruction_error = np.mean((tensor - tensor_reconstructed) ** 2)
    
    print(f"Reconstruction error: {reconstruction_error:.6f}")
    return decomp_normalized, reconstruction_error

def manual_l1_normalize_cp(cp_decomposition, min_norm=1e-12):
    """
    Manually normalize CP factors using L1 norm.
    Each factor column sums to 1
    The scaling is absorbed into the weights lambda_i
    Factors can be interpreted as probability distributions
    """

    # Extract weights and factors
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

    return (weights, factors)

def extract_agent_features(decomposition, phenotypes):
    """Extract agent features from CP decomposition."""
    agent_factors = decomposition[1][0]
    print(f"Extracted {agent_factors.shape[1]} agent features from CP decomposition")
    return agent_factors, None



def evaluate_phenotype_classification(agent_features, phenotypes, test_size=0.5, random_state=42):
    """Evaluate phenotype classification using extracted CP features."""
    print("Evaluating phenotype classification using CP features...")
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(phenotypes)
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        agent_features, y_encoded, test_size=test_size, 
        random_state=random_state, stratify=y_encoded
    )
    
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_split=5, 
        min_samples_leaf=2, random_state=random_state, n_jobs=-1
    )
    
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    report = classification_report(y_test, y_pred, target_names=le.classes_)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Classification accuracy: {accuracy:.4f}")
    return accuracy, report, cm

def create_confusion_matrix_heatmap(cm, phenotypes, accuracy, output_dir='datasets/decomposition_results'):
    """Create and save a confusion matrix heatmap visualization."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    import os
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Set the phenotype order as requested
    phenotype_order = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
    
    # Get the actual phenotype order from the data (sklearn maintains this order)
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    le.fit(phenotypes)
    actual_phenotype_order = le.classes_.tolist()
    
    # Reorder confusion matrix to match the desired phenotype order
    phenotype_indices = []
    for p in phenotype_order:
        if p in actual_phenotype_order:
            phenotype_indices.append(actual_phenotype_order.index(p))
    
    # Reorder the confusion matrix
    cm_reordered = cm[phenotype_indices][:, phenotype_indices]
    
    # Create figure with larger size
    plt.figure(figsize=(10, 8))
    
    # Create heatmap with custom styling
    sns.heatmap(cm_reordered, 
                annot=True, 
                fmt='d', 
                cmap='Blues', 
                xticklabels=phenotype_order,
                yticklabels=phenotype_order,
                cbar_kws={'label': 'Number of Predictions'},
                square=True,
                linewidths=0.5,
                linecolor='white')
    
    plt.title('Confusion Matrix - CP Decomposition Classification', 
              fontsize=16, fontweight='bold', pad=20)
    
    # Add accuracy rate under the title
    plt.figtext(0.5, 0.92, f'Classification Accuracy: {accuracy:.1%}', 
                ha='center', fontsize=14, fontweight='bold')
    
    plt.xlabel('Predicted Phenotype', fontsize=12, fontweight='bold')
    plt.ylabel('True Phenotype', fontsize=12, fontweight='bold')
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Generate filename without timestamp
    filename = f'confusion_matrix_heatmap_rank{cm.shape[0]}.png'
    filepath = os.path.join(output_dir, filename)
    
    # Save the plot
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confusion matrix heatmap saved to: {filepath}")

def save_decomposition_matrix(decomposition, output_dir='datasets/decomposition_results', l1_normalized=True):
    """Save CP decomposition matrices to CSV files."""
    import os
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    weights, factors = decomposition
    n_components = len(weights)
    
    # Determine output filename suffix based on normalization
    norm_suffix = "_l1_normalized" if l1_normalized else "_raw"
    
    # Save agent factors (agents × components)
    agent_factors = factors[0]
    agent_df = pd.DataFrame(
        agent_factors, 
        columns=[f'component_{i+1}' for i in range(n_components)]
    )
    agent_df.index.name = 'agent_id'
    agent_file = os.path.join(output_dir, f'cp_agent_factors_rank{n_components}{norm_suffix}.csv')
    agent_df.to_csv(agent_file)
    print(f"Agent factors saved to: {agent_file}")
    
    # Save trial factors (trials × components)
    trial_factors = factors[1]
    trial_df = pd.DataFrame(
        trial_factors, 
        columns=[f'component_{i+1}' for i in range(n_components)]
    )
    trial_df.index.name = 'trial_id'
    trial_file = os.path.join(output_dir, f'cp_trial_factors_rank{n_components}{norm_suffix}.csv')
    trial_df.to_csv(trial_file)
    print(f"Trial factors saved to: {trial_file}")
    
    # Save feature factors (features × components)
    feature_factors = factors[2]
    feature_df = pd.DataFrame(
        feature_factors, 
        columns=[f'component_{i+1}' for i in range(n_components)]
    )
    feature_df.index.name = 'feature_id'
    feature_file = os.path.join(output_dir, f'cp_feature_factors_rank{n_components}{norm_suffix}.csv')
    feature_df.to_csv(feature_file)
    print(f"Feature factors saved to: {feature_file}")
    
    # Save weights (both original and normalized)
    total_weight = np.sum(weights)
    normalized_weights = weights / total_weight
    
    weights_df = pd.DataFrame({
        'component': [f'component_{i+1}' for i in range(n_components)],
        'weight_original': weights,
        'weight_normalized': normalized_weights,
        'weight_percentage': normalized_weights * 100
    })
    weights_file = os.path.join(output_dir, f'cp_weights_rank{n_components}{norm_suffix}.csv')
    weights_df.to_csv(weights_file, index=False)
    print(f"Component weights saved to: {weights_file}")
    
    # Print normalized weights summary
    print(f"\nComponent Weight Distribution (sums to 1.0):")
    for i in range(n_components):
        print(f"  Component {i+1}: {normalized_weights[i]:.4f} ({normalized_weights[i]*100:.2f}%)")
    
    # Save decomposition summary
    summary_data = {
        'metric': ['n_components', 'n_agents', 'n_trials', 'n_features', 'l1_normalized'],
        'value': [n_components, agent_factors.shape[0], trial_factors.shape[0], feature_factors.shape[0], l1_normalized]
    }
    summary_df = pd.DataFrame(summary_data)
    summary_file = os.path.join(output_dir, f'cp_decomposition_summary_rank{n_components}{norm_suffix}.csv')
    summary_df.to_csv(summary_file, index=False)
    print(f"Decomposition summary saved to: {summary_file}")
    
    # Print normalization status
    if l1_normalized:
        print(f"\nL1 Normalization: Applied - Factors sum to 1.0, weights adjusted accordingly")
    else:
        print(f"\nL1 Normalization: Skipped - Using raw CP decomposition factors and weights")

def main():
    """Main function for CP decomposition pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Raw Dataset CP Tensor Decomposition")
    parser.add_argument("--data-path", type=str, default="datasets/raw_datasets/raw_train_dataset_original.csv",
                       help="Path to raw dataset CSV file (default: 2000 agents)")
    parser.add_argument("--rank", type=int, default=5, help="Number of CP components (default: 5)")
    parser.add_argument("--preprocessing", type=str, default="minmax", 
                       choices=["minmax", "standard", "none"],
                       help="Preprocessing method (default: minmax)")
    parser.add_argument("--max-iter", type=int, default=5000, help="Maximum iterations (default: 5000)")
    parser.add_argument("--tol", type=float, default=1e-8, help="Convergence tolerance (default: 1e-8)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 456)")
    parser.add_argument("--no-viz", action="store_true", help="Skip visualization")
    parser.add_argument("--save-dec", action="store_true", help="Save decomposition matrices to CSV")
    parser.add_argument("--no-l1-normalize", action="store_true", help="Skip L1 normalization of CP factors")
    
    args = parser.parse_args()
    
    try:
        print("=" * 60)
        print("RAW DATASET CP TENSOR DECOMPOSITION")
        print("=" * 60)
        
        tensor, _, phenotypes, _, _ = load_raw_dataset_tensor(args.data_path)
        tensor_processed, _ = preprocess_tensor(tensor, method=args.preprocessing)
        
        decomposition, reconstruction_error = perform_cp_decomposition(
            tensor_processed, rank=args.rank, random_state=args.random_state,
            max_iter=args.max_iter, tol=args.tol, apply_l1_normalize=not args.no_l1_normalize
        )
        
        agent_features, _ = extract_agent_features(decomposition, phenotypes)
        
        # Save decomposition matrices if requested
        if args.save_dec:
            l1_normalized = not args.no_l1_normalize
            save_decomposition_matrix(decomposition, l1_normalized=l1_normalized)
        
        accuracy, report, cm = evaluate_phenotype_classification(
            agent_features, phenotypes, random_state=args.random_state
        )
        

        print(f"Dataset: {args.data_path}")
        print(f"Tensor shape: {tensor.shape}")
        print(f"CP rank: {args.rank}")
        print(f"Preprocessing: {args.preprocessing}")
        print(f"L1 Normalization: {'Applied' if not args.no_l1_normalize else 'Skipped'}")
        print(f"Reconstruction error: {reconstruction_error:.6f}")
        print(f"Classification accuracy: {accuracy:.4f}")
        
        print(f"\nClassification Report:")
        print(report)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # Create and save confusion matrix heatmap
        if not args.no_viz:
            create_confusion_matrix_heatmap(cm, phenotypes, accuracy)

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
