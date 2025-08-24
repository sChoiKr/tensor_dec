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

try:
    import tensorly as tl
    from tensorly.decomposition import non_negative_parafac
    from tensorly.cp_tensor import cp_normalize
    TENSORLY_AVAILABLE = True
except ImportError:
    print("Warning: tensorly not available. Install with: pip install tensorly")
    TENSORLY_AVAILABLE = False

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

def perform_cp_decomposition(tensor, rank=5, random_state=42, max_iter=5000, tol=1e-8):
    """Perform nonnegative CP decomposition."""
    if not TENSORLY_AVAILABLE:
        raise ImportError("tensorly is required for CP decomposition")
    
    print(f"Performing nonnegative CP decomposition with rank {rank}...")
    
    decomp = non_negative_parafac(
        tensor, rank=rank, init="random", n_iter_max=max_iter, 
        tol=tol, random_state=random_state, verbose=1
    )
    
    decomp_normalized = cp_normalize(decomp)
    tensor_reconstructed = tl.cp_to_tensor(decomp_normalized)
    reconstruction_error = np.mean((tensor - tensor_reconstructed) ** 2)
    
    print(f"Reconstruction error: {reconstruction_error:.6f}")
    return decomp_normalized, reconstruction_error

def extract_agent_features(decomposition, phenotypes):
    """Extract agent features from CP decomposition."""
    agent_factors = decomposition[1][0]
    feature_names = [f'CP_Component_{i+1}' for i in range(agent_factors.shape[1])]
    print(f"Extracted {agent_factors.shape[1]} agent features from CP decomposition")
    return agent_factors, feature_names

def evaluate_phenotype_classification(agent_features, phenotypes, test_size=0.3, random_state=42):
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

def main():
    """Main function for CP decomposition pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Raw Dataset CP Tensor Decomposition")
    parser.add_argument("--data-path", type=str, default="datasets/raw_datasets/raw_train_dataset.csv",
                       help="Path to raw dataset CSV file")
    parser.add_argument("--rank", type=int, default=5, help="Number of CP components (default: 5)")
    parser.add_argument("--preprocessing", type=str, default="minmax", 
                       choices=["minmax", "standard", "none"],
                       help="Preprocessing method (default: minmax)")
    parser.add_argument("--max-iter", type=int, default=5000, help="Maximum iterations (default: 5000)")
    parser.add_argument("--tol", type=float, default=1e-8, help="Convergence tolerance (default: 1e-8)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--no-viz", action="store_true", help="Skip visualization")
    
    args = parser.parse_args()
    
    try:
        print("=" * 60)
        print("RAW DATASET CP TENSOR DECOMPOSITION")
        print("=" * 60)
        
        if not TENSORLY_AVAILABLE:
            print("Error: tensorly is required for CP decomposition")
            print("Install with: pip install tensorly")
            return None
        
        tensor, features, phenotypes, agent_ids, trial_ids = load_raw_dataset_tensor(args.data_path)
        tensor_processed, scaler_info = preprocess_tensor(tensor, method=args.preprocessing)
        
        decomposition, reconstruction_error = perform_cp_decomposition(
            tensor_processed, rank=args.rank, random_state=args.random_state,
            max_iter=args.max_iter, tol=args.tol
        )
        
        agent_features, feature_names = extract_agent_features(decomposition, phenotypes)
        accuracy, report, cm = evaluate_phenotype_classification(
            agent_features, phenotypes, random_state=args.random_state
        )
        
        print("\n" + "=" * 60)
        print("CP DECOMPOSITION RESULTS")
        print("=" * 60)
        print(f"Dataset: {args.data_path}")
        print(f"Tensor shape: {tensor.shape}")
        print(f"CP rank: {args.rank}")
        print(f"Preprocessing: {args.preprocessing}")
        print(f"Reconstruction error: {reconstruction_error:.6f}")
        print(f"Classification accuracy: {accuracy:.4f}")
        
        print(f"\nClassification Report:")
        print(report)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        print("\n" + "=" * 60)
        print("CP DECOMPOSITION COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        return {
            'decomposition': decomposition,
            'agent_features': agent_features,
            'accuracy': accuracy,
            'reconstruction_error': reconstruction_error
        }
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()
