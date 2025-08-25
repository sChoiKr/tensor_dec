#!/usr/bin/env python3
"""
Feature Selection Script for CP Tensor Decomposition
Systematically tests each additional feature to find the most influential ones
for reducing reconstruction error and improving UMAP clustering.
"""

import os
import sys
import numpy as np
import pandas as pd
import argparse
from typing import List, Dict, Tuple
import time

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bandit.bandit_phenotypes_observable import PhenotypeExperimentObservable

def generate_base_dataset(n_agents=2000, n_trials=150, seed=42):
    """Generate base dataset with core features"""
    np.random.seed(seed)
    exp = PhenotypeExperimentObservable(n_agents=n_agents, n_trials=n_trials)
    data = exp.run_experiment_original(include_phenotype=True)
    return data

def calculate_action_consistency(agent_data: pd.DataFrame) -> float:
    """Calculate action consistency (how much agent sticks to same action)"""
    actions = agent_data['action'].values
    if len(actions) < 2:
        return 0.0
    # Lower value = more consistent
    return 1 - np.sum(np.abs(np.diff(actions))) / (len(actions) - 1)

def calculate_reward_volatility(agent_data: pd.DataFrame) -> float:
    """Calculate reward volatility (standard deviation of rewards)"""
    rewards = agent_data['reward'].values
    if len(rewards) < 2:
        return 0.0
    return np.std(rewards)

def calculate_exploration_frequency(agent_data: pd.DataFrame) -> float:
    """Calculate exploration frequency (how often agent switches actions)"""
    actions = agent_data['action'].values
    if len(actions) < 2:
        return 0.0
    switches = np.sum(np.abs(np.diff(actions)))
    return switches / (len(actions) - 1)

def calculate_risk_aversion(agent_data: pd.DataFrame) -> float:
    """Calculate risk aversion (proportion of negative rewards)"""
    rewards = agent_data['reward'].values
    if len(rewards) == 0:
        return 0.0
    negative_rewards = np.sum(rewards < 0)
    return negative_rewards / len(rewards)

def calculate_strategy_switches(agent_data: pd.DataFrame) -> float:
    """Calculate strategy switches (normalized by trial length)"""
    actions = agent_data['action'].values
    if len(actions) < 2:
        return 0.0
    switches = np.sum(np.diff(actions) != 0)
    return switches / (len(actions) - 1)

def calculate_adaptation_speed(agent_data: pd.DataFrame) -> float:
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

def calculate_performance_trend(agent_data: pd.DataFrame) -> float:
    """Calculate performance trend (slope of cumulative reward over time)"""
    rewards = agent_data['reward'].values
    trial_indices = agent_data['trial_index'].values
    
    if len(rewards) < 2:
        return 0.0
    
    cumulative_rewards = np.cumsum(rewards)
    if len(trial_indices) >= len(cumulative_rewards):
        trial_indices = trial_indices[:len(cumulative_rewards)]
    
    # Calculate trend (positive = improving, negative = declining)
    if len(trial_indices) > 1:
        slope = np.polyfit(trial_indices, cumulative_rewards, 1)[0]
        return slope
    return 0.0

def add_feature_to_dataset(base_data: pd.DataFrame, feature_name: str, feature_func, **kwargs) -> pd.DataFrame:
    """Add a new feature to the dataset"""
    print(f"  Adding feature: {feature_name}")
    
    # Create a copy to avoid modifying original
    enhanced_data = base_data.copy()
    
    # Calculate agent-level features by grouping
    agent_features = {}
    
    for agent_id in base_data['agent_id'].unique():
        agent_data = base_data[base_data['agent_id'] == agent_id]
        
        # Calculate the feature for this agent
        if feature_name in ['action_consistency', 'strategy_switches', 'exploration_frequency']:
            feature_value = feature_func(agent_data)
        elif feature_name in ['reward_volatility', 'risk_aversion']:
            feature_value = feature_func(agent_data)
        elif feature_name in ['adaptation_speed', 'performance_trend']:
            feature_value = feature_func(agent_data)
        else:
            feature_value = 0.0
        
        # Store feature value for this agent
        agent_features[agent_id] = feature_value
    
    # Add feature column to all rows (same value for all trials of same agent)
    enhanced_data[feature_name] = enhanced_data['agent_id'].map(agent_features)
    
    # Normalize the new feature to [0,1] range
    if feature_name in enhanced_data.columns:
        feature_values = enhanced_data[feature_name]
        if feature_values.dtype in ['float64', 'int64']:
            min_val = feature_values.min()
            max_val = feature_values.max()
            if max_val > min_val:
                enhanced_data[feature_name] = (feature_values - min_val) / (max_val - min_val)
            else:
                enhanced_data[feature_name] = 0.0
    
    return enhanced_data

def prepare_tensor_for_decomposition(data: pd.DataFrame, feature_columns: List[str]) -> np.ndarray:
    """Prepare data as tensor for CP decomposition"""
    print(f"  Preparing tensor with {len(feature_columns)} features...")
    
    # Group by agent and trial to create tensor
    tensor_data = []
    for agent_id in data['agent_id'].unique():
        agent_data = data[data['agent_id'] == agent_id]
        agent_trials = []
        
        for trial_idx in range(150):  # Assuming 150 trials
            trial_data = agent_data[agent_data['trial_index'] == trial_idx]
            if len(trial_data) > 0:
                # Extract feature values for this trial
                trial_features = []
                for feature in feature_columns:
                    if feature in trial_data.columns:
                        trial_features.append(trial_data[feature].iloc[0])
                    else:
                        # Handle missing features
                        if feature in ['action', 'reward', 'cumulative_reward', 'win_streak', 'action_switch']:
                            trial_features.append(0.0)  # Default value
                        else:
                            trial_features.append(0.0)
                agent_trials.append(trial_features)
            else:
                # Fill missing trial with zeros
                agent_trials.append([0.0] * len(feature_columns))
        
        tensor_data.append(agent_trials)
    
    tensor = np.array(tensor_data)
    print(f"  Tensor shape: {tensor.shape}")
    return tensor

def run_cp_decomposition(tensor: np.ndarray, rank: int = 5, max_iter: int = 1000, random_state: int = 42) -> Tuple[float, int]:
    """Run CP decomposition and return reconstruction error and iterations"""
    try:
        import tensorly as tl
        from tensorly.decomposition import non_negative_parafac
        
        print(f"    Running CP decomposition (rank={rank})...")
        start_time = time.time()
        
        # Run decomposition
        decomp = non_negative_parafac(
            tensor, rank=rank, init="svd", n_iter_max=max_iter,
            tol=1e-8, random_state=random_state, verbose=0, normalize_factors=True
        )
        
        # Calculate reconstruction error
        tensor_reconstructed = tl.cp_to_tensor(decomp)
        reconstruction_error = np.mean((tensor - tensor_reconstructed) ** 2)
        
        # Get number of iterations (approximate from time)
        elapsed_time = time.time() - start_time
        estimated_iterations = int(elapsed_time * 100)  # Rough estimate
        
        print(f"    Reconstruction error: {reconstruction_error:.6f}")
        print(f"    Estimated iterations: {estimated_iterations}")
        
        return reconstruction_error, estimated_iterations
        
    except ImportError:
        print("    ERROR: tensorly not available")
        return float('inf'), 0
    except Exception as e:
        print(f"    ERROR: {e}")
        return float('inf'), 0

def feature_selection_analysis(base_features: List[str], additional_features: List[str], 
                             n_agents: int = 500, n_trials: int = 150, 
                             cp_rank: int = 5, max_iter: int = 1000):
    """Run systematic feature selection analysis"""
    
    print("=" * 80)
    print("FEATURE SELECTION ANALYSIS FOR CP TENSOR DECOMPOSITION")
    print("=" * 80)
    print(f"Base features: {base_features}")
    print(f"Additional features to test: {additional_features}")
    print(f"Dataset size: {n_agents} agents × {n_trials} trials")
    print(f"CP rank: {cp_rank}")
    print("=" * 80)
    
    # Generate base dataset
    print("\n1. Generating base dataset...")
    base_data = generate_base_dataset(n_agents=n_agents, n_trials=n_trials, seed=42)
    print(f"   Base dataset shape: {base_data.shape}")
    
    # Test base features first
    print("\n2. Testing base features...")
    base_tensor = prepare_tensor_for_decomposition(base_data, base_features)
    base_error, base_iterations = run_cp_decomposition(base_tensor, rank=cp_rank, max_iter=max_iter)
    
    results = {
        'base': {
            'features': base_features,
            'error': base_error,
            'iterations': base_iterations,
            'improvement': 0.0
        }
    }
    
    print(f"\n   Base reconstruction error: {base_error:.6f}")
    print(f"   Base iterations: {base_iterations}")
    
    # Test each additional feature individually
    print("\n3. Testing additional features one by one...")
    
    for i, feature_name in enumerate(additional_features):
        print(f"\n   Testing feature {i+1}/{len(additional_features)}: {feature_name}")
        
        # Get feature function
        feature_functions = {
            'action_consistency': calculate_action_consistency,
            'reward_volatility': calculate_reward_volatility,
            'exploration_frequency': calculate_exploration_frequency,
            'risk_aversion': calculate_risk_aversion,
            'strategy_switches': calculate_strategy_switches,
            'adaptation_speed': calculate_adaptation_speed,
            'performance_trend': calculate_performance_trend
        }
        
        if feature_name not in feature_functions:
            print(f"    WARNING: Unknown feature '{feature_name}', skipping...")
            continue
        
        # Add feature to dataset
        feature_func = feature_functions[feature_name]
        enhanced_data = add_feature_to_dataset(base_data, feature_name, feature_func)
        
        # Prepare tensor with new feature
        current_features = base_features + [feature_name]
        current_tensor = prepare_tensor_for_decomposition(enhanced_data, current_features)
        
        # Run CP decomposition
        current_error, current_iterations = run_cp_decomposition(
            current_tensor, rank=cp_rank, max_iter=max_iter
        )
        
        # Calculate improvement
        improvement = base_error - current_error
        
        # Store results
        results[feature_name] = {
            'features': current_features,
            'error': current_error,
            'iterations': current_iterations,
            'improvement': improvement
        }
        
        print(f"    Reconstruction error: {current_error:.6f}")
        print(f"    Improvement: {improvement:+.6f}")
        print(f"    Iterations: {current_iterations}")
    
    # Rank features by improvement
    print("\n" + "=" * 80)
    print("FEATURE SELECTION RESULTS")
    print("=" * 80)
    
    # Sort by improvement (descending)
    sorted_results = sorted(
        [(k, v) for k, v in results.items() if k != 'base'],
        key=lambda x: x[1]['improvement'],
        reverse=True
    )
    
    print(f"{'Feature':<20} {'Error':<12} {'Improvement':<12} {'Iterations':<12}")
    print("-" * 60)
    
    for feature_name, result in sorted_results:
        print(f"{feature_name:<20} {result['error']:<12.6f} {result['improvement']:<+12.6f} {result['iterations']:<12}")
    
    # Summary
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)
    
    if sorted_results:
        best_feature = sorted_results[0]
        print(f" BEST FEATURE: {best_feature[0]}")
        print(f"   Improvement: {best_feature[1]['improvement']:+.6f}")
        print(f"   Final error: {best_feature[1]['error']:.6f}")
        
        print(f"\n FEATURE RANKING:")
        for i, (feature_name, result) in enumerate(sorted_results[:3]):
            print(f"   {i+1}. {feature_name}: {result['improvement']:+.6f}")
        
        print(f"\n NEXT STEPS:")
        print(f"   1. Add {best_feature[0]} to your base feature set")
        print(f"   2. Re-run analysis with new base features")
        print(f"   3. Test remaining features for additional improvements")
    
    return results

def main():
    """Main function for command-line usage"""
    parser = argparse.ArgumentParser(description="Feature Selection for CP Tensor Decomposition")
    parser.add_argument("--agents", type=int, default=1000, help="Number of agents (default: 500)")
    parser.add_argument("--trials", type=int, default=150, help="Number of trials (default: 150)")
    parser.add_argument("--rank", type=int, default=5, help="CP decomposition rank (default: 5)")
    parser.add_argument("--max-iter", type=int, default=1000, help="Max iterations (default: 1000)")
    
    args = parser.parse_args()
    
    # Define base features (current best performing set)
    base_features = ['action', 'reward', 'cumulative_reward', 'win_streak', 'action_switch', 'trial_index']
    
    # Define additional features to test
    additional_features = [
        'action_consistency',
        'reward_volatility', 
        'exploration_frequency',
        'risk_aversion',
        'strategy_switches',
        'adaptation_speed',
        'performance_trend'
    ]
    
    # Run feature selection analysis
    results = feature_selection_analysis(
        base_features=base_features,
        additional_features=additional_features,
        n_agents=args.agents,
        n_trials=args.trials,
        cp_rank=args.rank,
        max_iter=args.max_iter
    )
    
    # Save results
    output_dir = "feature_selection_results"
    os.makedirs(output_dir, exist_ok=True)
    
    results_file = os.path.join(output_dir, f"feature_selection_results_{int(time.time())}.txt")
    with open(results_file, 'w') as f:
        f.write("FEATURE SELECTION RESULTS\n")
        f.write("=" * 50 + "\n")
        for feature_name, result in results.items():
            f.write(f"{feature_name}: {result}\n")
    
    print(f"\n💾 Results saved to: {results_file}")

if __name__ == "__main__":
    main()
