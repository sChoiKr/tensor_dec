#!/usr/bin/env python3
"""
Generate Ultra-Minimal Dataset
Creates a dataset with only 6 core features: action, reward, trial_index, cumulative_reward, win_streak, action_switch
"""

import os
import sys
import numpy as np
import pandas as pd
# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bandit.bandit_phenotypes_observable import PhenotypeExperimentObservable

def generate_train_test_datasets(n_train_agents=1000, n_test_agents=1000, n_trials=150, train_seed=42, test_seed=123):
    """Generate separate train and test datasets with specified number of agents and random seeds"""
    np.random.seed(train_seed)
    exp_train = PhenotypeExperimentObservable(n_agents=n_train_agents, n_trials=n_trials)
    train_data = exp_train.run_experiment_ultra_minimal(include_phenotype=True)  # Training set includes phenotype labels
    
    np.random.seed(test_seed)
    exp_test = PhenotypeExperimentObservable(n_agents=n_test_agents, n_trials=n_trials)
    test_data = exp_test.run_experiment_ultra_minimal(include_phenotype=True)  # Test set excludes phenotype labels
    
    return train_data, test_data

def generate_original_raw_datasets(n_train_agents=2000, n_test_agents=1000, n_trials=150, train_seed=42, test_seed=123):
    """Generate original raw dataset format: trial-level data (agents × trials × features)"""
    np.random.seed(train_seed)
    exp_train = PhenotypeExperimentObservable(n_agents=n_train_agents, n_trials=n_trials)
    train_data = exp_train.run_experiment_original(include_phenotype=True)
    
    np.random.seed(test_seed)
    exp_test = PhenotypeExperimentObservable(n_agents=n_test_agents, n_trials=n_trials)
    test_data = exp_test.run_experiment_original(include_phenotype=True)
    
    return train_data, test_data

def generate_enhanced_raw_datasets(n_train_agents=2000, n_test_agents=1000, n_trials=150, train_seed=42):
    """Generate enhanced raw dataset format: more features (agents × trials × features)"""
    np.random.seed(train_seed)
    exp_train = PhenotypeExperimentObservable(n_agents=n_train_agents, n_trials=n_trials)
    train_data = exp_train.run_experiment_minimal()
    
    # Add engineered features
    print("Adding engineered features...")
    
    # Group by agent to calculate agent-level features
    agent_features = {}
    
    for agent_id in train_data['agent_id'].unique():
        agent_data = train_data[train_data['agent_id'] == agent_id]
        
        # Calculate action consistency (how much agent sticks to same action)
        actions = agent_data['action'].values
        if len(actions) >= 2:
            action_consistency = 1 - np.sum(np.abs(np.diff(actions))) / (len(actions) - 1)
        else:
            action_consistency = 0.0
        
        # Calculate reward volatility (standard deviation of rewards)
        rewards = agent_data['reward'].values
        if len(rewards) >= 2:
            reward_volatility = np.std(rewards)
        else:
            reward_volatility = 0.0
        
        # Calculate exploration frequency (how often agent switches actions)
        if len(actions) >= 2:
            exploration_frequency = np.sum(np.abs(np.diff(actions))) / (len(actions) - 1)
        else:
            exploration_frequency = 0.0
        
        # Calculate risk aversion (proportion of negative rewards)
        if len(rewards) > 0:
            risk_aversion = np.sum(rewards < 0) / len(rewards)
        else:
            risk_aversion = 0.0
        
        # Calculate strategy switches (normalized by trial length)
        if len(actions) >= 2:
            strategy_switches = np.sum(np.diff(actions) != 0) / (len(actions) - 1)
        else:
            strategy_switches = 0.0
        
        # Calculate adaptation speed (trials to first positive streak)
        adaptation_speed = 1.0  # Default: never adapted
        if len(rewards) >= 3:
            for i in range(len(rewards) - 2):
                if rewards[i] > 0 and rewards[i+1] > 0 and rewards[i+2] > 0:
                    adaptation_speed = agent_data['trial_index'].iloc[i] if i < len(agent_data) else i
                    break
        
        # Calculate cumulative reward for each trial
        cumulative_rewards = np.cumsum(rewards)
        
        # Store all features for this agent
        agent_features[agent_id] = {
            'action_consistency': action_consistency,
            'reward_volatility': reward_volatility,
            'exploration_frequency': exploration_frequency,
            'risk_aversion': risk_aversion,
            'strategy_switches': strategy_switches,
            'adaptation_speed': adaptation_speed,
            'cumulative_reward': cumulative_rewards[-1]  # Final cumulative reward
        }
    
    # Add engineered features to all rows (same value for all trials of same agent)
    for feature_name in ['action_consistency', 'reward_volatility', 'exploration_frequency', 
                        'risk_aversion', 'strategy_switches', 'adaptation_speed', 'cumulative_reward']:
        train_data[feature_name] = train_data['agent_id'].map(
            {agent_id: features[feature_name] for agent_id, features in agent_features.items()}
        )
    
    # Normalize engineered features to [0,1] range
    for feature_name in ['action_consistency', 'reward_volatility', 'exploration_frequency', 
                        'risk_aversion', 'strategy_switches', 'adaptation_speed', 'cumulative_reward']:
        feature_values = train_data[feature_name]
        if feature_values.dtype in ['float64', 'int64']:
            min_val = feature_values.min()
            max_val = feature_values.max()
            if max_val > min_val:
                train_data[feature_name] = (feature_values - min_val) / (max_val - min_val)
            else:
                train_data[feature_name] = 0.0
    
    print(f"Enhanced dataset created with {len(train_data.columns)} features")
    print(f"Features: {list(train_data.columns)}")
    
    return train_data

def save_train_test_datasets(train_data, test_data, train_filename='raw_train_dataset.csv', test_filename='raw_test_dataset.csv', output_dir='datasets/raw_datasets'):
    """Save train and test datasets to separate CSV files"""
    os.makedirs(output_dir, exist_ok=True)
    
    train_filepath = os.path.join(output_dir, train_filename)
    train_data.to_csv(train_filepath, index=False)
    print(f"Train dataset saved to: {train_filepath}")
    
    test_filepath = os.path.join(output_dir, test_filename)
    test_data.to_csv(test_filepath, index=False)
    print(f"Test dataset saved to: {test_filepath}")
    
    return train_filepath, test_filepath

def save_original_raw_datasets(train_data, test_data, train_filename='raw_train_dataset_original.csv', test_filename='raw_test_dataset_original.csv', output_dir='datasets/raw_datasets'):
    """Save original raw datasets (trial-level format) to separate CSV files"""
    os.makedirs(output_dir, exist_ok=True)
    
    train_filepath = os.path.join(output_dir, train_filename)
    train_data.to_csv(train_filepath, index=False)
    print(f"Original train dataset saved to: {train_filepath}")
    print(f"  Shape: {train_data.shape} (rows × columns)")
    print(f"  Format: Trial-level data (agents × trials × features)")
    
    test_filepath = os.path.join(output_dir, test_filename)
    test_data.to_csv(test_filepath, index=False)
    print(f"Original test dataset saved to: {test_filepath}")
    print(f"  Shape: {test_data.shape} (rows × columns)")
    print(f"  Format: Trial-level data (agents × trials × features)")
    
    return train_filepath, test_filepath

def save_enhanced_raw_datasets(train_data, train_filename='raw_train_dataset_enhanced.csv', output_dir='datasets/raw_datasets'):
    """Save enhanced raw dataset (trial-level format with more features) to CSV file"""
    os.makedirs(output_dir, exist_ok=True)
    
    train_filepath = os.path.join(output_dir, train_filename)
    train_data.to_csv(train_filepath, index=False)
    print(f"Enhanced train dataset saved to: {train_filepath}")
    print(f"  Shape: {train_data.shape} (rows × columns)")
    print(f"  Format: Trial-level data with enhanced features (agents × trials × features)")
    print(f"  Features: action, reward, cumulative_reward, win_streak, action_switch, trial_index, action_consistency, reward_volatility, exploration_frequency, risk_aversion, strategy_switches, adaptation_speed")
    
    return train_filepath

def main():
    """Generate separate train and test datasets"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate separate train and test datasets")
    parser.add_argument("--train-agents", type=int, default=2000, help="Number of training agents (default: 1000, 200 per phenotype)")
    parser.add_argument("--test-agents", type=int, default=1000, help="Number of testing agents (default: 1000)")
    parser.add_argument("--trials", type=int, default=150, help="Number of trials (default: 150)")
    parser.add_argument("--train-seed", type=int, default=42, help="Training dataset seed (default: 42)")
    parser.add_argument("--test-seed", type=int, default=123, help="Testing dataset seed (default: 123)")
    parser.add_argument("--format", type=str, default="agent", choices=["agent", "original", "enhanced"], 
                       help="Dataset format: 'agent' for agent-level (flattened), 'original' for trial-level, 'enhanced' for enhanced features (default: agent)")
    
    args = parser.parse_args()
    
    try:
        if args.format == "original":
            print("Generating ORIGINAL raw datasets (trial-level format)...")
            train_data, test_data = generate_original_raw_datasets(
                n_train_agents=args.train_agents,
                n_test_agents=args.test_agents,
                n_trials=args.trials,
                train_seed=args.train_seed,
                test_seed=args.test_seed
            )
            train_path, test_path = save_original_raw_datasets(train_data, test_data)
        elif args.format == "enhanced":
            print("Generating ENHANCED raw datasets (trial-level format with more features)...")
            train_data = generate_enhanced_raw_datasets(
                n_train_agents=args.train_agents,
                n_trials=args.trials,
                train_seed=args.train_seed
            )
            train_path = save_enhanced_raw_datasets(train_data)
            test_path = None
        else:
            print("Generating AGENT-LEVEL datasets (flattened format)...")
            train_data, test_data = generate_train_test_datasets(
                n_train_agents=args.train_agents,
                n_test_agents=args.test_agents,
                n_trials=args.trials,
                train_seed=args.train_seed,
                test_seed=args.test_seed
            )
            train_path, test_path = save_train_test_datasets(train_data, test_data)
        
        if args.format == "enhanced":
            return train_data, train_path
        else:
            return (train_data, test_data), (train_path, test_path)
    except Exception as e:
        print(f"Error generating datasets: {e}")
        return None, None


if __name__ == "__main__":
    main()
