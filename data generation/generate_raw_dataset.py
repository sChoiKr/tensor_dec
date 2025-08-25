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
    train_data = exp_train.run_experiment_minimal(include_phenotype=True)
    #features: action, reward, cumulative_reward, win_streak, action_switch, trial_index, action_history, reward_history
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
    print(f"  Features: action, reward, cumulative_reward, win_streak, action_switch, trial_index, action_history, reward_history")
    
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
