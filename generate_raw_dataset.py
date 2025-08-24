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
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from bandit.bandit_phenotypes_observable import PhenotypeExperimentObservable

def generate_train_test_datasets(n_train_agents=1000, n_test_agents=1000, n_trials=150, train_seed=42, test_seed=123):
    """Generate separate train and test datasets with specified number of agents and random seeds"""
    np.random.seed(train_seed)
    exp_train = PhenotypeExperimentObservable(n_agents=n_train_agents, n_trials=n_trials)
    train_data = exp_train.run_experiment_ultra_minimal()
    
    np.random.seed(test_seed)
    exp_test = PhenotypeExperimentObservable(n_agents=n_test_agents, n_trials=n_trials)
    test_data = exp_test.run_experiment_ultra_minimal()
    
    return train_data, test_data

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

def main():
    """Generate separate train and test datasets"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate separate train and test datasets")
    parser.add_argument("--train-agents", type=int, default=1000, help="Number of training agents (default: 1000)")
    parser.add_argument("--test-agents", type=int, default=1000, help="Number of testing agents (default: 1000)")
    parser.add_argument("--trials", type=int, default=150, help="Number of trials (default: 150)")
    parser.add_argument("--train-seed", type=int, default=42, help="Training dataset seed (default: 42)")
    parser.add_argument("--test-seed", type=int, default=123, help="Testing dataset seed (default: 123)")
    parser.add_argument("--legacy", action="store_true", help="Generate single dataset (legacy mode)")
    parser.add_argument("--agents", type=int, default=2000, help="Number of agents for legacy mode (default: 2000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for legacy mode (default: 42)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("GENERATING SEPARATE TRAIN AND TEST DATASETS")
    print("=" * 60)
    
    try:
        train_data, test_data = generate_train_test_datasets(
            n_train_agents=args.train_agents,
            n_test_agents=args.test_agents,
            n_trials=args.trials,
            train_seed=args.train_seed,
            test_seed=args.test_seed
        )
        
        train_path, test_path = save_train_test_datasets(train_data, test_data)
        
        print(f"\n" + "=" * 60)
        print("TRAIN AND TEST DATASETS GENERATION COMPLETED!")
        print("=" * 60)
        print(f"Train dataset: {train_path}")
        print(f"  - Agents: {args.train_agents}")
        print(f"  - Trials: {args.trials}")
        print(f"  - Total samples: {len(train_data)}")
        print(f"  - Random seed: {args.train_seed}")
        print(f"\nTest dataset: {test_path}")
        print(f"  - Agents: {args.test_agents}")
        print(f"  - Trials: {args.trials}")
        print(f"  - Total samples: {len(test_data)}")
        print(f"  - Random seed: {args.test_seed}")
        print(f"\nFeatures: 6 core behavioral features")
        
        return (train_data, test_data), (train_path, test_path)
        
    except Exception as e:
        print(f"Error: {e}")
        return None, None

if __name__ == "__main__":
    main()
