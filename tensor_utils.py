#!/usr/bin/env python3
"""
Centralized utility functions for tensor decomposition and bandit experiments
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorly as tl
import tensorly.decomposition as tld
import pandas as pd
import os
from scipy.stats import entropy
from sklearn.preprocessing import StandardScaler

# =============================================================================
# TENSOR DECOMPOSITION FUNCTIONS
# =============================================================================

def standardize_tensor(tensor):
    """Standardize features to zero mean and unit variance"""
    n_agents, n_trials, n_features = tensor.shape
    tensor_2d = tensor.reshape(-1, n_features)
    scaler = StandardScaler()
    tensor_2d_scaled = scaler.fit_transform(tensor_2d)
    return tl.tensor(tensor_2d_scaled.reshape(n_agents, n_trials, n_features))

def load_and_preprocess(data_path, scaler=None, fit_scaler=False):
    """
    Load and preprocess data with proper scaling for tensor decomposition.
    
    CRITICAL: This function handles scaling consistently between train/test sets.
    For training data: fit_scaler=True (creates new scaler)
    For test data: fit_scaler=False, scaler=training_scaler (uses existing scaler)
    
    Args:
        data_path: Path to the CSV data file
        scaler: Tuple of (T_min, T_max) for consistent scaling (use None for training)
        fit_scaler: If True, fit new scaler; if False, use provided scaler
    
    Returns:
        tuple: (tensor, features, phenotypes, scaler)
    """
    print(f"Loading and preparing data from: {data_path}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Error: Data file not found at {data_path}")

    # Load data
    data = pd.read_csv(data_path)
    
    # Define features for tensor
    features = [
        'trial_index', 'action', 'reward', 'recent_reward_rate', 'win_streak',
        'action_consistency', 'recent_action_preference', 'action_switch',
        'win_stay_prob', 'lose_shift_prob'
    ]
    features = [col for col in features if col in data.columns]
    
    # Get unique agents and trials
    agent_ids = np.sort(data['agent_id'].unique())
    trial_ids = np.sort(data['trial'].unique())
    n_agents, n_trials, n_features = len(agent_ids), len(trial_ids), len(features)

    # Reindex agents and trials into contiguous integers
    agent_index = pd.Series(range(n_agents), index=agent_ids)
    trial_index = pd.Series(range(n_trials), index=trial_ids)
    data['agent_idx'] = data['agent_id'].map(agent_index)
    data['trial_idx'] = data['trial'].map(trial_index)

    # Build 3D tensor in one go
    T = np.full((n_agents, n_trials, n_features), 0.0) 
    # Pivot to wide format: rows=agent, cols=(trial, feature)
    arr = data.pivot(index='agent_idx', columns='trial_idx', values=features) 
    # arr is a MultiIndex column: (feature, trial_idx)
    for f_idx, feat in enumerate(features):
        T[:, :, f_idx] = arr[feat].values  # shape (n_agents, n_trials)

    # Scaling
    if fit_scaler:
        T_min = T.min(axis=(0,1), keepdims=True)
        T_max = T.max(axis=(0,1), keepdims=True)
        scaler = (T_min, T_max)
    else:
        if scaler is None:
            raise ValueError("scaler must be provided when fit_scaler=False")
        T_min, T_max = scaler

    T_scaled = (T - T_min) / (T_max - T_min + 1e-10)

    # Phenotypes aligned to agent order
    phenotypes = data.groupby('agent_id')['phenotype'].first().loc[agent_ids].values
    
    print(f"  -> Prepared tensor with shape: {T_scaled.shape}")
    return tl.tensor(T_scaled), features, phenotypes, scaler

def load_bandit_tensor_data(data_path='datasets/raw_datasets/raw_observable_dataset.csv', 
                     feature_set='full', use_npz=False):
    """
    Load bandit data and reshape into 3D tensor
    Tensor dimensions: [agents, trials, features]
    Features are standardized (zero mean, unit variance) along the feature dimension
    
    Args:
        data_path: Path to the data file (.csv or .npz)
        feature_set: 'full' (16 features) or 'reduced' (6 features)
        use_npz: If True, load from NPZ file, otherwise load from CSV
    
    Returns:
        tuple: (tensor, feature_names, phenotypes, scaler)
    """
    print(f"Loading data from: {data_path}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Error: Data file not found at {data_path}")

    data = pd.read_csv(data_path)
    n_agents = data['agent_id'].nunique()
    n_trials = data['trial'].nunique()
    print(f"Found {n_agents} agents × {n_trials} trials")

    # Define the canonical feature set
    feature_columns = [
        'trial_index', 'action', 'reward', 'recent_reward_rate', 'win_streak',
        'action_consistency', 'recent_action_preference', 'action_switch',
        'win_stay_prob', 'lose_shift_prob'
    ]
    
    # Ensure all expected feature columns exist in the dataframe
    feature_columns = [col for col in feature_columns if col in data.columns]
    n_features = len(feature_columns)
    print(f"Using {n_features} features for the tensor.")

    # Build tensor efficiently by sorting and reshaping
    data_sorted = data.sort_values(['agent_id', 'trial'])
    tensor_data = data_sorted[feature_columns].values.reshape(n_agents, n_trials, n_features)
    tensor = tl.tensor(tensor_data)
    
    # Standardize the tensor
    tensor_scaled = standardize_tensor(tensor)
    
    # Get phenotypes
    phenotypes = data.groupby('agent_id')['phenotype'].first().values
    
    return tensor_scaled, phenotypes


def perform_cp_decomposition(tensor, rank=3, n_iter_max=5000, random_state=1):
    """Perform non-negative CP decomposition"""
    decomp = tld.non_negative_parafac(
        tensor,
        init="random",
        rank=rank,
        n_iter_max=n_iter_max,
        tol=1e-9, 
        random_state=random_state,
        normalize_factors=False
    )
    
    print("CP decomposition completed!")
    return decomp

def manual_l1_normalize_cp(cp_decomposition, min_norm=1e-12):
    """
    Normalize CP factors using L1 norm and adjust lambda weights accordingly.
    
    This function:
    1. Normalizes each factor matrix so that each column sums to 1 (L1 norm)
    2. Adjusts the lambda weights to preserve the mathematical relationship
    3. Makes factors interpretable as probability distributions
    
    Mathematical relationship:
    λ_new = λ_original × ||U||₁ × ||V||₁ × ||W||₁
    where ||·||₁ is the L1 norm of each factor matrix
    """
    weights = cp_decomposition[0].copy()
    factors = [f.copy() for f in cp_decomposition[1]]
    
    for idx, factor in enumerate(factors):
        l1_norms = np.sum(np.abs(factor), axis=0)
        l1_norms[l1_norms < min_norm] = 1.0 # Avoid division by zero
        factors[idx] = factor / l1_norms[np.newaxis, :]
        weights *= l1_norms
    
    return (weights, factors)


# =============================================================================
# BANDIT EXPERIMENT CLASSES
# =============================================================================

class TwoArmedBandit: 
    def __init__(self, p=[0.7, 0.3]): #initialize the two-armed bandit with reward probabilities (0.7 and 0.3)
        """Initialize two-armed bandit with reward probabilities"""
        self.p = np.array(p) #assign the reward probabilities to the variable p (0.7 and 0.3)
        self.n_arms = 2 #assign the number of arms to the variable n_arms (2)
    
    def pull(self, action): #pull an arm and get reward 
        """Pull an arm and get reward"""
        return np.random.binomial(1, self.p[action]) #return the reward for the action (1 if reward, 0 if no reward)

class QLearningAgent:
    def __init__(self, alpha, temperature=1.0): #initialize the Q-learning agent with learning rate and temperature
        """Initialize Q-learning agent with learning rate and temperature"""
        self.alpha = alpha #assign the learning rate to the variable alpha
        self.temperature = temperature #assign the temperature to the variable temperature
        self.reset()
    
    def reset(self): #reset the agent state
        """Reset agent state"""
        self.Q = np.zeros(2)  # Q value for each arm (0.0 for both arms)
        self.trial_count = 0  # number of trials (0)
        self.history = []     # history of actions and rewards (empty list)
    
    def get_action_probabilities(self): #get the action probabilities using softmax
        """Get action probabilities using softmax"""
        exp_q = np.exp(self.Q / self.temperature) #calculate the exponential of the Q values divided by the temperature (high temperature -> more exploration, low temperature -> more exploitation)
        return exp_q / np.sum(exp_q) #return the action probabilities (softmax probabilities) (probability of choosing each arm)
    
    def choose_action(self): #choose an action based on the softmax probabilities
        """Choose action based on softmax probabilities"""
        probs = self.get_action_probabilities() #get the action probabilities
        return np.random.choice(2, p=probs) #return the action (0 or 1) based on the probabilities
    
    def update(self, action, reward): #update the Q values using TD learning
        """Update Q values using TD learning"""
        td_error = reward - self.Q[action] #calculate the TD error
        self.Q[action] += self.alpha * td_error #update the Q value for the chosen action
        self.trial_count += 1 
        return td_error
    
    def get_features(self, action, reward, td_error, trial): 
        """Extract features for analysis""" 
        probs = self.get_action_probabilities() #get the action probabilities (probability of choosing each arm) 
        features = {
            'q_value_arm0': abs(self.Q[0]), #absolute value of the Q value for arm 0 (how much the agent believes arm 0 is better than arm 1)
            'q_value_arm1': abs(self.Q[1]), #absolute value of the Q value for arm 1 (how much the agent believes arm 1 is better than arm 0)
            'td_error': abs(td_error), #absolute value of the TD error (difference between the predicted and actual reward)
            'choice_prob': probs[action], #probability of choosing the action
            'value_diff': abs(self.Q[0] - self.Q[1]), #absolute value of the difference between the Q values for the two arms
            'entropy': -np.sum(probs * np.log(probs + 1e-10)), #entropy of the action probabilities
            'trial_index': trial / 150.0, #trial index normalized to 0-1
            'temperature': self.temperature #temperature
        }
        return features #return the features as a dictionary

# =============================================================================
# FEATURE EXTRACTION FUNCTIONS
# =============================================================================

def extract_behavioral_loadings(features_factor, feature_names, n_components=3):
    """Extract behavioral feature loadings for each component"""
    behavioral_features = []
    
    # Define the 3 most important observable features we want to analyze
    observable_features = ['reward', 'cumulative_reward', 'win_streak']
    
    for comp in range(n_components):
        # Extract feature loadings for this component
        feature_loadings = features_factor[:, comp]
        
        # Create mapping from feature names to loadings
        feature_dict = dict(zip(feature_names, feature_loadings))
        
        # Extract loadings for the 3 most important observable features
        comp_loadings = []
        for feat in observable_features:
            if feat in feature_dict:
                comp_loadings.append(feature_dict[feat])
            else:
                # If feature not found, use 0
                comp_loadings.append(0.0)
        
        behavioral_features.extend(comp_loadings)
    
    return behavioral_features

def save_feature_datasets(data, save_dir='datasets/raw_datasets'):
    """
    Save datasets in both CSV (tabular) and NPZ (tensor) formats:
    1. Observable features only (what an external observer could measure)
    2. Complete features (observables + internal states)
    
    Tensors are saved in raw form. Standardization is handled during loading
    to ensure consistent scaling across different analyses.
    
    Args:
        data: DataFrame containing all features
        save_dir: Directory to save the files
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Observable features (behavioral measures)
    observable_columns = [
        'agent_id', 'trial', 'phenotype',  # Identifiers
        'trial_index', 'action', 'reward',  # Core trial data
        'recent_reward_rate', 'win_streak',  # Performance metrics
        'action_consistency', 'recent_action_preference',  # Strategy & bias metrics
        'action_switch', 'win_stay_prob', 'lose_shift_prob'  # Reactive strategy metrics
    ]
    
    # Agent parameters (no internal states in observable version)
    internal_columns = [
        'initial_alpha', 'learning_rate', 'temperature'  # Agent parameters
    ]
    
    # Get dimensions for tensor reshaping
    n_agents = data['agent_id'].nunique()
    n_trials = data['trial'].nunique()
    
    # Save observable features
    observable_data = data[observable_columns].copy() 
    observable_data.to_csv(os.path.join(save_dir, 'observable_features.csv'), index=False)
    
    # Save observable features as tensor [agents × trials × features]
    feature_columns = [col for col in observable_columns if col not in ['agent_id', 'trial', 'phenotype']]
    T_obs = np.zeros((n_agents, n_trials, len(feature_columns)))
    
    # Get metadata arrays
    agent_ids = np.sort(observable_data['agent_id'].unique())
    trials = np.sort(observable_data['trial'].unique())
    phenotypes = observable_data.groupby('agent_id')['phenotype'].first().values
    
    for agent_id in range(n_agents):
        for trial in range(n_trials):
            agent_trial_data = observable_data[
                (observable_data['agent_id'] == agent_id) & 
                (observable_data['trial'] == trial)
            ]
            if len(agent_trial_data) > 0:
                for feat_idx, feat_name in enumerate(feature_columns):
                    T_obs[agent_id, trial, feat_idx] = agent_trial_data[feat_name].iloc[0]
    
    # Save tensor with metadata
    np.savez_compressed(
        os.path.join(save_dir, 'observable_tensor.npz'),
        tensor=T_obs,
        feature_names=feature_columns,
        agent_ids=agent_ids,
        trials=trials,
        phenotypes=phenotypes
    )
    
    # Save complete dataset (observables + internal states)
    complete_columns = observable_columns + internal_columns
    complete_data = data[complete_columns].copy()
    complete_data.to_csv(os.path.join(save_dir, 'complete_features.csv'), index=False)
    
    # Save complete features as tensor
    feature_columns = [col for col in complete_columns if col not in ['agent_id', 'trial', 'phenotype']]
    T_complete = np.zeros((n_agents, n_trials, len(feature_columns)))
    
    # Get metadata (same as above since we're using same agents)
    phenotypes = complete_data.groupby('agent_id')['phenotype'].first().values
    
    for agent_id in range(n_agents):
        for trial in range(n_trials):
            agent_trial_data = complete_data[
                (complete_data['agent_id'] == agent_id) & 
                (complete_data['trial'] == trial)
            ]
            if len(agent_trial_data) > 0:
                for feat_idx, feat_name in enumerate(feature_columns):
                    T_complete[agent_id, trial, feat_idx] = agent_trial_data[feat_name].iloc[0]
    
    # Save complete tensor with metadata
    np.savez_compressed(
        os.path.join(save_dir, 'complete_tensor.npz'),
        tensor=T_complete,
        feature_names=feature_columns,
        agent_ids=agent_ids,
        trials=trials,
        phenotypes=phenotypes
    )
    
    print(f"\nDatasets saved to {save_dir}/")
    print(f"Observable features:")
    print(f" - CSV shape: {observable_data.shape}")
    print(f" - Tensor shape: {T_obs.shape}")
    print(" - What an external observer could measure")
    print(" - Pure behavioral analysis")
    
    print(f"\nComplete features:")
    print(f" - CSV shape: {complete_data.shape}")
    print(f" - Tensor shape: {T_complete.shape}")
    print(" - Observables + internal states")
    print(" - For validating behavioral metrics against ground truth")
