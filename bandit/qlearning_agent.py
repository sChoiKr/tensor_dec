#!/usr/bin/env python3
"""
Q-Learning Agent for Two-Armed Bandit Experiments
"""

import numpy as np

class QLearningAgent:
    """Q-Learning agent for two-armed bandit problem"""
    
    def __init__(self, alpha=0.5, temperature=1.0, n_actions=2):
        """
        Initialize Q-Learning agent
        
        Args:
            alpha: Learning rate (0.0 to 1.0)
            temperature: Exploration temperature (higher = more random)
            n_actions: Number of available actions
        """
        self.alpha = alpha
        self.temperature = temperature
        self.n_actions = n_actions
        
        # Initialize Q-values for each action
        self.Q = np.zeros(n_actions)
        
        # Track action history for feature extraction
        self.action_history = []
        self.reward_history = []
        
    def choose_action(self):
        """Choose action using epsilon-greedy policy with temperature"""
        if self.temperature == 0:
            # Greedy policy
            return np.argmax(self.Q)
        else:
            # Softmax policy
            exp_q = np.exp(self.Q / self.temperature)
            probs = exp_q / np.sum(exp_q)
            return np.random.choice(self.n_actions, p=probs)
    
    def update(self, action, reward):
        """
        Update Q-values using Q-learning update rule
        
        Args:
            action: The action taken
            reward: The reward received
            
        Returns:
            td_error: Temporal difference error
        """
        # Store history
        self.action_history.append(action)
        self.reward_history.append(reward)
        
        # Q-learning update
        old_q = self.Q[action]
        self.Q[action] = old_q + self.alpha * (reward - old_q)
        
        # Calculate TD error
        td_error = reward - old_q
        
        return td_error
    
    def get_features(self, action, reward, td_error, trial):
        """
        Get internal features for analysis (not used in ultra-minimal dataset)
        
        Args:
            action: The action taken
            reward: The reward received
            td_error: Temporal difference error
            trial: Current trial number
            
        Returns:
            dict: Internal features
        """
        return {
            'q_value_0': self.Q[0],
            'q_value_1': self.Q[1],
            'td_error': td_error,
            'action_value': self.Q[action],
            'max_q_value': np.max(self.Q),
            'q_value_diff': self.Q[1] - self.Q[0]
        }
    
    def reset(self):
        """Reset agent to initial state"""
        self.Q = np.zeros(self.n_actions)
        self.action_history = []
        self.reward_history = []

class TwoArmedBandit:
    """Simple two-armed bandit environment"""
    
    def __init__(self, reward_probs=[0.7, 0.3]):
        """
        Initialize two-armed bandit
        
        Args:
            reward_probs: Probability of reward for each arm [arm_0, arm_1]
        """
        self.reward_probs = reward_probs
        
    def pull(self, action):
        """
        Pull the specified arm
        
        Args:
            action: Which arm to pull (0 or 1)
            
        Returns:
            reward: Binary reward (0 or 1)
        """
        return np.random.binomial(1, self.reward_probs[action])
    
    def reset(self):
        """Reset bandit to initial state"""
        pass  # No state to reset for simple bandit
