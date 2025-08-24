import numpy as np
import pandas as pd
import os

# Import local bandit classes
from .qlearning_agent import TwoArmedBandit, QLearningAgent
# Define constant feature set for consistency - ONLY TRULY OBSERVABLE FEATURES
FEATURE_NAMES = [
    # ===== CORE OBSERVABLES =====
    'trial_index',
    'action', 
    'reward',
    
    # ===== PERFORMANCE METRICS =====
    'recent_reward_rate',
    'win_streak',
    
    # ===== ACTION PATTERNS =====
    'action_switch',
    'action_consistency', 
    'recent_action_preference',
    
    # ===== STAY/SHIFT STRATEGIES =====
    'win_stay_prob',
    'lose_shift_prob',
    
    # ===== EXPLORATION & EXPLOITATION =====
    'exploitation_streak',
    
    # ===== BIASES =====
    'side_bias',
    'alternation_bias',
    
    # ===== LEARNING INDICATORS =====
    'choice_stickiness'
]

def get_observable_features(action, reward, trial, action_history, reward_history, n_total_trials):
    """
    Get a comprehensive set of observable features from agent behavior.
    Enhanced with Q-learning and bandit-specific behavioral indicators.
    
    Args:
        action: Current action (0 or 1)
        reward: Current reward (0 or 1)
        trial: Current trial number
        action_history: List of past actions (includes current)
        reward_history: List of past rewards (includes current)
        n_total_trials: Total number of trials in experiment
    """
    # Convert to numpy arrays for faster computation
    actions = np.array(action_history)
    rewards = np.array(reward_history)
    n_trials = len(actions)
    
    # Handle first trial case
    if n_trials <= 1:
        return {
            'trial_index': trial / n_total_trials,
            'action': action,
            'reward': reward,
            'recent_reward_rate': reward,
            'reward_prediction_error': 0,
            'action_switch': 0,
            'action_consistency': 0,
            'recent_action_preference': 2 * action - 1,
            'win_streak': int(reward == 1),
            'win_stay_prob': 0,
            'lose_shift_prob': 0,
            'choice_entropy': 0,
            'exploration_rate': 0,
            'reward_sensitivity': 0,
            'choice_stickiness': 0,
            'side_bias': abs(action - 0.5),
            'alternation_bias': 0,
            'exploitation_streak': 1
        }
    
    # Window sizes for different calculations
    short_window = min(5, n_trials)
    med_window = min(10, n_trials) 
    long_window = min(20, n_trials)
    
    # =====================================
    # BASIC OBSERVABLES & PERFORMANCE
    # =====================================
    
    recent_reward_rate = np.mean(rewards[-med_window:])
    cumulative_reward = np.sum(rewards)
    
    # Reward prediction error (difference from expected)
    if n_trials > 1:
        expected_reward = np.mean(rewards[:-1])  # Expected based on history
        reward_prediction_error = abs(reward - expected_reward)
    else:
        reward_prediction_error = 0
        
    # =====================================
    # ACTION PATTERNS & SWITCHES
    # =====================================
    
    action_switch = int(actions[-1] != actions[-2]) if n_trials > 1 else 0
    action_consistency = 1 - np.mean(np.diff(actions[-med_window:]) != 0) if n_trials > 1 else 0
    
    # Recent action preference (scaled to [-1, 1])
    recent_action_0_freq = np.mean(actions[-med_window:] == 0)
    recent_action_preference = 2 * recent_action_0_freq - 1
    
    # =====================================
    # WIN-STAY, LOSE-SHIFT STRATEGIES
    # =====================================
    
    if n_trials > 1:
        rewarded_trials = (rewards[:-1] == 1)
        unrewarded_trials = (rewards[:-1] == 0)
        stay_actions = (actions[1:] == actions[:-1])
        
        win_stay_prob = np.mean(stay_actions[rewarded_trials]) if np.any(rewarded_trials) else 0
        lose_shift_prob = np.mean(~stay_actions[unrewarded_trials]) if np.any(unrewarded_trials) else 0
    else:
        win_stay_prob = lose_shift_prob = 0
    
    # =====================================
    # STREAKS & EXPLOITATION
    # =====================================
    
    # Win streak (consecutive rewards)
    win_streak = 0
    for r in rewards[::-1]:
        if r == 1:
            win_streak += 1
        else:
            break
            
    # Current exploitation streak (same action)
    exploitation_streak = 1
    for a in actions[-2::-1]:  # Go backwards from second-to-last
        if a == actions[-1]:
            exploitation_streak += 1
        else:
            break
    
    # =====================================
    # EXPLORATION & CHOICE PATTERNS
    # =====================================
    
    # Choice entropy (randomness in recent choices)
    recent_actions = actions[-med_window:]
    p0 = np.mean(recent_actions == 0)
    p1 = np.mean(recent_actions == 1)
    if p0 > 0 and p1 > 0:
        choice_entropy = -(p0 * np.log2(p0) + p1 * np.log2(p1))
    else:
        choice_entropy = 0
    
    # Exploration rate (choosing non-preferred action)
    if n_trials > short_window:
        preferred_action = 1 if np.mean(actions[:-1]) > 0.5 else 0
        recent_exploration = actions[-short_window:] != preferred_action
        exploration_rate = np.mean(recent_exploration)
    else:
        exploration_rate = 0.5
    
    # =====================================
    # BIASES
    # =====================================
    
    # Side bias (preference magnitude)
    side_bias = abs(recent_action_0_freq - 0.5)
    
    # Alternation bias (tendency to switch)
    if n_trials > 1:
        alternation_bias = np.mean(np.diff(actions[-med_window:]) != 0)
    else:
        alternation_bias = 0
    
    # =====================================
    # LEARNING & SENSITIVITY
    # =====================================
    
    # Reward sensitivity (how much recent rewards influence choice)
    if n_trials > short_window:
        recent_rewards = rewards[-short_window:-1]  # Exclude current
        recent_choices = actions[-short_window+1:]   # Subsequent choices
        if len(recent_rewards) > 1 and len(recent_choices) > 1:
            correlation = np.corrcoef(recent_rewards, recent_choices)[0, 1]
            reward_sensitivity = abs(correlation) if not np.isnan(correlation) else 0
        else:
            reward_sensitivity = 0
    else:
        reward_sensitivity = 0
    
    # Choice stickiness (tendency to repeat regardless of outcome)
    if n_trials > 1:
        stickiness_window = min(med_window, n_trials - 1)
        repeat_count = np.sum(actions[-stickiness_window:] == actions[-stickiness_window-1:-1])
        choice_stickiness = repeat_count / stickiness_window
    else:
        choice_stickiness = 0
    
    # =====================================
    # ADDITIONAL Q-LEARNING INDICATORS
    # =====================================
    
    # Recency effect (recent vs distant reward influence)
    if n_trials >= long_window:
        recent_reward_avg = np.mean(rewards[-short_window:])
        distant_reward_avg = np.mean(rewards[-long_window:-short_window])
        recency_effect = recent_reward_avg - distant_reward_avg
    else:
        recency_effect = 0
    
    # Policy consistency (how "deterministic" choices appear)
    if n_trials > short_window:
        action_variance = np.var(actions[-short_window:])
        policy_consistency = 1 - (4 * action_variance)  # Max variance is 0.25 for binary
    else:
        policy_consistency = 0
    
    return {
        # ===== CORE OBSERVABLES =====
        'trial_index': trial / n_total_trials,
        'action': action,
        'reward': reward,
        
        # ===== PERFORMANCE METRICS =====
        'recent_reward_rate': recent_reward_rate,
        'win_streak': win_streak,
        
        # ===== ACTION PATTERNS =====
        'action_switch': action_switch,
        'action_consistency': action_consistency,
        'recent_action_preference': recent_action_preference,
        
        # ===== STAY/SHIFT STRATEGIES =====
        'win_stay_prob': win_stay_prob,
        'lose_shift_prob': lose_shift_prob,
        
        # ===== EXPLORATION & EXPLOITATION =====
        'exploitation_streak': exploitation_streak,
        
        # ===== BIASES =====
        'side_bias': side_bias,
        'alternation_bias': alternation_bias,
        
        # ===== LEARNING INDICATORS =====
        'choice_stickiness': choice_stickiness
    }


class PhenotypeExperimentObservable: 
    def __init__(self, n_agents=1000, n_trials=150, random_seed=None):  # 200 agents per phenotype
        """
        Initialize bandit experiment.
        
        Args:
            n_agents: Number of agents (should be divisible by 5 for balanced phenotypes)
            n_trials: Number of trials per agent
            random_seed: Random seed for reproducibility
        """
        if random_seed is not None:
            np.random.seed(random_seed)
        self.n_agents = n_agents
        self.n_trials = n_trials
        self.data = None
        
        # Define the 5 behavioral phenotypes    
        self.phenotypes = {
            'fast_learner': {'alpha': 0.8, 'temperature': 0.1},
            'slow_learner': {'alpha': 0.2, 'temperature': 0.1},
            'explorer': {'alpha': 0.5, 'temperature': 1.0},
            'exploiter': {'alpha': 0.5, 'temperature': 0.05},
            'random': {'alpha': 0.1, 'temperature': 5.0}
        }
    
    def _sample_phenotypes(self):
        """Sample phenotypes evenly with random assignment of remainders"""
        phenotypes = list(self.phenotypes.keys())
        n_per_phenotype = self.n_agents // len(phenotypes)
        
        # Create base list with equal distribution
        phenotype_list = []
        for phenotype in phenotypes:
            phenotype_list.extend([phenotype] * n_per_phenotype)
        
        # Add remaining agents randomly
        remaining = self.n_agents - len(phenotype_list)
        if remaining > 0:
            phenotype_list.extend(np.random.choice(phenotypes, remaining))
        
        # Shuffle for random agent assignment
        np.random.shuffle(phenotype_list)
        return phenotype_list
    
    def run_experiment(self):
        """Run experiment with 5 distinct behavioral phenotypes"""
        phenotypes = self._sample_phenotypes()
        all_data = []
        
        for agent_id, phenotype_name in enumerate(phenotypes):
            # Initialize agent and environment
            params = self.phenotypes[phenotype_name]
            agent = QLearningAgent(alpha=params['alpha'], temperature=params['temperature'])
            bandit = TwoArmedBandit()
            
            # Track history
            action_history = []
            reward_history = []
            cumulative_reward = 0
            
            # Run trials
            for trial in range(self.n_trials):
                # Agent-environment interaction
                action = agent.choose_action()
                reward = bandit.pull(action)
                cumulative_reward += reward
                
                # Update histories
                action_history.append(action)
                reward_history.append(reward)
                
                # Extract observable features before update
                observable_features = get_observable_features(action, reward, trial, action_history, reward_history, self.n_trials)
                
                # Update agent (but don't extract internal features)
                agent.update(action, reward)
                
                # Combine only observable data
                all_data.append({
                    # Metadata
                    'agent_id': agent_id,
                    'trial': trial,
                    'phenotype': phenotype_name,
                    
                    # Agent parameters (these are known from experimental setup)
                    'initial_alpha': params['alpha'],
                    'learning_rate': params['alpha'],
                    'temperature': params['temperature'],
                    
                    # Observable features only
                    **observable_features
                })
        
        self.data = pd.DataFrame(all_data)
        return self.data
    
    def run_experiment_with_internal_states(self):
        """Run experiment and include internal states (Q-values, TD errors, etc.)"""
        phenotypes = self._sample_phenotypes()
        all_data = []
        
        for agent_id, phenotype_name in enumerate(phenotypes):
            # Initialize agent and environment
            params = self.phenotypes[phenotype_name]
            agent = QLearningAgent(alpha=params['alpha'], temperature=params['temperature'])
            bandit = TwoArmedBandit()
            
            # Track history
            action_history = []
            reward_history = []
            cumulative_reward = 0
            
            # Run trials
            for trial in range(self.n_trials):
                # Agent-environment interaction
                action = agent.choose_action()
                reward = bandit.pull(action)
                cumulative_reward += reward
                
                # Update histories
                action_history.append(action)
                reward_history.append(reward)
                
                # Extract observable features before update
                observable_features = get_observable_features(action, reward, trial, action_history, reward_history, self.n_trials)
                
                # Get internal features and update agent
                td_error = agent.update(action, reward)
                internal_features = agent.get_features(action, reward, td_error, trial)
                
                # Combine all data including internal states
                all_data.append({
                    # Metadata
                    'agent_id': agent_id,
                    'trial': trial,
                    'phenotype': phenotype_name,
                    
                    # Agent parameters
                    'initial_alpha': params['alpha'],
                    'learning_rate': params['alpha'],
                    'temperature': params['temperature'],
                    
                    # Observable features
                    **observable_features,
                    
                    # Internal states (ground truth)
                    **internal_features
                })
        
        self.data = pd.DataFrame(all_data)
        return self.data
    
    def run_experiment_minimal(self):
        """Run experiment with only minimal core observable features"""
        phenotypes = self._sample_phenotypes()
        all_data = []
        
        for agent_id, phenotype_name in enumerate(phenotypes):
            # Initialize agent and environment
            params = self.phenotypes[phenotype_name]
            agent = QLearningAgent(alpha=params['alpha'], temperature=params['temperature'])
            bandit = TwoArmedBandit()
            
            # Track history
            action_history = []
            reward_history = []
            
            # Run trials
            for trial in range(self.n_trials):
                # Agent-environment interaction
                action = agent.choose_action()
                reward = bandit.pull(action)
                
                # Update histories
                action_history.append(action)
                reward_history.append(reward)
                
                # Extract only minimal observable features
                minimal_features = self._get_minimal_features(action, reward, trial, action_history, reward_history, self.n_trials)
                
                # Update agent (but don't extract internal features)
                agent.update(action, reward)
                
                # Combine only minimal data
                all_data.append({
                    # Core identifiers
                    'agent_id': agent_id,
                    'trial': trial,
                    'phenotype': phenotype_name,
                    'initial_alpha': params['alpha'],
                    'learning_rate': params['alpha'],
                    'temperature': params['temperature'],
                    
                    # Minimal observable features only
                    **minimal_features
                })
        
        self.data = pd.DataFrame(all_data)
        return self.data
    
    def _get_minimal_features(self, action, reward, trial, action_history, reward_history, n_total_trials):
        """Get only the minimal set of observable features"""
        actions = np.array(action_history)
        rewards = np.array(reward_history)
        n_trials = len(actions)
        
        # Handle first trial case
        if n_trials <= 1:
            return {
                'trial_index': trial / n_total_trials,
                'action': action,
                'reward': reward,
                'win_streak': int(reward == 1),
                'action_switch': 0,
                'choice_entropy': 0,
                'win_stay_prob': 0,
                'recent_action_preference': 2 * action - 1
            }
        
        # Window for calculations
        med_window = min(10, n_trials)
        
        # Basic features
        trial_index = trial / n_total_trials
        
        # Win streak (consecutive rewards)
        win_streak = 0
        for r in rewards[::-1]:
            if r == 1:
                win_streak += 1
            else:
                break
        
        # Action switch
        action_switch = int(actions[-1] != actions[-2]) if n_trials > 1 else 0
        
        # Choice entropy (randomness in recent choices)
        recent_actions = actions[-med_window:]
        p0 = np.mean(recent_actions == 0)
        p1 = np.mean(recent_actions == 1)
        if p0 > 0 and p1 > 0:
            choice_entropy = -(p0 * np.log2(p0) + p1 * np.log2(p1))
        else:
            choice_entropy = 0
        
        # Win-stay, lose-shift probabilities
        if n_trials > 1:
            rewarded_trials = (rewards[:-1] == 1)
            unrewarded_trials = (rewards[:-1] == 0)
            stay_actions = (actions[1:] == actions[:-1])
            
            win_stay_prob = np.mean(stay_actions[rewarded_trials]) if np.any(rewarded_trials) else 0
        else:
            win_stay_prob = 0
        
        # Recent action preference
        recent_action_0_freq = np.mean(actions[-med_window:] == 0)
        recent_action_preference = 2 * recent_action_0_freq - 1
        
        return {
            'trial_index': trial_index,
            'action': action,
            'reward': reward,
            'win_streak': win_streak,
            'action_switch': action_switch,
            'choice_entropy': choice_entropy,
            'win_stay_prob': win_stay_prob,
            'recent_action_preference': recent_action_preference
        }
    
    def run_experiment_ultra_minimal(self, include_phenotype=True):
        """Run experiment with ultra-minimal features, structured by agent (one row per agent)"""
        phenotypes = self._sample_phenotypes()
        all_data = []
        
        for agent_id, phenotype_name in enumerate(phenotypes):
            # Initialize agent and environment
            params = self.phenotypes[phenotype_name]
            agent = QLearningAgent(alpha=params['alpha'], temperature=params['temperature'])
            bandit = TwoArmedBandit()
            
            # Track history
            action_history = []
            reward_history = []
            cumulative_reward = 0
            
            # Store all trial features for this agent
            agent_features = {}
            
            # Run trials
            for trial in range(self.n_trials):
                # Agent-environment interaction
                action = agent.choose_action()
                reward = bandit.pull(action)
                cumulative_reward += reward
                
                # Update histories
                action_history.append(action)
                reward_history.append(reward)
                
                # Extract only ultra-minimal observable features
                ultra_minimal_features = self._get_ultra_minimal_features(action, reward, trial, action_history, reward_history, cumulative_reward, self.n_trials)
                
                # Update agent (but don't extract internal features)
                agent.update(action, reward)
                
                # Store features for this trial
                for feature_name, feature_value in ultra_minimal_features.items():
                    agent_features[f'trial_{trial+1}_{feature_name}'] = feature_value
            
            # Create one row per agent with all trial features flattened
            agent_row = {'agent_id': agent_id}
            if include_phenotype:
                agent_row['phenotype'] = phenotype_name
            
            # Add all trial features
            agent_row.update(agent_features)
            all_data.append(agent_row)
        
        self.data = pd.DataFrame(all_data)
        return self.data
    
    def _get_ultra_minimal_features(self, action, reward, trial, action_history, reward_history, cumulative_reward, n_total_trials):
        """Get only the 6 ultra-minimal observable features"""
        actions = np.array(action_history)
        rewards = np.array(reward_history)
        n_trials = len(actions)
        
        # Handle first trial case
        if n_trials <= 1:
            return {
                'trial_index': trial / n_total_trials,
                'action': action,
                'reward': reward,
                'cumulative_reward': cumulative_reward,
                'win_streak': int(reward == 1),
                'action_switch': 0
            }
        
        # Basic features
        trial_index = trial / n_total_trials
        
        # Win streak (consecutive rewards)
        win_streak = 0
        for r in rewards[::-1]:
            if r == 1:
                win_streak += 1
            else:
                break
        
        # Action switch
        action_switch = int(actions[-1] != actions[-2]) if n_trials > 1 else 0
        
        return {
            'trial_index': trial_index,
            'action': action,
            'reward': reward,
            'cumulative_reward': cumulative_reward,
            'win_streak': win_streak,
            'action_switch': action_switch
        }
    
    def run_experiment_original(self, include_phenotype=True):
        """Run experiment with ultra-minimal features, structured by trial (one row per trial per agent)"""
        phenotypes = self._sample_phenotypes()
        all_data = []
        
        for agent_id, phenotype_name in enumerate(phenotypes):
            # Initialize agent and environment
            params = self.phenotypes[phenotype_name]
            agent = QLearningAgent(alpha=params['alpha'], temperature=params['temperature'])
            bandit = TwoArmedBandit()
            
            # Track history
            action_history = []
            reward_history = []
            cumulative_reward = 0
            
            # Run trials
            for trial in range(self.n_trials):
                # Agent-environment interaction
                action = agent.choose_action()
                reward = bandit.pull(action)
                cumulative_reward += reward
                
                # Update histories
                action_history.append(action)
                reward_history.append(reward)
                
                # Extract only ultra-minimal observable features
                ultra_minimal_features = self._get_ultra_minimal_features(action, reward, trial, action_history, reward_history, cumulative_reward, self.n_trials)
                
                # Update agent (but don't extract internal features)
                agent.update(action, reward)
                
                # Create one row per trial per agent
                trial_row = {'agent_id': agent_id, 'trial': trial}
                if include_phenotype:
                    trial_row['phenotype'] = phenotype_name
                
                # Add trial features
                trial_row.update(ultra_minimal_features)
                all_data.append(trial_row)
        
        self.data = pd.DataFrame(all_data)
        return self.data
    
    def save_csv(self, filename='bandit_phenotypes_observable.csv', output_dir='datasets/raw_datasets'):
        """Save experiment data to CSV in the datasets directory"""
        if self.data is None:
            self.run_experiment()
            
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, filename)
        self.data.to_csv(out_path, index=False)
        print(f'Saved observable phenotype data to {out_path}')
