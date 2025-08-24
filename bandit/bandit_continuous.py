import numpy as np
import pandas as pd
import os

# Import centralized bandit classes
from ..tensor_utils import TwoArmedBandit, QLearningAgent

class ContinuousAlphaExperiment:
    def __init__(self, n_agents=50, n_trials=150, learning_rate='uniform'):
        self.n_agents = n_agents
        self.n_trials = n_trials
        self.learning_rate = learning_rate
        self.data = None
    
    def _sample_alphas(self):
        n = self.n_agents
        if self.learning_rate == 'fixed_high':
            return np.full(n, 0.8)
        elif self.learning_rate == 'fixed_low':
            return np.full(n, 0.2)
        elif self.learning_rate == 'uniform':
            return np.random.uniform(0.1, 0.9, n)
        elif self.learning_rate == 'normal':
            return np.clip(np.random.normal(0.5, 0.15, n), 0.1, 0.9)
        elif self.learning_rate == 'beta':
            return np.random.beta(0.5, 0.5, n) * 0.8 + 0.1
        else:
            raise ValueError(f'Unknown learning rate distribution: {self.learning_rate}')
    
    def run_experiment(self):
        """Run experiment with continuous alpha distributions"""
        alphas = self._sample_alphas()
        all_data = []
        for agent_id, alpha in enumerate(alphas):
            agent = QLearningAgent(alpha=alpha, temperature=1.0)
            bandit = TwoArmedBandit()
            agent.reset()
            cumulative_reward = 0
            for trial in range(self.n_trials):
                action = agent.choose_action()
                reward = bandit.pull(action)
                cumulative_reward += reward
                td_error = agent.update(action, reward)
                features = agent.get_features(action, reward, td_error, trial)
                row = {
                    'agent_id': agent_id,
                    'trial': trial,
                    'action': action,
                    'reward': reward,
                    'cumulative_reward': cumulative_reward,
                    'initial_alpha': alpha,
                    'learning_rate': alpha,
                    'temperature': 1.0,
                    'experiment_type': 'continuous_alpha'
                }
                row.update(features)
                all_data.append(row)
        self.data = pd.DataFrame(all_data)
        return self.data
    
    def save_csv(self, filename='bandit_continuous.csv', output_dir='results'):
        if self.data is None:
            self.run_experiment()
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, filename)
        self.data.to_csv(out_path, index=False)
        print(f'Saved continuous alpha experiment data to {out_path}')
