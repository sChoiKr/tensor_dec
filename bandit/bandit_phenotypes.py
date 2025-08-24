import numpy as np
import pandas as pd
import os

# Import centralized bandit classes
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tensor_utils import TwoArmedBandit, QLearningAgent

class PhenotypeExperiment:
    def __init__(self, n_agents=50, n_trials=150):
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
        phenotypes = list(self.phenotypes.keys())
        
        # Assign phenotypes evenly across agents (50 agents, 5 phenotypes)
        n_per_phenotype = self.n_agents // len(phenotypes)
        remaining = self.n_agents % len(phenotypes) #remaining agents
        
        phenotype_list = [] #list of phenotypes
        for phenotype_name in phenotypes:
            phenotype_list.extend([phenotype_name] * n_per_phenotype) #add phenotype to list
        
        # Add remaining agents to the first phenotypes
        for i in range(remaining): #add remaining agents to the first phenotypes
            phenotype_list.append(phenotypes[i]) #add phenotype to list
        
        # Shuffle to randomize order
        np.random.shuffle(phenotype_list) #shuffle list
        
        return phenotype_list
    
    def run_experiment(self):
        """Run experiment with 5 distinct behavioral phenotypes"""
        phenotypes = self._sample_phenotypes()
        all_data = [] #list of data
        for agent_id, phenotype_name in enumerate(phenotypes):
            phenotype_params = self.phenotypes[phenotype_name] #get phenotype parameters
            agent_alpha = phenotype_params['alpha'] #get alpha
            agent_temperature = phenotype_params['temperature'] #get temperature
            
            agent = QLearningAgent(alpha=agent_alpha, temperature=agent_temperature) #create agent  
            bandit = TwoArmedBandit() #create bandit
            agent.reset() #reset agent
            cumulative_reward = 0 #initialize cumulative reward
            for trial in range(self.n_trials): #run trials
                action = agent.choose_action() #choose action
                reward = bandit.pull(action) #pull arm and get reward
                cumulative_reward += reward #update cumulative reward
                td_error = agent.update(action, reward) #update Q value
                features = agent.get_features(action, reward, td_error, trial) #get features
                row = {
                    'agent_id': agent_id,
                    'trial': trial,
                    'action': action, #0 or 1
                    'reward': reward, #0 or 1
                    'cumulative_reward': cumulative_reward, #reward accumulated over trials
                    'initial_alpha': agent_alpha,
                    'learning_rate': agent_alpha, #higher alpha means agent learns faster
                    'temperature': agent_temperature, #higher temperature means more exploration
                    'phenotype': phenotype_name,
                    'experiment_type': 'phenotypes'
                }
                row.update(features)
                all_data.append(row)
        self.data = pd.DataFrame(all_data) 
        return self.data
    
    def get_phenotype_summary(self):
        """Get summary statistics for each phenotype"""
        if self.data is None:
            self.run_experiment()
        
        summary = {}
        for phenotype in self.phenotypes.keys():
            phenotype_data = self.data[self.data['phenotype'] == phenotype]
            if len(phenotype_data) > 0:
                summary[phenotype] = {
                    'n_agents': phenotype_data['agent_id'].nunique(),
                    'mean_cumulative_reward': phenotype_data.groupby('agent_id')['cumulative_reward'].last().mean(),
                    'mean_alpha': phenotype_data['initial_alpha'].iloc[0],
                    'mean_temperature': phenotype_data['temperature'].iloc[0],
                    'final_choice_accuracy': (phenotype_data[phenotype_data['trial'] >= 100]['action'] == 0).mean()
                }
        return summary
    
    def save_csv(self, filename='bandit_phenotypes.csv', output_dir='results'):
        if self.data is None:  
            self.run_experiment() 
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, filename)
        self.data.to_csv(out_path, index=False) 
        print(f'Saved phenotype experiment data to {out_path}') 
