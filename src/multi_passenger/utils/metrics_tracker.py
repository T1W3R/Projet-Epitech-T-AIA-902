import numpy as np

import numpy as np

class MetricsTracker:
    """
    Uniform storage for agent performance metrics.
    """
    def __init__(self):
        self.rewards = []
        self.steps = []
        self.true_rewards = []
        self.losses = []
        self.q_values = []
        self.q_maxes = []
        self.q_mins = []
        self.pickups = []
        self.dropoffs = []
        self.invalid_actions = []
        self.epsilons = []
        self.state_coverages = []
        
    def reset(self):
        self.rewards = []
        self.steps = []
        self.true_rewards = []
        self.losses = []
        self.q_values = []
        self.q_maxes = []
        self.q_mins = []
        self.pickups = []
        self.dropoffs = []
        self.invalid_actions = []
        self.epsilons = []
        self.state_coverages = []
        
    def log_episode(self, reward, steps, true_reward=None, loss=None, q_value=None, q_max=None, q_min=None, pickups=0, dropoffs=0, invalid_actions=0, epsilon=None, state_coverage=None):
        self.rewards.append(reward)
        self.steps.append(steps)
        if true_reward is not None:
            self.true_rewards.append(true_reward)
        if loss is not None:
            self.losses.append(loss)
        if q_value is not None:
            self.q_values.append(q_value)
        if q_max is not None:
            self.q_maxes.append(q_max)
        if q_min is not None:
            self.q_mins.append(q_min)
            
        self.pickups.append(pickups)
        self.dropoffs.append(dropoffs)
        self.invalid_actions.append(invalid_actions)
        if epsilon is not None:
            self.epsilons.append(epsilon)
        if state_coverage is not None:
            self.state_coverages.append(state_coverage)
        
    def get_mean_reward(self, window=None):
        if not self.rewards:
            return 0
        if window is not None and len(self.rewards) > window:
            return np.mean(self.rewards[-window:])
        return np.mean(self.rewards)
        
    def get_mean_steps(self, window=None):
        if not self.steps:
            return 0
        if window is not None and len(self.steps) > window:
            return np.mean(self.steps[-window:])
        return np.mean(self.steps)
        
    def get_history(self):
        return {
            "rewards": self.rewards,
            "steps": self.steps
        }
