import numpy as np

class MetricsTracker:
    """
    Uniform storage for agent performance metrics.
    """
    def __init__(self):
        self.rewards = []
        self.steps = []
        
    def reset(self):
        self.rewards = []
        self.steps = []
        
    def log_episode(self, reward, steps):
        self.rewards.append(reward)
        self.steps.append(steps)
        
    def get_mean_reward(self):
        if not self.rewards:
            return 0
        return np.mean(self.rewards)
        
    def get_mean_steps(self):
        if not self.steps:
            return 0
        return np.mean(self.steps)
        
    def get_history(self):
        return {
            "rewards": self.rewards,
            "steps": self.steps
        }
