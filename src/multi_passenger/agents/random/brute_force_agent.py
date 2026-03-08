import numpy as np
from src.multi_passenger.agents.base_agent import BaseAgent

class BruteForceAgent(BaseAgent):
    """
    Baseline agent that takes completely random actions.
    Expected to solve the environment in ~350 steps on average.
    """
    def __init__(self, action_space_size, state_space_size=None, **kwargs):
        super().__init__(action_space_size, state_space_size)
        
    def get_action(self, state, explore=True, **kwargs):
        # Always pick a random action regardless of state or exploration mode
        return np.random.randint(self.action_space_size)
        
    def update(self, state, action, reward, next_state, done, **kwargs):
        # A brute force agent does not learn.
        pass
