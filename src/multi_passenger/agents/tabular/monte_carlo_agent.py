import numpy as np
import random
from src.multi_passenger.agents.base_agent import BaseAgent

class MonteCarloAgent(BaseAgent):
    """
    Monte Carlo (First-Visit) Agent for Episodic tasks.
    Waits until the end of the episode to update values based on actual returns.
    """
    def __init__(self, action_space_size, state_space_size, 
                 alpha=0.1, gamma=0.99, epsilon=1.0, 
                 epsilon_decay=0.995, epsilon_min=0.01, **kwargs):
        super().__init__(action_space_size, state_space_size)
        
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-table
        self.q_table = np.zeros((state_space_size, action_space_size))
        
        # Buffer to store the current episode's transitions
        self.episode_buffer = []
        
    def get_action(self, state, explore=True, **kwargs):
        """
        Epsilon-greedy action selection with Action Masking.
        """
        valid_actions_mask = kwargs.get('valid_actions_mask', None)
        
        if explore and random.uniform(0, 1) < self.epsilon:
            if valid_actions_mask is not None:
                valid_actions = np.where(valid_actions_mask == 1)[0]
                if len(valid_actions) > 0:
                    return random.choice(valid_actions)
            return random.randint(0, self.action_space_size - 1)
        
        q_values = self.q_table[state].copy()
        if valid_actions_mask is not None:
            q_values[valid_actions_mask == 0] = -np.inf
            
        return np.argmax(q_values)
        
    def update(self, state, action, reward, next_state, done, **kwargs):
        """
        Instead of learning immediately, Monte Carlo stores the transition.
        Learning happens at the end of the episode.
        """
        self.episode_buffer.append((state, action, reward))
        
    def on_episode_end(self, episode):
        """
        Calculates returns and updates the Q-table at the end of the episode.
        """
        G = 0
        
        # Calculate returns from the end of the episode to the beginning
        returns = []
        for state, action, reward in reversed(self.episode_buffer):
            G = self.gamma * G + reward
            returns.append((state, action, G))
            
        # Reverse returns to process them chronologically (from start to end of episode)
        returns.reverse()
        
        # First-Visit MC: only update Q-table the first time a (state, action) occurs in the episode
        visited_state_actions = set()
        for state, action, G_val in returns:
            if (state, action) not in visited_state_actions:
                visited_state_actions.add((state, action))
                self.q_table[state, action] = self.q_table[state, action] + self.alpha * (G_val - self.q_table[state, action])
                
        # Clear buffer for next episode
        self.episode_buffer = []

        # Decay exploration
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
