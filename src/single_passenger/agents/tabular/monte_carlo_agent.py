import numpy as np
import random
from src.single_passenger.agents.base_agent import BaseAgent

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
        
    def get_action(self, state, explore=True):
        """
        Epsilon-greedy action selection.
        """
        if explore and random.uniform(0, 1) < self.epsilon:
            return random.randint(0, self.action_space_size - 1)
        
        return np.argmax(self.q_table[state])
        
    def update(self, state, action, reward, next_state, done):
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
        
        # Traverse backwards, accumulating return and updating the Q-table using constant alpha
        for state, action, reward in reversed(self.episode_buffer):
            G = self.gamma * G + reward
            self.q_table[state, action] = self.q_table[state, action] + self.alpha * (G - self.q_table[state, action])
                
        # Clear buffer for next episode
        self.episode_buffer = []

        # Decay exploration
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
