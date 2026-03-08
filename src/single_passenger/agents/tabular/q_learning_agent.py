import numpy as np
import random
from src.single_passenger.agents.base_agent import BaseAgent

class QLearningAgent(BaseAgent):
    """
    Standard Tabular Q-Learning Agent.
    Uses an epsilon-greedy policy for exploration and updates a Q-table
    using the Bellman equation.
    """
    def __init__(self, action_space_size, state_space_size, 
                 alpha=0.1, gamma=0.99, epsilon=1.0, 
                 epsilon_decay=0.995, epsilon_min=0.01, **kwargs):
        super().__init__(action_space_size, state_space_size)
        
        self.alpha = alpha                # Learning rate
        self.gamma = gamma                # Discount factor
        self.epsilon = epsilon            # Exploration rate
        self.epsilon_decay = epsilon_decay# Decay rate for exploration
        self.epsilon_min = epsilon_min    # Minimum exploration rate
        
        # Initialize Q-table with zeros
        # Taxi-v3 has 500 states and 6 actions
        self.q_table = np.zeros((state_space_size, action_space_size))
        
    def get_action(self, state, explore=True):
        """
        Epsilon-greedy action selection.
        """
        # If we are training (explore=True) AND we trigger the exploration rate
        if explore and random.uniform(0, 1) < self.epsilon:
            return random.randint(0, self.action_space_size - 1)
        
        # Otherwise, exploit (choose best action according to Q-table)
        # Note: np.argmax automatically breaks ties by taking the first max index,
        # but since table is zero-initialized, all actions are tied initially.
        return np.argmax(self.q_table[state])
        
    def update(self, state, action, reward, next_state, done):
        """
        Updates the Q-value for the (state, action) pair.
        Q(S, A) <- Q(S, A) + alpha * [R + gamma * max_a(Q(S', a)) - Q(S, A)]
        """
        # Max expected future reward given the new state
        best_next_action = np.max(self.q_table[next_state])
        
        # Calculate Target
        # If episode is done, there is no future reward
        target = reward if done else reward + self.gamma * best_next_action
        
        # Update Q-value
        q_value = self.q_table[state, action]
        self.q_table[state, action] = q_value + self.alpha * (target - q_value)
        
    def on_episode_end(self, episode):
        """
        Decay exploration rate at the end of every episode.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
