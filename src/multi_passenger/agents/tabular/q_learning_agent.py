import numpy as np
import random
import pickle
from src.multi_passenger.agents.base_agent import BaseAgent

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
        Updates the Q-value for the (state, action) pair.
        Q(S, A) <- Q(S, A) + alpha * [R + gamma * max_a(Q(S', a)) - Q(S, A)]
        """
        next_valid_mask = kwargs.get('next_valid_mask', None)
        
        # Max expected future reward given the new state
        q_values = self.q_table[next_state].copy()
        if next_valid_mask is not None:
            q_values[next_valid_mask == 0] = -np.inf
            
        best_next_action = np.max(q_values) if not np.isinf(np.max(q_values)) else 0
        
        # Calculate Target
        # If episode is done, there is no future reward
        target = reward if done else reward + self.gamma * best_next_action
        
        # Update Q-value
        q_value = self.q_table[state, action]
        td_error = target - q_value
        self.q_table[state, action] = q_value + self.alpha * td_error
        
        return {
            'loss': abs(td_error),
            'q_mean': self.q_table[state, action],
            'q_max': self.q_table[state, action],
            'q_min': self.q_table[state, action]
        }
        
    def on_episode_end(self, episode):
        """
        Decay exploration rate at the end of every episode.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath):
        """
        Save the Q-table to a file.
        """
        with open(filepath, 'wb') as f:
            pickle.dump(self.q_table, f)
            
    def load(self, filepath):
        """
        Load the Q-table from a file.
        """
        import os
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                self.q_table = pickle.load(f)
            print(f"Q-table chargée depuis {filepath}")
        else:
            print(f"Fichier {filepath} introuvable. Q-table non chargée.")
