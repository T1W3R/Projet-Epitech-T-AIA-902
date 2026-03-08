import numpy as np
import random
from src.multi_passenger.agents.base_agent import BaseAgent

class SarsaAgent(BaseAgent):
    """
    Standard SARSA (On-Policy) Agent.
    Uses an epsilon-greedy policy for exploration and updates a Q-table
    using the observed next action instead of the maximum next action.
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
        Updates the Q-value for the (state, action) pair using the SARSA rule.
        Q(S, A) <- Q(S, A) + alpha * [R + gamma * Q(S', A') - Q(S, A)]
        
        Note: The runner loop only calls update with (state, action, reward, next_state, done).
        To implement strict SARSA within this interface without modifying the runner, 
        we must sample the next action here internally.
        """
        # Sample the next action based on the current policy (epsilon-greedy)
        # Since the runner evaluates the episode based on get_action(),
        # this sampled action here might technically differ from what the runner 
        # actually executes in the next step due to stochasticity.
        # For a pure strict SARSA, the runner would need to pass `next_action`.
        # In this implementation framework, we estimate A' using the same policy.
        
        next_valid_mask = kwargs.get('next_valid_mask', None)
        next_action = self.get_action(next_state, explore=self.epsilon > self.epsilon_min, valid_actions_mask=next_valid_mask)
        
        target = reward if done else reward + self.gamma * self.q_table[next_state, next_action]
        
        q_value = self.q_table[state, action]
        self.q_table[state, action] = q_value + self.alpha * (target - q_value)
        
    def on_episode_end(self, episode):
        """
        Decay exploration rate at the end of every episode.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
