import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
from src.single_passenger.agents.base_agent import BaseAgent

class DQN(nn.Module):
    """
    Neural Network mapping state to Q-values.
    Since Taxi-v3 state is a discrete integer (0-499), 
    we use an Embedding layer followed by linear layers.
    """
    def __init__(self, state_space_size, action_space_size):
        super(DQN, self).__init__()
        self.embedding = nn.Embedding(state_space_size, 32)
        self.fc1 = nn.Linear(32, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, action_space_size)

    def forward(self, x):
        x = self.embedding(x)
        x = self.fc1(x)
        x = self.relu(x)
        return self.fc2(x)

class DQNAgent(BaseAgent):
    """
    Deep Q-Network Agent with Experience Replay and Target Network.
    """
    def __init__(self, action_space_size, state_space_size, 
                 lr=1e-3, gamma=0.99, epsilon=1.0, 
                 epsilon_decay=0.995, epsilon_min=0.05, 
                 batch_size=64, memory_size=10000, target_update=10, **kwargs):
        super().__init__(action_space_size, state_space_size)
        
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update = target_update
        
        self.memory = deque(maxlen=memory_size)
        
        # Use CPU by default as the model is extremely small and passing 
        # single samples to GPU/MPS overhead will be slower than CPU processing.
        self.device = torch.device("cpu")
        
        self.policy_net = DQN(state_space_size, action_space_size).to(self.device)
        self.target_net = DQN(state_space_size, action_space_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval() # Target net is not trained directly
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        
        self.episode_count = 0
        
    def get_action(self, state, explore=True):
        if explore and random.random() < self.epsilon:
            return random.randint(0, self.action_space_size - 1)
            
        with torch.no_grad():
            state_tensor = torch.tensor([state], dtype=torch.long, device=self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax().item()
            
    def update(self, state, action, reward, next_state, done):
        # Save experience into replay buffer
        self.memory.append((state, action, reward, next_state, done))
        
        # Only train once we have enough memory
        if len(self.memory) < self.batch_size:
            return
            
        # Sample random mini-batch
        batch = random.sample(self.memory, self.batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.tensor(states, dtype=torch.long, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.tensor(next_states, dtype=torch.long, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)
        
        # Current Q values from policy net
        current_q = self.policy_net(states).gather(1, actions).squeeze(1)
        
        # Next Q values from target net (Double DQN)
        with torch.no_grad():
            best_next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
            max_next_q = self.target_net(next_states).gather(1, best_next_actions).squeeze(1)
            target_q = rewards + (1 - dones) * self.gamma * max_next_q
            
        # Compute loss
        loss = self.criterion(current_q, target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
    def on_episode_end(self, episode):
        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        self.episode_count += 1
        # Update target network periodically
        if self.episode_count % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
