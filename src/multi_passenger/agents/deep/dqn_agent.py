import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
from src.multi_passenger.agents.base_agent import BaseAgent

# ------------------------------------------------------------------ #
#  Network                                                             #
# ------------------------------------------------------------------ #

class DQN(nn.Module):
    """
    Feed-forward network mapping an 18-dim feature vector to 6 Q-values.

    Architecture: 18 → 256 → 256 → 128 → 6
    Wider than before to accommodate the richer 18-dim state space.
    """
    def __init__(self, input_size, action_space_size):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.LeakyReLU(0.01),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.01),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.01),
            nn.Linear(128, action_space_size),
        )

    def forward(self, x):
        return self.net(x)


# ------------------------------------------------------------------ #
#  Agent                                                               #
# ------------------------------------------------------------------ #

class DQNAgent(BaseAgent):
    """
    Deep Q-Network Agent with:
      - Action Masking: illegal actions are zeroed out before argmax,
        so the agent never wastes capacity learning physical impossibilities.
      - Double DQN: decouples action selection (policy_net) from value
        evaluation (target_net), dramatically reducing Q-value overestimation.
      - Experience Replay + Target Network.
    """
    def __init__(
        self,
        action_space_size,
        state_space_size,
        lr=1e-3,
        gamma=0.995,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.02,
        batch_size=128,
        memory_size=50000,
        target_update=10,
        **kwargs,
    ):
        super().__init__(action_space_size, state_space_size)

        self.lr_base        = lr
        self.gamma          = gamma
        self.epsilon        = epsilon
        self.epsilon_decay  = epsilon_decay
        self.epsilon_min    = epsilon_min
        self.batch_size     = batch_size
        self.target_update  = target_update

        # (state, action, reward, next_state, done)
        # We removed next_valid_mask because we want the DQN to learn the hard way
        self.memory = deque(maxlen=memory_size)

        # Device selection
        # Force CPU device because it is much faster for single sample small MLP inference
        self.device = torch.device("cpu")
        print(f"DQN Agent initialized on device: {self.device}")

        # 18-dim input to match the new get_features() layout
        INPUT_DIM = 18
        self.policy_net = DQN(INPUT_DIM, action_space_size).to(self.device)
        self.target_net = DQN(INPUT_DIM, action_space_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()

        self.episode_count = 0

    # ------------------------------------------------------------------ #
    #  Action selection with masking                                       #
    # ------------------------------------------------------------------ #

    def get_action(self, state, explore=True, valid_actions_mask=None, **kwargs):
        """
        Epsilon-greedy selection WITH action masking.
        Invalid actions are forced to -inf so they are never argmaxed.
        """

        if explore and random.random() < self.epsilon:
            if valid_actions_mask is not None:
                valid_indices = np.where(valid_actions_mask)[0]
                return int(random.choice(valid_indices))
            return random.randint(0, self.action_space_size - 1)

        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.policy_net(state_t).squeeze(0)   # shape (6,)
            
            if valid_actions_mask is not None:
                mask_t = torch.tensor(valid_actions_mask, dtype=torch.bool, device=self.device)
                q_values[~mask_t] = -1e9

            return int(q_values.argmax().item())

    # ------------------------------------------------------------------ #
    #  Learning                                                            #
    # ------------------------------------------------------------------ #

    def update(self, state, action, reward, next_state, done, next_valid_mask=None, **kwargs):
        """
        Standard DQN update WITH next state masking.
        """
        if next_valid_mask is None:
            next_valid_mask = np.ones(self.action_space_size, dtype=bool)

        self.memory.append((state, action, reward, next_state, done, next_valid_mask))

        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones, next_masks = zip(*batch)

        states      = torch.tensor(np.array(states),      dtype=torch.float32, device=self.device)
        actions     = torch.tensor(actions,               dtype=torch.long,    device=self.device).unsqueeze(1)
        rewards     = torch.tensor(rewards,               dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        dones       = torch.tensor(dones,                 dtype=torch.float32, device=self.device)
        next_masks  = torch.tensor(np.array(next_masks),  dtype=torch.bool,    device=self.device)

        # Current Q-values
        current_q = self.policy_net(states).gather(1, actions).squeeze(1)

        # Target Q-values (Double DQN + Action Masking)
        with torch.no_grad():
            next_policy_q = self.policy_net(next_states)
            next_policy_q[~next_masks] = -1e9  # Mask illegal next actions
            next_actions = next_policy_q.argmax(1, keepdim=True)
            
            next_q       = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            target_q     = rewards + (1 - dones) * self.gamma * next_q

        loss = self.criterion(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Less aggressive clip, expect things to be a bit chaotic at first
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        # Detailed metrics tracking
        return dict(
            loss=loss.item(),
            q_mean=current_q.mean().item(),
            q_max=current_q.max().item(),
            q_min=current_q.min().item(),
        )

    def on_episode_end(self, episode):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.episode_count += 1
        if self.episode_count % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    # ------------------------------------------------------------------ #
    #  Curriculum lifecycle hooks (kept for compatibility)                 #
    # ------------------------------------------------------------------ #

    def on_stage_advance(self, from_stage: int, to_stage: int):
        """Called by CurriculumTrainer at stage transitions (no-op in base mode)."""
        pass

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def save(self, filepath):
        torch.save(self.policy_net.state_dict(), filepath)
        print(f"Modèle DQN sauvegardé sous {filepath}")

    def load(self, filepath):
        self.policy_net.load_state_dict(torch.load(filepath, map_location=self.device))
        self.policy_net.eval()
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.epsilon = self.epsilon_min
        print(f"Modèle DQN chargé depuis {filepath}")
