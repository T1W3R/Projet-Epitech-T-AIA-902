import torch
import numpy as np
from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent
from src.multi_passenger.utils.metrics_tracker import MetricsTracker

env = MultiPassengerTaxiEnv()
agent = DQNAgent(env.action_space.n, env.observation_space.n, epsilon=0.0)

# Load arbitrary state to see what it predicts
s, _ = env.reset()
print(f"Taxi at: {env.taxi_row}, {env.taxi_col}")
print(f"P1 at: {env.locs[env.p1_loc] if env.p1_loc < 4 else 'Taxi'}")

with torch.no_grad():
    st = torch.tensor([s], dtype=torch.long, device=agent.device)
    q = agent.policy_net(st)
    print(f"Initial Q-values: {q}")
