import torch
import torch.nn as nn
from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent

env = MultiPassengerTaxiEnv()
agent = DQNAgent(env.action_space.n, env.observation_space.n, lr=2e-3, epsilon_decay=0.9)

for ep in range(10):
    state, _ = env.reset()
    total_reward = 0
    for step in range(400):
        action = agent.get_action(state, explore=True)
        next_state, reward, done, truncated, _ = env.step(action)
        agent.update(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward
        if done or truncated:
            break
    agent.on_episode_end(ep)
    print(f"Ep {ep}: steps={step+1}, reward={total_reward}, eps={agent.epsilon:.2f}, memory={len(agent.memory)}")
