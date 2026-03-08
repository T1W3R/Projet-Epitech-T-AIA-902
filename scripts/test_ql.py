import numpy as np
import random
from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.tabular.q_learning_agent import QLearningAgent

class EasyEnv(MultiPassengerTaxiEnv):
    def step(self, a):
        state, reward, done, trunc, info = super().step(a)
        if reward == -10:
            reward = -1 # remove penalty temporarily
        return state, reward, done, trunc, info

env = EasyEnv()
agent = QLearningAgent(env.action_space.n, env.observation_space.n, alpha=0.1, gamma=0.99, epsilon_decay=0.9999)

successes = 0
for ep in range(10000):
    state, _ = env.reset()
    total_reward = 0
    for step in range(400):
        action = agent.get_action(state, explore=True)
        next_state, reward, done, truncated, _ = env.step(action)
        agent.update(state, action, reward, next_state, done)
        state = next_state
        if done:
            successes += 1
            break
    agent.on_episode_end(ep)
print(f"QLearning EasyEnv successes in 10k eps: {successes}")
