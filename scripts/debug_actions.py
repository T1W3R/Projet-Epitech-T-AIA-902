from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent
import torch

env = MultiPassengerTaxiEnv()
agent = DQNAgent(env.action_space.n, env.observation_space.n, lr=2e-3, epsilon_decay=0.9)


for ep in range(15):
    state, _ = env.reset()
    total_reward = 0
    actions_taken = {0:0, 1:0, 2:0, 3:0, 4:0, 5:0}
    for step in range(400):
        action = agent.get_action(state, explore=True)
        actions_taken[action] += 1
        next_state, reward, done, truncated, _ = env.step(action)
        agent.update(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward
        if done or truncated:
            break
            
    agent.on_episode_end(ep)
    print(f"Ep {ep}: steps={step+1}, return={total_reward}, acts={actions_taken}")
