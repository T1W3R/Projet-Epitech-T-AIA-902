import torch
import numpy as np
from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent

env = MultiPassengerTaxiEnv()
agent = DQNAgent(env.action_space.n, env.observation_space.n, lr=2e-3, epsilon_decay=0.99)

failures = 0
for ep in range(1500):
    state, _ = env.reset()
    total_reward = 0
    total_loss = 0
    updates = 0
    
    for step in range(400):
        action = agent.get_action(state, explore=True)
        next_state, reward, done, truncated, _ = env.step(action)
        agent.update(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward
        if done or truncated:
            break
            
    agent.on_episode_end(ep)
    
    if ep % 50 == 0:
        print(f"Ep {ep}: steps={step+1}, return={total_reward}, eps={agent.epsilon:.2f}, mem={len(agent.memory)}")

    if step == 399:
        failures += 1
    else:
        # Success!!
        pass

print(f"Agent finished training. Failures: {failures}/1500")

# Final greedy test
state, _ = env.reset()
for step in range(400):
    action = agent.get_action(state, explore=False)
    next_state, reward, done, truncated, _ = env.step(action)
    state = next_state
    if done:
        break
print(f"Greedy steps: {step+1}, done: {done}")
