import torch
import numpy as np
from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent

env = MultiPassengerTaxiEnv()
agent = DQNAgent(env.action_space.n, env.observation_space.n, lr=1e-3, epsilon_decay=0.98, target_update=2)

print("Starting debug training...")
for ep in range(150):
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
    
    if ep % 20 == 0 or ep == 149:
        # Eval Greedy
        eval_rwds = []
        eval_steps = []
        for _ in range(5):
            eval_s, _ = env.reset()
            eval_r_sum = 0
            for eval_st in range(400):
                a = agent.get_action(eval_s, explore=False)
                eval_next_s, eval_r, eval_d, eval_t, _ = env.step(a)
                eval_s = eval_next_s
                eval_r_sum += eval_r
                if eval_d or eval_t:
                    break
            eval_rwds.append(eval_r_sum)
            eval_steps.append(eval_st+1)
            
        print(f"Ep {ep}: steps={step+1}, eps={agent.epsilon:.2f} | Eval R: {np.mean(eval_rwds):.1f}, Eval Steps: {np.mean(eval_steps):.1f}")
