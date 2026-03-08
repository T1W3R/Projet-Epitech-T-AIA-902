import torch
import numpy as np
from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent

env = MultiPassengerTaxiEnv()

# Let's forcefully populate memory with some good actions!
def get_good_action(env):
    # Returns an action that brings the taxi closer to the current goal
    # Goal is P1 if p1_loc < 4. Else P1 dest.
    t_r, t_c = env.taxi_row, env.taxi_col
    if env.p1_loc < 4:
        g_r, g_c = env.locs[env.p1_loc]
        if t_r == g_r and t_c == g_c: return 4
    elif env.p1_loc == 4:
        g_r, g_c = env.locs[env.p1_dest]
        if t_r == g_r and t_c == g_c: return 5
    elif env.p2_loc < 4:
        g_r, g_c = env.locs[env.p2_loc]
        if t_r == g_r and t_c == g_c: return 4
    else:
        g_r, g_c = env.locs[env.p2_dest]
        if t_r == g_r and t_c == g_c: return 5
        
    if t_r < g_r: return 0
    if t_r > g_r: return 1
    if t_c < g_c: return 2
    if t_c > g_c: return 3
    return 0

agent = DQNAgent(env.action_space.n, env.observation_space.n, lr=5e-4, epsilon_decay=0.95, target_update=5)

print("Pre-filling memory with supervised expert actions...")
s, _ = env.reset()
for i in range(1000):
    a = get_good_action(env)
    next_s, r, d, t, _ = env.step(a)
    agent.memory.append((s, a, r, next_s, d))
    s = next_s
    if d or t:
        s, _ = env.reset()

print(f"Memory populated. Positive rewards: {len([m for m in agent.memory if m[2] > 0])}")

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
    
    if ep % 10 == 0 or ep == 149:
        # Eval Greedy
        eval_rwds = []
        for _ in range(3):
            eval_s, _ = env.reset()
            eval_r_sum = 0
            for eval_st in range(400):
                a = agent.get_action(eval_s, explore=False)
                eval_next_s, eval_r, eval_d, eval_t, _ = env.step(a)
                eval_s = eval_next_s
                eval_r_sum += eval_r
                if eval_d or eval_t:
                    break
            eval_rwds.append(eval_st)
            
        print(f"Ep {ep}: eps={agent.epsilon:.2f} | Eval Steps Required to solve completely: {np.mean(eval_rwds):.1f}")
