import torch
import numpy as np
from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent

env = MultiPassengerTaxiEnv()
agent = DQNAgent(env.action_space.n, env.observation_space.n, lr=2e-3, epsilon_decay=0.9)

print("Starting debug training for 50 episodes...")
for ep in range(50):
    state, _ = env.reset()
    total_reward = 0
    total_loss = 0
    updates = 0
    
    # Just to track some Q values
    q_vals = []
    
    for step in range(400):
        # We want to see some Q-values at the start of learning
        with torch.no_grad():
            st_tensor = torch.tensor([state], dtype=torch.long, device=agent.device)
            qs = agent.policy_net(st_tensor)[0]
            q_vals.append(qs.mean().item())
            
        action = agent.get_action(state, explore=True)
        next_state, reward, done, truncated, _ = env.step(action)
        
        # Keep track of agent params
        loss = agent.update(state, action, reward, next_state, done)
        # Note: the current agent.update does not return loss, let's just observe if we can debug it
        
        state = next_state
        total_reward += reward
        if done or truncated:
            break
            
    agent.on_episode_end(ep)
    mean_q = np.mean(q_vals)
    print(f"Ep {ep}: steps={step+1}, return={total_reward}, mean_Q={mean_q:.2f}, eps={agent.epsilon:.2f}, mem={len(agent.memory)}")
