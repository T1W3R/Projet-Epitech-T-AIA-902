import time
import numpy as np
import sys
import os

from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent
from src.multi_passenger.core.runner import Runner
from src.multi_passenger.utils.metrics_tracker import MetricsTracker
from src.multi_passenger.utils.visualizer import Visualizer

def main():
    print("--- Starting 500 Episodes DQN Evaluation ---")
    env = MultiPassengerTaxiEnv()
    
    params = {
        "lr": 2e-3, 
        "gamma": 0.99, 
        "epsilon_decay": 0.995,
        "batch_size": 128, 
        "memory_size": 50000
    }
    
    agent = DQNAgent(env.action_space.n, env.observation_space.n, **params)
    metrics = MetricsTracker()
    runner = Runner(env, agent, metrics)
    
    # Run episodes manually to disable tqdm and print formatted logs
    disable_tqdm = True
    for ep in range(500):
        state, _ = env.reset()
        done = False
        truncated = False
        total_train_reward = 0
        total_true_reward = 0
        steps = 0
        pickups = 0
        dropoffs = 0
        invalid_actions = 0
        episode_losses = []
        episode_q_values = []
        
        while not done and not truncated:
            action = agent.get_action(state, explore=True)
            next_state, reward, done, truncated, info = env.step(action)
            true_reward = info.get("true_reward", reward)
            
            if info.get("successful_pickup"): pickups += 1
            if info.get("successful_dropoff"): dropoffs += 1
            if info.get("invalid_action"): invalid_actions += 1
            
            l, q = agent.update(state, action, reward, next_state, done)
            if l is not None:
                episode_losses.append(l)
            if q is not None:
                episode_q_values.append(q)
                
            state = next_state
            total_train_reward += reward
            total_true_reward += true_reward
            steps += 1
            
        agent.on_episode_end(ep)
        ep_loss = np.mean(episode_losses) if episode_losses else None
        ep_q = np.mean(episode_q_values) if episode_q_values else None
            
        metrics.log_episode(
            reward=total_train_reward, 
            steps=steps, 
            true_reward=total_true_reward,
            loss=ep_loss,
            q_value=ep_q,
            pickups=pickups,
            dropoffs=dropoffs,
            invalid_actions=invalid_actions
        )
        
        if ep % 20 == 0 or ep == 499:
            q_val = np.mean(metrics.q_values[-20:]) if len(metrics.q_values) >= 20 else (np.mean(metrics.q_values) if metrics.q_values else 0)
            inv_a = np.mean(metrics.invalid_actions[-20:]) if len(metrics.invalid_actions) >= 20 else (np.mean(metrics.invalid_actions) if metrics.invalid_actions else 0)
            drops = np.mean(metrics.dropoffs[-20:]) if len(metrics.dropoffs) >= 20 else (np.mean(metrics.dropoffs) if metrics.dropoffs else 0)
            picks = np.mean(metrics.pickups[-20:]) if len(metrics.pickups) >= 20 else (np.mean(metrics.pickups) if metrics.pickups else 0)
            true_r = metrics.get_mean_reward(window=20)
            s_mean = metrics.get_mean_steps(window=20)
            
            print(f"Ep {ep:<3} | True_R: {true_r:>6.1f} | Steps: {s_mean:>5.1f} | Eps: {agent.epsilon:>4.2f} | QVal: {q_val:>6.2f} | Loss: {ep_loss or 0:>5.3f} | Picks: {picks:>4.1f} | Drops: {drops:>4.1f} | InvAct: {inv_a:>5.1f}", flush=True)

    print("\n--- Training Complete ---")
    viz = Visualizer()
    path = viz.plot_convergence(metrics, "TEST_DQN_METRICS_500")
    print(f"Saved convergence plot to: {path}")

if __name__ == '__main__':
    main()
