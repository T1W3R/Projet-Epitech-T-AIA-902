import argparse
import sys
import os

# Append project root to path so 'src' can be found regardless of where you run it from
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.single_passenger.core.environment import TaxiEnvironmentSimulator
from src.single_passenger.core.runner import Runner
from src.single_passenger.utils.metrics_tracker import MetricsTracker
from src.single_passenger.utils.visualizer import Visualizer

# Import Agents here
from src.single_passenger.agents.random.brute_force_agent import BruteForceAgent
from src.single_passenger.agents.rule_based.rule_based_agent import RuleBasedAgent
from src.single_passenger.agents.tabular.q_learning_agent import QLearningAgent
from src.single_passenger.agents.tabular.sarsa_agent import SarsaAgent
from src.single_passenger.agents.tabular.monte_carlo_agent import MonteCarloAgent
from src.single_passenger.agents.deep.dqn_agent import DQNAgent

def get_agent(agent_name, action_space_size, state_space_size, params):
    agent_name = agent_name.lower()
    if agent_name == "bruteforce":
        return BruteForceAgent(action_space_size, state_space_size, **params)
    elif agent_name == "rulebased":
        return RuleBasedAgent(action_space_size, state_space_size, **params)
    elif agent_name == "qlearning":
        return QLearningAgent(action_space_size, state_space_size, **params)
    elif agent_name == "sarsa":
        return SarsaAgent(action_space_size, state_space_size, **params)
    elif agent_name == "montecarlo":
        return MonteCarloAgent(action_space_size, state_space_size, **params)
    elif agent_name == "dqn":
        return DQNAgent(action_space_size, state_space_size, **params)
    else:
        raise ValueError(f"Unknown agent type: {agent_name}")

def main():
    parser = argparse.ArgumentParser(description="Taxi-v3 RL Solver")
    parser.add_argument("--mode", type=str, choices=["user", "time_limited"], default="user",
                        help="Operating mode.")
    parser.add_argument("--agent", type=str, default="bruteforce", help="Which agent to run.")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes.")
    parser.add_argument("--render", action="store_true", help="Render the environment visually.")
    parser.add_argument("--render_every", type=int, default=0, help="Render 1 episode every N episodes.")
    parser.add_argument("--render_delay", type=float, default=0.5, help="Delay in seconds between steps during rendering (default: 0.5s).")
    parser.add_argument("--disable_final_render", action="store_true", help="Disable the final rendered evaluation in time_limited mode.")
    
    args = parser.parse_args()
    
    print(f"--- Starting Taxi Driver Project ---")
    print(f"Mode: {args.mode}")
    print(f"Agent: {args.agent}")
    print(f"Episodes: {args.episodes}")
    
    # Use ANSI render mode which returns strings instead of using PyGame "human" mode
    render_mode = "ansi" if (args.render or args.render_every > 0 or args.mode == "time_limited") else None
    env = TaxiEnvironmentSimulator(render_mode=render_mode)
    
    # Initialize metric tracking
    metrics = MetricsTracker()
    
    # User Mode vs Time Limited Mode Parameters
    params = {}
    if args.mode == "time_limited":
        print("--- TIME LIMITED MODE (Optimal Parameters Overridden) ---")
        if args.agent.lower() == "qlearning":
            params = {
                "alpha": 0.1,
                "gamma": 0.99,
                "epsilon": 1.0,
                "epsilon_decay": 0.999,
                "epsilon_min": 0.05
            }
            # Forcing enough episodes to guarantee convergence for the correcteur
            if args.episodes < 5000:
                print("Forcing 5000 episodes for optimal Q-Learning convergence.")
                args.episodes = 5000
        elif args.agent.lower() == "sarsa":
            params = {"alpha": 0.1, "gamma": 0.99, "epsilon_decay": 0.999, "epsilon_min": 0.05}
            if args.episodes < 5000: args.episodes = 5000
        elif args.agent.lower() == "montecarlo":
            params = {"alpha": 0.1, "gamma": 0.99, "epsilon_decay": 0.999, "epsilon_min": 0.05}
            if args.episodes < 5000: 
                print("Forcing 5000 episodes for optimal Monte Carlo convergence.")
                args.episodes = 5000
        elif args.agent.lower() == "dqn":
            params = {"lr": 1e-3, "gamma": 0.99, "batch_size": 64, "memory_size": 10000}
            if args.episodes < 1000: args.episodes = 1000
    else:
        # We would parse hyperparams from args here in user mode
        pass
        
    agent = get_agent(args.agent, env.action_space_size, env.state_space_size, params)
    
    # Core loop
    runner = Runner(env, agent, metrics)
    print("Running...")
    results = runner.run_episodes(args.episodes, is_training=True, render=args.render, render_every=args.render_every, render_delay=args.render_delay)
    
    print(f"--- Results ---")
    print(f"Execution Time : {results['execution_time_seconds']:.2f}s")
    print(f"Mean Reward    : {results['mean_reward']:.2f}")
    print(f"Mean Steps     : {results['mean_steps']:.2f}")
    
    if args.mode == "time_limited":
        print("\n--- Training Complete. Starting Final Evaluation (Rendered) ---")
        if not args.disable_final_render:
            runner.run_episodes(1, is_training=False, render=True)
        
    # Save visualizations
    if args.episodes >= 10:
        viz = Visualizer()
        try:
            import numpy as np
            path = viz.plot_convergence(metrics, args.agent)
            print(f"Saved convergence plot to: {path}")
        except Exception as e:
            print(f"Could not generate plot: {e}")
    else:
        print("Skipped convergence plot generation (episodes < 10).")
        
    env.close()

if __name__ == "__main__":
    main()
