import sys
import os

# Append project root to path so 'src' can be found regardless of where you run it from
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.single_passenger.core.environment import TaxiEnvironmentSimulator
from src.single_passenger.core.runner import Runner
from src.single_passenger.utils.metrics_tracker import MetricsTracker
from src.single_passenger.utils.visualizer import Visualizer

from src.single_passenger.main import get_agent

def main():
    episodes = 1000
    agents_to_run = ["bruteforce", "rulebased", "qlearning", "sarsa", "montecarlo", "dqn"]
    
    print(f"--- Starting Comparative Benchmark for {episodes} episodes ---")
    
    env = TaxiEnvironmentSimulator(render_mode=None)
    viz = Visualizer()
    
    all_histories = {}
    
    for agent_name in agents_to_run:
        print(f"\nTraining {agent_name.upper()}...")
        metrics = MetricsTracker()
        agent = get_agent(agent_name, env.action_space_size, env.state_space_size, {})
        
        runner = Runner(env, agent, metrics)
        # Suppress render for benchmarking
        results = runner.run_episodes(episodes, is_training=True, render=False)
        
        print(f"  Execution Time : {results['execution_time_seconds']:.2f}s")
        print(f"  Mean Reward    : {results['mean_reward']:.2f}")
        print(f"  Mean Steps     : {results['mean_steps']:.2f}")
        
        all_histories[agent_name] = metrics.get_history()
        
    print("\nGenerating comparison plots...")
    path = viz.plot_comparison(all_histories, window_size=None)
    print(f"Comparison graph saved to: {path}")
    
    env.close()

if __name__ == "__main__":
    main()
