import argparse
import sys
import os

# Append project root to path so 'src' can be found regardless of where you run it from
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.multi_passenger.core.environment import TaxiEnvironmentSimulator
from src.multi_passenger.core.runner import Runner
from src.multi_passenger.core.curriculum_trainer import CurriculumTrainer
from src.multi_passenger.utils.metrics_tracker import MetricsTracker
from src.multi_passenger.utils.visualizer import Visualizer

# Import Agents here
from src.multi_passenger.agents.random.brute_force_agent import BruteForceAgent
from src.multi_passenger.agents.rule_based.rule_based_agent import RuleBasedAgent
from src.multi_passenger.agents.tabular.q_learning_agent import QLearningAgent
from src.multi_passenger.agents.tabular.sarsa_agent import SarsaAgent
from src.multi_passenger.agents.tabular.monte_carlo_agent import MonteCarloAgent
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent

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

def check_environment_sanity():
    """
    Runs the deterministic optimal RuleBasedAgent for a few episodes
    to guarantee the environment physics and logic are solvable
    before wasting time on RL training.
    """
    print("--- 🛡️ Pre-flight Sanity Check: Verifying Environment Viability ---")
    sanity_env = TaxiEnvironmentSimulator()
    sanity_agent = RuleBasedAgent(6)
    
    success_count = 0
    test_episodes = 5
    for ep in range(test_episodes):
        state, _ = sanity_env.reset(seed=ep + 1000)
        sanity_agent.reset_episode()
        for step in range(400):
            action = sanity_agent.get_action(state, env=sanity_env)
            state, reward, done, _, _ = sanity_env.step(action)
            if done:
                success_count += 1
                break
                
    sanity_env.close()
    if success_count == test_episodes:
        print("✅ Environment is fully solvable by RuleBasedAgent.")
    else:
        print(f"❌ CRITICAL ERROR: Environment is fundamentally broken or unsolvable!")
        print(f"RuleBasedAgent only solved {success_count}/{test_episodes} episodes.")
        print("Aborting training to save time.")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Taxi-v3 RL Solver")
    parser.add_argument("--mode", type=str, choices=["user", "time_limited"], default="user",
                        help="Operating mode.")
    parser.add_argument("--agent", type=str, default="bruteforce", help="Which agent to run.")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes.")
    parser.add_argument("--render", action="store_true", help="Render the environment visually.")
    parser.add_argument("--render_every", type=int, default=0, help="Render 1 episode every N episodes.")
    parser.add_argument("--render_delay", type=float, default=0.5, help="Delay in seconds between steps during rendering (default: 0.5s).")
    parser.add_argument("--save_model", type=str, default="", help="Path to save the trained model.")
    parser.add_argument("--load_model", type=str, default="", help="Path to load a trained model.")
    parser.add_argument("--eval", action="store_true", help="Run in evaluation mode (no training).")
    # Curriculum learning options
    parser.add_argument("--curriculum", action="store_true", help="Enable 3-stage curriculum learning (DQN only).")
    parser.add_argument("--curriculum_eps_per_stage", type=int, default=500, help="Max episodes per curriculum stage before forced advance.")
    parser.add_argument("--curriculum_pickup_thresh", type=float, default=0.7, help="Mean pickups/ep to advance from stage 1 (default: 0.7).")
    parser.add_argument("--curriculum_dropoff_thresh", type=float, default=0.7, help="Mean dropoffs/ep to advance from stage 2 (default: 0.7).")
    parser.add_argument("--curriculum_mix_thresh", type=float, default=0.6, help="Mean (pickups+dropoffs)/2 to advance from stage 2.5 (default: 0.6).")
    
    args = parser.parse_args()
    
    print(f"--- Starting Taxi Driver Project ---")
    print(f"Mode: {args.mode}")
    print(f"Agent: {args.agent}")
    print(f"Episodes: {args.episodes}")
    
    # 🛡️ Auto-verification as requested: ensure the env is solvable before RL
    if args.agent.lower() in ["dqn", "qlearning", "sarsa", "montecarlo"]:
        check_environment_sanity()
        
    
    if args.render:
        render_mode = "human"
    elif args.render_every > 0 or args.mode == "time_limited":
        render_mode = "ansi"
    else:
        render_mode = None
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
            if args.curriculum:
                # Curriculum-specific hyperparams:
                # - Lower LR: avoids blowing up weights between stages
                # - Slower epsilon decay: 1500+ episodes need more exploration time
                # - Larger memory: anti-forgetting mixing needs diverse past transitions
                params = {
                    "lr": 2e-4,
                    "gamma": 0.99,
                    "epsilon_decay": 0.997,
                    "epsilon_min": 0.02,
                    "batch_size": 128,
                    "memory_size": 100000,
                    "target_update": 20,
                }
            else:
                params = {
                    "lr": 2e-3,
                    "gamma": 0.995,
                    "epsilon_decay": 0.995,
                    "epsilon_min": 0.02,
                    "batch_size": 128,
                    "memory_size": 50000,
                    "target_update": 10,
                }
            if args.episodes < 2000: args.episodes = 2000
    else:
        # We would parse hyperparams from args here in user mode
        pass
        
    agent = get_agent(args.agent, env.action_space_size, env.state_space_size, params)
    
    if args.load_model:
        if hasattr(agent, "load"):
            agent.load(args.load_model)
        else:
            print(f"Agent {args.agent} does not support loading models yet.")
    
    # ------------------------------------------------------------------ #
    #  Curriculum Learning Mode                                            #
    # ------------------------------------------------------------------ #
    if args.curriculum:
        if args.agent.lower() != "dqn":
            print("⚠️  Curriculum learning est conçu pour le DQN uniquement. Passage en mode standard.")
        else:
            print("🎓 Mode Curriculum Learning activé")
            trainer = CurriculumTrainer(
                env=env,
                agent=agent,
                metrics=metrics,
                episodes_per_stage=args.curriculum_eps_per_stage,
                pickup_threshold=args.curriculum_pickup_thresh,
                dropoff_threshold=args.curriculum_dropoff_thresh,
                mix_threshold=args.curriculum_mix_thresh,
            )
            results = trainer.train(
                total_episodes=args.episodes,
                render_every=args.render_every,
                render_delay=args.render_delay,
            )
            print(f"\n--- Résultats Curriculum ---")
            print(f"Durée totale  : {results['execution_time_seconds']:.2f}s")
            print(f"Épisodes      : {results['episodes_run']}")
            print(f"Mean Reward   : {results['mean_reward']:.2f}")
            print(f"Mean Steps    : {results['mean_steps']:.2f}")

            if args.save_model and hasattr(agent, "save"):
                agent.save(args.save_model)

            viz = Visualizer()
            try:
                import numpy as np
                path = viz.plot_convergence(metrics, f"{args.agent}_curriculum")
                print(f"Graphe sauvegardé : {path}")
            except Exception as e:
                print(f"Impossible de générer le graphe : {e}")
            env.close()
            return

    # ------------------------------------------------------------------ #
    #  Standard Training / Eval Mode                                       #
    # ------------------------------------------------------------------ #
    runner = Runner(env, agent, metrics)
    print("Running...")
    results = runner.run_episodes(
        args.episodes, 
        is_training=not args.eval, 
        render=args.render, 
        render_every=args.render_every, 
        render_delay=args.render_delay
    )
    
    print(f"--- Results ---")
    print(f"Execution Time : {results['execution_time_seconds']:.2f}s")
    print(f"Mean Reward    : {results['mean_reward']:.2f}")
    print(f"Mean Steps     : {results['mean_steps']:.2f}")
    
    if args.mode == "time_limited":
        print("\n--- Training Complete. Starting Final Evaluation (Rendered) ---")
        runner.run_episodes(1, is_training=False, render=True)
        
    if args.save_model:
        if hasattr(agent, "save"):
            agent.save(args.save_model)
        else:
            print(f"Agent {args.agent} does not support saving models yet.")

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
