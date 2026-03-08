#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script d'évaluation automatisée pour l'environnement Multi Passenger.
Entraîne successivement tous les agents disponibles et sauvegarde les courbes de convergence 
individuelles ainsi qu'un graphique comparatif global.
"""

import os
import time
import sys
import datetime
import pickle
import torch

# Append project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.multi_passenger.core.environment import TaxiEnvironmentSimulator
from src.multi_passenger.core.runner import Runner
from src.multi_passenger.utils.metrics_tracker import MetricsTracker
from src.multi_passenger.utils.visualizer import Visualizer

from src.multi_passenger.agents.random.brute_force_agent import BruteForceAgent
from src.multi_passenger.agents.rule_based.rule_based_agent import RuleBasedAgent
from src.multi_passenger.agents.tabular.q_learning_agent import QLearningAgent
from src.multi_passenger.agents.tabular.sarsa_agent import SarsaAgent
from src.multi_passenger.agents.tabular.monte_carlo_agent import MonteCarloAgent
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent

def get_agent(agent_name, action_space_size, state_space_size):
    if agent_name == "bruteforce":
        return BruteForceAgent(action_space_size, state_space_size)
    elif agent_name == "rulebased":
        return RuleBasedAgent(action_space_size, state_space_size)
    elif agent_name == "qlearning":
        return QLearningAgent(action_space_size, state_space_size, alpha=0.1, gamma=0.99, epsilon_decay=0.999, epsilon_min=0.05)
    elif agent_name == "sarsa":
        return SarsaAgent(action_space_size, state_space_size, alpha=0.1, gamma=0.99, epsilon_decay=0.999, epsilon_min=0.05)
    elif agent_name == "montecarlo":
        return MonteCarloAgent(action_space_size, state_space_size, alpha=0.1, gamma=0.99, epsilon_decay=0.999, epsilon_min=0.05)
    elif agent_name == "dqn":
        return DQNAgent(action_space_size, state_space_size, lr=1e-3, gamma=0.99, epsilon_decay=0.995, batch_size=64, memory_size=10000)
    else:
        raise ValueError(f"Unknown agent type: {agent_name}")

if __name__ == "__main__":
    print("🚦 DÉBUT DE L'ÉVALUATION COMPARATIVE (MULTI PASSENGER)")
    
    # Afin de garder des temps d'entraînement cohérents, on spécifie le nombre d'épisodes optimal.
    # On sait que le DQN converge vite avec Action Masking, mais on l'assure sur 2000.
    # Q-Learning a besoin de beaucoup pour remplir ses 14400 cases, on le met à 5000 pour la comparaison (le script va forcer l'entrainement).
    # BruteForce et RuleBased n'ont pas de mémoire, on peut limiter leurs épisodes.
    
    agents_to_run = [
        {"name": "bruteforce", "episodes": 5000},
        {"name": "rulebased", "episodes": 5000},
        {"name": "qlearning", "episodes": 5000},
        {"name": "sarsa", "episodes": 5000},
        {"name": "montecarlo", "episodes": 5000},
        {"name": "dqn", "episodes": 5000}
    ]
    
    histories = {}
    viz = Visualizer()
    
    for config in agents_to_run:
        agent_name = config["name"]
        episodes = config["episodes"]
        
        print(f"\n{'='*60}")
        print(f"🚀 Lancement de l'Entraînement : {agent_name.upper()} ({episodes} épisodes)")
        print(f"{'='*60}")
        
        env = TaxiEnvironmentSimulator(render_mode=None)
        metrics = MetricsTracker()
        
        agent = get_agent(agent_name, env.action_space_size, env.state_space_size)
        runner = Runner(env, agent, metrics)
        
        start_time = time.time()
        
        # Entraînement sans render
        runner.run_episodes(episodes, is_training=True, render=False)
        
        duration = time.time() - start_time
        print(f"✅ Entraînement de {agent_name} terminé en {duration:.1f} secondes.")
        
        # Sauvegarde du modèle si pertinent
        if agent_name not in ["bruteforce", "rulebased"]:
            target_model_dir = os.path.join("models", "multi_passenger", agent_name)
            os.makedirs(target_model_dir, exist_ok=True)
            
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            if agent_name == "dqn":
                model_path = os.path.join(target_model_dir, f"{timestamp}_{agent_name}_optimal.pth")
                torch.save(agent.policy_net.state_dict(), model_path)
            else:
                model_path = os.path.join(target_model_dir, f"{timestamp}_{agent_name}_optimal.pkl")
                with open(model_path, 'wb') as f:
                    if hasattr(agent, 'q_table'):
                        pickle.dump(agent.q_table, f)
                    else:
                        pickle.dump(agent, f)
            print(f"💾 Modèle sauvegardé dans : {model_path}")
            
        histories[agent_name] = metrics.get_history()
        
        env.close()

    print("\n" + "="*60)
    print("📊 GÉNÉRATION DU GRAPHIQUE COMPARATIF GLOBAL...")
    print("="*60)
    
    viz.plot_comparison(histories)
    
    print("\n🎉 ÉVALUATION COMPLÈTE TERMINÉE.")
    print("Tous les modèles ont été comparés et sauvegardés dans `/models/multi_passenger/`.")
    print("Les graphiques sont disponibles dans `/data/multi_passenger/figures/`.")
