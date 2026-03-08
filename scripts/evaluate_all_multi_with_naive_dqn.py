#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script d'évaluation automatisée pour l'environnement Multi Passenger.
Même script que evaluate_all_multi, mais utilise un DQN NAIF (sans reward shaping 
ni action masking) à la place du DQN optimisé pour le graphique final.
"""

import os
import time
import sys
import datetime
import pickle
import torch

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

# ---------------------------------------------------------
# Environnement Naïf (Sans Reward Shaping)
# ---------------------------------------------------------
class NaiveTaxiEnv(TaxiEnvironmentSimulator):
    def step(self, action):
        next_state, reward, done, truncated, info = super().step(action)
        reward = info.get("true_reward", reward)
        return next_state, reward, done, truncated, info

# ---------------------------------------------------------
# Agent DQN Naïf (Sans Action Masking)
# ---------------------------------------------------------
class NaiveDQNAgent(DQNAgent):
    def get_action(self, state, explore=True, **kwargs):
        kwargs.pop('valid_actions_mask', None)
        return super().get_action(state, explore=explore, valid_actions_mask=None, **kwargs)
        
    def update(self, state, action, reward, next_state, done, **kwargs):
        kwargs.pop('next_valid_mask', None)
        return super().update(state, action, reward, next_state, done, next_valid_mask=None, **kwargs)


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
    elif agent_name == "dqn_naif":
        return NaiveDQNAgent(action_space_size, state_space_size, lr=1e-3, gamma=0.99, epsilon_decay=0.995, batch_size=64, memory_size=10000)
    else:
        raise ValueError(f"Unknown agent type: {agent_name}")

if __name__ == "__main__":
    print("🚦 DÉBUT DE L'ÉVALUATION COMPARATIVE MULTI (AVEC DQN NAÏF)")
    
    agents_to_run = [
        {"name": "bruteforce", "episodes": 5000},
        {"name": "rulebased", "episodes": 5000},
        {"name": "qlearning", "episodes": 5000},
        {"name": "sarsa", "episodes": 5000},
        {"name": "montecarlo", "episodes": 5000},
        {"name": "dqn_naif", "episodes": 5000}
    ]
    
    histories = {}
    viz = Visualizer()
    
    for config in agents_to_run:
        agent_name = config["name"]
        episodes = config["episodes"]
        
        print(f"\n{'='*60}")
        print(f"🚀 Lancement de l'Entraînement : {agent_name.upper()} ({episodes} épisodes)")
        print(f"{'='*60}")
        
        if agent_name == "dqn_naif":
            env = NaiveTaxiEnv(render_mode=None)
        else:
            env = TaxiEnvironmentSimulator(render_mode=None)
            
        metrics = MetricsTracker()
        
        agent = get_agent(agent_name, env.action_space_size, env.state_space_size)
        runner = Runner(env, agent, metrics)
        
        start_time = time.time()
        
        runner.run_episodes(episodes, is_training=True, render=False)
        
        duration = time.time() - start_time
        print(f"✅ Entraînement de {agent_name} terminé en {duration:.1f} secondes.")
        
        # On ne sauvegarde pas vraiment les modèles car c'est une run démonstrative (à part si besoin)
        # Mais le script demande de générer le graph par rapport aux autres   
        histories[agent_name] = metrics.get_history()
        
        env.close()

    print("\n" + "="*60)
    print("📊 GÉNÉRATION DU GRAPHIQUE COMPARATIF GLOBAL...")
    print("="*60)
    
    viz.plot_comparison(histories)
    
    print("\n🎉 ÉVALUATION COMPLÈTE TERMINÉE.")
    print("Le graphique de comparaison contenant le DQN NAÏF est disponible dans `/data/multi_passenger/figures/comparatif/`.")
