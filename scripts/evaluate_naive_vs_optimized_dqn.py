#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script d'évaluation comparative : Navie DQN vs Optimized DQN 
(Multi Passenger Environment)

Ce script désactive volontairement l'Action Masking et le Reward Shaping 
pour prouver que le DQN s'effondre sans ces optimisations.
"""

import os
import time
import sys
import datetime
import torch

# Append project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.multi_passenger.core.environment import TaxiEnvironmentSimulator
from src.multi_passenger.core.runner import Runner
from src.multi_passenger.utils.metrics_tracker import MetricsTracker
from src.multi_passenger.utils.visualizer import Visualizer
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent

# ---------------------------------------------------------
# Environnement Naïf (Sans Reward Shaping)
# ---------------------------------------------------------
class NaiveTaxiEnv(TaxiEnvironmentSimulator):
    def step(self, action):
        next_state, reward, done, truncated, info = super().step(action)
        # On écrase le reward "manucuré" par le vrai reward creux (Sparse Reward)
        # C'est à dire -1 constant, et +20 seulement en cas de réussite.
        reward = info.get("true_reward", reward)
        return next_state, reward, done, truncated, info

# ---------------------------------------------------------
# Agent DQN Naïf (Sans Action Masking)
# ---------------------------------------------------------
class NaiveDQNAgent(DQNAgent):
    def get_action(self, state, explore=True, **kwargs):
        kwargs.pop('valid_actions_mask', None)
        # On force le masque à 'None' pour que le réseau fasse des probabilités sur les murs
        return super().get_action(state, explore=explore, valid_actions_mask=None, **kwargs)
        
    def update(self, state, action, reward, next_state, done, **kwargs):
        kwargs.pop('next_valid_mask', None)
        # On force le masque suivant à 'None' pour le Bootstrapping Double-DQN
        return super().update(state, action, reward, next_state, done, next_valid_mask=None, **kwargs)

# ---------------------------------------------------------

if __name__ == "__main__":
    print("🚦 DÉBUT DE L'ÉVALUATION : NAIVE DQN vs OPTIMIZED DQN (MULTI PASSENGER)")
    print("Cette expérience prouve la nécessité des optimisations IA appliquées.")
    
    # On réduit à 2000 épisodes pour que ce soit rapide mais mathématiquement pertinent
    episodes = 2000
    
    agents_to_run = [
        {"name": "navie_dqn", "agent_class": NaiveDQNAgent, "env_class": NaiveTaxiEnv},
        {"name": "optimized_dqn", "agent_class": DQNAgent, "env_class": TaxiEnvironmentSimulator}
    ]
    
    histories = {}
    viz = Visualizer()
    
    for config in agents_to_run:
        agent_name = config["name"]
        
        print(f"\n{'='*60}")
        print(f"🚀 Lancement de l'Entraînement : {agent_name.upper()} ({episodes} épisodes)")
        print(f"{'='*60}")
        
        env = config["env_class"](render_mode=None)
        metrics = MetricsTracker()
        
        agent = config["agent_class"](
            action_space_size=env.action_space_size, 
            state_space_size=env.state_space_size,
            lr=1e-3, gamma=0.99, epsilon_decay=0.995, batch_size=64, memory_size=10000
        )
        
        runner = Runner(env, agent, metrics)
        
        start_time = time.time()
        runner.run_episodes(episodes, is_training=True, render=False)
        duration = time.time() - start_time
        print(f"✅ Entraînement de {agent_name} terminé en {duration:.1f} secondes.")
        
        # Save model
        target_model_dir = os.path.join("models", "multi_passenger", "dqn")
        os.makedirs(target_model_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = os.path.join(target_model_dir, f"{timestamp}_{agent_name}_optimal.pth")
        torch.save(agent.policy_net.state_dict(), model_path)
        print(f"💾 Modèle sauvegardé dans : {model_path}")
            
        histories[agent_name] = metrics.get_history()
        env.close()

    print("\n" + "="*60)
    print("📊 GÉNÉRATION DU GRAPHIQUE COMPARATIF ABLATION (NAIVE vs OPTIMIZED)...")
    print("="*60)
    
    # On ruse un peu pour sauver la comparaison dans un dossier spécifique
    output_path = viz.plot_comparison(histories)
    
    print("\n🎉 ÉVALUATION TERMINÉE.")
    print("Graphique d'ablation DQN disponible dans le dossier des figures comparatives.")
