import os
import sys
import numpy as np
import matplotlib
matplotlib.use('TkAgg') # Use Tkinter for live GUI
import matplotlib.pyplot as plt
import gymnasium as gym
import matplotlib.patches as patches

# Permet d'importer le projet peu importe d'où l'on lance le script
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.single_passenger.agents.tabular.monte_carlo_agent import MonteCarloAgent

import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", type=int, default=0, help="Nombre d'épisodes à pré-entraîner silencieusement avant l'affichage")
    args = parser.parse_args()

    print("Initialisation de l'environnement pour Monte Carlo...")
    env = gym.make('Taxi-v3')
    
    agent = MonteCarloAgent(
        action_space_size=env.action_space.n,
        state_space_size=env.observation_space.n,
        alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01
    )
    
    if args.skip > 0:
        print(f"Pré-entraînement silencieux et ultra-rapide de {args.skip} épisodes...")
        for ep in range(args.skip):
            state, _ = env.reset()
            done = False
            truncated = False
            while not (done or truncated):
                action = agent.get_action(state, explore=True)
                next_state, reward, done, truncated, _ = env.step(action)
                agent.update(state, action, reward, next_state, done)
                state = next_state
            agent.on_episode_end(ep)
        print("Pré-entraînement terminé ! Lancement de l'affichage en direct...")
    
    print("Création de la fenêtre graphique Tkinter...")
    plt.ion()
    plt.style.use('dark_background')
    
    fig = plt.figure(figsize=(10, 8))
    fig.canvas.manager.set_window_title('Live Monte Carlo Visualizer')
    
    import matplotlib.gridspec as gridspec
    gs = gridspec.GridSpec(1, 1)
    ax_q = plt.subplot(gs[0])
    
    fig.suptitle("Entraînement Monte Carlo Graphique", fontsize=18, fontweight='bold', color='yellow')
    
    actions = ["Sud", "Nord", "Est", "Ouest", "Prendre", "Déposer"]
    
    im = ax_q.imshow(agent.q_table, aspect='auto', cmap='coolwarm', origin='upper', vmin=-15, vmax=20, interpolation='nearest')
    ax_q.set_title("Q-Table Initiale\n", pad=30, color='cyan', fontsize=14)
    
    ax_q.xaxis.tick_top()
    ax_q.xaxis.set_label_position('top')
    ax_q.set_xlabel("Actions (Colonnes)", labelpad=10, fontsize=12, fontweight='bold')
    ax_q.set_ylabel("États de l'environnement (Lignes 0 à 499)", labelpad=10)
    
    ax_q.set_xticks(range(len(actions)))
    ax_q.set_xticklabels(actions, rotation=0, ha='center', fontsize=11, fontweight='bold')
    
    for x in range(len(actions) - 1):
        ax_q.axvline(x=x + 0.5, color='#000000', linewidth=3)
        
    for spine in ax_q.spines.values():
        spine.set_visible(False)
    ax_q.tick_params(axis='both', which='both', length=0)
    
    cbar = fig.colorbar(im, ax=ax_q)
    cbar.set_label("Valeur Q (Apprentissage)", rotation=270, labelpad=15)
    
    plt.tight_layout()
    plt.show(block=False)
    
    episodes = 500
    highlight_patches = []

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        truncated = False
        steps = 0
        total_reward = 0
        
        while not (done or truncated) and steps < 200:
            action = agent.get_action(state, explore=True)
            next_state, reward, done, truncated, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            
            total_reward += reward
            steps += 1
            state = next_state
            
        # Identifier et surligner tous les états visités ce tour-ci AVANT la purge
        visited_states = set(transition[0] for transition in agent.episode_buffer)
        
        agent.on_episode_end(ep)
        
        # Nettoyer les anciens rectangles
        for p in highlight_patches:
            p.remove()
        highlight_patches.clear()
        
        for s in visited_states:
            rect = patches.Rectangle((-0.5, s - 0.5), len(actions), 1, fill=False, edgecolor='yellow', linewidth=1.5, alpha=0.6)
            ax_q.add_patch(rect)
            highlight_patches.append(rect)

        im.set_data(agent.q_table)
        ax_q.set_title(f"Q-Table Monte Carlo\nÉpisode : {args.skip + ep+1} | Pas : {steps} | Récompense finale : {total_reward}", pad=30, color='cyan', fontsize=15)
        
        if not plt.fignum_exists(fig.number):
            print("Fenêtre fermée par l'utilisateur.")
            env.close()
            return

        # Rafraîche l'UI
        plt.pause(0.2)
        
    print("Démonstration terminée ! Laissez la fenêtre ouverte.")
    plt.ioff()
    plt.show()
    env.close()

if __name__ == "__main__":
    main()
