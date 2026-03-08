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
from src.single_passenger.agents.tabular.q_learning_agent import QLearningAgent

import argparse

def draw_env(ax, state, env, ep, episodes, steps, total_reward, action, actions):
    """
    Dessine l'environnement Taxi sous forme de vraie carte graphique en 2D
    """
    ax.clear()
    ax.set_xlim(-1, 5)
    ax.set_ylim(5, -2)
    ax.set_aspect('equal')
    ax.axis('off')

    taxi_row, taxi_col, pass_idx, dest_idx = env.unwrapped.decode(state)

    for r in range(5):
        for c in range(5):
            rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, linewidth=1, edgecolor='#444444', facecolor='#1e1e1e')
            ax.add_patch(rect)

    desc = env.unwrapped.desc.tolist()
    for r in range(5):
        for c in range(5):
            if c < 4 and desc[r+1][c*2+2] in [b'|', ord('|')]:
                ax.plot([c+0.5, c+0.5], [r-0.5, r+0.5], color='white', linewidth=4)
            if r < 4 and desc[r+2][c*2+1] in [b'-', ord('-')]:
                ax.plot([c-0.5, c+0.5], [r+0.5, r+0.5], color='white', linewidth=4)
                
    ax.plot([-0.5, 4.5, 4.5, -0.5, -0.5], [-0.5, -0.5, 4.5, 4.5, -0.5], color='white', linewidth=4)

    locs = [(0,0), (0,4), (4,0), (4,3)]
    loc_colors = ['#ff5555', '#55ff55', '#ffff55', '#5555ff']
    loc_names = ['R', 'G', 'Y', 'B']

    for i, (lr, lc) in enumerate(locs):
        rect = patches.Rectangle((lc-0.4, lr-0.4), 0.8, 0.8, linewidth=2, edgecolor=loc_colors[i], facecolor='none', linestyle='dotted')
        ax.add_patch(rect)
        ax.text(lc, lr, loc_names[i], color=loc_colors[i], ha='center', va='center', fontsize=16, fontweight='bold', alpha=0.4)

    dr, dc = locs[dest_idx]
    dest_marker = patches.Circle((dc, dr), 0.35, color='#ff00ff', zorder=2, alpha=0.3)
    ax.add_patch(dest_marker)
    ax.text(dc, dr+0.3, 'Dest.', color='#ff00ff', ha='center', va='center', fontsize=10, fontweight='bold')

    if pass_idx < 4:
        pr, pc = locs[pass_idx]
        pass_marker = patches.Circle((pc-0.25, pr+0.25), 0.15, color='#00ffff', zorder=3)
        ax.add_patch(pass_marker)
        ax.text(pc-0.25, pr+0.25, 'P', color='black', ha='center', va='center', fontsize=9, fontweight='bold', zorder=4)

    taxi_color = '#00ff00' if pass_idx == 4 else '#ffaa00'
    taxi_icon = 'Taxi+P' if pass_idx == 4 else 'Taxi'
    taxi_rect = patches.Rectangle((taxi_col-0.25, taxi_row-0.25), 0.5, 0.5, facecolor=taxi_color, edgecolor='white', linewidth=2, zorder=5)
    ax.add_patch(taxi_rect)
    ax.text(taxi_col, taxi_row, taxi_icon, color='black', ha='center', va='center', fontsize=8, fontweight='bold', zorder=6)

    header = f"Épisode : {ep+1} / {episodes}  |  Étape : {steps}  |  Récompense : {total_reward}"
    action_text = f"Action : {actions[action] if action is not None else 'En cours...'}"
    ax.text(2, -1.2, header + "\n" + action_text, color='white', ha='center', va='center', 
            fontsize=13, family='monospace', bbox=dict(facecolor='#222222', alpha=0.8, edgecolor='cyan', boxstyle='round,pad=0.5'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", type=int, default=0, help="Nombre d'épisodes à pré-entraîner silencieusement avant l'affichage")
    args = parser.parse_args()

    print("Initialisation de l'environnement visuel 2D...")
    env = gym.make('Taxi-v3')
    
    agent = QLearningAgent(
        action_space_size=env.action_space.n,
        state_space_size=env.observation_space.n,
        alpha=0.5, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01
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
    
    fig = plt.figure(figsize=(16, 7))
    fig.canvas.manager.set_window_title('Live Q-Learning Visualizer')
    
    import matplotlib.gridspec as gridspec
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.5])
    ax_env = plt.subplot(gs[0])
    ax_q = plt.subplot(gs[1])
    
    fig.suptitle("Entraînement Q-Learning Graphique", fontsize=18, fontweight='bold', color='yellow')
    
    actions = ["Sud", "Nord", "Est", "Ouest", "Prendre", "Déposer"]
    
    # Init
    state, _ = env.reset()
    draw_env(ax_env, state, env, 0, 0, 0, 0, None, actions)
    
    im = ax_q.imshow(agent.q_table, aspect='auto', cmap='coolwarm', origin='upper', vmin=-15, vmax=20, interpolation='nearest')
    ax_q.set_title("Q-Table (500 états x 6 actions)", pad=30)
    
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
    
    highlight_rect = patches.Rectangle((-0.5, state - 0.5), len(actions), 1, fill=False, edgecolor='yellow', linewidth=3, alpha=0.8)
    ax_q.add_patch(highlight_rect)
    
    plt.tight_layout()
    plt.show(block=False)
    
    episodes = 20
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
            
            draw_env(ax_env, next_state, env, ep, episodes, steps, total_reward, action, actions)
            im.set_data(agent.q_table)
            highlight_rect.set_y(next_state - 0.5)
            plt.pause(0.2)
            
            state = next_state
            
            if not plt.fignum_exists(fig.number):
                print("Fenêtre fermée par l'utilisateur.")
                env.close()
                return
                
        agent.on_episode_end(ep)
        
    print("Démonstration terminée ! Laissez la fenêtre ouverte.")
    plt.ioff()
    plt.show()
    env.close()

if __name__ == "__main__":
    main()
