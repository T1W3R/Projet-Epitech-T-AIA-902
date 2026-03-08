import os
import sys
import numpy as np
import matplotlib
matplotlib.use('TkAgg') # Use Tkinter for live GUI
import matplotlib.pyplot as plt
import gymnasium as gym
import matplotlib.patches as patches
import torch

# Permet d'importer le projet peu importe d'où l'on lance le script
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent
from src.multi_passenger.core.environment import TaxiEnvironmentSimulator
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

    taxi_row, taxi_col, p1_loc, p1_dest, p2_loc, p2_dest = env.env.decode(state)

    for r in range(5):
        for c in range(5):
            rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, linewidth=1, edgecolor='#444444', facecolor='#1e1e1e')
            ax.add_patch(rect)

    desc = env.env.desc.tolist()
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

    # Passenger 1 destination
    if p1_loc != 5: # if not delivered
        dr, dc = locs[p1_dest]
        dest_marker = patches.Circle((dc, dr), 0.35, color='#ff00ff', zorder=2, alpha=0.3)
        ax.add_patch(dest_marker)
        ax.text(dc, dr+0.3, 'Dest.1', color='#ff00ff', ha='center', va='center', fontsize=9, fontweight='bold')

    # Passenger 2 destination
    if p2_loc != 5: # if not delivered
        dr2, dc2 = locs[p2_dest]
        dest2_marker = patches.Circle((dc2, dr2), 0.35, color='#ff8800', zorder=2, alpha=0.3)
        ax.add_patch(dest2_marker)
        ax.text(dc2, dr2+0.1, 'Dest.2', color='#ff8800', ha='center', va='center', fontsize=9, fontweight='bold')

    # Passenger 1
    if p1_loc < 4:
        pr, pc = locs[p1_loc]
        pass_marker = patches.Circle((pc-0.25, pr+0.25), 0.15, color='#00ffff', zorder=3)
        ax.add_patch(pass_marker)
        ax.text(pc-0.25, pr+0.25, 'P1', color='black', ha='center', va='center', fontsize=8, fontweight='bold', zorder=4)

    # Passenger 2
    if p2_loc < 4:
        pr2, pc2 = locs[p2_loc]
        pass2_marker = patches.Circle((pc2-0.25, pr2-0.25), 0.15, color='#ffff00', zorder=3)
        ax.add_patch(pass2_marker)
        ax.text(pc2-0.25, pr2-0.25, 'P2', color='black', ha='center', va='center', fontsize=8, fontweight='bold', zorder=4)

    # Taxi
    taxi_p1 = (p1_loc == 4)
    taxi_p2 = (p2_loc == 4)
    
    if taxi_p1 and taxi_p2:
        taxi_color = '#00ff00'
        taxi_icon = 'Taxi(2)'
    elif taxi_p1 or taxi_p2:
        taxi_color = '#55ff55'
        taxi_icon = 'Taxi(1)'
    else:
        taxi_color = '#ffaa00'
        taxi_icon = 'Taxi'
        
    taxi_rect = patches.Rectangle((taxi_col-0.25, taxi_row-0.25), 0.5, 0.5, facecolor=taxi_color, edgecolor='white', linewidth=2, zorder=5)
    ax.add_patch(taxi_rect)
    ax.text(taxi_col, taxi_row, taxi_icon, color='black', ha='center', va='center', fontsize=8, fontweight='bold', zorder=6)

    header = f"Épisode : {ep+1} / {episodes}  |  Étape : {steps}  |  Récompense : {total_reward}"
    action_text = f"Dernière action reçue du Modele : {actions[action] if action is not None else 'Initialisation'}"
    ax.text(2, -1.2, header + "\n" + action_text, color='white', ha='center', va='center', 
            fontsize=13, family='monospace', bbox=dict(facecolor='#222222', alpha=0.8, edgecolor='cyan', boxstyle='round,pad=0.5'))


def draw_nn(ax, q_values, actions, chosen_action, is_random):
    """
    Dessine un schéma de Réseau de Neurones pour les prédictions
    """
    ax.clear()
    ax.set_title("Réseau de Neurones DQN (Prédictions)", fontsize=16, color='cyan', pad=15)
    ax.set_facecolor('#1e1e1e')
    ax.axis('off')
    
    # Coordonnées des couches
    layer_x = [0.1, 0.5, 0.9]
    in_y = [0.5]
    hid_y = [0.2, 0.4, 0.6, 0.8]
    # L'action 0 en haut, l'action 5 en bas, donc on inverse le linspace
    out_y = np.linspace(0.9, 0.1, 6)
    
    # ---  Lignes de connexions ---
    # Input -> Hidden
    for iy in in_y:
        for hy in hid_y:
            ax.plot([layer_x[0], layer_x[1]], [iy, hy], color='#555555', zorder=1, linewidth=1)
            
    # Hidden -> Output
    for hy in hid_y:
        for i, oy in enumerate(out_y):
            # Si c'est l'action choisie, la ligne s'illumine
            color = '#ffff00' if i == chosen_action and not is_random else '#333333'
            linewidth = 2.5 if i == chosen_action and not is_random else 1
            alpha = 1.0 if (i == chosen_action and not is_random) else 0.4
            ax.plot([layer_x[1], layer_x[2]], [hy, oy], color=color, zorder=1, linewidth=linewidth, alpha=alpha)
            
    # --- Noeuds ---
    # Input
    ax.scatter(layer_x[0], in_y[0], s=800, color='#4444ff', zorder=2, edgecolors='white', linewidth=2)
    ax.text(layer_x[0] - 0.05, in_y[0], "État du\nTaxi", color='white', ha='right', va='center', fontsize=12, fontweight='bold')
    
    # Hidden
    for hy in hid_y:
        ax.scatter(layer_x[1], hy, s=500, color='#8888ff', zorder=2, edgecolors='white', linewidth=2)
        
    # Output
    for i, oy in enumerate(out_y):
        color = '#00ff00' if i == chosen_action else '#5555ff'
        edgecolor = 'yellow' if i == chosen_action else 'white'
        size = 800 if i == chosen_action else 500
        
        ax.scatter(layer_x[2], oy, s=size, color=color, zorder=2, edgecolors=edgecolor, linewidth=2)
        
        # Etiquette de l'action + valeur Q
        label = f"{actions[i]} ({q_values[i]:.2f})"
        text_color = '#00ff00' if i == chosen_action else 'white'
        fontweight = 'bold' if i == chosen_action else 'normal'
        ax.text(layer_x[2] + 0.05, oy, label, color=text_color, ha='left', va='center', fontsize=12, fontweight=fontweight)
        
    # Avertissement d'état aléatoire
    if is_random:
        ax.text(0.5, 1.1, "⚠️ ACTION AU HASARD (Exploration) ⚠️", color='#ff5555', ha='center', va='center', fontweight='bold', fontsize=14)
    else:
        ax.text(0.5, 1.1, "✅ ACTION PRÉDITE (Exploitation) ✅", color='#00ff00', ha='center', va='center', fontweight='bold', fontsize=14)
        
    ax.set_xlim(-0.1, 1.3)
    ax.set_ylim(-0.1, 1.25)
        

def draw_buffer(ax, current_size, max_size, batch_size):
    """
    Affiche la jauge de l'Experience Replay (les données stockées pour l'entraînement)
    """
    ax.clear()
    ax.set_xlim(0, max_size)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Fond sombre
    rect_bg = patches.Rectangle((0, 0.2), max_size, 0.6, color='#333333')
    ax.add_patch(rect_bg)
    
    # Jauge de remplissage dynamique
    fill_color = '#00ff00' if current_size >= batch_size else '#ffaa00'
    rect_fill = patches.Rectangle((0, 0.2), current_size, 0.6, color=fill_color)
    ax.add_patch(rect_fill)
    
    # Ligne de la "Batch Size"
    ax.axvline(x=batch_size, color='yellow', linestyle='--', linewidth=3)
    ax.text(batch_size, 0.05, f'Batch Size ({batch_size})', color='yellow', ha='center', fontsize=12)
    
    percentage = (current_size / max_size) * 100
    texte = f"Mémoire : Experience Replay Buffer [{current_size} / {max_size} souvenirs collectés] ({percentage:.1f}%)"
    if current_size < batch_size:
        texte += "  En attente pour l'entraînement..."
    else:
        texte += "  Prêt pour la Backpropagation !"
        
    ax.text(max_size / 2, 0.5, texte, color='white', ha='center', va='center', fontsize=14, fontweight='bold')


def draw_backpropagation(ax_nn, ax_buffer, agent, batch_size):
    """
    Illustre visuellement la phase de Backpropagation !
    On dessine des rayons rouges et on fige temporairement l'animation pour expliquer le processus d'apprentissage.
    """
    # 1. On montre que le Buffer est en train d'être échantillonné
    ax_buffer.clear()
    ax_buffer.set_xlim(0, agent.memory.maxlen)
    ax_buffer.set_ylim(0, 1)
    ax_buffer.axis('off')
    
    rect_bg = patches.Rectangle((0, 0.2), agent.memory.maxlen, 0.6, color='#333333')
    ax_buffer.add_patch(rect_bg)
    rect_fill = patches.Rectangle((0, 0.2), len(agent.memory), 0.6, color='#00ff00')
    ax_buffer.add_patch(rect_fill)
    
    # On dessine 64 petites barres blanches clignotantes aléatoires pour simuler le "Mini-Batch" pioché
    sampled_indices = np.random.randint(0, len(agent.memory), size=batch_size)
    for idx in sampled_indices:
        ax_buffer.axvline(x=idx, color='white', linewidth=2, ymin=0.2, ymax=0.8)
        
    ax_buffer.text(agent.memory.maxlen / 2, 0.5, f"🔥 EXTRACTION D'UN MINI-BATCH DE {batch_size} SOUVENIRS AU HASARD ! 🔥", color='white', ha='center', va='center', fontsize=15, fontweight='bold', bbox=dict(facecolor='red', alpha=0.9))

    # 2. On dessine la Backpropagation sur le Réseau de neurones
    ax_nn.clear()
    ax_nn.set_title("🔥 PHASE D'APPRENTISSAGE (BACKPROPAGATION) 🔥", fontsize=18, color='red', pad=15, fontweight='bold')
    ax_nn.set_facecolor('#330000') # Fond légèrement rouge pour l'alerte
    ax_nn.axis('off')
    
    layer_x = [0.1, 0.5, 0.9]
    in_y = [0.5]
    hid_y = [0.2, 0.4, 0.6, 0.8]
    out_y = np.linspace(0.9, 0.1, 6)
    
    # On dessine toutes les connexions en ROUGE qui vont de DROITE À GAUCHE (Retro-Propagation)
    # Output -> Hidden
    for oy in out_y:
        for hy in hid_y:
            # Epaisseur aléatoire pour simuler l'ajustement des poids
            ew = np.random.uniform(1, 4)
            ax_nn.plot([layer_x[2], layer_x[1]], [oy, hy], color='#ff4444', zorder=1, linewidth=ew, alpha=0.7)
            
    # Hidden -> Input
    for hy in hid_y:
        for iy in in_y:
            ew = np.random.uniform(2, 6)
            ax_nn.plot([layer_x[1], layer_x[0]], [hy, iy], color='#ff4444', zorder=1, linewidth=ew, alpha=0.9)
            
    # Noeuds
    ax_nn.scatter(layer_x[0], in_y[0], s=800, color='red', zorder=2, edgecolors='white', linewidth=2)
    for hy in hid_y:
        ax_nn.scatter(layer_x[1], hy, s=500, color='red', zorder=2, edgecolors='white', linewidth=2)
    for oy in out_y:
        ax_nn.scatter(layer_x[2], oy, s=800, color='red', zorder=2, edgecolors='white', linewidth=2)
        
    ax_nn.text(0.5, 0.9, "Calcul de l'Erreur (Loss MSE)\net ajustement des Poids...", color='white', ha='center', va='center', transform=ax_nn.transAxes, fontweight='bold', fontsize=14, bbox=dict(facecolor='black', alpha=0.8))
    
    ax_nn.set_xlim(-0.1, 1.3)
    ax_nn.set_ylim(-0.1, 1.25)
    
    plt.pause(2.0) # On fige VRAIMENT l'écran pour que le spectateur réalise l'entraînement !

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", type=int, default=0, help="Nombre d'épisodes à pré-entraîner silencieusement avant l'affichage")
    args = parser.parse_args()

    print("Initialisation de l'environnement visuel 2D pour DQN...")
    env = TaxiEnvironmentSimulator()
    
    agent = DQNAgent(
        action_space_size=env.action_space_size,
        state_space_size=env.state_space_size,
        lr=1e-3, gamma=0.99, epsilon=1.0, epsilon_decay=0.999, epsilon_min=0.01,
        batch_size=64, memory_size=10000, target_update=10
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
            
            # Barre de progression
            if (ep + 1) % max(1, args.skip // 20) == 0 or (ep + 1) == args.skip:
                progress = int(20 * (ep + 1) / args.skip)
                sys.stdout.write(f"\r[{'=' * progress}{' ' * (20 - progress)}] {ep + 1}/{args.skip}")
                sys.stdout.flush()
                
        print("\nPré-entraînement terminé ! Lancement de l'affichage en direct...")
    
    print("Création de la fenêtre graphique Tkinter...")
    plt.ion()
    plt.style.use('dark_background')
    
    fig = plt.figure(figsize=(16, 9))
    fig.canvas.manager.set_window_title('Live Deep Q-Network Visualizer')
    
    import matplotlib.gridspec as gridspec
    # Grille à 3 cases : En haut (Taxi | Réseau), En bas (Replay Buffer)
    gs = gridspec.GridSpec(2, 2, height_ratios=[4, 1], width_ratios=[1, 1.2])
    
    ax_env = plt.subplot(gs[0, 0])
    ax_nn = plt.subplot(gs[0, 1])
    ax_buffer = plt.subplot(gs[1, :])
    
    # Titre général plus haut avec moins de padding pour le graphique en dessous
    fig.suptitle("Entraînement Deep Q-Network (DQN) en direct", fontsize=20, fontweight='bold', color='yellow')
    
    actions = ["Sud", "Nord", "Est", "Ouest", "Prendre", "Déposer"]
    
    # On laisse 8% de marge en haut pour le suptitle afin qu'il ne touche plus les autres titres
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.show(block=False)
    
    episodes = 50
    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        truncated = False
        steps = 0
        total_reward = 0
        
        # Dessiner le premier frame
        draw_env(ax_env, state, env, ep, episodes, steps, total_reward, None, actions)
        
        # Compteur pour déclencher l'animation de backprop après le remplissage d'un batch entier
        backprop_steps = 0
        
        while not (done or truncated) and steps < 200:
            
            # 1. On interroge le réseau pour visualiser ses poids AVANT l'action
            with torch.no_grad():
                state_tensor = torch.tensor([state], dtype=torch.long, device=agent.device)
                q_values_tensor = agent.policy_net(state_tensor).squeeze()
                q_values = q_values_tensor.cpu().numpy()
                
            # Mode exploration vs exploitation factice pour le visuel
            is_random = False
            if np.random.rand() < agent.epsilon:
                action = np.random.randint(env.action_space.n)
                is_random = True
            else:
                action = np.argmax(q_values)
                
            draw_nn(ax_nn, q_values, actions, action, is_random)
            
            # Petite pause pour voir le réseau "réfléchir"
            plt.pause(0.1)
            
            # 2. Le vrai DQN interagit
            next_state, reward, done, truncated, _ = env.step(action)
            # On stocke l'info dans la mémoire (et backpropagation éventuelle derrière)
            agent.update(state, action, reward, next_state, done)
            
            total_reward += reward
            steps += 1
            backprop_steps += 1
            
            # 3. Mise à jour des Vues (Taxi bouge, jauge se remplit)
            draw_env(ax_env, next_state, env, ep, episodes, steps, total_reward, action, actions)
            draw_buffer(ax_buffer, len(agent.memory), agent.memory.maxlen, agent.batch_size)
            
            # On déclenche la super animation visuelle
            if len(agent.memory) >= agent.batch_size and backprop_steps >= agent.batch_size:
                draw_backpropagation(ax_nn, ax_buffer, agent, agent.batch_size)
                backprop_steps = 0 # On remet le compteur à zero
                # Redessiner le buffer et le NN à leur état normal après l'animation
                draw_buffer(ax_buffer, len(agent.memory), agent.memory.maxlen, agent.batch_size)
            
            state = next_state
            
            if not plt.fignum_exists(fig.number):
                print("Fenêtre fermée par l'utilisateur.")
                env.close()
                return
            
            # Deuxième pause pour voir le résultat de l'action
            plt.pause(0.1)
                
        agent.on_episode_end(ep)
        
    print("Démonstration terminée ! Laissez la fenêtre ouverte.")
    plt.ioff()
    plt.show()
    env.close()

if __name__ == "__main__":
    main()
