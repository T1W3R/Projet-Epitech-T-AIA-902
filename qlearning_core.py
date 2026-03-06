# Q LEARNING :
# Utilisation d'une Q table

# Q(s,a) = Q(s,a) + α [ r + γ max(Q(s',a')) - Q(s,a) ]
#α = learning rate
#γ = discount factor
#r = reward
#s' = nouvel état

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


def run_q_learning(
    nb_episodes=5000, #Recommandation entre 5000 et 10000
    max_steps=200,
    learning_rate=0.1, #Vitesse d'apprentissage (Q = Q + α * (nouvelle_information)  -> 0.01	apprentissage lent, 0.1	stable, 0.5	instable)
    gamma=0.95, #discount factor
    epsilon=1.0,
    epsilon_decay=0.999,
    epsilon_min=0.01,
    render=False,
    env_name="Taxi-v3",
):
    """
    Implémentation simple du Q-Learning pour Taxi-v3
    Exécute la boucle Q-learning et retourne (q_table, total_steps, total_rewards).
    """

    #env = gym.make("Taxi-v3")
    #env = gym.make("Taxi-v3", render_mode="human")
    env = gym.make(env_name, render_mode="human" if render else None)

    
    # Nombre d'états possibles
    state_size = env.observation_space.n

    # Nombre d'actions possibles
    action_size = env.action_space.n

    # Création de la Q-table
    q_table = np.zeros((state_size, action_size))

    total_rewards = []
    total_steps = []

    for episode in range(nb_episodes):


        state, info = env.reset()

        reward_episode = 0

        for step in range(max_steps):

            # Exploration vs exploitation
            if np.random.rand() < epsilon:

                # action aléatoire
                action = env.action_space.sample()

            else:

                # meilleure action connue
                action = np.argmax(q_table[state])

            next_state, reward, terminated, truncated, info = env.step(action)
             
            if render:
                #affichage de la step
                env.render()

            # Calcul de la meilleure action future
            best_next_action = np.max(q_table[next_state])

            # Mise à jour Q-learning
            q_table[state, action] = q_table[state, action] + learning_rate * (
                reward + gamma * best_next_action - q_table[state, action]
            )

            state = next_state
            reward_episode += reward

            if terminated or truncated:

                total_steps.append(step + 1)
                break

        total_rewards.append(reward_episode)

        # Réduction progressive de l'exploration
        epsilon = max(epsilon * epsilon_decay, epsilon_min)

    env.close()

    return q_table, total_steps, total_rewards


def run_q_learning_live(
    nb_episodes=500,
    max_steps=200,
    learning_rate=0.1,
    gamma=0.95,
    epsilon=1.0,
    epsilon_decay=0.999,
    epsilon_min=0.01,
    env_name="Taxi-v3",
):
    """
    Variante de Q-learning avec visualisation temps réel :
    - render Taxi à chaque step (via Gymnasium, mode human)
    - affichage dynamique de la Q-table
    - suivi d'epsilon et du reward par épisode
    """

    env = gym.make(env_name, render_mode="human")

    state_size = env.observation_space.n
    action_size = env.action_space.n
    q_table = np.zeros((state_size, action_size))

    rewards_per_episode = []
    epsilons = []

    # Configuration des graphiques interactifs
    plt.ion()
    fig, (ax_q, ax_eps, ax_rew) = plt.subplots(1, 3, figsize=(15, 4))

    # Q-table : actions en lignes, états en colonnes
    im_q = ax_q.imshow(q_table.T, aspect="auto", cmap="viridis")
    ax_q.set_title("Q-table (actions vs états)")
    ax_q.set_xlabel("état")
    ax_q.set_ylabel("action")
    fig.colorbar(im_q, ax=ax_q)

    # Courbe epsilon
    line_eps, = ax_eps.plot([], [], label="epsilon")
    ax_eps.set_title("Évolution d'epsilon")
    ax_eps.set_xlabel("épisode")
    ax_eps.set_ylabel("epsilon")
    ax_eps.set_ylim(0, 1.05)
    ax_eps.legend()

    # Courbe rewards
    line_rew, = ax_rew.plot([], [], label="reward")
    ax_rew.set_title("Reward par épisode")
    ax_rew.set_xlabel("épisode")
    ax_rew.set_ylabel("reward")
    ax_rew.legend()

    fig.tight_layout()
    # Affichage non bloquant de la fenêtre de graphes
    plt.show(block=False)

    for episode in range(nb_episodes):
        state, info = env.reset()
        episode_reward = 0

        for step in range(max_steps):
            # Render Taxi à chaque step
            env.render()

            # Politique epsilon-greedy
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            next_state, reward, terminated, truncated, info = env.step(action)

            # Mise à jour Q-learning
            best_next_action = np.max(q_table[next_state])
            q_table[state, action] = q_table[state, action] + learning_rate * (
                reward + gamma * best_next_action - q_table[state, action]
            )

            state = next_state
            episode_reward += reward

            # --- Mise à jour de la Q-table en temps réel (à chaque step) ---
            im_q.set_data(q_table.T)
            im_q.set_clim(vmin=np.min(q_table), vmax=np.max(q_table))
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(0.001)

            if terminated or truncated:
                break

        rewards_per_episode.append(episode_reward)
        epsilons.append(epsilon)
        epsilon = max(epsilon * epsilon_decay, epsilon_min)

        # Mise à jour des courbes epsilon / reward après chaque épisode
        x = np.arange(len(epsilons))
        line_eps.set_data(x, epsilons)
        ax_eps.set_xlim(0, max(1, len(epsilons)))

        line_rew.set_data(x, rewards_per_episode)
        ax_rew.set_xlim(0, max(1, len(rewards_per_episode)))

    env.close()
    plt.ioff()
    return q_table, rewards_per_episode, epsilons