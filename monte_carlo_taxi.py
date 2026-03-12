import gymnasium as gym
import numpy as np

from save_results import save_experiment_results
from plots import save_training_plots


def epsilon_greedy(Q, state, epsilon):
    """
    Politique epsilon-greedy tabulaire:
    - avec probabilité epsilon: action aléatoire
    - sinon: argmax_a Q[state, a]
    """
    n_actions = Q.shape[1]
    if np.random.rand() < epsilon:
        return np.random.randint(n_actions)
    return int(np.argmax(Q[state]))


def monte_carlo_taxi(
    episodes: int = 5000,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.999,
    render: bool = False,
    env_name: str = "Taxi-v3",
):
    """
    Contrôle Monte Carlo on-policy (première visite) pour Taxi-v3.

    Idée:
    - On génère des épisodes complets en suivant une politique epsilon-greedy basée sur Q.
    - À la fin de chaque épisode, on calcule le retour G_t pour chaque (state, action).
    - Pour la première visite de (state, action) dans l'épisode, on met à jour Q vers la moyenne des retours.
    """

    env = gym.make(env_name, render_mode="human" if render else None)

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    # Q-table initialisée à 0
    Q = np.zeros((n_states, n_actions), dtype=np.float32)

    # Somme des retours et nombre de visites pour faire une moyenne incrémentale
    returns_sum = np.zeros_like(Q, dtype=np.float32)
    returns_count = np.zeros_like(Q, dtype=np.float32)

    epsilon = epsilon_start

    rewards_per_episode = []
    steps_per_episode = []

    for ep in range(episodes):
        state, _ = env.reset()

        episode_states = []
        episode_actions = []
        episode_rewards = []

        done = False
        steps = 0

        while not done:
            if render:
                env.render()

            action = epsilon_greedy(Q, state, epsilon)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            episode_states.append(state)
            episode_actions.append(action)
            episode_rewards.append(reward)

            state = next_state
            steps += 1

        # Fin d'épisode: calcul des retours Monte Carlo (G_t)
        G = 0.0
        visited = set()  # pour première visite (state, action)

        # On parcourt l'épisode à l'envers pour accumuler les rewards
        for t in reversed(range(len(episode_rewards))):
            s_t = episode_states[t]
            a_t = episode_actions[t]
            r_t = episode_rewards[t]

            G = gamma * G + r_t

            if (s_t, a_t) not in visited:
                visited.add((s_t, a_t))

                returns_sum[s_t, a_t] += G
                returns_count[s_t, a_t] += 1.0

                # Moyenne incrémentale
                Q[s_t, a_t] = returns_sum[s_t, a_t] / returns_count[s_t, a_t]

        total_reward = sum(episode_rewards)
        rewards_per_episode.append(total_reward)
        steps_per_episode.append(steps)

        # Mise à jour epsilon (on-policy epsilon-greedy de plus en plus déterministe)
        epsilon = max(epsilon * epsilon_decay, epsilon_end)

    env.close()

    # Stats sur les 100 derniers épisodes
    last_steps = steps_per_episode[-100:] if len(steps_per_episode) >= 100 else steps_per_episode
    last_rewards = rewards_per_episode[-100:] if len(rewards_per_episode) >= 100 else rewards_per_episode

    # Sauvegarde des résultats
    max_steps_meta = 200  # borne "théorique" d'un épisode Taxi-v3
    save_experiment_results(
        algorithm="montecarlo",
        nb_episodes=episodes,
        max_steps=max_steps_meta,
        total_steps=steps_per_episode,
        total_rewards=rewards_per_episode,
        extra={
            "gamma": gamma,
            "epsilon_start": epsilon_start,
            "epsilon_end": epsilon_end,
            "epsilon_decay": epsilon_decay,
            "last_100": {
                "episodes": len(last_steps),
                "mean_steps": float(np.mean(last_steps)) if last_steps else None,
                "std_steps": float(np.std(last_steps)) if last_steps else None,
                "mean_reward": float(np.mean(last_rewards)) if last_rewards else None,
                "std_reward": float(np.std(last_rewards)) if last_rewards else None,
            },
        },
    )

    save_training_plots(steps_per_episode, rewards_per_episode, "montecarlo")

    # Résumé terminal
    print("\n===== RÉSULTATS MONTE CARLO =====")
    print("Episodes :", episodes)
    if steps_per_episode:
        print("Steps moyens pour finir le jeu :", np.mean(steps_per_episode))
    if rewards_per_episode:
        print("Reward moyenne :", np.mean(rewards_per_episode))
    if last_steps:
        print("Steps moyens (100 derniers épisodes) :", np.mean(last_steps))
    if last_rewards:
        print("Reward moyenne (100 derniers épisodes) :", np.mean(last_rewards))

    return Q, rewards_per_episode, steps_per_episode


if __name__ == "__main__":
    monte_carlo_taxi(episodes=5000)

