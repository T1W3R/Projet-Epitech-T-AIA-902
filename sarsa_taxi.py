import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from save_results import save_experiment_results
from plots import save_training_plots


def epsilon_greedy(Q, state, epsilon):

    if np.random.uniform(0, 1) < epsilon:
        return np.random.randint(Q.shape[1])
    else:
        return np.argmax(Q[state])


def sarsa_taxi(
    episodes=5000,
    alpha=0.1,
    gamma=0.99,
    epsilon=1.0,
    epsilon_decay=0.995,
    epsilon_min=0.01,
    render=False,
    env_name="Taxi-v3",
):

    env = gym.make(env_name, render_mode="human" if render else None)

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    Q = np.zeros((n_states, n_actions))

    rewards = []
    steps_per_episode = []

    for episode in range(episodes):

        state, _ = env.reset()

        action = epsilon_greedy(Q, state, epsilon)

        total_reward = 0
        steps = 0

        done = False

        while not done:

            if render:
                env.render()

            next_state, reward, terminated, truncated, _ = env.step(action)

            next_action = epsilon_greedy(Q, next_state, epsilon)

            # update SARSA
            Q[state, action] += alpha * (
                reward
                + gamma * Q[next_state, next_action]
                - Q[state, action]
            )

            state = next_state
            action = next_action

            total_reward += reward
            steps += 1

            done = terminated or truncated

        rewards.append(total_reward)
        steps_per_episode.append(steps)

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    # Sauvegarde des résultats (comme pour Q-learning / brute force)
    max_steps_meta = 200  # limite théorique d'un épisode Taxi-v3
    # Stats sur les 100 derniers épisodes
    last_steps = steps_per_episode[-100:] if len(steps_per_episode) >= 100 else steps_per_episode
    last_rewards = rewards[-100:] if len(rewards) >= 100 else rewards

    save_experiment_results(
        algorithm="sarsa",
        nb_episodes=episodes,
        max_steps=max_steps_meta,
        total_steps=steps_per_episode,
        total_rewards=rewards,
        extra={
            "alpha": alpha,
            "gamma": gamma,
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

    save_training_plots(steps_per_episode, rewards, "sarsa")

    # Résumé terminal
    print("\n===== RÉSULTATS SARSA =====")
    print("Episodes :", episodes)
    if steps_per_episode:
        print("Steps moyens pour finir le jeu :", np.mean(steps_per_episode))
    if rewards:
        print("Reward moyenne :", np.mean(rewards))
    if last_steps:
        print("Steps moyens (100 derniers épisodes) :", np.mean(last_steps))
    if last_rewards:
        print("Reward moyenne (100 derniers épisodes) :", np.mean(last_rewards))

    env.close()

    return Q, rewards, steps_per_episode