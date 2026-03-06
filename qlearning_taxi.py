import numpy as np

from qlearning_core import run_q_learning
from save_results import save_experiment_results
from plots import save_training_plots

def q_learning_taxi(
    nb_episodes=5000,
    max_steps=200,
    learning_rate=0.1,
    gamma=0.95,
    epsilon=1.0,
    epsilon_decay=0.999,
    epsilon_min=0.01,
    render=False,
):
    q_table, total_steps, total_rewards = run_q_learning(
        nb_episodes=nb_episodes,
        max_steps=max_steps,
        learning_rate=learning_rate,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        render=render,
    )

    # Stats sur les 100 derniers épisodes
    last_steps = total_steps[-100:] if len(total_steps) >= 100 else total_steps
    last_rewards = total_rewards[-100:] if len(total_rewards) >= 100 else total_rewards

    save_experiment_results(
        algorithm="qlearning",
        nb_episodes=nb_episodes,
        max_steps=max_steps,
        total_steps=total_steps,
        total_rewards=total_rewards,
        extra={
            "learning_rate": learning_rate,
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

    save_training_plots(total_steps, total_rewards, "qlearning")

    # Résumé terminal
    print("\n===== RÉSULTATS Q-LEARNING =====")
    print("Episodes :", nb_episodes)
    if total_steps:
        print("Steps moyens pour finir le jeu :", np.mean(total_steps))
    if total_rewards:
        print("Reward moyenne :", np.mean(total_rewards))
    if last_steps:
        print("Steps moyens (100 derniers épisodes) :", np.mean(last_steps))
    if last_rewards:
        print("Reward moyenne (100 derniers épisodes) :", np.mean(last_rewards))

    return q_table, total_steps, total_rewards