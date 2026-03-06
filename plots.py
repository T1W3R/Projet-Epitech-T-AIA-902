import os
import matplotlib.pyplot as plt
import numpy as np


def save_training_plots(total_steps, total_rewards, algorithm, results_dir="results"):

    plot_dir = os.path.join(results_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    episodes = np.arange(len(total_steps))

    # ----------------------
    # Graphique Steps
    # ----------------------

    plt.figure()

    plt.plot(episodes, total_steps)

    plt.title(f"{algorithm} - Steps per episode")
    plt.xlabel("Episode")
    plt.ylabel("Steps")

    steps_path = os.path.join(plot_dir, f"{algorithm}_steps.png")

    plt.savefig(steps_path)

    plt.close()

    # ----------------------
    # Graphique Rewards
    # ----------------------

    plt.figure()

    plt.plot(episodes, total_rewards)

    plt.title(f"{algorithm} - Reward per episode")
    plt.xlabel("Episode")
    plt.ylabel("Reward")

    rewards_path = os.path.join(plot_dir, f"{algorithm}_rewards.png")

    plt.savefig(rewards_path)

    plt.close()

    print("Graphs saved in:", plot_dir)