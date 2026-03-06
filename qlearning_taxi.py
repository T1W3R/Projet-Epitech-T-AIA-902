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
        },
    )

    save_training_plots(total_steps, total_rewards, "qlearning")

    return q_table, total_steps, total_rewards