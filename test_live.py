from qlearning_core import run_q_learning_live


def main():
    run_q_learning_live(
        nb_episodes=1,
        max_steps=200,
        learning_rate=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_decay=0.999,
        epsilon_min=0.01,
        env_name="Taxi-v3",
    )


if __name__ == "__main__":
    main()

