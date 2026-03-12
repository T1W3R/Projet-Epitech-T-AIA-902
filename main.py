import argparse
from deed_q_learning_taxi import dqn_taxi
from qlearning_taxi import q_learning_taxi
from taxi_bruteforce import brute_force_taxi
from sarsa_taxi import sarsa_taxi
from monte_carlo_taxi import monte_carlo_taxi

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algo",
        choices=["qlearning", "sarsa", "bruteforce", "dqn", "montecarlo"],
        default="qlearning",
    )
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    if args.algo == "qlearning":
        q_learning_taxi(nb_episodes=args.episodes, render=args.render)
    elif args.algo == "sarsa":
        sarsa_taxi(episodes=args.episodes, render=args.render)
    elif args.algo == "dqn":
        dqn_taxi(nb_episodes=args.episodes, render=args.render)
    elif args.algo == "montecarlo":
        monte_carlo_taxi(episodes=args.episodes, render=args.render)
    else:
        brute_force_taxi(nb_episodes=args.episodes)


if __name__ == "__main__":
    main()