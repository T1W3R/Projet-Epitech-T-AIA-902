import gymnasium as gym
import numpy as np
import os
import csv
import json
from datetime import datetime, UTC

from plots import save_training_plots

from save_results import save_experiment_results



def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# def save_experiment_results(  algorithm,
#     nb_episodes,
#     max_steps,
#     total_steps,
#     total_rewards,
#     results_dir="results",
#     results_file="results_summary.csv",
#     extra=None):
#     _ensure_dir(results_dir)
#     timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")    
#     exp_id = f"{algorithm}_{timestamp}"
#     summary = {
#             "id": exp_id,
#             "timestamp": timestamp,
#             "algorithm": algorithm,
#             "nb_episodes": nb_episodes,
#             "max_steps": max_steps,
#             "episodes_finished": len(total_steps),

#             # Statistiques sur le nombre d'étapes
#             "mean_steps": float(np.mean(total_steps)) if total_steps else None,
#             "std_steps": float(np.std(total_steps)) if total_steps else None,
#             "min_steps": int(np.min(total_steps)) if total_steps else None,
#             "max_steps_episode": int(np.max(total_steps)) if total_steps else None,

#             # Statistiques sur les récompenses
#             "mean_reward": float(np.mean(total_rewards)) if total_rewards else None,
#             "std_reward": float(np.std(total_rewards)) if total_rewards else None,
#             "min_reward": float(np.min(total_rewards)) if total_rewards else None,
#             "max_reward": float(np.max(total_rewards)) if total_rewards else None,
#          }
#     if extra:
#         summary.update(extra)

#     # Append summary CSV (creates header if absent)
#     csv_path = os.path.join(results_dir, results_file)
#     write_header = not os.path.exists(csv_path)
#     with open(csv_path, "a", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
#         if write_header:
#             writer.writeheader()
#         writer.writerow(summary)

#     # Save full per-episode data as JSON
#     full_path = os.path.join(results_dir, f"{exp_id}_full.json")
#     with open(full_path, "w") as f:
#         json.dump({"summary": summary, "steps": total_steps, "rewards": total_rewards}, f, indent=2)

#     return csv_path, full_path


def brute_force_taxi(nb_episodes=1000, max_steps=500):
    """
    Algorithme naïf :
    l'agent choisit une action aléatoire à chaque étape.
    """

    # Création de l'environnement du jeu
    env = gym.make("Taxi-v3")

    # Liste de stockage des récompenses
    total_rewards = []

    # Liste de stockage du nombre d'étapes nécessaires pour terminer chaque épisode
    total_steps = []

    for episode in range(nb_episodes):

        # reset de l'environnement dans un état initial
            # state représente la position actuelle du taxi
            # info contient des informations supplémentaires
        state, info = env.reset()

        # variable de stockage de la récompense totale d'un épisode
        reward_episode = 0

        # Pour chaque step de l'épisode : 
        for step in range(max_steps):

            # 6 actions possibles :
            #
            # 0 = south (descendre)
            # 1 = north (monter)
            # 2 = east (droite)
            # 3 = west (gauche)
            # 4 = pickup (prendre passager)
            # 5 = dropoff (déposer passager)

            # action aléatoire parmi les 6 possibles (sample() = tire une action aléatoire)
            action = env.action_space.sample()

            #env.step(action) = exécute l'action dans l'environnement et renvoie:
            # next_state :
            # nouvel état après l'action

            # reward :
            # récompense donnée par l'environnement

            # terminated :
            # True si la mission est terminée

            # truncated :
            # True si l'épisode est arrêté par une limite (ex: trop d'étapes)

            # info :
            # informations supplémentaires
            next_state, reward, terminated, truncated, info = env.step(action)

            # Accumulation des récompenses de l'épisode
            reward_episode += reward

            #L'état courant devient le nouvel état 
            state = next_state

            if terminated or truncated:
                total_steps.append(step + 1)
                break

        total_rewards.append(reward_episode)

    #Fermeture de l'environnement
    env.close()

    print("\n===== RESULTATS BRUTE FORCE =====")
    print("Episodes :", nb_episodes)
    print("Steps moyens pour finir le jeu :", np.mean(total_steps))
    print("Reward moyen :", np.mean(total_rewards))

    # Stats sur les 100 derniers épisodes
    last_steps = total_steps[-100:] if len(total_steps) >= 100 else total_steps
    last_rewards = total_rewards[-100:] if len(total_rewards) >= 100 else total_rewards
    if last_steps:
        print("Steps moyens (100 derniers épisodes) :", np.mean(last_steps))
    if last_rewards:
        print("Reward moyen (100 derniers épisodes) :", np.mean(last_rewards))

    # Save experiment (history + summary)
    save_experiment_results(
        algorithm="bruteforce",
        nb_episodes=nb_episodes,
        max_steps=max_steps,
        total_steps=total_steps,
        total_rewards=total_rewards,
        extra={
            "note": "random policy baseline",
            "last_100": {
                "episodes": len(last_steps),
                "mean_steps": float(np.mean(last_steps)) if last_steps else None,
                "std_steps": float(np.std(last_steps)) if last_steps else None,
                "mean_reward": float(np.mean(last_rewards)) if last_rewards else None,
                "std_reward": float(np.std(last_rewards)) if last_rewards else None,
            },
        }
    )

    save_training_plots(total_steps, total_rewards, "bruteforce")

    return total_steps, total_rewards


if __name__ == "__main__":

    episodes = int(input("Nombre d'episodes : "))

    brute_force_taxi(episodes)