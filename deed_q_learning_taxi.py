import random
from collections import deque

import gymnasium as gym
import numpy as np
#torch pour réseau de neurones
import torch
import torch.nn as nn
import torch.optim as optim

from save_results import save_experiment_results
from plots import save_training_plots

#Céation du réseau de neurones 
# state_size  = nombre d'états possibles
# action_size = nombre d'actions possibles
# hidden_dim  = taille des couches cachées
class deep_Q_Learning(nn.Module):
    def __init__(self, state_size: int, action_size: int, hidden_dim: int = 128):
        super().__init__()
        #Création des couches
        # Sequential => les couches sont appliquées les unes après les autrs
        self.net = nn.Sequential(
            # Transformation de l'entrée (exple : 500 valeurs -> 128 neurones)
            nn.Linear(state_size, hidden_dim),
            # ReLu : fonction d'activation , permet au réseau d'apprendre des relations complexes
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_size), #Sorties 6 valeurs (Car 6 actions)
        )
    # on passe les données dans le réseau
    def forward(self, x):
        return self.net(x)

#Mémoire de l'agent , stockage des expériences
class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    # Ajout des expériences dans la mémoire
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    # Extraction aléatoire des expériences pour l'apprentissage
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.array, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)



# Taxi a 500 états.
# Mais le réseau préfère recevoir un vecteur.
# Donc on transforme l’état
def one_hot_state(state: int, state_size: int) -> np.ndarray:
    vec = np.zeros(state_size, dtype=np.float32)
    vec[state] = 1.0
    return vec


def dqn_taxi(
    nb_episodes: int = 5000, #nombre total d'épisodes d'entraînement
    max_steps: int = 200, #limite de steps par épisode
    gamma: float = 0.99, #facteur de discount pour les récompenses futures
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.999,
    target_update: int = 1000,
    buffer_capacity: int = 100_000,
    render: bool = False,
    env_name: str = "Taxi-v3",
):
    """
    Deep Q-Learning sur Taxi-v3 avec:
    - one-hot encoding des 500 états
    - réseau MLP simple
    - experience replay + target network
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = gym.make(env_name, render_mode="human" if render else None)
    state_size = env.observation_space.n
    action_size = env.action_space.n

    # Création des réseaux
    # policy_net = réseau de neurones principal (apprentissage)
    policy_net = deep_Q_Learning(state_size, action_size).to(device)
    # target_net = réseau de neurones cible (pour stabiliser l'apprentissage)
    target_net = deep_Q_Learning(state_size, action_size).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
    replay_buffer = ReplayBuffer(capacity=buffer_capacity)

    epsilon = epsilon_start
    total_rewards = []
    total_steps = []

    step_count = 0

    for episode in range(nb_episodes):
        state, _ = env.reset()
        episode_reward = 0

        for t in range(max_steps):
            if render:
                env.render()

            # epsilon-greedy
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                s = torch.from_numpy(one_hot_state(state, state_size)).unsqueeze(0).to(device)
                with torch.no_grad():
                    q_values = policy_net(s)
                action = int(torch.argmax(q_values, dim=1).item())

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # stocke dans le buffer
            replay_buffer.push(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward
            step_count += 1

            # apprentissage à partir du buffer
            if len(replay_buffer) >= batch_size:
                batch_state, batch_action, batch_reward, batch_next_state, batch_done = replay_buffer.sample(
                    batch_size
                )

                # tensors
                batch_state_t = torch.from_numpy(
                    np.stack([one_hot_state(s, state_size) for s in batch_state])
                ).to(device)
                batch_next_state_t = torch.from_numpy(
                    np.stack([one_hot_state(s, state_size) for s in batch_next_state])
                ).to(device)
                batch_action_t = torch.from_numpy(batch_action.astype(np.int64)).unsqueeze(1).to(
                    device
                )
                batch_reward_t = torch.from_numpy(batch_reward.astype(np.float32)).to(device)
                batch_done_t = torch.from_numpy(batch_done.astype(np.float32)).to(device)

                # Q(s,a) Le réseau prédit les Q values 
                q_values = policy_net(batch_state_t).gather(1, batch_action_t).squeeze(1)

                # max_a' Q_target(s', a')
                with torch.no_grad():
                    next_q_values = target_net(batch_next_state_t).max(1)[0]
                    #Formule DQN 
                    target = batch_reward_t + gamma * next_q_values * (1.0 - batch_done_t)

                # Calcul de la perte (erreur entre prédiction et cible)
                loss = nn.functional.mse_loss(q_values, target)

                optimizer.zero_grad()
                #calcul du gradient de la perte
                loss.backward()
                #mise à jour des poids du réseau
                optimizer.step()

            # mise à jour du réseau cible
            if step_count % target_update == 0:
                target_net.load_state_dict(policy_net.state_dict())

            if done:
                total_steps.append(t + 1)
                break

        total_rewards.append(episode_reward)

        # decay epsilon
        epsilon = max(epsilon * epsilon_decay, epsilon_end)

    env.close()

    # Stats sur les 100 derniers épisodes
    last_steps = total_steps[-100:] if len(total_steps) >= 100 else total_steps
    last_rewards = total_rewards[-100:] if len(total_rewards) >= 100 else total_rewards

    save_experiment_results(
        algorithm="dqn",
        nb_episodes=nb_episodes,
        max_steps=max_steps,
        total_steps=total_steps,
        total_rewards=total_rewards,
        extra={
            "gamma": gamma,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epsilon_start": epsilon_start,
            "epsilon_end": epsilon_end,
            "epsilon_decay": epsilon_decay,
            "target_update": target_update,
            "buffer_capacity": buffer_capacity,
            "last_100": {
                "episodes": len(last_steps),
                "mean_steps": float(np.mean(last_steps)) if last_steps else None,
                "std_steps": float(np.std(last_steps)) if last_steps else None,
                "mean_reward": float(np.mean(last_rewards)) if last_rewards else None,
                "std_reward": float(np.std(last_rewards)) if last_rewards else None,
            },
        },
    )

    save_training_plots(total_steps, total_rewards, "dqn")

    # résumé terminal
    print("\n===== RÉSULTATS DQN =====")
    print("Episodes :", nb_episodes)
    if total_steps:
        print("Steps moyens pour finir le jeu :", np.mean(total_steps))
    if total_rewards:
        print("Reward moyenne :", np.mean(total_rewards))
    if last_steps:
        print("Steps moyens (100 derniers épisodes) :", np.mean(last_steps))
    if last_rewards:
        print("Reward moyenne (100 derniers épisodes) :", np.mean(last_rewards))

    return policy_net, total_steps, total_rewards


if __name__ == "__main__":
    dqn_taxi(nb_episodes=2000)

