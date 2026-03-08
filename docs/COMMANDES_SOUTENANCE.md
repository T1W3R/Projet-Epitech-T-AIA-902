# 🎓 Commandes de Présentation pour la Soutenance

Ce document regroupe les différentes commandes terminales pour lancer toutes les animations visuelles en direct lors de la soutenance. 

### L'Argument Magique `--skip X` ⏳
Chaque script d'animation a été spécialement codé avec un argument `--skip X` : cela force le programme à s'auto-entraîner en silence extrêmement vite sur **X** épisodes, et n'ouvre la fenêtre d'animation qu'après.
C'est indispensable pour montrer en direct le comportement "avant / après" d'un même algorithme face au Jury.

> **Note :** Placez-vous à la racine du projet (`Taxi-Driver`) et assurez-vous d'avoir l'environnement chargé (`source venv/bin/activate`) pour lancer ces scripts.

---

## 1. Q-Learning Tabulaire (Apprentissage Instantané)
Cette visualisation montre l'agent et la gigantesque Table Q (500x6) simultanément.

* **Mode "Nouveau Né" (Exploration) :**
  ```bash
  python src/single_passenger/live_q_learning_viz.py
  ```
  **À expliquer au jury :** "Le taxi est ignorant. Il teste au hasard. À *chaque* étape, la case correspondante du tableur clignote en jaune et met à jour sa valeur selon la récompense immédiate."

* **Mode "Expérimenté" (Exploitation) :**
  ```bash
  python src/single_passenger/live_q_learning_viz.py --skip 500
  ```
  **À expliquer au jury :** "Le réseau a 500 parties d'expérience. La grille ressemble à une carte thermique avec l'autoroute des bons choix en rouge chaud, et les impasses en bleu froid. Le taxi fonce à la destination sans erreur."

---

## 2. Monte Carlo Tabulaire (Apprentissage Différé)
Contrairement au Q-Learning, Monte Carlo ne tire de leçons qu'à la *fin d'une partie*.

* **Entraînement en cours (sans environnement 2D) :**
  ```bash
  python src/single_passenger/live_monte_carlo_viz.py
  ```
  **À expliquer au jury :** "Pour lui, on a retiré l'affichage du Taxi car Monte Carlo joue tout un épisode jusqu'au bout. À la fin, tous les blocs jaunes s'allument sur la Table pour marquer le chemin emprunté par l'épisode, et toutes leurs valeurs sont mises à jour en fonction du gain (ou de l'accident) final de l'épisode !"


* **Visualisation plus avancée :**
  ```bash
  python src/single_passenger/live_monte_carlo_viz.py --skip 500
  ```

---

## 3. Deep Q-Network (Réseaux de Neurones / IA Moderne)
L'affichage a été repensé sans Table (puisqu'il n'y en a théoriquement pas), mais avec les rouages du véritable modèle `PyTorch`.

* **Démonstration "Du Hasard à la Structure" :**
  ```bash
  python src/single_passenger/live_dqn_viz.py
  ```
  **À expliquer au jury :** "Regardez l'animation en bas : le Replay Buffer. Le Taxi avance au hasard mais ne tire aucune conclusion sur ses actions. À la place, il ajoute ce mouvement dans ce tampon de mémoire long-terme. Ce n'est que lorsque la limite (Batch Size = 64) est franchie que l'écran crashe au rouge flash : L'algorithme pioche un mini-batch au hasard dans son pot-pourri de souvenirs diversifiés et recalcule la couche linéaire de Cerveau par Backpropagation !"

* **Le Maître de l'Environnement (Les synapses affutés) :**
  ```bash
  python src/single_passenger/live_dqn_viz.py --skip 2500
  ```
  **À expliquer au jury :** "L'Experience Replay buffer clignote avec 100% de remplissage (le DQN n'oublie jamais). Si on regarde l'animation en haut à droite, le Cerveau n'hésite plus du tout : dès que l'État du Taxi entre dans le réseau, une solution verte perce les poids pour déclencher net l'action calculée."

---

## 4. Commandes `main.py` — Entraînement & Évaluation

Ces commandes utilisent le script `main.py` (sans visualisation Tkinter). Elles servent à **entraîner, évaluer et comparer** les agents en mode terminal, avec ou sans rendu visuel ANSI.

> **Note :** Remplacer `single_passenger` par `multi_passenger` pour lancer les mêmes commandes sur l'environnement multi-passagers.

---

### 4.1 Mode `--render` — Voir chaque étape en direct (ANSI)

Affiche l'état de la grille dans le terminal à **chaque step** de chaque épisode.

> **`--render_delay`** : délai en secondes entre chaque step (défaut : `0.5s`). Utiliser `0.25` pour x4 vitesse, `1.0` pour ralentir.

```bash
# Single passenger
python src/single_passenger/main.py --agent qlearning --episodes 10 --render
python src/single_passenger/main.py --agent montecarlo --episodes 10 --render
python src/single_passenger/main.py --agent dqn --episodes 10 --render

# Multi passenger
python src/multi_passenger/main.py --agent qlearning --episodes 10 --render
python src/multi_passenger/main.py --agent dqn --episodes 10 --render

# Avec vitesse personnalisée
python src/multi_passenger/main.py --agent qlearning --episodes 10 --render --render_delay 0.25
```

### 4.2 Mode `--render_every N` — Rendu 1 épisode sur N

Moins verbeux : rend uniquement **1 épisode toutes les N itérations**. Le délai est contrôlable via `--render_delay` (défaut `0.5s`).

```bash
# Défaut (0.5s/step)
python src/single_passenger/main.py --agent qlearning --episodes 1000 --render_every 100
python src/multi_passenger/main.py --agent qlearning --episodes 1000 --render_every 100

# Rapide (0.25s/step = x2)
python src/multi_passenger/main.py --agent qlearning --episodes 1000 --render_every 100 --render_delay 0.25

# Très rapide (0.1s/step)
python src/multi_passenger/main.py --agent qlearning --episodes 1000 --render_every 100 --render_delay 0.1
```

---

### 4.3 Mode `time_limited` — Paramètres optimaux garantis

Le mode `time_limited` **impose automatiquement les hyperparamètres optimaux** et force un nombre minimum d'épisodes pour garantir la convergence. À la fin de l'entraînement, il lance **1 épisode final rendu** pour montrer la politique apprise.

| Agent | Épisodes min. forcés |
|---|---|
| Q-Learning | 5 000 |
| SARSA | 5 000 |
| Monte Carlo | 5 000 |
| DQN (single) | 1 000 |
| DQN (multi) | 2 000 |

```bash
# Single passenger
python src/single_passenger/main.py --mode time_limited --agent qlearning
python src/single_passenger/main.py --mode time_limited --agent sarsa
python src/single_passenger/main.py --mode time_limited --agent montecarlo
python src/single_passenger/main.py --mode time_limited --agent dqn

# Multi passenger
python src/multi_passenger/main.py --mode time_limited --agent qlearning
python src/multi_passenger/main.py --mode time_limited --agent sarsa
python src/multi_passenger/main.py --mode time_limited --agent montecarlo
python src/multi_passenger/main.py --mode time_limited --agent dqn
```

---

### 4.4 Mode `user` (défaut) — Contrôle total des paramètres

Mode libre : on choisit l'agent et le nombre d'épisodes. Aucun paramètre n'est forcé.

```bash
# Exemples classiques
python src/single_passenger/main.py --agent bruteforce --episodes 50
python src/single_passenger/main.py --agent rulebased --episodes 50
python src/single_passenger/main.py --agent qlearning --episodes 500

python src/multi_passenger/main.py --agent qlearning --episodes 500
python src/multi_passenger/main.py --agent dqn --episodes 1000
```

---

### 4.5 Multi-passenger uniquement — Sauvegarde / Chargement de modèle

Le `main.py` multi-passenger supporte la persistance du modèle entraîné (utile pour le DQN).

```bash
# Sauvegarder le modèle après entraînement
python src/multi_passenger/main.py --mode time_limited --agent dqn --save_model models/multi_passenger/dqn/dqn_multi_nouveau.pth

# Charger un modèle pré-entraîné et l'évaluer directement
python src/multi_passenger/main.py --agent dqn --episodes 1 --load_model models/multi_passenger/dqn/dqn_multi_passenger_action_masking.pth --render
```

---

### 4.6 Notes sur l'Optimisation du DQN (Multi-Passenger) 🛠️

Bien que le Deep Q-Learning (DQN) ne soit théoriquement pas la méthode la plus adaptée pour résoudre un environnement discret strict comme un labyrinthe (Town Gridworld) comparé au Q-Learning Tabulaire, d'importantes optimisations ont été réalisées pour forcer la convergence du réseau de neurones face au défi des 2 passagers (14 400 états) :

1. **Action Masking (Le plus impactant)** : La suppression des actions illégales (foncer dans un mur, faux pickup) directement dans le tenseur Pytorch (Q-Values à `-1e9`). Sans cela, la probabilité statistique aléatoire de trouver l'ordre exact "Prendre P1 -> Poser P1 -> Prendre P2 -> Poser P2" était proche de zéro (Sparse Reward total empéchant le constructeur d'apprendre de ses échecs).
2. **Dense Reward Shaping** : Remplacement de la simple pénalité de `-1` par pas, par un calcul de distance de Manhattan inverse `(-1 - (distance * 0.1))`. Le DQN a ainsi eu des "miettes de pain" régulières qui ont guidé ses gradients vers sa cible.
3. **Double DQN (Target Network)** : Découplage du réseau qui choisit l'action de celui qui évalue l'état, réduisant dramatiquement la sur-estimation catastrophique des récompenses futures inhérente aux algorithmes Q-Learning.
4. **Représentation Spatiale (Input Layer de 18 dims)** : Remplacer l'état unique chiffré par un vecteur détaillé de coordonnées spatiales en 18 dimensions décomposées (`taxi_x, taxi_y, P1_x, P1_dest_x...`) et de flags booléens isolés, permettant aux neurones de faire des inférences de type convolutif sur les distances.

Grâce à cette sur-ingéniérie, le DQN parvient tout de même à atteindre les scores parfaits sur ce puzzle séquentiel complexe.
